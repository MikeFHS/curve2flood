from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
import polars.selectors as cs
from numba import njit, prange

from curve2flood._log import LOG
from curve2flood.config import Config, is_parquet

if TYPE_CHECKING:
    import pandas as pd


def calculate_interpolated_curvefile(CurveParamFileName: str, COMID_Unique_Flow: dict, TW_MultFact: float) -> pd.DataFrame:
    """Evaluate the curve file's rating curves at each reach's flow.

    Depth, top width and velocity follow ``a * Q**b`` power laws, and WSE is
    the depth plus the cell's ``BaseElev``.  Cells more than two standard
    deviations from their reach's mean are dropped, and top widths are scaled
    by ``TW_MultFact``.
    """
    # Imported here: only curve files need pandas
    import pandas as pd

    from curve2flood.spreaders.multi_point import filter_outliers

    LOG.debug('\nOpening and Reading ' + CurveParamFileName)

    if is_parquet(CurveParamFileName):
        curve_df = pd.read_parquet(CurveParamFileName)
    else:
        curve_df = pd.read_csv(CurveParamFileName)

    # Add COMID flow information
    comid_flow_df = pd.DataFrame(COMID_Unique_Flow.items(), columns=['COMID', 'Flow'])
    curve_df = curve_df.merge(comid_flow_df, on="COMID", how="left")

    curve_df['Depth'] = curve_df['depth_a']*curve_df['Flow']**curve_df['depth_b']
    curve_df['TopWidth'] = curve_df['tw_a']*curve_df['Flow']**curve_df['tw_b']
    curve_df['Velocity'] = curve_df['vel_a']*curve_df['Flow']**curve_df['vel_b']
    curve_df = curve_df[curve_df['Depth']>0]
    curve_df = curve_df[curve_df['TopWidth']>0]
    curve_df['WSE'] = curve_df['Depth'] + curve_df['BaseElev']

    curve_df = filter_outliers(curve_df)

    curve_df['TopWidth'] = curve_df['TopWidth'].astype(np.float32) * np.float32(TW_MultFact)

    return curve_df

def Calculate_TW_D_V_ForEachCOMID_CurveFile(CurveParamFileName: str, COMID_Unique_Flow: dict, COMID_Unique, T_Rast, W_Rast, S_Rast, TW_MultFact):
    """Fill the top-width, WSE and slope rasters from the curve file for one event.

    Returns ``(COMID_Unique_TW, COMID_Unique_Depth, TopWidthMax, T_Rast,
    W_Rast, S_Rast)``: each reach's median top width and depth (0 for reaches
    without curves), and the largest of those top widths.
    """
    import pandas as pd

    curve_df = calculate_interpolated_curvefile(CurveParamFileName, COMID_Unique_Flow, TW_MultFact)

    T_Rast[curve_df['Row'], curve_df['Col']] = curve_df['TopWidth']
    W_Rast[curve_df['Row'], curve_df['Col']] = curve_df['WSE']
    if S_Rast is not None:
        S_Rast[curve_df['Row'], curve_df['Col']] = curve_df['Slope']

    median_values = curve_df.groupby('COMID').agg({'TopWidth': 'median', 'Depth': 'median'})

    # Map results back to the unique COMID list
    comid_result_df = pd.DataFrame({'COMID': COMID_Unique})
    comid_result_df = comid_result_df.merge(median_values, on='COMID', how='left').fillna(0)

    comid_result_df['TopWidth'] = comid_result_df['TopWidth'].astype(np.float32)
    comid_result_df['Depth'] = comid_result_df['Depth'].astype(np.float32)

    COMID_Unique_TW = comid_result_df.set_index('COMID')['TopWidth'].to_dict()
    COMID_Unique_Depth = comid_result_df.set_index('COMID')['Depth'].to_dict()

    TopWidthMax = comid_result_df['TopWidth'].max()

    return (
        COMID_Unique_TW,
        COMID_Unique_Depth,
        TopWidthMax,
        T_Rast,
        W_Rast,
        S_Rast,
    )

# ARC writes a cell's baseflow as its QBaseflow, but puts the flow that stands for it among the cell's VDT flows
# ARC_BASEFLOW_MARGIN (its BASEFLOW_MARGIN, arc.rating_curve) below it. So a flow up to BASEFLOW_REACH below QBaseflow
# is taken for the baseflow: ARC's margin and half as much again, for a QBaseflow and flows rounded to 3 decimals
# apart, and FLOAT32_REACH of QBaseflow (two float32 spacings) more, as both are read as float32
ARC_BASEFLOW_MARGIN = 0.001
BASEFLOW_REACH = 1.5 * ARC_BASEFLOW_MARGIN
FLOAT32_REACH = 2.0 ** -22

@njit("float32(float32, float32[:], float32[:])", cache=True)
def Find_TopWidth_at_Baseflow_when_using_VDT(QB, flow_values, top_width_values):
    """Top width at the baseflow ``QB``: at the first VDT flow that is at least ``QB``, or that falls short of it by
    no more than ``BASEFLOW_REACH`` (and ``FLOAT32_REACH`` of it), as the flow ARC puts just below the baseflow, in
    its place, does.  Without such a flow (a cell ARC gave none), that is the first flow at or above ``QB``.

    Returns the last top width when ``QB`` is above every flow.
    """
    lowest = np.float32(np.float64(QB) - BASEFLOW_REACH - abs(np.float64(QB)) * FLOAT32_REACH)
    idx = np.searchsorted(flow_values, lowest, side="left")
    if idx >= len(flow_values):
        return top_width_values[-1]
    else:
        return top_width_values[idx]

@njit(cache=True)
def top_widths_at_baseflow(qb, flow_values, top_width_values):
    """``Find_TopWidth_at_Baseflow_when_using_VDT`` of each VDT row (float32 baseflows ``qb``, and flows and top
    widths a row each), float32."""
    out = np.empty(qb.size, dtype=np.float32)
    for i in range(qb.size):
        out[i] = Find_TopWidth_at_Baseflow_when_using_VDT(qb[i], flow_values[i], top_width_values[i])

    return out

@njit("float32(float32[:], float32[:], float32)", cache=True)
def interp1d_numba(x: np.ndarray, y: np.ndarray, xi: float) -> float:
    """Linearly interpolate ``y(x)`` at ``xi``, extrapolating from the end segments.

    ``x`` must be sorted.  Same as SciPy's ``interp1d(..., fill_value='extrapolate')``.
    """
    n = len(x)

    if xi <= x[0]:
        # extrapolate left
        return y[0] + (xi - x[0]) * (y[1] - y[0]) / (x[1] - x[0]) if (x[1] - x[0]) != 0 else y[0]
    elif xi >= x[n - 1]:
        # extrapolate right
        return y[n - 2] + (xi - x[n - 2]) * (y[n - 1] - y[n - 2]) / (x[n - 1] - x[n - 2]) if (x[n - 1] - x[n - 2]) != 0 else y[n - 1]

    # binary search for correct interval
    low = 0
    high = n - 1
    while high - low > 1:
        mid = (high + low) // 2
        if x[mid] > xi:
            high = mid
        else:
            low = mid

    # linear interpolation
    x0 = x[low]
    x1 = x[high]
    y0 = y[low]
    y1 = y[high]

    return y0 + (xi - x0) * (y1 - y0) / (x1 - x0) if (x1 - x0) != 0 else y0

@njit(cache=True)
def vdt_interpolate(flow: np.ndarray,
                    qb: np.ndarray,
                    flow_values: np.ndarray,
                    top_width_values: np.ndarray,
                    wse_values: np.ndarray,
                    vel_values: np.ndarray,
                    elev: np.ndarray,
                    tw_mult_fact: np.ndarray) -> tuple[np.ndarray, ...]:
    """Interpolate each VDT row's curves at its flow.

    Returns ``(top_width, depth, wse, velocity)``.  Flows above a row's largest
    flow take its last values.  Smaller flows are interpolated linearly (and
    extrapolated below the first flow), with the WSE kept at or above the
    cell's elevation ``elev`` and the depth at least 1 mm.  Depths are
    measured from ``elev``.  The top width is at least the top
    width at baseflow ``qb`` (``Find_TopWidth_at_Baseflow_when_using_VDT``),
    and is then multiplied by ``tw_mult_fact``.
    """
    top_width = np.empty_like(flow)
    depth = np.empty_like(flow)
    wse = np.empty_like(flow)
    baseflow_tw = np.empty_like(flow)
    vel = np.empty_like(flow)

    for i in range(len(flow)):
        top_width[i], depth[i], wse[i], vel[i], baseflow_tw[i] = _interpolate_cell(
            flow[i], qb[i], flow_values[i], top_width_values[i], wse_values[i], vel_values[i], elev[i])

    # Ensure TopWidth respects baseflow and scale
    top_width = np.maximum(top_width, baseflow_tw) * tw_mult_fact

    return top_width, depth, wse, vel

@njit(cache=True, inline="always")
def _interpolate_cell(flow, qb, flow_values, top_width_values, wse_values, vel_values, elev):
    """One VDT row's ``vdt_interpolate``: its top width (not yet at least the baseflow's, nor scaled), depth, WSE,
    velocity and top width at baseflow, float32."""
    if flow >= flow_values[-1]:
        # Above the maximum flow value
        top_width = top_width_values[-1]
        wse = wse_values[-1]
        depth = wse - elev
        vel = vel_values[-1]
    else:
        # Interpolate
        wse = interp1d_numba(flow_values, wse_values, flow)
        top_width = max(interp1d_numba(flow_values, top_width_values, flow), 0.0)
        wse = max(wse, elev)
        depth = max(wse - elev, 0.001)
        vel = max(interp1d_numba(flow_values, vel_values, flow), 0.0)

    return (np.float32(top_width), np.float32(depth), np.float32(wse), np.float32(vel),
            Find_TopWidth_at_Baseflow_when_using_VDT(qb, flow_values, top_width_values))

@njit(cache=True, inline="always")
def _round_2(value):
    """A float32 rounded to the centimetre as polars rounds it: in float64, half to even."""
    return np.float32(np.rint(np.float64(value) * 100.0) / 100.0)

@njit(cache=True, inline="always")
def _nearest_rank(n, quantile):
    """The rank of polars' ``'nearest'`` quantile of ``n`` values: ``(n - 1) * quantile``, rounded half away from
    0, as Rust rounds."""
    position = (n - 1) * quantile
    rank = np.floor(position)
    if position - rank >= 0.5:
        rank += 1.0
    return int(rank)

@njit(cache=True, parallel=True)
def _interpolate_simulations(flows, reach, qb, flow_values, top_width_values, wse_values, vel_values, elev,
                             tw_mult_fact):
    """``vdt_interpolate`` of each VDT row at each of its simulations' flows (its reach's, ``flows[reach[i], s]``,
    as float32), with ``calculate_interpolated_vdt``'s rounding: ``(top_width, depth, wse, valid)``, the top width
    and WSE rounded to the centimetre, and ``valid`` where none of them, the depth and the velocity is NaN.  The
    depth is the first simulation's alone (only its reaches' depths are ever told); the velocity, needed only to
    find outliers, is worked out again there (``_keep_within_velocity_percentiles``)."""
    n = reach.size
    sims = flows.shape[1]
    top_width = np.empty((n, sims), dtype=np.float32)
    depth = np.empty(n, dtype=np.float32)
    wse = np.empty((n, sims), dtype=np.float32)
    valid = np.empty((n, sims), dtype=np.bool_)
    for i in prange(n):
        for s in range(sims):
            t, d, w, v, baseflow = _interpolate_cell(np.float32(flows[reach[i], s]), qb[i], flow_values[i],
                                                     top_width_values[i], wse_values[i], vel_values[i], elev[i])
            t = np.maximum(t, baseflow) * tw_mult_fact
            valid[i, s] = not (np.isnan(t) or np.isnan(d) or np.isnan(w) or np.isnan(v))
            top_width[i, s] = _round_2(t)
            if s == 0:
                depth[i] = d
            wse[i, s] = _round_2(w)

    return top_width, depth, wse, valid

@njit(cache=True, parallel=True)
def _keep_within_velocity_percentiles(order, starts, kept, flows, reach, qb, flow_values, top_width_values,
                                      wse_values, vel_values, elev):
    """``_keep_within_percentiles`` of the rows' velocities (``_interpolate_simulations``'), each worked out as
    it is needed rather than kept for every row and simulation."""
    sims = kept.shape[1]
    for g in prange(starts.size - 1):
        rows = order[starts[g]:starts[g + 1]]
        velocity = np.empty(rows.size, dtype=np.float32)
        buffer = np.empty(rows.size, dtype=np.float32)
        for s in range(sims):
            m = 0
            for k in range(rows.size):
                r = rows[k]
                if kept[r, s]:
                    _, _, _, v, _ = _interpolate_cell(np.float32(flows[reach[r], s]), qb[r], flow_values[r],
                                                      top_width_values[r], wse_values[r], vel_values[r], elev[r])
                    velocity[k] = _round_2(v)
                    buffer[m] = velocity[k]
                    m += 1

            if m == 0:
                continue

            ranked = np.sort(buffer[:m])
            low = ranked[_nearest_rank(m, 0.01)]
            high = ranked[_nearest_rank(m, 0.99)]
            for k in range(rows.size):
                r = rows[k]
                if kept[r, s] and not (low <= velocity[k] <= high):
                    kept[r, s] = False

@njit(cache=True, parallel=True)
def _keep_within_percentiles(order, starts, values, kept):
    """In each group (rows ``order[starts[g]:starts[g + 1]]``) and simulation (column), keep only the kept rows whose
    value is between their 1st and 99th percentiles, both kept: polars' ``quantile`` (``'nearest'``) of each, over
    the group, and ``is_between``."""
    sims = values.shape[1]
    for g in prange(starts.size - 1):
        rows = order[starts[g]:starts[g + 1]]
        buffer = np.empty(rows.size, dtype=values.dtype)
        for s in range(sims):
            m = 0
            for r in rows:
                if kept[r, s]:
                    buffer[m] = values[r, s]
                    m += 1

            if m == 0:
                continue

            ranked = np.sort(buffer[:m])
            low = ranked[_nearest_rank(m, 0.01)]
            high = ranked[_nearest_rank(m, 0.99)]
            for r in rows:
                if kept[r, s] and not (low <= values[r, s] <= high):
                    kept[r, s] = False

@njit(cache=True, parallel=True)
def _group_medians(order, starts, values, kept):
    """Each group's (see ``_keep_within_percentiles``) median of its kept values in each simulation, as polars'
    ``median`` of float32: the middle value, or between the two middle ones in float64; NaN for none."""
    sims = values.shape[1]
    medians = np.full((starts.size - 1, sims), np.nan, dtype=np.float32)
    for g in prange(starts.size - 1):
        rows = order[starts[g]:starts[g + 1]]
        buffer = np.empty(rows.size, dtype=values.dtype)
        for s in range(sims):
            m = 0
            for r in rows:
                if kept[r, s]:
                    buffer[m] = values[r, s]
                    m += 1

            if m == 0:
                continue

            ranked = np.sort(buffer[:m])
            if m % 2:
                medians[g, s] = ranked[m // 2]
            else:
                lower = np.float64(ranked[m // 2 - 1])
                upper = np.float64(ranked[m // 2])
                medians[g, s] = np.float32(lower + (upper - lower) * 0.5)

    return medians

@dataclass
class VdtSimulations:
    """A VDT database interpolated at the flows of each of several simulations, as ``calculate_interpolated_vdt``
    interpolates it at one event's (see ``simulate_vdt``).

    ``rows`` are the VDT's rows with a flow, in its order, and ``comid``,
    ``row``, ``col`` theirs; ``top_width`` (None unless asked for) and
    ``wse`` are rows by simulations, float32, ``depth`` the first
    simulation's, and ``kept`` where a row is in the simulation's table (not
    NaN, nor an outlier of its reach).  The rows of each reach are
    ``order[starts[g]:starts[g + 1]]``, reach ``reaches[g]``.
    """
    rows: np.ndarray
    comid: np.ndarray
    row: np.ndarray
    col: np.ndarray
    top_width: np.ndarray | None
    depth: np.ndarray
    wse: np.ndarray
    kept: np.ndarray
    order: np.ndarray
    starts: np.ndarray
    reaches: np.ndarray

    @property
    def simulations(self) -> int:
        return self.kept.shape[1]

    def table(self, vdt_df: pl.DataFrame, simulation: int) -> pl.DataFrame:
        """Simulation ``simulation``'s table of ``COMID``, ``Row``, ``Col``, ``Elev`` and ``WSE``, its rows as
        ``calculate_interpolated_vdt`` keeps them (``vdt_df`` is the VDT database they were made from)."""
        kept = self.kept[:, simulation]
        at = self.rows[kept]
        return pl.DataFrame({
            'COMID': vdt_df['COMID'].gather(at), 'Row': self.row[kept].astype(np.int32),
            'Col': self.col[kept].astype(np.int32), 'Elev': vdt_df['Elev'].gather(at),
            'WSE': self.wse[kept, simulation]})


def simulate_vdt(vdt_df: pl.DataFrame, reach_ids: np.ndarray, flows: np.ndarray, TW_MultFact: float,
                 with_top_width: bool = True) -> VdtSimulations:
    """``calculate_interpolated_vdt`` at the flows of each of several simulations at once: ``flows[r, s]`` is reach
    ``reach_ids[r]``'s flow in simulation ``s`` (see ``VdtSimulations``).  Each simulation's rows and values are
    those ``calculate_interpolated_vdt`` gives at ``dict(zip(reach_ids, flows[:, s]))``, to the last bit; the top
    widths are kept with ``with_top_width``."""
    reach_ids = np.asarray(reach_ids, dtype=np.int64)
    by_id = np.argsort(reach_ids, kind='stable')
    comid = vdt_df['COMID'].to_numpy().astype(np.int64)
    at = np.minimum(np.searchsorted(reach_ids[by_id], comid), max(reach_ids.size - 1, 0))
    has_flow = reach_ids.size > 0
    with_flow = (reach_ids[by_id][at] == comid) if has_flow else np.zeros(comid.size, dtype=np.bool_)
    rows = np.flatnonzero(with_flow)
    reach = by_id[at[rows]]
    comid = comid[rows]

    every_row = rows.size == vdt_df.height

    def column(name):
        values = vdt_df[name].to_numpy()
        return (values if every_row else values[rows]).astype(np.float32, copy=False)

    def curves(prefix):
        # As float32 straight away (the float64 calculate_interpolated_vdt makes on the way is rounded the same)
        table = vdt_df.select(cs.starts_with(prefix).cast(pl.Float64).cast(pl.Float32))
        return np.ascontiguousarray(table.to_numpy() if every_row else table.to_numpy()[rows])

    flows = np.ascontiguousarray(flows, dtype=np.float64)
    curve_columns = (column('QBaseflow'), curves('q_'), curves('t_'), curves('wse_'), curves('v_'), column('Elev'))
    top_width, depth, wse, kept = _interpolate_simulations(flows, reach, *curve_columns, np.float32(TW_MultFact))

    # Each reach's rows, and its outliers dropped: by top width, then by velocity
    order = np.argsort(comid, kind='stable')
    starts = np.flatnonzero(np.r_[True, comid[order][1:] != comid[order][:-1]]) if comid.size else np.empty(0, int)
    reaches = comid[order][starts]
    starts = np.append(starts, comid.size).astype(np.int64)
    _keep_within_percentiles(order, starts, top_width, kept)
    _keep_within_velocity_percentiles(order, starts, kept, flows, reach, *curve_columns)
    del curve_columns
    return VdtSimulations(rows, comid, vdt_df['Row'].to_numpy()[rows].astype(np.int64),
                          vdt_df['Col'].to_numpy()[rows].astype(np.int64), top_width if with_top_width else None,
                          depth, wse, kept, order, starts, reaches)


def stream_cell_simulations(simulations: VdtSimulations, cells: np.ndarray, ncols: int, COMID_Unique,
                            TopWidthPlausibleLimit: float, flows: np.ndarray, reach_ids: np.ndarray,
                            quiet: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``Calculate_TW_D_V_ForEachCOMID_VDTDatabase`` and ``Calculate_Depth_TopWidth_TWMax_Velocity`` of each
    simulation: each stream cell's top width (-1 for none) and WSE (NaN for none), simulations by stream cells
    (``cells``, flat indices, ascending), and each simulation's largest median top width of a reach, capped at
    ``TopWidthPlausibleLimit``.  Without ``quiet``, the first simulation's reaches wider than the limit are named,
    their flows from ``flows`` (by ``reach_ids``)."""
    n = simulations.simulations
    T = np.full((n, cells.size), -1.0, dtype=np.float32)
    W = np.full((n, cells.size), np.nan, dtype=np.float32)
    flat = simulations.row * ncols + simulations.col
    at = np.minimum(np.searchsorted(cells, flat), max(cells.size - 1, 0))
    stream = (cells[at] == flat) if cells.size else np.zeros(flat.size, dtype=np.bool_)
    _set_stream_cells(at, stream, simulations.top_width, simulations.wse, simulations.kept, T, W)

    widths = _group_medians(simulations.order, simulations.starts, simulations.top_width, simulations.kept)
    # The reaches with stream cells; the others don't count
    listed = np.isin(simulations.reaches, np.asarray(COMID_Unique, dtype=np.int64))
    TW_m = np.zeros(n, dtype=np.float64)
    for s in range(n):
        values = widths[listed, s]
        values = values[~np.isnan(values)]
        if values.size:
            TW_m[s] = min(float(values.max()), TopWidthPlausibleLimit)

    LOG.info('Maximum Top Width = ' + str(TW_m[0] if n else 0.0))

    if not quiet and n:
        depths = _group_medians(simulations.order, simulations.starts, simulations.depth[:, None],
                                np.ascontiguousarray(simulations.kept[:, :1]))
        flow_of = dict(zip(np.asarray(reach_ids).tolist(), flows[:, 0].tolist()))
        for g in np.flatnonzero(listed & (widths[:, 0] > TopWidthPlausibleLimit)):
            comid = int(simulations.reaches[g])
            LOG.warning(f"Reach {comid} (flow {flow_of.get(comid)}, depth {depths[g, 0]}) has a median top width of "
                        f"{widths[g, 0]}, above TopWidthPlausibleLimit; it is capped there.")
            
    return T, W, TW_m

@njit(cache=True, parallel=True)
def _set_stream_cells(at, stream, top_width, wse, kept, T, W):
    """``T[s, at[i]]`` and ``W[s, at[i]]`` set to row ``i``'s top width and WSE where it is kept and on the stream,
    the last such row of a cell winning, as when the rasters are set from a table."""
    sims = kept.shape[1]
    for s in prange(sims):
        for i in range(at.size):
            if stream[i] and kept[i, s]:
                T[s, at[i]] = top_width[i, s]
                W[s, at[i]] = wse[i, s]

def read_vdt_database(VDTDatabaseFileName: str) -> pl.DataFrame:
    """A VDT database, Parquet or CSV, whole, as ``calculate_interpolated_vdt`` reads it."""
    LOG.debug('\nOpening and Reading ' + str(VDTDatabaseFileName))

    if is_parquet(VDTDatabaseFileName):
        vdt_df = pl.read_parquet(VDTDatabaseFileName)
    else:
        vdt_df = pl.read_csv(VDTDatabaseFileName)

    if vdt_df.is_empty():
        raise ValueError("The VDT Database file is empty or could not be read properly.")
    if 'Elev' not in vdt_df.columns:
        raise ValueError(f"The VDT database {VDTDatabaseFileName} has no Elev column.")

    return vdt_df

def calculate_interpolated_vdt(
        VDTDatabaseFileName: str | pl.DataFrame,
        COMID_Unique_Flow: dict,
        TW_MultFact: float,
        ) -> pl.DataFrame:
    """Interpolate the VDT database (its file, or the table ``read_vdt_database`` read from it, for several flows
    to share) at each reach's flow.

    Returns one row per stream cell with ``TopWidth``, ``Depth``, ``WSE`` and
    ``Velocity`` (see ``vdt_interpolate``), measured from the VDT's ``Elev``,
    the channel bed under the cell.  Within each reach, cells outside the
    1st-99th percentile of top width or velocity are dropped.  WSE isn't
    filtered: it falls along a reach, so its extremes are the reach's two
    ends, and dropping them left gaps at every junction.
    """
    if isinstance(VDTDatabaseFileName, pl.DataFrame):
        vdt_df = VDTDatabaseFileName
    else:
        vdt_df = read_vdt_database(VDTDatabaseFileName)

    # Add COMID flow information
    comid_flow_df = pl.DataFrame(data=list(COMID_Unique_Flow.items()), schema=['COMID', 'Flow'], orient='row')
    vdt_df = vdt_df.join(comid_flow_df, on='COMID', how='inner')

    vdt_df = vdt_df.with_columns([
        pl.col('Row').cast(pl.Int32),
        pl.col('Col').cast(pl.Int32)
    ])

    flow = vdt_df['Flow'].to_numpy().astype(np.float32, copy=False)
    qb = vdt_df['QBaseflow'].to_numpy().astype(np.float32, copy=False)
    elev = vdt_df['Elev'].to_numpy().astype(np.float32, copy=False)

    # The flow, top-width, WSE and velocity curves, one row per cell
    flow_values = vdt_df.select(cs.starts_with('q_')).to_numpy().astype(np.float32, copy=False)
    top_width_values = vdt_df.select(cs.starts_with('t_')).to_numpy().astype(np.float32, copy=False)
    wse_values = vdt_df.select(cs.starts_with('wse_')).to_numpy().astype(np.float32, copy=False)
    vel_values = vdt_df.select(cs.starts_with('v_')).to_numpy().astype(np.float32, copy=False)

    tw_mult_fact = np.full(flow.size, TW_MultFact, dtype=np.float32)
    top_width, depth, wse, velocity = vdt_interpolate(flow, qb, flow_values, top_width_values, wse_values, vel_values, elev, tw_mult_fact)

    # Add the interpolated values back to the DataFrame.  The ~120 curve columns
    # they came from are dropped first, or every filter below would copy them.
    vdt_df = vdt_df.drop(cs.starts_with('q_', 't_', 'wse_', 'v_')).with_columns([
        pl.Series('TopWidth', top_width),
        pl.Series('Depth', depth),
        pl.Series('WSE', wse),
        pl.Series('Velocity', velocity),
    ])

    vdt_df = vdt_df.drop_nans(subset=['TopWidth', 'Depth', 'WSE', 'Velocity'])

    vdt_df = vdt_df.with_columns(
        pl.col('TopWidth').round(2),
        pl.col('WSE').round(2),
        pl.col('Velocity').round(2),
    )

    # Drop each reach's outliers (not by WSE: see above)
    cols = ['TopWidth', 'Velocity']
    for col in cols:
        vdt_df = vdt_df.with_columns(
            pl.col(col).quantile(0.01).over("COMID").alias("q01"),
            pl.col(col).quantile(0.99).over("COMID").alias("q99"),
        ).filter(
            pl.col(col).is_between(pl.col("q01"), pl.col("q99"))
        ).drop("q01", "q99")

    return vdt_df

@njit(cache=True)
def _held_velocities(flow: np.ndarray, flow_values: np.ndarray, vel_values: np.ndarray) -> np.ndarray:
    """Each VDT row's velocity at its flow (float32): interpolated linearly in its curve, and beyond the curve's
    flows held at its first or last velocity, never below 0."""
    vel = np.empty(flow.size, dtype=np.float32)
    for i in range(flow.size):
        q = flow_values[i]
        held = np.float32(min(max(flow[i], q[0]), q[-1]))
        vel[i] = max(interp1d_numba(q, vel_values[i], held), np.float32(0.0))

    return vel

def arc_velocities(vdt_df: pl.DataFrame, COMID_Unique_Flow: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ARC's velocity at each cell of the VDT database (``read_vdt_database``'s table) whose reach has a flow in
    ``COMID_Unique_Flow``: its ``v_*`` curve, the whole cross section's discharge over its area, at that flow.
    Returns ``(rows, cols, velocity)``.

    Beyond the curve's flows the velocity is held at its first or last value, not extrapolated as
    ``vdt_interpolate`` extrapolates the WSE: ARC writes two flows close about the baseflow, and the curve's first
    segment, extrapolated below them, ran to tens of m/s.  Within each reach, the cells outside the 1st-99th
    percentile of velocity are dropped, as ``calculate_interpolated_vdt`` drops them.
    """
    flows = pl.DataFrame(data=list(COMID_Unique_Flow.items()), schema=['COMID', 'Flow'], orient='row')
    df = vdt_df.select('COMID', 'Row', 'Col', cs.starts_with('q_'), cs.starts_with('v_')).join(flows, on='COMID',
                                                                                                  how='inner')
    velocity = _held_velocities(df['Flow'].to_numpy().astype(np.float32),
                                df.select(cs.starts_with('q_')).to_numpy().astype(np.float32),
                                df.select(cs.starts_with('v_')).to_numpy().astype(np.float32))
    df = df.select('COMID', 'Row', 'Col').with_columns(pl.Series('Velocity', velocity)).drop_nans(subset=['Velocity'])
    df = df.with_columns(
        pl.col('Velocity').quantile(0.01).over('COMID').alias('q01'),
        pl.col('Velocity').quantile(0.99).over('COMID').alias('q99'),
    ).filter(pl.col('Velocity').is_between(pl.col('q01'), pl.col('q99')))
    return df['Row'].to_numpy(), df['Col'].to_numpy(), df['Velocity'].to_numpy()

def Calculate_TW_D_V_ForEachCOMID_VDTDatabase(VDTDatabaseFileName: str | pl.DataFrame, COMID_Unique_Flow: dict, COMID_Unique, T_Rast, W_Rast, S_Rast, TW_MultFact, V_Rast=None):
    """Fill the top-width, WSE and slope rasters from the VDT database (its file, or the table
    ``read_vdt_database`` read from it) for one event.

    ``V_Rast``, when given, gets the VDT's valley slopes (``Valley_Slope``).

    Returns ``(COMID_Unique_TW, COMID_Unique_Depth, TopWidthMax, T_Rast,
    W_Rast, S_Rast)``: each reach's median top width and depth, and the
    largest of those top widths.
    """
    vdt_df = calculate_interpolated_vdt(VDTDatabaseFileName, COMID_Unique_Flow, TW_MultFact)

    T_Rast[vdt_df['Row'], vdt_df['Col']] = vdt_df['TopWidth']
    W_Rast[vdt_df['Row'], vdt_df['Col']] = vdt_df['WSE']
    if S_Rast is not None:
        S_Rast[vdt_df['Row'], vdt_df['Col']] = vdt_df['Slope']
    if V_Rast is not None:
        V_Rast[vdt_df['Row'], vdt_df['Col']] = vdt_df['Valley_Slope']

    median_values = vdt_df.group_by('COMID').agg([
        pl.col('TopWidth').median(),
        pl.col('Depth').median(),
    ])

    # Map results back to the unique COMID list
    comid_result_df = pl.DataFrame({'COMID': COMID_Unique})
    comid_result_df = comid_result_df.join(median_values, on='COMID', how='left').fill_nan(0)
    comid_result_df = comid_result_df.with_columns(
        pl.col('TopWidth').cast(pl.Float32),
        pl.col('Depth').cast(pl.Float32),
    )

    COMID_Unique_TW = dict(zip(comid_result_df['COMID'].to_numpy(), comid_result_df['TopWidth'].to_numpy()))
    COMID_Unique_Depth = dict(zip(comid_result_df['COMID'].to_numpy(), comid_result_df['Depth'].to_numpy()))

    TopWidthMax = comid_result_df['TopWidth'].max()

    return (
        COMID_Unique_TW,
        COMID_Unique_Depth,
        TopWidthMax,
        T_Rast,
        W_Rast,
        S_Rast
    )


def Calculate_Depth_TopWidth_TWMax_Velocity(config: Config, COMID_Unique_Flow, COMID_Unique, T_Rast, W_Rast, S_Rast, quiet,
                                            V_Rast=None, vdt: pl.DataFrame | None = None):
    """Fill the per-cell rasters for one flow event and summarise each reach.

    Returns ``(COMID_Unique_TW, COMID_Unique_Depth, TopWidthMax, T_Rast,
    W_Rast, S_Rast)``: the median top width and depth of each reach, and the
    largest top width, capped at ``TopWidthPlausibleLimit``.  With
    ``Set_Depth`` every reach gets that depth and the plausible-limit top
    width instead, and the rasters are left untouched.  ``V_Rast``, when
    given, gets the VDT's valley slopes.  ``vdt`` is the VDT database already
    read (``read_vdt_database``); it is read when None.
    """
    Set_Depth = config.set_depth
    TopWidthPlausibleLimit = config.topwidthplausiblelimit
    if Set_Depth > 0.0:
        top_width = TopWidthPlausibleLimit if TopWidthPlausibleLimit > 0 else -9999.0
        COMID_Unique_TW = {comid: top_width for comid in COMID_Unique}
        COMID_Unique_Depth = {comid: Set_Depth for comid in COMID_Unique}
        TopWidthMax = TopWidthPlausibleLimit
    elif config.print_vdt_database:
        # The VDT database is preferred over the curve file when both are given
        (COMID_Unique_TW, COMID_Unique_Depth, TopWidthMax, T_Rast, W_Rast, S_Rast) = Calculate_TW_D_V_ForEachCOMID_VDTDatabase(
            config.print_vdt_database if vdt is None else vdt, COMID_Unique_Flow, COMID_Unique, T_Rast, W_Rast,
            S_Rast, config.tw_multfact, V_Rast)
    else:
        (COMID_Unique_TW, COMID_Unique_Depth, TopWidthMax, T_Rast, W_Rast, S_Rast) = Calculate_TW_D_V_ForEachCOMID_CurveFile(
            config.print_curve_file, COMID_Unique_Flow, COMID_Unique, T_Rast, W_Rast, S_Rast, config.tw_multfact)

    LOG.info('Maximum Top Width = ' + str(TopWidthMax))

    if not quiet:
        for comid in COMID_Unique:
            if COMID_Unique_TW[comid]>TopWidthPlausibleLimit:
                LOG.warning(f"Reach {comid} (flow {COMID_Unique_Flow.get(comid)}, depth {COMID_Unique_Depth[comid]}) has a "
                            f"median top width of {COMID_Unique_TW[comid]}, above TopWidthPlausibleLimit; it is capped there.")

    TopWidthMax = min(TopWidthMax, TopWidthPlausibleLimit)

    return COMID_Unique_TW, COMID_Unique_Depth, TopWidthMax, T_Rast, W_Rast, S_Rast