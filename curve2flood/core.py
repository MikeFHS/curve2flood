"""Curve2Flood driver.

Reads the settings, maps the flood extent of each flow event with one of the
three mappers, and writes the requested rasters: flood extent, depth, water
surface elevation (WSE), velocity and an optional topobathymetric DEM.
"""
# built-in imports
import math
import os
from collections import Counter
from dataclasses import dataclass

# third-party imports
import numpy as np
import polars as pl
import polars.selectors as cs
from numba import njit, prange
from osgeo import gdal
from pyproj import CRS, Geod

from curve2flood import LOG
from curve2flood._ids import as_ids, id_dtype
from curve2flood._patches import counts_of_patches_holding
from curve2flood._raster import (
    Grid,
    Read_Raster_GDAL,
    _check_shape,
    open_raster,
    read_array,
    read_into,
)
from curve2flood.bathymetry import create_bathymetry
from curve2flood.config import (
    FLDPLN,
    KERNEL_WEIGHTED,
    MAX_FLOW_EVENTS,
    MULTI_POINT,
    Config,
    is_parquet,
)
from curve2flood.outputs import (
    accumulate_positive_max,
    main_flood_ouputs,
    remove_cells_not_connected,
)
from curve2flood.rating_curves import (
    Calculate_Depth_TopWidth_TWMax_Velocity,
    arc_velocities,
    calculate_interpolated_vdt,
    read_vdt_database,
    simulate_vdt,
    stream_cell_simulations,
    top_widths_at_baseflow,
)
from curve2flood.spreaders.fldpln import (
    FloodDepths,
    library_metadata,
    library_sources,
    make_fldpln_flood_map,
    segment_depths,
    simulation_flood_bits,
    simulation_segment_depths,
)
from curve2flood.spreaders.kernel_weighted import (
    simulation_reaches,
    spread_simulations,
    spread_stream_cells,
)
from curve2flood.stochastic import (
    SimulatedFlows,
    percent_of_simulations,
    simulation_flows,
)
from curve2flood.streamcell_values import StreamCellValues

gdal.UseExceptions()

# Whether a stochastic kernel-weighted or FLDPLN flood map maps its simulations together (spread_simulations,
# simulation_flood_bits), rather than one at a time as the flow events of a deterministic run: they give the same map
_MAP_SIMULATIONS_TOGETHER = True
# The decimals, of a metre, a geographic DEM's cell size is rounded to (see convert_cell_size)
CELL_SIZE_DECIMALS = 6

def convert_cell_size(
    d_dem_cell_size_x: float,
    d_dem_cell_size_y: float,
    d_dem_lower_left: float,
    d_dem_upper_right: float,
    s_dem_projection: str
):
    """Return the DEM cell size in metres as ``(dx, dy)``.

    A geographic DEM's (degrees) cells are measured on its ellipsoid at its middle latitude, by
    ``cell_size_on_ellipsoid``, and rounded to the micrometre (``CELL_SIZE_DECIMALS``), as ARC measures them: rounded,
    the size is the same on every system. Unrounded, its last digits differed between Windows and Linux, and with
    them where the FLDPLN library cuts reaches into segments. Projected rasters are already in metres and are returned
    unchanged.
    """
    d_x_cell_size = np.fabs(d_dem_cell_size_x)
    d_y_cell_size = np.fabs(d_dem_cell_size_y)

    try:
        o_crs = CRS.from_user_input(s_dem_projection)
    except Exception as e:
        raise ValueError("Unable to parse DEM projection for cell-size conversion.") from e

    if o_crs.is_geographic:
        d_lat = (d_dem_lower_left + d_dem_upper_right) / 2.0
        o_geod = _geod(o_crs)
        d_x_metres, d_y_metres = cell_size_on_ellipsoid(o_geod.a, o_geod.es, float(d_lat), float(d_x_cell_size),
                                                        float(d_y_cell_size))
        d_x_cell_size = round(d_x_metres, CELL_SIZE_DECIMALS)
        d_y_cell_size = round(d_y_metres, CELL_SIZE_DECIMALS)

    return d_x_cell_size, d_y_cell_size

def _geod(crs: CRS) -> Geod:
    """The geodesic on a coordinate system's ellipsoid, from its semi-major axis and inverse flattening, or else
    WGS 84, as ARC's ``Raster._geod``."""
    ellipsoid = crs.ellipsoid
    if ellipsoid is not None and ellipsoid.semi_major_metre:
        if ellipsoid.inverse_flattening:
            return Geod(a=ellipsoid.semi_major_metre, rf=ellipsoid.inverse_flattening)
        return Geod(a=ellipsoid.semi_major_metre, b=ellipsoid.semi_minor_metre)  # a sphere
    return Geod(ellps="WGS84")

def cell_size_on_ellipsoid(a: float, e2: float, latitude: float, size_x: float, size_y: float) -> tuple[float, float]:
    """The width and height in metres of a cell ``size_x`` by ``size_y`` degrees from a latitude to
    ``latitude + size_y``, on an ellipsoid of semi-major axis ``a`` (m) and squared eccentricity ``e2``. ARC's
    ``arc.io.raster.cell_size_on_ellipsoid``, formula for formula, so that both models measure a DEM alike: keep them
    so.

    Its height is the meridian's arc across it, by Simpson's rule on the meridian's radius of curvature; its width the
    geodesic across it along the latitude: the parallel's arc, less its curvature's share,
    ``(size_x sin(latitude))^2 / 24``. For cells of up to 36 arcseconds, both are pyproj's geodesics (``Geod.inv``) to
    within 2e-9 m, the geodesics' own error. A geodesic is worked out from two distances from the equator, so a
    last-digit difference in sin or cos from one system's C math library to another's moved it by 6e-10 m between
    Windows and Linux: enough to round differently where a size falls that near a micrometre's half. These move by
    1e-14 m.
    """
    phi, d_phi, d_lambda = math.radians(latitude), math.radians(size_y), math.radians(size_x)

    def meridian_radius(at: float) -> float:
        return a * (1.0 - e2) / (1.0 - e2 * math.sin(at) ** 2) ** 1.5

    height = d_phi / 6.0 * (meridian_radius(phi) + 4.0 * meridian_radius(phi + d_phi / 2.0)
                            + meridian_radius(phi + d_phi))
    prime_vertical_radius = a / math.sqrt(1.0 - e2 * math.sin(phi) ** 2)
    width = prime_vertical_radius * math.cos(phi) * d_lambda * (1.0 - (d_lambda * math.sin(phi)) ** 2 / 24.0)
    return abs(width), abs(height)

def create_weightbox(tw: int, dx: float, dy: float) -> np.ndarray:
    """Inverse squared distance weights for a ``(2*tw + 1)`` square window, float32.

    ``tw`` is the window's half width in cells; the centre weight is capped at
    ``1 / 0.0001``.  Worked out with ``tw`` as int32 and ``dx`` and ``dy`` as
    float32.
    """
    return _create_weightbox(np.int32(tw), np.float32(dx), np.float32(dy))

@njit(cache=True)
def _create_weightbox(tw, dx, dy):
    """``create_weightbox``, compiled when first used rather than on import."""
    n = 2*tw + 1
    indices = np.arange(n)
    # Squared distance (m^2) of each column and row from the centre cell
    X = ((indices - tw) * dx) ** 2
    Y = ((indices - tw) * dy) ** 2

    WeightBox = X[None, :] + Y[:, None]
    # Avoid very small values (to prevent division by zero)
    WeightBox = np.clip(WeightBox, 0.0001, None)
    WeightBox = 1.0 / WeightBox

    return (WeightBox).astype(np.float32)

def _at_stream_cells(raster, RR, CC):
    """A raster's values at the stream cells ``(RR, CC)`` of the padded grid; None for None."""
    if raster is None or isinstance(raster, StreamCellValues):
        return None if raster is None else raster.values
    return raster[RR - 1, CC - 1]

def CreateSimpleKernelFloodMap(config: Config, RR, CC, T_Rast, W_Rast, S_Rast, E,
                         nrows, ncols, TW_m, dx, dy,
                         WeightBox, TW_for_WeightBox_ElipseMask, flood_vdt_cells, V_Rast=None, channel=None):
    """Kernel-weighted mapper: ``(flood, depth, slope)`` for one flow event.

    Each stream cell spreads its WSE to the cells up to one top width away,
    weighted by inverse squared distance, and a cell floods where the weighted
    WSE is above the DEM.  ``depth`` is None unless a depth, WSE or velocity
    raster is written, and ``slope`` is None unless a velocity raster is.
    The slope averages the stream cells' slopes ``S_Rast`` with the same
    weights, or, given the valley slopes ``V_Rast``, theirs outside the
    ``channel`` (see ``channel_cells``).
    """
    WSE_array, Total_Weight, Slope_Times_Weight = spread_stream_cells(
        RR,
        CC,
        _at_stream_cells(T_Rast, RR, CC),
        _at_stream_cells(W_Rast, RR, CC),
        _at_stream_cells(S_Rast, RR, CC),
        E,
        nrows,
        ncols,
        TW_m,
        dx,
        dy,
        config.localfloodoption,
        WeightBox,
        TW_for_WeightBox_ElipseMask,
        config.topwidthplausiblelimit,
        config.set_depth,
        _at_stream_cells(V_Rast, RR, CC),
        channel,
    )

    with_depth = bool(config.outdep or config.outwse or S_Rast is not None)
    with_slope = S_Rast is not None
    Flooded_array = _kernel_maps(WSE_array, E, Total_Weight, Slope_Times_Weight, with_depth, with_slope)
    del Total_Weight

    # Also make sure all the Cells that have Stream are counted as flooded.
    if flood_vdt_cells:
        Flooded_array[RR - 1, CC - 1] = 1

    # The depth and slope are written over the sums they came from
    return (Flooded_array, WSE_array[1:-1, 1:-1] if with_depth else None,
            Slope_Times_Weight[1:-1, 1:-1] if with_slope else None)

@njit(cache=True, parallel=True, error_model='numpy')
def _kernel_maps(WSE_array, E, Total_Weight, Slope_Times_Weight, with_depth, with_slope):
    """The kernel-weighted mapper's flood, unpadded, from its padded sums (see ``create_kernel_weighted_spread_map``):
    a cell floods where the weighted WSE is above a valid DEM.  With ``with_depth``, ``WSE_array`` gets the depth
    there, and with ``with_slope`` ``Slope_Times_Weight`` the weighted slope (at least 0.0002), each NaN elsewhere.
    Cells no stream cell reached have no weight, hence 0 / 0."""
    nrows, ncols = E.shape[0] - 2, E.shape[1] - 2
    flooded = np.empty((nrows, ncols), dtype=np.uint8)
    nan = np.float32(np.nan)
    for r in prange(nrows):
        for c in range(ncols):
            water, ground = WSE_array[r + 1, c + 1], E[r + 1, c + 1]
            wet = water > ground > -9998.0
            flooded[r, c] = 1 if wet else 0
            if with_depth:
                WSE_array[r + 1, c + 1] = water - ground if wet else nan
            if with_slope:
                value = Slope_Times_Weight[r + 1, c + 1] / Total_Weight[r + 1, c + 1] if wet else nan
                Slope_Times_Weight[r + 1, c + 1] = np.float32(0.0002) if value <= 0 else value

    return flooded

def _make_fldpln_flood_map(
        config: Config,
        COMID_Unique_Flow,
        S_Rast,
        fill_below_dem,
        stream_info,
        flow_dir,
        fldpln_library,
        V_Rast=None,
        sources=None,
        ):
    """FLDPLN mapper: ``(flood, depth, None)`` for one flow event.

    The VDT gives each stream cell's WSE for the event and the floodplain
    library spreads it (see ``_make_fldpln_flood_map``); neither the DEM nor
    the filled DEM is needed.  ``depth`` is None unless a depth, WSE or
    velocity raster is written.  When ``S_Rast`` is given, the stream cells'
    slopes are written into it, and their valley slopes into ``V_Rast``; when
    ``fill_below_dem`` is, how far the filled DEM sits below the DEM at each
    library cell (for ``water_surface``), unless ``sources``, the library's
    stream pixels and fills (``library_sources``), are given: it was written
    as they were read.
    """
    vdt_df = calculate_interpolated_vdt(
        config.print_vdt_database,
        COMID_Unique_Flow,
        config.tw_multfact
    )
    if S_Rast is not None:
        S_Rast[vdt_df['Row'].to_numpy(), vdt_df['Col'].to_numpy()] = vdt_df['Slope'].to_numpy()
    if V_Rast is not None:
        V_Rast[vdt_df['Row'].to_numpy(), vdt_df['Col'].to_numpy()] = vdt_df['Valley_Slope'].to_numpy()

    depth = make_fldpln_flood_map(
        vdt_df,
        flow_dir,
        fldpln_library,
        stream_info,
        fill_below_dem=fill_below_dem,
        min_depth=config.fldpln_min_flood_depth,
        sources=sources,
    )

    # 1 where the depth is above 0, else 0: the comparison's bools are those bytes
    Flood_array = np.greater(depth, 0).view(np.uint8)
    # Depths are only used to write depth, WSE or velocity rasters
    Depth_array = depth if config.outdep or config.outwse or config.outvel else None

    return Flood_array, Depth_array, None  # Slopes are spread after all events are mapped

def Curve2Flood(config: Config, E, B, RR, CC, nrows, ncols, dx, dy, COMID_Unique,
                COMID_Unique_Flow, WeightBox,
                TW_for_WeightBox_ElipseMask,
                quiet, flood_vdt_cells, T_Rast, W_Rast, S_Rast,
                flowdir,
                fill_below_dem,
                stream_info,
                fldpln_library,
                V_Rast=None,
                channel=None,
                sources=None,
                vdt=None,):
    """Map one flow event with the configured mapper.

    Returns ``(flood, depth, slope)`` on the DEM grid; ``depth`` and ``slope``
    are None when no output needs them.  ``E`` and ``B`` (DEM and stream ids)
    are padded by one cell, and ``RR``/``CC`` index their stream cells.  The
    FLDPLN mapper reads neither.  ``V_Rast`` gets the stream cells' valley
    slopes, and the kernel-weighted mapper's slope outside the ``channel``
    is theirs (see ``channel_cells``).  ``sources`` are the FLDPLN library's
    stream pixels and fills (``library_sources``).  ``vdt`` is the VDT
    database already read (``read_vdt_database``), for the kernel-weighted
    mapper not to read it again; it is read when None.
    """
    if config.mapper == FLDPLN:
        return _make_fldpln_flood_map(
            config,
            COMID_Unique_Flow,
            S_Rast,
            fill_below_dem,
            stream_info,
            flowdir,
            fldpln_library,
            V_Rast,
            sources,
        )

    if config.mapper == MULTI_POINT:
        # Imported here: it alone needs pandas and SciPy
        from curve2flood.spreaders.multi_point import multi_point_interpolation
        # It reads its rating curves itself, at its points
        Flood_array, Depth_array, Slope_array, stats_message = multi_point_interpolation(
            E=E,
            B=B,
            RR=RR,
            CC=CC,
            COMID_Unique_Flow=COMID_Unique_Flow,
            CurveParamFileName=config.print_curve_file,
            VDTDatabaseFileName=config.print_vdt_database,
            dx=dx,
            dy=dy,
            TopWidthPlausibleLimit=config.topwidthplausiblelimit,
            Set_Depth=config.set_depth,
            flood_vdt_cells=flood_vdt_cells,
            mapper_options=config.multi_point_options,
            with_depth=bool(config.outdep or config.outwse or config.outvel),
            with_slope=bool(config.outvel),
        )
        LOG.info(stats_message)
        return Flood_array, Depth_array, Slope_array

    (_, _, TopWidthMax, T_Rast, W_Rast, S_Rast) = Calculate_Depth_TopWidth_TWMax_Velocity(
         config, COMID_Unique_Flow, COMID_Unique,
         T_Rast, W_Rast, S_Rast, quiet, V_Rast, vdt)

    LOG.info('Creating Rough Flood Map Data...')

    return CreateSimpleKernelFloodMap(config, RR, CC, T_Rast, W_Rast, S_Rast,
                                      E, nrows, ncols,
                                      TopWidthMax, dx, dy,
                                      WeightBox,
                                      TW_for_WeightBox_ElipseMask,
                                      flood_vdt_cells,
                                      V_Rast,
                                      channel)

def _check_dem_units(dem_projection: str):
    """Raise a ValueError unless the DEM's coordinate system is in metres or degrees."""
    try:
        raster_crs = CRS.from_wkt(dem_projection)
    except Exception as ex:
        raise ValueError(f'Unable to parse the DEM coordinate system: {ex}') from ex

    axis_units = {(axis.unit_name or '').strip().lower() for axis in raster_crs.axis_info if axis is not None}
    axis_units.discard('')
    if not axis_units:
        raise ValueError('Unable to determine the units of the DEM coordinate system.')

    invalid_units = sorted(axis_units - {'meter', 'meters', 'metre', 'metres', 'degree', 'degrees'})
    if invalid_units:
        raise ValueError(f'The DEM coordinate system must be in metres or degrees, not {", ".join(invalid_units)}.')

def Set_Stream_Locations(nrows: int, ncols: int, infilename: str, one_based: bool = False):
    """Stream raster built from the ``Row``, ``Col`` and ``COMID`` columns of a VDT or curve file.

    Cells without a stream are -9999.  The raster is int32 when every COMID
    fits, and int64 otherwise (see ``id_dtype``).  With ``one_based`` the
    rows and columns count from 1.  A cell outside the ``nrows`` by
    ``ncols`` grid raises a ValueError: the table is another DEM's.
    """
    rows, cols, ids = _stream_table(nrows, ncols, infilename, one_based)
    S = np.full((nrows, ncols), -9999, dtype=id_dtype(ids))
    S[rows, cols] = ids

    return S

def _stream_table(nrows: int, ncols: int, infilename: str, one_based: bool = False):
    """The ``Row``, ``Col`` (int64, from 0) and ``COMID`` columns of a VDT or curve file (``Set_Stream_Locations``)."""
    df = _read_table(infilename, ['Row', 'Col', 'COMID'])
    rows = df['Row'].to_numpy().astype(np.int64) - int(one_based)
    cols = df['Col'].to_numpy().astype(np.int64) - int(one_based)
    check_cells_inside(rows, cols, nrows, ncols, infilename)
    return rows, cols, df['COMID'].to_numpy()

def _stream_cells(nrows: int, ncols: int, infilename: str, one_based: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """The cells of ``Set_Stream_Locations``' raster with an id above 0, without the raster: their flat indices,
    ``row * ncols + col`` (int64), ascending, and their ids, int32 when every id of the table fits (see
    ``id_dtype``).  A cell listed twice keeps its last row's id, as the raster does."""
    rows, cols, ids = _stream_table(nrows, ncols, infilename, one_based)
    ids = ids.astype(id_dtype(ids), copy=False)
    cells = rows * ncols + cols
    order = np.argsort(cells, kind='stable')
    cells, ids = cells[order], ids[order]
    last = np.ones(cells.size, dtype=np.bool_)
    last[:-1] = cells[1:] != cells[:-1]
    last &= ids > 0
    return cells[last], ids[last]

def _read_table(path: str, columns: list[str]) -> pl.DataFrame:
    """Some columns of a CSV or Parquet table."""
    if is_parquet(path):
        return pl.read_parquet(path, columns=columns)
    
    return pl.read_csv(path, columns=columns)

def check_cells_inside(rows: np.ndarray, cols: np.ndarray, nrows: int, ncols: int, table: str):
    """Raise a ValueError if any of a table's cells ``(rows, cols)`` lies outside the ``nrows`` by ``ncols`` grid."""
    outside = (rows < 0) | (rows >= nrows) | (cols < 0) | (cols >= ncols)
    if outside.any():
        first = int(np.flatnonzero(outside)[0])
        raise ValueError(f"{int(outside.sum())} of the {rows.size} cells of {table} lie outside the DEM's {nrows} by "
                         f"{ncols} cells, the first at row {rows[first]}, column {cols[first]}: is it another DEM's, "
                         f"or do its rows and columns count from 1?")

@njit(cache=True, parallel=True)
def _positive_cells(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``np.nonzero(values > 0)``, row by row in parallel."""
    nrows, ncols = values.shape
    counts = np.zeros(nrows + 1, dtype=np.int64)
    for r in prange(nrows):
        n = 0
        for c in range(ncols):
            if values[r, c] > 0:
                n += 1
        counts[r + 1] = n

    starts = np.cumsum(counts)
    rows = np.empty(starts[-1], dtype=np.int64)
    cols = np.empty(starts[-1], dtype=np.int64)
    for r in prange(nrows):
        k = starts[r]
        for c in range(ncols):
            if values[r, c] > 0:
                rows[k] = r
                cols[k] = c
                k += 1

    return rows, cols

def check_flow_file(FlowFileName: str) -> int:
    """The number of flow events in a flow file, after checking it has at least one and at most
    ``MAX_FLOW_EVENTS``, and no negative flow.  Raises a ValueError otherwise."""
    table = _scan_flows(FlowFileName)
    events = table.collect_schema().names()[1:]
    if not events:
        raise ValueError(f"The flow file {FlowFileName} has no flow events: a column of flows for each after its "
                         f"COMID column.")
    
    if len(events) > MAX_FLOW_EVENTS:
        raise ValueError(f"The flow file {FlowFileName} has {len(events)} flow events; a run maps at most "
                         f"{MAX_FLOW_EVENTS}. Split the events between runs.")
    
    lowest = table.select(pl.col(events).cast(pl.Float64, strict=False).min()).collect().row(0)
    negative = [name for name, value in zip(events, lowest) if value is not None and value < 0]
    if negative:
        raise ValueError(f"The flow file {FlowFileName} has negative flows in event(s) {', '.join(negative)}.")
    
    return len(events)

def check_single_event(config: Config, num_flows: int):
    """Raise a ValueError if ``config``'s run is stochastic and its flow file's ``num_flows`` events aren't 1: a
    stochastic run maps one event many times (see curve2flood.stochastic)."""
    if config.stochastic and num_flows != 1:
        raise ValueError(f"Model_Type Stochastic maps a single flow event, and the flow file {config.comid_flow_file} "
                         f"has {num_flows}: give it one event's flows (a COMID column and one of flows).")


def stochastic_flows(config: Config) -> SimulatedFlows:
    """The flows of each of a stochastic run's simulations (see ``simulation_flows``)."""
    return simulation_flows(FindFlowRateForEachCOMID_Ensemble(config.comid_flow_file, 0),
                            config.stochastic_simulations, config.stochastic_flow_sigma,
                            config.stochastic_reach_sigma, config.stochastic_seed)


def _warn_reaches_without_flows(FlowFileName: str, stream_ids: np.ndarray):
    """Say which reaches with stream cells have no flow in the flow file, and how many of its reaches have no
    stream cell: the ones without a flow don't flood."""
    flow_ids = _scan_flows(FlowFileName).select(pl.first()).collect().to_series().to_numpy()
    no_flow = np.setdiff1d(stream_ids, flow_ids)
    if no_flow.size:
        LOG.warning(f"{no_flow.size} of the {stream_ids.size} reaches with stream cells have no flow in "
                    f"{FlowFileName} (such as {', '.join(map(str, no_flow[:5]))}): they don't flood.")
    no_cells = np.setdiff1d(flow_ids, stream_ids)
    if no_cells.size:
        LOG.info(f"{no_cells.size} of the {np.unique(flow_ids).size} reaches of {FlowFileName} have no stream cell "
                 f"here.")

def FindFlowRateForEachCOMID_Ensemble(FlowFileName: str, flow_event_num: int) -> dict:
    """Return ``{COMID: flow}`` for one flow event.

    The flow file (CSV or Parquet) has the COMID in its first column and one
    column of flows per event.  Missing flows are treated as zero.
    """
    table = _scan_flows(FlowFileName)
    names = table.collect_schema().names()
    comid, event = names[0], names[flow_event_num + 1]
    flow_df = table.select(comid, pl.col(event).cast(pl.Float64)).collect()
    flows = flow_df[event]
    if flows.is_null().any() or flows.is_nan().any():
        LOG.warning(f"Warning: NaN values found in flow data for event {flow_event_num}. These will be treated as zero flow.")
        flows = flows.fill_nan(0.0).fill_null(0.0)

    # A COMID listed twice keeps its last flow
    return dict(zip(flow_df[comid].to_list(), flows.to_list()))

def _scan_table(path: str) -> pl.LazyFrame:
    """A CSV or Parquet table, lazily."""
    return pl.scan_parquet(path) if is_parquet(path) else pl.scan_csv(path)

def _scan_flows(path: str) -> pl.LazyFrame:
    """A flow file, lazily: a CSV's column types from all of its rows, as pandas read it, so that a flow with
    decimals after whole ones is a float."""
    return pl.scan_parquet(path) if is_parquet(path) else pl.scan_csv(path, infer_schema_length=None)

def has_valley_slopes(VDTDatabaseFileName: str | None) -> bool:
    """Whether a VDT database gives its stream cells' valley slopes (``Valley_Slope``, ARC's with Valley_Sections)."""
    return bool(VDTDatabaseFileName) and "Valley_Slope" in _scan_table(VDTDatabaseFileName).collect_schema().names()

def channel_cells(VDTDatabaseFileName: str, nrows: int, ncols: int, dx: float, dy: float) -> np.ndarray:
    """The channels: the cells within half their reach's baseflow top width of a stream cell of the VDT database, and
    the stream cells themselves.

    The water in a channel runs along it, at the stream's slope, but over the
    floodplain of a meandering river it runs straight down the valley, at the
    valley's slope: the stream's times its sinuosity.  So outside the channels
    the velocity takes the valley's slope, where the VDT gives it.

    A stream cell's baseflow top width is the VDT's at its ``QBaseflow``, as
    the kernel-weighted mapper's top widths are held at or above it
    (``Find_TopWidth_at_Baseflow_when_using_VDT``: at the flow ARC puts just
    below the baseflow, or else the first flow at or above it), and a reach's
    is the median of its cells'.
    """
    vdt = _scan_table(VDTDatabaseFileName).select(
        'COMID', 'Row', 'Col', 'QBaseflow', cs.starts_with('q_'), cs.starts_with('t_')).collect()
    flows = vdt.select(cs.starts_with('q_')).to_numpy().astype(np.float32, copy=False)
    top_widths = vdt.select(cs.starts_with('t_')).to_numpy().astype(np.float32, copy=False)
    baseflow = vdt['QBaseflow'].to_numpy().astype(np.float32, copy=False)
    cell_width = top_widths_at_baseflow(baseflow, flows, top_widths).astype(np.float64)
    half_width = pl.DataFrame({'COMID': vdt['COMID'], 'width': cell_width}).select(
        pl.col('width').median().over('COMID') / 2.0).to_series().to_numpy()
    channel = np.zeros((nrows, ncols), dtype=np.bool_)
    _paint_channel(vdt['Row'].to_numpy().astype(np.int64), vdt['Col'].to_numpy().astype(np.int64), half_width,
                   float(dx), float(dy), channel)
    return channel

@njit(cache=True)
def _paint_channel(rows, cols, half_widths, dx, dy, channel):
    """Mark ``channel`` within ``half_widths[i]`` metres of each cell ``(rows[i], cols[i])``, and at the cell itself."""
    nrows, ncols = channel.shape
    for i in range(rows.size):
        r, c, h = rows[i], cols[i], half_widths[i]
        channel[r, c] = True
        if not h > 0.0:
            continue

        reach_rows, reach_cols = int(h // dy), int(h // dx)
        for a in range(max(r - reach_rows, 0), min(r + reach_rows + 1, nrows)):
            for b in range(max(c - reach_cols, 0), min(c + reach_cols + 1, ncols)):
                if ((a - r) * dy) ** 2 + ((b - c) * dx) ** 2 <= h * h:
                    channel[a, b] = True

def _vdt_cells(VDTDatabaseFileName: str, ncols: int) -> np.ndarray:
    """The flat indices, ``row * ncols + col``, of a VDT database's cells, ascending."""
    df = _read_table(VDTDatabaseFileName, ['Row', 'Col'])
    return np.unique(df['Row'].to_numpy().astype(np.int64) * ncols + df['Col'].to_numpy().astype(np.int64))

def spread_flood(
        config: Config,
        E: np.ndarray | None,
        nrows: int,
        ncols: int,
        WeightBox: np.ndarray,
        TW_for_WeightBox_ElipseMask: int,
        dx: float,
        dy: float,
        dem_projection: str,
        quiet: bool = False,
        flood_vdt_cells: bool = False,
        num_flows: int | None = None):
    """Map every flow event and write the flood, depth, WSE and velocity rasters.

    Returns the flood raster: 0 is dry, and 1-100 the percentage of flow events
    that flooded the cell, rounded down (100 with a single event), in patches
    that each touch a stream cell (see ``remove_cells_not_connected``).  ``E`` is
    the DEM padded by one cell; the FLDPLN mapper doesn't need it, and reads
    the DEM for ``OutWSE`` a strip at a time when it is None.  ``num_flows``
    is the flow file's number of events, counted when None.
    """
    return _finish(_spread_flood_steps(config, E, nrows, ncols, WeightBox, TW_for_WeightBox_ElipseMask, dx, dy,
                                       dem_projection, quiet, flood_vdt_cells, num_flows))


def _finish(steps):
    """Run a generator of steps (``_spread_flood_steps``, ``_run_steps``) to its end, and return what it returns."""
    try:
        while True:
            next(steps)
    except StopIteration as stop:
        return stop.value


@dataclass
class _FldplnInputs:
    """What the FLDPLN mapper reads besides the VDT and the flows, the same for every flow event of every run that
    shares them (see ``_Shared``): the flow directions, the stream table, the library (its path, or a LazyFrame of a
    CSV library), its stream pixels and fills, ``fill_below_dem`` (see ``library_sources``) and the flood events
    queued on it (``FloodDepths``)."""
    flow_dir: np.ndarray
    stream_info: pl.DataFrame
    library: str | pl.LazyFrame
    sources: object
    fill_below_dem: np.ndarray | None
    depths: FloodDepths

    @classmethod
    def read(cls, config: Config, nrows: int, ncols: int, with_wse: bool) -> "_FldplnInputs":
        """Read them for ``config``, with ``fill_below_dem`` when ``with_wse``."""
        flow_dir = read_array(config.flow_direction_file, np.uint8)
        _check_shape(flow_dir, (nrows, ncols), "Flow direction raster")

        stream_info = _read_table(config.stream_info_file, ['stream_id', 'start_pixel', 'length'])

        # A Parquet library is read by its path, a part at a time (see make_fldpln_flood_map)
        if is_parquet(config.fldpln_library):
            library = config.fldpln_library
        else:
            library = pl.scan_csv(config.fldpln_library)
        # How far the filled DEM sits below the DEM, from the library, for the water surface (see water_surface)
        fill_below_dem = np.full((nrows, ncols), np.nan, np.float32) if with_wse else None
        # The library's stream pixels and fills are the same for every event: read once, writing fill_below_dem
        sources = library_sources(library, nrows * ncols, fill_below_dem)
        return cls(flow_dir, stream_info, library, sources, fill_below_dem, FloodDepths(library, sources,
                                                                                         (nrows, ncols)))


class _Shared:
    """What the runs of a batch share (see ``Curve2Flood_Batch``), each read once for every run that reads it.

    - The FLDPLN flood maps' ``_FldplnInputs``, for every run with the same
      library, flow directions, stream table and grid.
    - The files listed by ``_cached_reads``: each VDT database, a
      kernel-weighted flood map's DEM (padded, see ``read_padded_dem``),
      stream cells and weight box, and every flood map's land cover and water
      mask.  Each is let go of once every run that reads it has finished, or
      when a run writes over its file, and the VDT databases also once every
      FLDPLN flow event is queued.  Their arrays are made read-only: every run
      reads the same one.
    """

    def __init__(self, configs: list[Config]):
        # Libraries whose fill_below_dem a run's OutWSE needs
        self._with_wse = {self._key(c, None) for c in configs if _batched(c) and c.outwse}
        self._inputs = {}
        # The files read, by (what they were read as, _file_key(path), whatever else the reading took)
        self._files = {}
        # How many of the runs still to finish read each file
        self._readers = Counter(path for config in configs for path in {_file_key(p) for p in _cached_reads(config)})

    def _read(self, kind: str, path: str, read, *args):
        """``read()``, the file at ``path`` read as ``kind`` (with ``args``), once."""
        key = (kind, _file_key(path), *args)
        if key not in self._files:
            value = read()
            for array in value if isinstance(value, tuple) else (value,):
                if isinstance(array, np.ndarray):
                    array.flags.writeable = False
            self._files[key] = value
        return self._files[key]

    def vdt(self, path: str) -> pl.DataFrame:
        """The VDT database at ``path`` (``read_vdt_database``)."""
        return self._read('vdt', path, lambda: read_vdt_database(path))

    def dem(self, path: str, nrows: int, ncols: int) -> np.ndarray:
        """The DEM at ``path``, padded (``read_padded_dem``)."""
        return self._read('dem', path, lambda: read_padded_dem(path, nrows, ncols), nrows, ncols)

    def weightbox(self, dem_path: str, tw: int, dx: float, dy: float) -> np.ndarray:
        """``create_weightbox(tw, dx, dy)``, kept as long as the DEM at ``dem_path`` it was made for."""
        return self._read('weightbox', dem_path, lambda: create_weightbox(tw, dx, dy), tw, dx, dy)

    def stream_cells(self, path: str, nrows: int, ncols: int, one_based: bool) -> tuple[np.ndarray, np.ndarray]:
        """The stream cells of the VDT or curve file at ``path`` (``_stream_cells``)."""
        return self._read('stream cells', path, lambda: _stream_cells(nrows, ncols, path, one_based), nrows, ncols,
                          one_based)

    def raster(self, path: str) -> np.ndarray:
        """Band 1 of the raster at ``path``, as ``Read_Raster_GDAL`` reads it."""
        return self._read('raster', path, lambda: Read_Raster_GDAL(path)[0])

    def release(self, kind: str, path: str):
        """Let go of the file at ``path`` read as ``kind`` now, unless a run still to finish besides the one asking
        reads it too."""
        if self._readers[_file_key(path)] <= 1:
            for key in [key for key in self._files if key[:2] == (kind, _file_key(path))]:
                del self._files[key]

    def forget_vdts(self):
        """Let go of the VDT databases, once every flow event is queued: the depths are mapped without them."""
        for key in [key for key in self._files if key[0] == 'vdt']:
            del self._files[key]

    def finished(self, config: Config):
        """Let go of the files no run still to finish reads, now that ``config``'s has, and of those it wrote over."""
        for path in {_file_key(p) for p in _cached_reads(config)}:
            self._readers[path] -= 1
        written = {_file_key(path) for path in config.output_paths().values()}
        for key in list(self._files):
            if key[1] in written or self._readers[key[1]] <= 0:
                del self._files[key]

    @staticmethod
    def _key(config: Config, shape) -> tuple:
        return (str(config.fldpln_library), str(config.flow_direction_file), str(config.stream_info_file), shape)

    def fldpln(self, config: Config, nrows: int, ncols: int) -> _FldplnInputs:
        key = self._key(config, (nrows, ncols))
        if key not in self._inputs:
            with_wse = config.outwse or self._key(config, None) in self._with_wse
            self._inputs[key] = _FldplnInputs.read(config, nrows, ncols, with_wse)
        return self._inputs[key]


def _batched(config: Config) -> bool:
    """Whether ``config``'s run maps its floods in two steps, its flow events' depths from passes of its FLDPLN
    library shared with other runs (see ``Curve2Flood_Batch``): FLDPLN flood maps."""
    return config.mapper == FLDPLN and config.needs_flood_map


def _cached_reads(config: Config) -> list[str]:
    """The files ``config``'s run reads through ``_Shared``: a flood map's land cover and water mask, an FLDPLN flood
    map's VDT database, and a kernel-weighted one's DEM and the VDT database or curve file of its stream cells."""
    if not config.needs_flood_map:
        return []
    paths = []
    if config.flood_waterlc_and_strm_cells or config.outvel:
        paths.append(config.lu_raster_sameres)
    if config.flood_bathy_mask:
        paths.append(config.bathywatermask)
    if config.mapper == FLDPLN:
        paths.append(config.print_vdt_database)
    elif config.mapper == KERNEL_WEIGHTED:
        paths.append(config.dem_file)
        if not config.uses_set_depth:
            paths.append(config.print_vdt_database or config.print_curve_file)
    return [path for path in paths if path]


def _file_key(path: str | os.PathLike) -> str:
    """A file's path as ``_Shared`` knows it: absolute, with its links resolved, so that a run that writes over a file
    is seen to, however either names it."""
    return os.path.realpath(path)


def read_padded_dem(path: str | os.PathLike, nrows: int, ncols: int) -> np.ndarray:
    """The ``nrows`` by ``ncols`` DEM at ``path`` as float32, padded by one cell of -9999, so that neighbour lookups
    need no bounds checks."""
    E = np.full((nrows + 2, ncols + 2), -9999.0, dtype=np.float32)
    read_into(open_raster(path), E[1:-1, 1:-1])
    return E


def _kernel_simulation_inputs(config: Config, simulations: SimulatedFlows, vdt, E, RR, CC, ncols, dx, dy,
                              COMID_Unique, quiet, T_Rast, W_Rast, S_Rast, V_Rast):
    """What a stochastic kernel-weighted flood map spreads (``spread_simulations``): each stream cell's reach and
    WSE in each simulation, simulations by stream cells, from its flows' rating curves, as
    ``Calculate_Depth_TopWidth_TWMax_Velocity`` gives them a flow event's.  The stream cells' slopes are written
    into ``S_Rast`` (and their valley slopes into ``V_Rast``) when given."""
    n = len(simulations)
    if vdt is not None:
        # Every simulation's rating curves at once
        vdt_simulations = simulate_vdt(vdt, simulations.reach_ids, simulations.flows, config.tw_multfact)
        T, W, TW_m = stream_cell_simulations(vdt_simulations, T_Rast.cells, ncols, COMID_Unique,
                                             config.topwidthplausiblelimit, simulations.flows,
                                             simulations.reach_ids, quiet)
        _write_vdt_slopes(vdt, vdt_simulations, S_Rast, V_Rast)
        del vdt_simulations
    else:
        # A curve file's, a simulation at a time
        T = np.empty((n, RR.size), dtype=np.float32)
        W = np.empty((n, RR.size), dtype=np.float32)
        TW_m = np.empty(n, dtype=np.float64)
        for s in range(n):
            T_Rast[:] = -1.0
            W_Rast[:] = np.nan
            # A reach's wide top width is warned of in the first simulation alone
            (_, _, TW_m[s], T_Rast, W_Rast, S_Rast) = Calculate_Depth_TopWidth_TWMax_Velocity(
                config, simulations.event(s), COMID_Unique, T_Rast, W_Rast, S_Rast, quiet or s > 0, V_Rast, vdt)
            T[s] = _at_stream_cells(T_Rast, RR, CC)
            W[s] = _at_stream_cells(W_Rast, RR, CC)

    # Each stream cell's reach in each simulation takes the place of its top width
    return simulation_reaches(RR, CC, T, W, E, TW_m, dx, dy), W


def _write_vdt_slopes(vdt: pl.DataFrame, simulations, S_Rast, V_Rast):
    """The VDT's slopes and valley slopes written into ``S_Rast`` and ``V_Rast`` (when given) at the rows any
    simulation keeps (see ``VdtSimulations``), as each simulation, mapped as a flow event, writes its own."""
    kept = simulations.kept.any(axis=1)
    rows, cols, at = simulations.row[kept], simulations.col[kept], simulations.rows[kept]
    if S_Rast is not None:
        S_Rast[rows, cols] = vdt['Slope'].to_numpy()[at]
    if V_Rast is not None:
        V_Rast[rows, cols] = vdt['Valley_Slope'].to_numpy()[at]


def _largest_flows(simulations: SimulatedFlows | None, flow_file: str, num_flows: int) -> dict:
    """Each reach's largest flow over a run's simulations, or else over the flow file's first ``num_flows`` events,
    read at once: a missing flow is 0 and a reach listed twice keeps its last row, as
    ``FindFlowRateForEachCOMID_Ensemble`` reads them."""
    if simulations is not None:
        return dict(zip(simulations.reach_ids.tolist(), simulations.flows.max(axis=1).tolist()))

    table = _scan_flows(flow_file)
    names = table.collect_schema().names()
    events = pl.col(names[1:num_flows + 1]).cast(pl.Float64).fill_nan(0.0).fill_null(0.0)
    largest = table.select(pl.col(names[0]).alias('reach'), pl.max_horizontal(events).alias('flow')).collect()
    return dict(zip(largest['reach'].to_list(), largest['flow'].to_list()))


def _arc_velocity_cells(vdt: pl.DataFrame, flows: dict, nrows: int, ncols: int,
                        one_based: bool) -> StreamCellValues:
    """ARC's velocity at each of the VDT database's cells at its reach's flow (``arc_velocities``), on the grid
    (rows and columns counted from 1 when ``one_based``); a cell listed twice keeps the larger."""
    rows, cols, velocity = arc_velocities(vdt, flows)
    rows, cols = rows.astype(np.int64) - one_based, cols.astype(np.int64) - one_based
    inside = (rows >= 0) & (rows < nrows) & (cols >= 0) & (cols < ncols)
    cells, at = np.unique(rows[inside] * ncols + cols[inside], return_inverse=True)
    values = StreamCellValues(cells, ncols, np.nan)
    np.fmax.at(values.values, at, velocity[inside].astype(np.float32))
    return values


def _fldpln_simulation_depths(config: Config, vdt: pl.DataFrame, simulations: SimulatedFlows, S_Rast, V_Rast,
                              fldpln: _FldplnInputs) -> list[np.ndarray | None]:
    """Each of a stochastic run's simulations' segment depths on the FLDPLN library (``segment_depths``), as
    ``_fldpln_event_depths`` gives a flow event's.  The stream cells' slopes are written into ``S_Rast`` (and their
    valley slopes into ``V_Rast``) when given."""
    vdt_simulations = simulate_vdt(vdt, simulations.reach_ids, simulations.flows, config.tw_multfact,
                                   with_top_width=False)
    _write_vdt_slopes(vdt, vdt_simulations, S_Rast, V_Rast)
    return simulation_segment_depths(vdt_simulations, vdt, fldpln.flow_dir, fldpln.stream_info, fldpln.sources)


def _fldpln_event_depths(config: Config, vdt: pl.DataFrame, COMID_Unique_Flow, S_Rast, V_Rast,
                         fldpln: _FldplnInputs) -> np.ndarray | None:
    """One flow event's segment depths on the FLDPLN library (``segment_depths``), from the WSE of ``vdt``, the
    run's VDT database (``read_vdt_database``), at its flows (see ``make_fldpln_flood_map``).  When ``S_Rast`` is
    given, the stream cells' slopes are written into it, and their valley slopes into ``V_Rast``."""
    vdt_df = calculate_interpolated_vdt(
        vdt,
        COMID_Unique_Flow,
        config.tw_multfact
    )
    if S_Rast is not None:
        S_Rast[vdt_df['Row'].to_numpy(), vdt_df['Col'].to_numpy()] = vdt_df['Slope'].to_numpy()
    if V_Rast is not None:
        V_Rast[vdt_df['Row'].to_numpy(), vdt_df['Col'].to_numpy()] = vdt_df['Valley_Slope'].to_numpy()

    return segment_depths(vdt_df, fldpln.flow_dir, fldpln.stream_info, fldpln.sources)


def _queue_fldpln_event(config: Config, vdt: pl.DataFrame, COMID_Unique_Flow, S_Rast, V_Rast,
                        fldpln: _FldplnInputs) -> int:
    """Queue one flow event on the FLDPLN library (``FloodDepths``): its segments' depths, from the WSE of ``vdt``,
    the run's VDT database (``read_vdt_database``), at its flows (see ``make_fldpln_flood_map``).  When ``S_Rast`` is
    given, the stream cells' slopes are written into it, and their valley slopes into ``V_Rast``.  Returns the
    event's number on ``fldpln.depths``."""
    dof = _fldpln_event_depths(config, vdt, COMID_Unique_Flow, S_Rast, V_Rast, fldpln)
    return fldpln.depths.add(dof, config.fldpln_min_flood_depth)


def _fldpln_event_maps(config: Config, fldpln: _FldplnInputs, event: int):
    """``(flood, depth, None)`` of a queued flow event (``_queue_fldpln_event``), as ``_make_fldpln_flood_map``
    gives them."""
    depth = fldpln.depths.take(event)
    # 1 where the depth is above 0, else 0: the comparison's bools are those bytes
    Flood_array = np.greater(depth, 0).view(np.uint8)
    # Depths are only used to write depth, WSE or velocity rasters
    Depth_array = depth if config.outdep or config.outwse or config.outvel else None
    return Flood_array, Depth_array, None  # Slopes are spread after all events are mapped


def _spread_flood_steps(
        config: Config,
        E: np.ndarray | None,
        nrows: int,
        ncols: int,
        WeightBox: np.ndarray,
        TW_for_WeightBox_ElipseMask: int,
        dx: float,
        dy: float,
        dem_projection: str,
        quiet: bool = False,
        flood_vdt_cells: bool = False,
        num_flows: int | None = None,
        shared: _Shared | None = None):
    """``spread_flood``, as a generator: it stops once, with every flow event of an FLDPLN flood map queued on its
    library (``_queue_fldpln_event``), and returns ``spread_flood``'s outputs.  The FLDPLN inputs, and a
    kernel-weighted flood map's stream cells and VDT database, are ``shared``'s, when given (see
    ``Curve2Flood_Batch``)."""
    set_depth = config.uses_set_depth
    kernel = config.mapper == KERNEL_WEIGHTED
    _check_dem_units(dem_projection)

    fldpln = None
    fill_below_dem = None
    if config.mapper == FLDPLN:
        fldpln = (shared.fldpln(config, nrows, ncols) if shared is not None else
                  _FldplnInputs.read(config, nrows, ncols, bool(config.outwse)))
        fill_below_dem = fldpln.fill_below_dem

    LOG.info("Executing flood mapping logic...")

    # Stream cells come from the stream raster with Set_Depth, otherwise from the VDT or curve file, whose rows and
    # columns the multi-point mapper may count from 1
    one_based = config.mapper == MULTI_POINT and config.mpi_one_based_vdt_rc
    # Where the stream cells are, row by row, and their ids, int32 when they all fit (see id_dtype).  After this
    # only whether a cell is a stream cell is needed (S), but for the multi-point mapper's padded stream ids.
    if set_depth:
        S, _, _ = Read_Raster_GDAL(config.stream_file)
        _check_shape(S, (nrows, ncols), "Stream raster")
        ids = as_ids(S)
        rows, cols = _positive_cells(ids)
        stream_ids = ids[rows, cols]
        del ids
        S = S > 0
    else:
        table = config.print_vdt_database or config.print_curve_file
        if kernel and shared is not None:
            cells, stream_ids = shared.stream_cells(table, nrows, ncols, one_based)
        else:
            cells, stream_ids = _stream_cells(nrows, ncols, table, one_based)
        rows, cols = np.divmod(cells, ncols)
        S = np.zeros((nrows, ncols), dtype=np.bool_)
        S.reshape(-1)[cells] = True
        del cells

    # As indices of the rasters padded by one cell
    RR, CC = rows + 1, cols + 1
    COMID_Unique = np.unique(stream_ids).astype(np.int64)  # Always sorted
    B = None
    if config.mapper == MULTI_POINT:
        # It reads them only at the stream cells (see StreamCellValues)
        B = StreamCellValues(RR * (ncols + 2) + CC, ncols + 2, 0, dtype=stream_ids.dtype)
        B.values[:] = stream_ids

    del stream_ids, rows, cols

    # A stochastic run's simulations, each its flow event's flows perturbed (see curve2flood.stochastic), mapped as a
    # deterministic run maps its events
    simulations = None
    if set_depth:
        # Every stream cell gets the same depth, so there is a single event
        num_flows = 1
        COMID_Unique_Flow = {}
    else:
        LOG.info('Opening and Reading ' + config.comid_flow_file)
        if num_flows is None:
            num_flows = check_flow_file(config.comid_flow_file)
        check_single_event(config, num_flows)
        _warn_reaches_without_flows(config.comid_flow_file, COMID_Unique)
        if config.stochastic:
            simulations = stochastic_flows(config)
            num_flows = len(simulations)

    def event_flows(flow_event_num: int) -> dict:
        if simulations is not None:
            return simulations.event(flow_event_num)
        return FindFlowRateForEachCOMID_Ensemble(config.comid_flow_file, flow_event_num)

    LOG.info(f'Evaluating {num_flows} ' + ('Simulations' if simulations is not None else 'Flow Events'))

    # Create initial rasters once, outside the loop.  The kernel-weighted mapper reads them only at the stream
    # cells, and the FLDPLN mapper writes its slopes only at the VDT's cells, so they keep only those cells' values.
    # The multi-point mapper reads its rating curves at its own points.
    cells = None
    if config.mapper == KERNEL_WEIGHTED:
        cells = (RR - 1) * ncols + (CC - 1)
    elif config.mapper == FLDPLN and config.outvel:
        cells = _vdt_cells(config.print_vdt_database, ncols)

    def raster(value):
        if cells is not None:
            return StreamCellValues(cells, ncols, value)
        return np.full((nrows, ncols), value, np.float32)

    T_Rast = W_Rast = S_Rast = V_Rast = channel = None
    if config.mapper == KERNEL_WEIGHTED:
        T_Rast = raster(-1.0)
        W_Rast = raster(np.nan)

    if config.outvel and config.mapper != MULTI_POINT:
        # Stream-cell slopes, only needed for velocity
        S_Rast = raster(np.nan)
        # With the VDT's valley slopes (ARC's Valley_Sections), the velocity outside the channels takes the valley's
        # slope rather than the stream's
        if has_valley_slopes(config.print_vdt_database):
            V_Rast = raster(np.nan)
            channel = channel_cells(config.print_vdt_database, nrows, ncols, dx, dy)

    # The VDT database, read once for every event (and with ``shared``, for every run with it), not once for each:
    # reading it took most of an FLDPLN event's time.  The kernel-weighted mapper reads it only without Set_Depth.
    vdt = None
    if (fldpln is not None or (kernel and not set_depth)) and config.print_vdt_database:
        vdt = shared.vdt(config.print_vdt_database) if shared is not None else \
            read_vdt_database(config.print_vdt_database)

    # ARC's velocity at the stream cells, at their reaches' largest flows, which the velocity raster keeps to (see
    # create_velocity): from the VDT database, whatever the mapper, and just its flow and velocity curves when the
    # mapper hasn't read it
    arc_velocity = None
    if config.outvel and config.print_vdt_database and not set_depth:
        curves = vdt if vdt is not None else _scan_table(config.print_vdt_database).select(
            'COMID', 'Row', 'Col', cs.starts_with('q_'), cs.starts_with('v_')).collect()
        arc_velocity = _arc_velocity_cells(curves, _largest_flows(simulations, config.comid_flow_file, num_flows),
                                           nrows, ncols, one_based)
        del curves

    # A stochastic kernel-weighted or FLDPLN flood map maps its simulations together, rather than as events
    together = simulations is not None and _MAP_SIMULATIONS_TOGETHER and config.mapper in (KERNEL_WEIGHTED, FLDPLN)

    # An FLDPLN flood map queues every event's depths on its library first, so that one pass of the library maps
    # many of them, of this run and of the others sharing it (see FloodDepths)
    events = []
    if fldpln is not None and together:
        # Every simulation's segment depths, for one pass of the library that maps them all (simulation_flood_bits)
        events = _fldpln_simulation_depths(config, vdt, simulations, S_Rast, V_Rast, fldpln)
    elif fldpln is not None:
        for flow_event_num in range(num_flows):
            if not set_depth:
                COMID_Unique_Flow = event_flows(flow_event_num)
            events.append(_queue_fldpln_event(config, vdt, COMID_Unique_Flow, S_Rast, V_Rast, fldpln))
    if fldpln is not None:
        # The VDT database goes before the events are mapped
        vdt = None
    yield

    if together:
        if fldpln is not None:
            bits, Depth_Max = simulation_flood_bits(
                fldpln.library, fldpln.sources, events, (nrows, ncols), config.fldpln_min_flood_depth,
                bool(config.outdep or config.outwse or config.outvel))
            Slope_Max = None
        else:
            reaches, W = _kernel_simulation_inputs(config, simulations, vdt, E, RR, CC, ncols, dx, dy, COMID_Unique,
                                                   quiet, T_Rast, W_Rast, S_Rast, V_Rast)
            # The VDT database isn't read again: the simulations' stream cells are all the spreading needs
            vdt = None
            if shared is not None and config.print_vdt_database:
                shared.release('vdt', config.print_vdt_database)
            LOG.info('Creating Rough Flood Map Data...')
            bits, Depth_Max, Slope_Max = spread_simulations(
                RR, CC, reaches, W, _at_stream_cells(S_Rast, RR, CC), _at_stream_cells(V_Rast, RR, CC), channel, E,
                nrows, ncols, WeightBox, TW_for_WeightBox_ElipseMask,
                bool(config.outdep or config.outwse or config.outvel), flood_vdt_cells)
            del reaches, W
        del T_Rast, W_Rast, fldpln, vdt, events
        counts = counts_of_patches_holding(bits, S)
        del bits
        return (percent_of_simulations(counts, num_flows), S, fill_below_dem, channel, S_Rast, V_Rast, Depth_Max,
                Slope_Max, arc_velocity)

    # How many events flooded each cell: uint16 holds MAX_FLOW_EVENTS
    Flood_Ensemble = np.zeros((nrows, ncols), dtype=np.uint16 if num_flows > 1 else np.uint8)
    # The largest depth and slope over the events so far (see accumulate_positive_max)
    Depth_Max = None
    Slope_Max = None
    for flow_event_num in range(num_flows):
        LOG.info('Working on Flow Event ' + str(flow_event_num))
        if fldpln is not None:
            Flood_array_this_flow, Depth_array, Slope_array = _fldpln_event_maps(config, fldpln,
                                                                                 events[flow_event_num])
        else:
            # clear out last events values
            if T_Rast is not None:
                T_Rast[:] = -1.0
            if W_Rast is not None:
                W_Rast[:] = np.nan

            if not set_depth:
                COMID_Unique_Flow = event_flows(flow_event_num)
            # A stochastic run warns of a reach's wide top width in its first simulation alone
            Flood_array_this_flow, Depth_array, Slope_array = Curve2Flood(
                config, E, B, RR, CC, nrows, ncols, dx, dy, COMID_Unique,
                COMID_Unique_Flow, WeightBox, TW_for_WeightBox_ElipseMask,
                quiet or (simulations is not None and flow_event_num > 0), flood_vdt_cells, T_Rast, W_Rast, S_Rast, None,
                None, None, None, V_Rast, channel, None, vdt
                )
        Flood_array_this_flow = remove_cells_not_connected(Flood_array_this_flow, S)
        Flood_Ensemble += Flood_array_this_flow
        # Neither is read again
        Depth_Max = accumulate_positive_max(Depth_Max, Depth_array, in_place=True)
        Slope_Max = accumulate_positive_max(Slope_Max, Slope_array, in_place=True)
        del Flood_array_this_flow, Depth_array, Slope_array

    # clear some memory by deleting large arrays that are no longer needed
    del T_Rast
    del W_Rast
    del fldpln, vdt

    flood = (percent_of_simulations(Flood_Ensemble, num_flows) if simulations is not None else
             _percent_of_events(Flood_Ensemble, num_flows))
    if simulations is None and num_flows > 100 and not (config.flood_waterlc_and_strm_cells or config.flood_bathy_mask):
        # Rounded down to 0, a cell flooded in too few of the events drops out, and may part a patch from its stream.
        # Not where water or water mask cells are added (main_flood_ouputs), which may join it to its stream again, and
        # the patches are traced once they are
        flood = remove_cells_not_connected(flood, S)
    return flood, S, fill_below_dem, channel, S_Rast, V_Rast, Depth_Max, Slope_Max, arc_velocity

def _percent_of_events(counts: np.ndarray, num_flows: int) -> np.ndarray:
    """The percentage of the ``num_flows`` flow events that flooded each cell, from how many did (``counts``, uint8
    or uint16, worked in), rounded down, as uint8.  ``MAX_FLOW_EVENTS`` times 100 fits uint16."""
    counts *= 100
    if num_flows > 1:
        counts //= num_flows
        
    return counts.astype(np.uint8, copy=False)

def run_grid(config: Config) -> Grid:
    """The grid a run maps on: the DEM's, or for an FLDPLN flood map its library's (see ``library_metadata``) or,
    for a library that doesn't say, its flow directions'.  The rasters given must all share it."""
    if not (config.mapper == FLDPLN and config.needs_flood_map):
        return Grid.of(config.dem_file)

    flow_directions = Grid.of(config.flow_direction_file)
    metadata = library_metadata(config.fldpln_library)
    if metadata is None:
        grid = flow_directions
    else:
        grid = Grid(tuple(metadata["geotransform"]), metadata["crs"], metadata["nrows"], metadata["ncols"])
        grid.check_matches(flow_directions, "The FLDPLN library's grid", "Flow_Direction_File")
    if config.dem_file:
        grid.check_matches(Grid.of(config.dem_file), "The FLDPLN grid", "DEM_File")
    return grid

def Curve2Flood_MainFunction(input_file: str | os.PathLike | Config = None,
                             args: dict | None = None,
                             quiet: bool = False,
                             flood_vdt_cells: bool = True,
                             bathymetry_creation_options: list[str] | None = None):
    """Run Curve2Flood: map the flood events and write the requested outputs.

    Before anything is read, every input file must exist and every output's
    folder must (see ``Config.check_paths``), and the flow file must have at
    most ``MAX_FLOW_EVENTS`` events and no negative flow.

    Parameters
    ----------
    input_file : str, os.PathLike or Config, optional
        Path to a YAML or ``key value`` text input file, or the settings
        already read into a `Config`.  Used instead of ``args`` when given.
    args : dict, optional
        The same settings as a dict.  Paths may be strings or ``Path`` objects.
    quiet : bool
        Skip the per-reach warnings about top widths above
        ``TopWidthPlausibleLimit``.
    flood_vdt_cells : bool
        Always mark the stream cells as flooded (kernel-weighted and
        multi-point mappers).
    bathymetry_creation_options : list[str], optional
        GDAL creation options for the bathymetry raster.
    """
    if isinstance(input_file, Config):
        config = input_file
    elif input_file:
        config = Config.from_file(input_file)
    elif args:
        config = Config.from_mapping(args)
    else:
        raise ValueError("Provide an input file, a dict of settings or a Config.")

    Curve2Flood_Batch([config], quiet, flood_vdt_cells, bathymetry_creation_options)


def Curve2Flood_Batch(input_files: list[str | os.PathLike | Config | dict],
                      quiet: bool = False,
                      flood_vdt_cells: bool = True,
                      bathymetry_creation_options: list[str] | None = None):
    """Run Curve2Flood on several inputs, as ``Curve2Flood_MainFunction`` runs each, but mapping the FLDPLN flood
    maps of all of them that share a library together, and reading the files the runs share once for all of them.

    Reading the library takes most of an FLDPLN flood map's time, and is
    the same for every flow event: so the library's stream pixels and fills
    are read once for all of them, and its depths once for as many of their
    events as ``_PASS_BYTES`` of rasters hold (see ``FloodDepths``), rather
    than once for each run and each event.  The kernel-weighted flood maps'
    DEM, VDT database, stream cells and weight box, and every flood map's
    land cover and water mask, are likewise read once for all the runs that
    read them, and kept only until the last has (see ``_Shared``).  The maps
    are the same as each run's alone.  Every input is checked before any is
    run.

    Parameters
    ----------
    input_files : list
        Each run's settings: the path to an input file, a `Config`, or a dict
        (see ``Curve2Flood_MainFunction``).
    quiet, flood_vdt_cells, bathymetry_creation_options
        As for ``Curve2Flood_MainFunction``, for every run.
    """
    configs = []
    for input_file in input_files:
        if isinstance(input_file, Config):
            configs.append(input_file)
        elif isinstance(input_file, dict):
            configs.append(Config.from_mapping(input_file))
        else:
            configs.append(Config.from_file(input_file))

    # Everything every run reads and writes, before any of it
    flows = []
    for config in configs:
        config.check_paths()
        num_flows = None
        if config.needs_flood_map and not config.uses_set_depth:
            num_flows = check_flow_file(config.comid_flow_file)
            check_single_event(config, num_flows)
        flows.append(num_flows)

    # The FLDPLN flood maps first queue every flow event, and then all of them are mapped; the others run whole,
    # each in turn, as they hold whole rasters
    shared = _Shared(configs)
    queued = []
    for config, num_flows in zip(configs, flows):
        steps = _run_steps(config, num_flows, quiet, flood_vdt_cells, bathymetry_creation_options, shared)
        if _batched(config):
            next(steps)
            queued.append((config, steps))
        else:
            _finish(steps)
            shared.finished(config)

    shared.forget_vdts()
    for config, steps in queued:
        _finish(steps)
        shared.finished(config)


def _run_steps(config: Config, num_flows: int | None, quiet: bool, flood_vdt_cells: bool,
               bathymetry_creation_options: list[str] | None, shared: _Shared | None):
    """A checked config's run (see ``Curve2Flood_MainFunction``), as a generator: it stops once, with every flow event
    of an FLDPLN flood map queued on its library (see ``_spread_flood_steps``), and finishes the run when resumed.
    What it reads that other runs of its batch may share comes from ``shared``, when given (see ``_Shared``)."""
    grid = run_grid(config)
    dem_geotransform, dem_projection = grid.geotransform, grid.projection
    nrows, ncols = grid.nrows, grid.ncols
    yll = dem_geotransform[3] - nrows * abs(dem_geotransform[5])
    yur = dem_geotransform[3]

    # Only the curve-based mappers need the whole DEM at once: the FLDPLN mapper's WSE raster and the bathymetry
    # read it a strip of rows at a time.  The kernel-weighted mapper's is shared, for the runs of a batch with it.
    bathymetry = config.makes_bathymetry
    shared_kernel = config.needs_flood_map and config.mapper == KERNEL_WEIGHTED and shared is not None
    E = None
    if config.needs_flood_map and config.mapper != FLDPLN:
        LOG.info('Opening ' + config.dem_file)
        E = (shared.dem(config.dem_file, nrows, ncols) if shared_kernel else
             read_padded_dem(config.dem_file, nrows, ncols))

    # Cell size from the geotransform; the vector magnitudes also handle rotated grids. Python's hypot is the same on
    # every system; the C library's (np.hypot) isn't
    dem_cell_size_x = math.hypot(dem_geotransform[1], dem_geotransform[2])
    dem_cell_size_y = math.hypot(dem_geotransform[4], dem_geotransform[5])
    dx, dy = convert_cell_size(dem_cell_size_x, dem_cell_size_y, yll, yur, dem_projection)
    LOG.info('Cellsize X = ' + str(dx))
    LOG.info('Cellsize Y = ' + str(dy))

    TW_for_WeightBox_ElipseMask = int( max( np.round(config.topwidthplausiblelimit/dx,0), np.round(config.topwidthplausiblelimit/dy,0) ) )  # Half width of the weight box, in cells
    # Only the kernel-weighted mapper spreads with it
    WeightBox = None
    if config.needs_flood_map and config.mapper == KERNEL_WEIGHTED:
        LOG.info('Creating the Weight Box')
        WeightBox = (shared.weightbox(config.dem_file, TW_for_WeightBox_ElipseMask, dx, dy) if shared_kernel else
                     create_weightbox(TW_for_WeightBox_ElipseMask, dx, dy))

    if config.needs_flood_map:
        (flood_ensemble, S, fill_below_dem, channel, S_Rast, V_Rast, Depth_Max, Slope_Max,
         arc_velocity) = yield from _spread_flood_steps(
            config, E, nrows, ncols, WeightBox, TW_for_WeightBox_ElipseMask, dx, dy, dem_projection, quiet=quiet,
            flood_vdt_cells=flood_vdt_cells, num_flows=num_flows, shared=shared)
        main_flood_ouputs(flood_ensemble, fill_below_dem, S, S_Rast, V_Rast, Depth_Max, Slope_Max, channel, config, E,
                          nrows, ncols, dem_projection, dem_geotransform,
                          read_raster=None if shared is None else shared.raster, arc_velocity=arc_velocity,
                          connected=True)
    else:
        yield

    if bathymetry:
        create_bathymetry(config, E, nrows, ncols, dem_geotransform, dem_projection, bathymetry_creation_options)

    LOG.info("Flood mapping completed.")
