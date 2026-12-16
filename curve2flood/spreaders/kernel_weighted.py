"""Kernel-weighted flood mapper: spreads each stream cell's water surface over its neighbourhood."""
import numba
import numpy as np
from numba import njit, prange

from curve2flood._memory import sparse_zeros

# Cell states of FloodAllLocalAreas
_DRY, _WET, _REACHED = 0, 1, 2

@njit(cache=True)
def FloodAllLocalAreas(WSE, E, r_min, r_max, c_min, c_max, r_use, c_use, state):
    """Cells of ``E[r_min:r_max, c_min:c_max]`` at or below ``WSE`` that connect to the stream cell ``(r_use, c_use)``.

    Fills ``state``, at least ``(r_max - r_min + 2, c_max - c_min + 2)``, with
    ``_REACHED`` for those cells, offset by one row and column (a dry border).
    The connection is traced in a few sweeps, so a winding path can be
    missed.  The stream cell is always reached.
    """
    nrows_local = r_max - r_min + 2
    ncols_local = c_max - c_min + 2
    for r in range(nrows_local):
        for c in range(ncols_local):
            state[r, c] = _DRY
    for r in range(r_max - r_min):
        for c in range(c_max - c_min):
            if E[r_min + r, c_min + c] <= WSE:
                state[r + 1, c + 1] = _WET

    r_idx = r_use - r_min + 1
    c_idx = c_use - c_min + 1
    state[r_idx, c_idx] = _REACHED

    # Spread the mark to the wet neighbours of reached cells: down and right
    # of the stream cell, then up and left of it, then over the whole window
    for r in range(r_idx, nrows_local - 1):
        for c in range(c_idx, ncols_local - 1):
            if state[r, c] == _REACHED:
                _reach_neighbours(state, r, c)
    for r in range(r_idx, 0, -1):
        for c in range(c_idx, 0, -1):
            if state[r, c] == _REACHED:
                _reach_neighbours(state, r, c)
    for r in range(1, nrows_local - 1):
        for c in range(1, ncols_local - 1):
            if state[r, c] == _REACHED:
                _reach_neighbours(state, r, c)
    return state

@njit(cache=True, inline="always")
def _reach_neighbours(state, r, c):
    for a in range(r - 1, r + 2):
        for b in range(c - 1, c + 2):
            if state[a, b] == _WET:
                state[a, b] = _REACHED

# Bytes of FloodAllLocalAreas' windows worked out at once, in parallel, before they are spread
_LOCAL_BATCH_BYTES = 1 << 28

def create_kernel_weighted_spread_map(
    RR,
    CC,
    T_Rast,
    W_Rast,
    S_Rast,
    E,
    nrows,
    ncols,
    TW_m,
    dx,
    dy,
    LocalFloodOption,
    WeightBox,
    TW_for_WeightBox_ElipseMask,
    TopWidthPlausibleLimit,
    Set_Depth,
    V_Rast=None,
    channel=None,
):
    """Spread each stream cell's WSE over its neighbourhood.

    Stream cell ``(RR[i], CC[i])`` of the padded DEM ``E`` contributes its WSE
    (``W_Rast``) to the square window of cells up to one top width
    (``T_Rast``, capped at ``TW_m``) away, weighted by ``WeightBox``.  With
    ``LocalFloodOption`` it only reaches cells below its WSE that connect to it.  With ``Set_Depth > 0``
    each stream cell's WSE is its DEM elevation plus ``Set_Depth`` and its top
    width ``TopWidthPlausibleLimit``.

    Returns ``(WSE, total weight, slope times weight)`` on the padded grid;
    WSE is NaN where it is not above the DEM.  ``S_Rast`` (slopes) may be None,
    and the slope sums are then a 1 x 1 placeholder.  Given the stream cells'
    valley slopes ``V_Rast`` and the ``channel`` cells (unpadded, as
    ``S_Rast``), a cell outside the channel sums the valley slopes instead.

    The sums are added cell by cell, with the arithmetic of the array sums
    this replaced (a WSE times a weight in float64, a slope times a weight in
    float32, each added to a float32 sum), so the result is the same to the
    last bit without a temporary array per stream cell.  They are added in
    parallel, a band of rows each (``_row_bands``), but every cell still
    takes the stream cells' contributions in their order, so the sums, and
    their rounding, are those of one stream cell at a time.  The rasters are
    read at the stream cells alone (see ``spread_stream_cells``).
    """
    at = (RR - 1, CC - 1)
    return spread_stream_cells(RR, CC, T_Rast[at], W_Rast[at], None if S_Rast is None else S_Rast[at], E, nrows, ncols,
                               TW_m, dx, dy, LocalFloodOption, WeightBox, TW_for_WeightBox_ElipseMask,
                               TopWidthPlausibleLimit, Set_Depth, None if V_Rast is None else V_Rast[at], channel)

def spread_stream_cells(RR, CC, top_widths, water_surfaces, slopes, E, nrows, ncols, TW_m, dx, dy, LocalFloodOption,
                        WeightBox, TW_for_WeightBox_ElipseMask, TopWidthPlausibleLimit, Set_Depth, valley_slopes=None,
                        channel=None):
    """``create_kernel_weighted_spread_map`` with each stream cell's top width, WSE, slope and valley slope as
    vectors, ``top_widths[i]`` for the cell ``(RR[i], CC[i])``, rather than rasters of every cell."""
    return _spread(RR, CC, top_widths, water_surfaces, slopes, E, nrows, ncols, TW_m, dx, dy, LocalFloodOption,
                   WeightBox, TW_for_WeightBox_ElipseMask, TopWidthPlausibleLimit, Set_Depth, valley_slopes, channel,
                   4 * numba.get_num_threads())

@njit(cache=True, inline="always")
def _rounded(water_surface):
    """A stream cell's WSE, rounded to the centimetre."""
    return np.round(water_surface, 2)

@njit(cache=True, inline="always")
def _water_and_reach(top_width, water_surface, ground, Set_Depth, TopWidthPlausibleLimit, TW_m, dx, dy):
    """A stream cell's WSE (float64) and how many cells its water reaches from it, -1 where it spreads nothing: its
    top width (capped at ``TW_m``) in cells, from its own ``top_width`` and ``water_surface`` (rounded to the
    centimetre), or with ``Set_Depth > 0`` its ground plus ``Set_Depth`` and ``TopWidthPlausibleLimit``.  A cell
    without a top width, or whose water isn't a millimetre above its ground, spreads nothing."""
    if Set_Depth > 0.0:
        WSE = float(ground + Set_Depth)
        COMID_TW_m = TopWidthPlausibleLimit
    else:
        # ARC results for this cell
        WSE = _rounded(water_surface)
        COMID_TW_m = top_width

    if COMID_TW_m < 0.00001 or (WSE - ground) < 0.001:
        return WSE, -1

    COMID_TW_m = min(COMID_TW_m, TW_m)
    # How many cells the top width reaches from the stream cell
    return WSE, int(max(np.round(COMID_TW_m / dx), np.round(COMID_TW_m / dy)))

# Rows of a band of the deterministic spread (see _spread): its sums, 8 bytes a cell (12 with slopes), stay in a core's
# cache while every stream cell reaching the band adds to them
_SPREAD_BAND_ROWS = 16

@njit(cache=True, inline="always")
def _weighted_wse_row(WSE_Times_Weight, Total_Weight, E, a):
    """Row ``a`` of the padded sums finished: the weighted WSE where it is above a valid elevation, else NaN, in
    place of the WSE x weight sums."""
    nan = np.float32(np.nan)
    for b in range(E.shape[1]):
        elevation = E[a, b]
        total = Total_Weight[a, b]
        if elevation > -9998.0 and WSE_Times_Weight[a, b] > elevation * total:
            WSE_Times_Weight[a, b] = WSE_Times_Weight[a, b] / total
        else:
            WSE_Times_Weight[a, b] = nan

@njit(cache=True, parallel=True)
def _spread(RR, CC, T_cells, W_cells, S_cells, E, nrows, ncols, TW_m, dx, dy, LocalFloodOption, WeightBox,
            TW_for_WeightBox_ElipseMask, TopWidthPlausibleLimit, Set_Depth, V_cells, channel, n_bands):
    """``spread_stream_cells``, its rows in ``n_bands`` bands."""
    WSE_Times_Weight = np.zeros((nrows + 2, ncols + 2), dtype=np.float32)
    Total_Weight = np.zeros((nrows + 2, ncols + 2), dtype=np.float32)
    # Each a test of an argument alone, so that numba drops the branches of one that isn't given
    has_slope = S_cells is not None
    has_valley = V_cells is not None
    has_channel = channel is not None
    Slope_Times_Weight = np.zeros((nrows + 2, ncols + 2) if has_slope else (1, 1), dtype=np.float32)

    # Each stream cell's water, slopes and window, or skip[i] where it spreads nothing
    num_nonzero = len(RR)
    skip = np.ones(num_nonzero, dtype=np.bool_)
    water = np.zeros(num_nonzero)
    slopes = np.zeros(num_nonzero)
    valley_slopes = np.zeros(num_nonzero)
    windows = np.zeros((num_nonzero, 6), dtype=np.int64)  # r_min, r_max, c_min, c_max, w_r_min, w_c_min
    for i in range(num_nonzero):
        r = RR[i]
        c = CC[i]
        WSE, COMID_TW = _water_and_reach(T_cells[i], W_cells[i], E[r, c], Set_Depth, TopWidthPlausibleLimit, TW_m,
                                         dx, dy)
        if COMID_TW < 0:
            continue

        SLOPE = 0.0
        if has_slope:
            SLOPE = float(S_cells[i])
        # Outside the channel, the valley's slope (the stream's without valley slopes)
        VALLEY_SLOPE = SLOPE
        if has_valley:
            VALLEY_SLOPE = float(V_cells[i])

        r_min = max(r - COMID_TW, 1)
        r_max = min(r + COMID_TW + 1, nrows + 1)
        c_min = max(c - COMID_TW, 1)
        c_max = min(c + COMID_TW + 1, ncols + 1)

        # The weight box is centred on TW_for_WeightBox_ElipseMask, the half
        # width it was built with, not on this cell's top width
        w_r_min = TW_for_WeightBox_ElipseMask - (r - r_min)
        w_c_min = TW_for_WeightBox_ElipseMask - (c - c_min)

        skip[i] = False
        water[i] = WSE
        slopes[i] = SLOPE
        valley_slopes[i] = VALLEY_SLOPE
        windows[i, 0], windows[i, 1], windows[i, 2], windows[i, 3] = r_min, r_max, c_min, c_max
        windows[i, 4], windows[i, 5] = w_r_min, w_c_min

    if LocalFloodOption:
        bands = _row_bands(skip, windows, nrows + 2, n_bands)
        # The windows' FloodAllLocalAreas, a batch at a time in parallel, then spread like the others.  Window i's
        # cells are offsets[i] to offsets[i + 1] of the stream cells' in a row.
        offsets = np.zeros(num_nonzero + 1, dtype=np.int64)
        for i in range(num_nonzero):
            size = 0
            if not skip[i]:
                size = (windows[i, 1] - windows[i, 0] + 2) * (windows[i, 3] - windows[i, 2] + 2)
            offsets[i + 1] = offsets[i] + size

        first = 0
        while first < num_nonzero:
            last = first + 1
            while last < num_nonzero and offsets[last + 1] - offsets[first] <= _LOCAL_BATCH_BYTES:
                last += 1
            states = np.empty(offsets[last] - offsets[first], dtype=np.uint8)
            for i in prange(first, last):
                if skip[i]:
                    continue
                r_min, r_max, c_min, c_max = windows[i, 0], windows[i, 1], windows[i, 2], windows[i, 3]
                state = states[offsets[i] - offsets[first]:offsets[i + 1] - offsets[first]].reshape(
                    (r_max - r_min + 2, c_max - c_min + 2))
                FloodAllLocalAreas(water[i], E, r_min, r_max, c_min, c_max, RR[i], CC[i], state)

            for k in prange(bands.size - 1):
                for i in range(first, last):
                    if skip[i]:
                        continue
                    r_min, r_max, c_min, c_max = windows[i, 0], windows[i, 1], windows[i, 2], windows[i, 3]
                    w_r_min, w_c_min = windows[i, 4], windows[i, 5]
                    state = states[offsets[i] - offsets[first]:offsets[i + 1] - offsets[first]].reshape(
                        (r_max - r_min + 2, c_max - c_min + 2))
                    WSE = water[i]
                    SLOPE = slopes[i]
                    VALLEY_SLOPE = valley_slopes[i]
                    # Every cell of the window adds its weight times 0 or 1, as the
                    # masked array sums did (a NaN slope reaches the unreached cells)
                    width = c_max - c_min
                    for a in range(max(r_min, bands[k]) - r_min, min(r_max, bands[k + 1]) - r_min):
                        rr = r_min + a
                        # The window's row of each, as a line of its own
                        weights = WeightBox[w_r_min + a, w_c_min:w_c_min + width]
                        state_row = state[a + 1, 1:width + 1]
                        wse_sums = WSE_Times_Weight[rr, c_min:c_max]
                        totals = Total_Weight[rr, c_min:c_max]
                        for b in range(width):
                            reached = 1.0 if state_row[b] == _REACHED else 0.0
                            weight = weights[b]
                            wse_sums[b] = np.float32(np.float64(wse_sums[b]) + WSE * np.float64(weight) * reached)
                            totals[b] = np.float32(np.float64(totals[b]) + np.float64(weight) * reached)
                        if has_slope:
                            slope_sums = Slope_Times_Weight[rr, c_min:c_max]
                            for b in range(width):
                                reached = 1.0 if state_row[b] == _REACHED else 0.0
                                slope = SLOPE
                                if has_channel and not channel[rr - 1, c_min + b - 1]:
                                    slope = VALLEY_SLOPE
                                slope_sums[b] = np.float32(np.float64(slope_sums[b])
                                                           + np.float64(np.float32(slope) * weights[b]) * reached)
            first = last
        # Flood where the weighted WSE is above a valid elevation; the weighted
        # WSE takes the place of the WSE x weight sums
        for a in prange(nrows + 2):
            _weighted_wse_row(WSE_Times_Weight, Total_Weight, E, a)
    else:
        # The rows in bands of _SPREAD_BAND_ROWS, few enough that a band's sums stay in the core's cache while every
        # stream cell whose window reaches the band adds to them, and each band finished (_weighted_wse_row) while
        # they are there. A band takes its stream cells in their order, so each cell's sums take the same
        # contributions in the same order as one stream cell at a time over the whole raster: the same sums, to the
        # last bit. With the stream cells by row (as _stream_cells and _positive_cells give them), a band looks
        # only at those near it.
        widest = 0
        by_row = True
        for i in range(num_nonzero):
            if i > 0 and RR[i] < RR[i - 1]:
                by_row = False
            if not skip[i]:
                widest = max(widest, RR[i] - windows[i, 0], windows[i, 1] - 1 - RR[i])
        n_fine = (nrows + 2 + _SPREAD_BAND_ROWS - 1) // _SPREAD_BAND_ROWS
        # Each task's bands are every n_tasks-th, so that each meets crowded and empty rows alike
        n_tasks = max(1, min(n_fine, n_bands))
        for task in prange(n_tasks):
            for band in range(task, n_fine, n_tasks):
                b0 = band * _SPREAD_BAND_ROWS
                b1 = min(b0 + _SPREAD_BAND_ROWS, nrows + 2)
                lo, hi = 0, num_nonzero
                if by_row:
                    lo = np.searchsorted(RR, b0 - widest - 1)
                    hi = np.searchsorted(RR, b1 + widest)
                for i in range(lo, hi):
                    if skip[i]:
                        continue
                    r_min, r_max = windows[i, 0], windows[i, 1]
                    if r_max <= b0 or r_min >= b1:
                        continue
                    c_min, c_max = windows[i, 2], windows[i, 3]
                    w_r_min, w_c_min = windows[i, 4], windows[i, 5]
                    WSE = water[i]
                    SLOPE = slopes[i]
                    VALLEY_SLOPE = valley_slopes[i]
                    width = c_max - c_min
                    for a in range(max(r_min, b0) - r_min, min(r_max, b1) - r_min):
                        rr = r_min + a
                        # The window's row of each, as a line of its own: the loop along it vectorizes
                        weights = WeightBox[w_r_min + a, w_c_min:w_c_min + width]
                        wse_sums = WSE_Times_Weight[rr, c_min:c_max]
                        totals = Total_Weight[rr, c_min:c_max]
                        for b in range(width):
                            wse_sums[b] = np.float32(np.float64(wse_sums[b]) + WSE * np.float64(weights[b]))
                            totals[b] += weights[b]

                        # A weighted slope, for velocity: the valley's outside the channel, where there is one
                        if has_slope:
                            slope_sums = Slope_Times_Weight[rr, c_min:c_max]
                            for b in range(width):
                                slope = SLOPE
                                if has_channel and not channel[rr - 1, c_min + b - 1]:
                                        slope = VALLEY_SLOPE
                                slope_sums[b] += np.float32(slope) * weights[b]

                for a in range(b0, b1):
                    _weighted_wse_row(WSE_Times_Weight, Total_Weight, E, a)

    return WSE_Times_Weight, Total_Weight, Slope_Times_Weight

@njit(cache=True)
def _row_bands(skip, windows, nrows, n_bands):
    """Rows ``bands[k]`` to ``bands[k + 1]`` (exclusive) of ``n_bands`` bands with about as many window cells each:
    the stream cells' windows (``windows[i, 0:4]``, rows ``r_min`` to ``r_max`` and columns ``c_min`` to ``c_max``,
    unless ``skip[i]``) cover cells of some rows far more than others."""
    work = np.zeros(nrows + 1)
    for i in range(skip.size):
        if not skip[i]:
            width = windows[i, 3] - windows[i, 2]
            work[windows[i, 0]] += width
            work[windows[i, 1]] -= width
            
    total = np.cumsum(np.cumsum(work)[:nrows])
    bands = np.empty(n_bands + 1, dtype=np.int64)
    bands[0] = 0
    for k in range(1, n_bands):
        bands[k] = np.searchsorted(total, total[-1] * k / n_bands) if total.size else 0
    bands[n_bands] = nrows
    for k in range(1, n_bands + 1):
        bands[k] = max(bands[k], bands[k - 1])
    return bands

# Rows of a band of the stochastic spread (see spread_simulations): its sums are a band's alone, whatever the
# simulations, so they stay in cache
_SIMULATION_BAND_ROWS = 8
# Tasks of bands (see _spread_simulations) a thread
_TASKS_A_THREAD = 4

def simulation_reaches(RR, CC, T, W, E, TW_m, dx, dy) -> np.ndarray:
    """How many cells each stream cell's water reaches from it in each simulation (int16, -1 where it spreads
    nothing; see ``_water_and_reach``), from its top width ``T`` and WSE ``W`` (simulations by stream cells, the
    stream cells ``(RR[i], CC[i])`` of the padded DEM ``E``) and each simulation's cap on the top widths ``TW_m``."""
    return _simulation_reaches(RR, CC, T, W, E, np.asarray(TW_m, np.float64), float(dx), float(dy))

@njit(cache=True, parallel=True)
def _simulation_reaches(RR, CC, T, W, E, TW_m, dx, dy):
    """``simulation_reaches``, a simulation a thread."""
    n, m = T.shape
    reaches = np.empty((n, m), dtype=np.int16)
    for s in prange(n):
        for i in range(m):
            _, cells = _water_and_reach(T[s, i], W[s, i], E[RR[i], CC[i]], -1.0, 0.0, TW_m[s], dx, dy)
            reaches[s, i] = cells
    return reaches

def spread_simulations(RR, CC, reaches, W, slopes, valley_slopes, channel, E, nrows, ncols, WeightBox,
                       TW_for_WeightBox_ElipseMask, with_depth, flood_stream_cells):
    """The kernel-weighted mapper's flood (see ``create_kernel_weighted_spread_map`` and ``_kernel_maps``) in each of
    several simulations of one flow event, without a raster of sums for any of them.

    ``reaches`` and ``W`` are the stream cells' reaches (``simulation_reaches``)
    and WSEs, a row for each simulation and a column for each stream cell
    ``(RR[i], CC[i])``.  The slopes and valley slopes, one a stream cell, are
    the same in every simulation.  Each band of ``_SIMULATION_BAND_ROWS`` rows
    is spread a simulation at a time, in sums of its own rows alone, with the
    stream cells in the order the mapper takes them: each simulation's flood
    is the mapper's to the last bit.  With ``flood_stream_cells`` the stream
    cells flood in every simulation.

    Returns ``(bits, depth, slope)``: ``bits[:, :, s // 64]`` is a uint64
    raster with bit ``s % 64`` set where simulation ``s`` floods; ``depth``
    (with ``with_depth``) and ``slope`` (with ``slopes``) are the largest
    depth and slope (at least 0.0002) over the simulations that flood a cell,
    float32, -inf where none does, else None.
    """
    # Set aside as they are first written: only the flooded cells' bits are
    bits = sparse_zeros((nrows, ncols, (reaches.shape[0] + 63) // 64), np.uint64)
    depth, slope = _spread_simulations(
        RR, CC, reaches, W, slopes, valley_slopes, channel, E, nrows, ncols, WeightBox, TW_for_WeightBox_ElipseMask,
        with_depth, flood_stream_cells, _TASKS_A_THREAD * numba.get_num_threads(), _SIMULATION_BAND_ROWS, bits)
    return bits, depth if with_depth else None, slope if slopes is not None else None

@njit(cache=True, parallel=True, error_model='numpy')
def _spread_simulations(RR, CC, reaches, W, S_cells, V_cells, channel, E, nrows, ncols, WeightBox,
                        TW_for_WeightBox_ElipseMask, with_depth, flood_stream_cells, n_tasks, band_rows, bits):
    """``spread_simulations``, its bands shared among ``n_tasks`` tasks, into ``bits`` (zeros)."""
    n, m = reaches.shape
    words = (n + 63) // 64
    has_slope = S_cells is not None
    has_valley = V_cells is not None
    has_channel = channel is not None
    depth_max = np.full((nrows, ncols) if with_depth else (1, 1), -np.inf, dtype=np.float32)
    slope_max = np.full((nrows, ncols) if has_slope else (1, 1), -np.inf, dtype=np.float32)
    TWmask = TW_for_WeightBox_ElipseMask

    # Each stream cell's widest reach over the simulations
    reach = np.full(m, -1, dtype=np.int64)
    for i in prange(m):
        for s in range(n):
            reach[i] = max(reach[i], reaches[s, i])

    widest = 0
    for i in range(m):
        widest = max(widest, reach[i])

    # Each task's bands are every n_tasks-th, so that each meets crowded and empty rows alike
    n_bands = (nrows + band_rows - 1) // band_rows
    n_tasks = min(n_bands, n_tasks)
    for task in prange(n_tasks):
        # Kept at 0 between uses: only the cells a simulation's windows reached are set back
        wse_sums = np.zeros((band_rows, ncols + 2), dtype=np.float32)
        totals = np.zeros((band_rows, ncols + 2), dtype=np.float32)
        slope_sums = np.zeros((band_rows if has_slope else 1, ncols + 2), dtype=np.float32)
        near = np.empty(m, dtype=np.int64)
        for band in range(task, n_bands, n_tasks):
            # Rows b0 to b1 of the padded grid, and the stream cells that reach them in any simulation (RR ascends)
            b0 = 1 + band * band_rows
            b1 = min(b0 + band_rows, nrows + 1)
            n_near = 0
            for i in range(np.searchsorted(RR, b0 - widest), np.searchsorted(RR, b1 + widest)):
                if RR[i] + reach[i] >= b0 and RR[i] - reach[i] < b1:
                    near[n_near] = i
                    n_near += 1

            for s in range(n):
                # The rows and columns the windows reach
                top, bottom, left, right = b1, b0, ncols + 1, 1
                for k in range(n_near):
                    i = near[k]
                    COMID_TW = reaches[s, i]
                    if COMID_TW < 0:
                        continue

                    r = RR[i]
                    lo = max(r - COMID_TW, 1, b0)
                    hi = min(r + COMID_TW + 1, nrows + 1, b1)
                    if lo >= hi:
                        continue

                    c = CC[i]
                    WSE = np.float64(_rounded(W[s, i]))

                    SLOPE = 0.0
                    if has_slope:
                        SLOPE = float(S_cells[i])

                    VALLEY_SLOPE = SLOPE
                    if has_valley:
                        VALLEY_SLOPE = float(V_cells[i])

                    c_min = max(c - COMID_TW, 1)
                    c_max = min(c + COMID_TW + 1, ncols + 1)
                    top, bottom = min(top, lo), max(bottom, hi)
                    left, right = min(left, c_min), max(right, c_max)
                    w_c_min = TWmask - (c - c_min)
                    width = c_max - c_min
                    for rr in range(lo, hi):
                        # As create_kernel_weighted_spread_map adds them
                        weights = WeightBox[TWmask + rr - r, w_c_min:w_c_min + width]
                        sums = wse_sums[rr - b0, c_min:c_max]
                        weight_sums = totals[rr - b0, c_min:c_max]
                        for b in range(width):
                            sums[b] = np.float32(np.float64(sums[b]) + WSE * np.float64(weights[b]))
                            weight_sums[b] += weights[b]

                        if has_slope:
                            slopes_row = slope_sums[rr - b0, c_min:c_max]
                            for b in range(width):
                                slope = SLOPE
                                if has_channel and not channel[rr - 1, c_min + b - 1]:
                                    slope = VALLEY_SLOPE
                                slopes_row[b] += np.float32(slope) * weights[b]

                # The band's flood in this simulation, as _spread and _kernel_maps find it, where windows reached
                word = s >> 6
                bit = np.uint64(1) << np.uint64(s & 63)
                for rr in range(top, bottom):
                    for c in range(left, right):
                        elevation = E[rr, c]
                        total = totals[rr - b0, c]
                        wse_sum = wse_sums[rr - b0, c]
                        totals[rr - b0, c] = 0.0
                        wse_sums[rr - b0, c] = 0.0
                        slope_sum = np.float32(0.0)
                        if has_slope:
                            slope_sum = slope_sums[rr - b0, c]
                            slope_sums[rr - b0, c] = 0.0

                        if not (elevation > -9998.0 and wse_sum > elevation * total):
                            continue

                        water = wse_sum / total
                        if not water > elevation:
                            continue

                        bits[rr - 1, c - 1, word] |= bit
                        if with_depth:
                            depth = water - elevation
                            depth_max[rr - 1, c - 1] = max(depth_max[rr - 1, c - 1], depth)

                        if has_slope:
                            value = slope_sum / total
                            if value <= 0:
                                value = np.float32(0.0002)
                                
                            slope_max[rr - 1, c - 1] = max(slope_max[rr - 1, c - 1], value)

    if flood_stream_cells:
        for word in range(words):
            count = min(64, n - 64 * word)
            every = ~np.uint64(0) if count == 64 else (np.uint64(1) << np.uint64(count)) - np.uint64(1)
            for i in range(m):
                bits[RR[i] - 1, CC[i] - 1, word] = every

    return depth_max, slope_max
