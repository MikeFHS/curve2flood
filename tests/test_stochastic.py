"""Small tests of stochastic flood maps: the flows' perturbations, and each mapper's simulations mapped together, to
the last bit, as the flow events they stand for are mapped one at a time."""
import numpy as np
import pandas as pd
import polars as pl
import pytest
from osgeo import gdal, osr

from curve2flood import Config, Curve2Flood_Batch, Curve2Flood_MainFunction, core, stochastic
from curve2flood._patches import counts_of_patches_holding, patches_holding
from curve2flood.outputs import accumulate_positive_max
from curve2flood.rating_curves import calculate_interpolated_vdt, simulate_vdt, stream_cell_simulations
from curve2flood.spreaders import fldpln, kernel_weighted
from curve2flood.spreaders.fldpln import library as fldpln_library
from curve2flood.spreaders.fldpln import mapping

gdal.UseExceptions()


# --------------------------------------------------------------------------
# The flows' perturbations
# --------------------------------------------------------------------------

@pytest.mark.parametrize("n", [1, 2, 7, 100])
def test_the_quantiles_are_the_middles_of_equally_likely_strata(n):
    z = stochastic.normal_quantiles(n)
    assert z.size == n and (np.diff(z) > 0).all()
    np.testing.assert_allclose(z, -z[::-1], atol=1e-12)  # symmetric: the median is the middle
    if n % 2:
        assert z[n // 2] == pytest.approx(0.0, abs=1e-12)


def test_each_reach_takes_each_stratum_once_whatever_the_other_reaches():
    """A reach's strata come from the seed and its id alone, so a reach shared by two tiles' runs has the same flows
    in both."""
    strata = stochastic.reach_strata(np.array([7, 11, 55000400012345]), 50, seed=3)
    assert (np.sort(strata, axis=1) == np.arange(50)).all()
    alone = stochastic.reach_strata(np.array([11]), 50, seed=3)
    assert (alone[0] == strata[1]).all()
    assert not (stochastic.reach_strata(np.array([11]), 50, seed=4)[0] == alone[0]).all()


def test_the_flow_s_error_is_shared_and_the_reach_s_own():
    ids = np.array([1, 2, 3])
    shared = stochastic.flow_multipliers(ids, 9, 0.3, 0.0, seed=0)
    assert (shared == shared[0]).all() and shared[0, 4] == 1.0  # the middle simulation is the deterministic one
    np.testing.assert_allclose(np.log(shared[0]), 0.3 * stochastic.normal_quantiles(9))
    both = stochastic.flow_multipliers(ids, 9, 0.3, 0.2, seed=0)
    assert not (both == both[0]).all()
    # Each reach's own errors are the strata's quantiles in some order: the median of its flows is the event's
    own = np.log(both) - 0.3 * stochastic.normal_quantiles(9)
    np.testing.assert_allclose(np.sort(own, axis=1), np.tile(0.2 * stochastic.normal_quantiles(9), (3, 1)),
                               atol=1e-12)
    assert (stochastic.flow_multipliers(ids, 5, 0.0, 0.0, seed=0) == 1.0).all()


def test_each_simulation_s_flows_are_the_event_s_perturbed():
    flows = stochastic.simulation_flows({5: 10.0, 9: 0.0}, 4, 0.3, 0.2, seed=1)
    assert len(flows) == 4 and flows.flows.shape == (2, 4)
    for s in range(4):
        event = flows.event(s)
        assert list(event) == [5, 9] and event[9] == 0.0
        assert event[5] == flows.flows[0, s] and event[5] != 10.0


@pytest.mark.parametrize("n, counts, percent", [
    (100, [0, 1, 50, 99, 100], [0, 1, 50, 99, 100]),
    (300, [0, 1, 2, 3, 299, 300], [0, 1, 1, 1, 99, 100]),
    (7, [0, 1, 6, 7], [0, 14, 85, 100]),
])
def test_a_cell_floods_in_its_share_of_the_simulations_at_least_1_if_any(n, counts, percent):
    assert stochastic.percent_of_simulations(np.array(counts, np.uint16), n).tolist() == percent


# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------

def test_the_stochastic_settings_are_checked():
    config = Config.from_mapping({"Model_Type": "stochastic", "Stochastic_Simulations": "40",
                                  "Stochastic_Flow_Sigma": "0.1", "DEM_File": "dem.tif"})
    assert config.stochastic and config.stochastic_simulations == 40 and config.stochastic_flow_sigma == 0.1
    assert not Config(dem_file="dem.tif").stochastic
    for key, value in (("Stochastic_Simulations", 0), ("Stochastic_Simulations", 656),
                       ("Stochastic_Flow_Sigma", -0.1), ("Stochastic_Reach_Sigma", float("nan"))):
        with pytest.raises(ValueError, match=key):
            Config.from_mapping({key: value, "DEM_File": "dem.tif"})
    with pytest.raises(ValueError, match="(?i)model_type"):
        Config.from_mapping({"Model_Type": "random", "DEM_File": "dem.tif"})


def test_a_stochastic_run_varies_the_flows_so_needs_them():
    common = {"Model_Type": "Stochastic", "DEM_File": "dem.tif", "OutFLD": "flood.tif"}
    with pytest.raises(ValueError, match="Set_Depth"):
        Config.from_mapping({**common, "Set_Depth": 1.0, "Stream_File": "streams.tif"})
    with pytest.raises(ValueError, match="LocalFloodOption"):
        Config.from_mapping({**common, "LocalFloodOption": True, "Print_VDT_Database": "vdt.parquet",
                             "COMID_Flow_File": "flows.csv"})


def test_a_stochastic_run_maps_a_single_flow_event(tmp_path):
    inputs = _kernel_valley(tmp_path)
    pd.DataFrame({"COMID": [1], "q1": [14.0], "q2": [18.0]}).to_csv(tmp_path / "flows.csv", index=False)
    with pytest.raises(ValueError, match="single flow event"):
        Curve2Flood_MainFunction(args={**inputs, "Model_Type": "Stochastic", "OutFLD": tmp_path / "flood.tif"},
                                 quiet=True)


# --------------------------------------------------------------------------
# The VDT at every simulation's flows
# --------------------------------------------------------------------------

def _random_vdt(rng, reaches=4, rows=400, points=6):
    """A VDT database of a few reaches with rising rating curves, some cells' far off their reach's (a reach of 51
    cells or more loses its widest and narrowest), and WSEs and top widths at centimetres' halves."""
    comid = rng.choice(np.arange(1, reaches + 1) * 101, rows)
    q = np.cumsum(rng.uniform(1, 30, (rows, points)), axis=1)
    t = np.cumsum(rng.uniform(1, 40, (rows, points)), axis=1)
    t[rng.random(rows) < 0.1] *= 9  # outlying widths
    elev = rng.uniform(100, 110, rows).round(1)
    wse = elev[:, None] + np.cumsum(rng.uniform(0.1, 1, (rows, points)), axis=1) - 0.4
    wse[:, ::2] = np.round(wse[:, ::2] * 200) / 200  # halves of a centimetre
    v = np.cumsum(rng.uniform(0.05, 0.5, (rows, points)), axis=1)
    table = {"COMID": comid, "Row": np.arange(rows) // 10, "Col": np.arange(rows) % 10 * 3, "Elev": elev,
             "QBaseflow": q[:, 0] * rng.uniform(0.5, 2, rows), "Slope": rng.uniform(1e-4, 1e-2, rows),
             "Valley_Slope": rng.uniform(1e-4, 1e-2, rows)}
    for k in range(points):
        table |= {f"q_{k + 1}": q[:, k], f"v_{k + 1}": v[:, k], f"t_{k + 1}": t[:, k], f"wse_{k + 1}": wse[:, k]}
    return pl.DataFrame(table)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_every_simulation_s_vdt_is_calculate_interpolated_vdt_s(seed):
    """Interpolated together, each simulation keeps the rows calculate_interpolated_vdt keeps at its flows, with
    their values, to the last bit: rounded as polars rounds, and filtered by its quantiles."""
    rng = np.random.default_rng(seed)
    vdt = _random_vdt(rng)
    flows = stochastic.simulation_flows({101: 30.0, 202: 5.0, 303: 120.0, 505: 9.0}, 70, 0.5, 0.4, seed)
    together = simulate_vdt(vdt, flows.reach_ids, flows.flows, 1.5)
    assert not together.kept.all()  # the outliers go
    for s in range(70):
        alone = calculate_interpolated_vdt(vdt, flows.event(s), 1.5).sort("Row", "Col")
        kept = together.kept[:, s]
        assert together.row[kept].tolist() == alone["Row"].to_list()
        assert together.col[kept].tolist() == alone["Col"].to_list()
        for name, values in (("TopWidth", together.top_width), ("WSE", together.wse)):
            assert np.array_equal(values[kept, s], alone[name].to_numpy()), name
        if s == 0:
            assert np.array_equal(together.depth[kept], alone["Depth"].to_numpy())
        table = together.table(vdt, s)
        assert table["WSE"].to_list() == alone["WSE"].to_list() and table["Elev"].to_list() == alone["Elev"].to_list()


def test_each_simulation_s_stream_cells_are_the_kernel_mapper_s(tmp_path):
    """Their top widths, WSEs and the widest reach's median top width, as Calculate_Depth_TopWidth_TWMax_Velocity
    sets them for each simulation's flows."""
    rng = np.random.default_rng(5)
    vdt = _random_vdt(rng)
    flows = stochastic.simulation_flows({101: 30.0, 202: 5.0, 303: 120.0, 505: 9.0}, 20, 0.5, 0.4, 2)
    cells = np.unique(vdt["Row"].to_numpy() * 40 + vdt["Col"].to_numpy())
    comids = np.unique(vdt["COMID"].to_numpy())
    together = simulate_vdt(vdt, flows.reach_ids, flows.flows, 1.0)
    T, W, TW_m = stream_cell_simulations(together, cells, 40, comids, 150.0, flows.flows, flows.reach_ids, True)
    config = Config(dem_file="dem.tif", print_vdt_database="vdt.parquet", topwidthplausiblelimit=150.0,
                    tw_multfact=1.0)
    for s in range(20):
        T_Rast = core.StreamCellValues(cells, 40, -1.0)
        W_Rast = core.StreamCellValues(cells, 40, np.nan)
        _, _, widest, _, _, _ = core.Calculate_Depth_TopWidth_TWMax_Velocity(
            config, flows.event(s), comids, T_Rast, W_Rast, None, True, None, vdt)
        assert np.array_equal(T[s], T_Rast.values) and np.array_equal(W[s], W_Rast.values, equal_nan=True)
        assert TW_m[s] == widest


# --------------------------------------------------------------------------
# Kernel-weighted mapper
# --------------------------------------------------------------------------

@pytest.mark.parametrize("with_slope", [False, True])
@pytest.mark.parametrize("n", [3, 70])
def test_the_kernel_simulations_are_each_spread_as_alone(with_slope, n):
    """Spread together, a band of rows at a time, each simulation floods the cells the kernel-weighted mapper
    floods with its stream cells' widths and water, and the largest depth and slope are theirs."""
    rng = np.random.default_rng(n)
    nrows, ncols, dx, dy, limit = 23, 19, 10.0, 12.0, 60.0
    E = np.full((nrows + 2, ncols + 2), -9999.0, np.float32)
    E[1:-1, 1:-1] = 100.0 + rng.uniform(0, 3, (nrows, ncols)).astype(np.float32)
    E[5, 7] = -9999.0  # no data
    cells = np.sort(rng.choice(nrows * ncols, 25, replace=False))
    RR, CC = cells // ncols + 1, cells % ncols + 1
    T = rng.uniform(-20, 70, (n, 25)).astype(np.float32)
    W = (E[RR, CC][None, :] + rng.uniform(-0.5, 2.5, (n, 25))).astype(np.float32)
    W[rng.random((n, 25)) < 0.1] = np.nan
    TW_m = rng.uniform(20, limit, n)
    slopes = rng.uniform(-1e-3, 1e-2, 25).astype(np.float32) if with_slope else None
    valleys = rng.uniform(1e-4, 1e-2, 25).astype(np.float32) if with_slope else None
    channel = rng.random((nrows, ncols)) < 0.3 if with_slope else None
    tw = int(max(round(limit / dx), round(limit / dy)))
    weights = core.create_weightbox(tw, dx, dy)
    kernel_weighted._SIMULATION_BAND_ROWS = 4  # bands smaller than the windows
    try:
        reaches = kernel_weighted.simulation_reaches(RR, CC, T, W, E, TW_m, dx, dy)
        bits, depth, slope = kernel_weighted.spread_simulations(
            RR, CC, reaches, W, slopes, valleys, channel, E, nrows, ncols, weights, tw, True, True)
    finally:
        kernel_weighted._SIMULATION_BAND_ROWS = 32

    depth_max = slope_max = None
    for s in range(n):
        wse, total, slope_sum = kernel_weighted.spread_stream_cells(
            RR, CC, T[s], W[s], slopes, E, nrows, ncols, TW_m[s], dx, dy, False, weights, tw, limit, -1.0,
            valleys, channel)
        flood = core._kernel_maps(wse, E, total, slope_sum, True, with_slope)
        flood[RR - 1, CC - 1] = 1
        assert np.array_equal((bits[:, :, s // 64] >> np.uint64(s % 64)) & np.uint64(1), flood), s
        depth_max = accumulate_positive_max(depth_max, wse[1:-1, 1:-1])
        if with_slope:
            slope_max = accumulate_positive_max(slope_max, slope_sum[1:-1, 1:-1])
    assert np.array_equal(depth, depth_max)
    assert slope is None if not with_slope else np.array_equal(slope, slope_max)


@pytest.mark.parametrize("n", [5, 64, 130])
def test_the_patches_of_every_simulation_are_kept_at_once(n):
    """Each simulation's flood, kept where it touches a stream (patches_holding), counted for all of them from
    their bits."""
    rng = np.random.default_rng(n)
    floods = rng.random((n, 30, 41)) < rng.uniform(0.3, 0.7, n)[:, None, None]
    seeds = rng.random((30, 41)) < 0.01
    bits = np.zeros((30, 41, (n + 63) // 64), np.uint64)
    for s in range(n):
        bits[:, :, s // 64] |= floods[s].astype(np.uint64) << np.uint64(s % 64)
    expected = sum(patches_holding(floods[s], seeds, True).astype(np.uint16) for s in range(n))
    assert np.array_equal(counts_of_patches_holding(bits, seeds), expected)


# --------------------------------------------------------------------------
# FLDPLN mapper
# --------------------------------------------------------------------------

def _random_library(rng, path, shape, keys=5, rows=900, fill_nan=False):
    """A library of ``keys`` segments' rows over a grid of ``shape``, with fills above, at and below 0 (and NaN
    in a CSV library, with ``fill_nan``), its pixels and fills (``library_sources``)."""
    cells = shape[0] * shape[1]
    segment = np.sort(rng.integers(0, keys, rows)).astype(np.int32)
    fsp = (segment * 3 + rng.integers(0, 3, rows)).astype(np.int32)
    fpp = rng.integers(0, cells, rows).astype(np.int32)
    fpp[:keys * 3] = np.arange(keys * 3)  # own cells
    cell_fill = np.round(rng.choice([0.0, 0.0, 0.3, 1.2, -0.4, 0.005], cells), 2).astype(np.float32)
    if fill_nan:
        cell_fill[rng.random(cells) < 0.05] = np.nan
    table = {"FSP": fsp, "FPP": fpp, "DTF": np.round(rng.uniform(0, 3, rows), 2).astype(np.float32),
             "segment": segment, "fill": cell_fill[fpp]}
    if fill_nan:
        pd.DataFrame(table).to_csv(path, index=False)
        library = pl.scan_csv(path)
    else:
        fldpln_library.save_library(table, path)
        library = str(path)
    return library, mapping.library_sources(library, cells)


@pytest.mark.parametrize("min_depth", [0.0, 0.01, 0.3])
@pytest.mark.parametrize("csv", [False, True])
def test_every_fldpln_simulation_floods_as_its_depth_raster_does(tmp_path, min_depth, csv):
    """From one pass of the library, each simulation's bit is set where its depth raster (FloodDepths) is above 0,
    and the largest depth is the deepest of theirs."""
    rng = np.random.default_rng(int(min_depth * 100) + csv)
    shape = (13, 17)
    library, sources = _random_library(rng, tmp_path / ("library.csv" if csv else "library.parquet"), shape,
                                       fill_nan=csv)
    n = 70
    dofs = []
    for s in range(n):
        dof = rng.uniform(0, 3.5, 5).astype(np.float32)
        dof[rng.random(5) < 0.2] = np.nan
        dofs.append(None if s == 3 else dof[:4] if s == 4 else dof)
    bits, depth = mapping.simulation_flood_bits(library, sources, dofs, shape, min_depth, with_depth=True)

    depths = mapping.FloodDepths(library, sources, shape)
    events = [depths.add(dof, min_depth) for dof in dofs]
    depth_max = None
    for s, event in enumerate(events):
        alone = depths.take(event)
        assert np.array_equal((bits[:, :, s // 64] >> np.uint64(s % 64)) & np.uint64(1), alone > 0), s
        depth_max = accumulate_positive_max(depth_max, alone)
    depth_max[depth_max == -np.inf] = np.nan
    assert np.array_equal(depth, depth_max, equal_nan=True)


def test_a_cell_s_least_head_is_the_least_float32_that_floods_it():
    md = np.float32(0.01)
    fills = np.array([0.003, 0.009999, 0.01, 0.0100001, 0.5, 7.3, np.nan, 1e-8], np.float32)
    sources = mapping.LibrarySources("segment", pl.DataFrame(), np.empty(0, np.int32), np.empty(0, np.float32),
                                     np.arange(fills.size), fills)
    codes, heads = mapping._least_heads(fills.size + 1, sources, md)
    least = heads[codes]
    assert least[-1] == md  # a cell without fill
    for h, fill in zip(least[:-1], fills):
        if np.isnan(fill):
            assert h == np.inf
            continue
        assert h > 0 and h + fill >= md
        below = np.nextafter(h, np.float32(0))
        assert below <= 0 or below + fill < md


def _reach_inputs(rng):
    """Two reaches across a 6 x 12 grid, one flowing east along row 1 and the other along row 4, each cut into
    segments, the VDT missing some of their pixels: their flow directions, stream table, VDT and library."""
    fdr = np.zeros((6, 12), np.uint8)
    fdr[1, :11] = 2
    fdr[4, :11] = 2
    stream_info = pl.DataFrame({"stream_id": [7, 9], "start_pixel": [12, 48], "end_pixel": [23, 59],
                                "length": [12, 12]})
    pixels = np.r_[np.arange(12, 24), np.arange(48, 60)]
    measured = pixels[rng.random(pixels.size) < 0.7]
    rows = measured.size
    vdt = _random_vdt(rng, rows=rows)
    vdt = vdt.with_columns(pl.Series("COMID", np.where(measured < 40, 7, 9)), pl.Series("Row", measured // 12),
                           pl.Series("Col", measured % 12))
    segment = np.where(pixels < 40, (pixels - 12) // 5, 10 + (pixels - 48) // 4).astype(np.int32)
    return fdr, stream_info, vdt, pixels, segment


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_every_simulation_s_segment_depths_are_segment_depths_of_its_table(tmp_path, seed):
    """The reaches walked once for all the simulations, each one's depths are segment_depths' of its own table:
    unmeasured pixels interpolated within their segment, a median a segment."""
    rng = np.random.default_rng(seed)
    fdr, stream_info, vdt, pixels, segment = _reach_inputs(rng)
    fldpln_library.save_library({"FSP": pixels, "FPP": pixels, "DTF": np.zeros(pixels.size, np.float32),
                                 "segment": segment, "fill": rng.choice([0.0, 0.2], pixels.size).astype(np.float32)},
                                tmp_path / "library.parquet")
    sources = mapping.library_sources(str(tmp_path / "library.parquet"), fdr.size)
    flows = stochastic.simulation_flows({7: 40.0, 9: 12.0}, 30, 0.6, 0.5, seed)
    together = simulate_vdt(vdt, flows.reach_ids, flows.flows, 1.0)
    dofs = mapping.simulation_segment_depths(together, vdt, fdr, stream_info, sources)
    for s in range(30):
        alone = mapping.segment_depths(calculate_interpolated_vdt(vdt, flows.event(s), 1.0), fdr, stream_info,
                                       sources)
        assert np.array_equal(dofs[s], alone, equal_nan=True), s


# --------------------------------------------------------------------------
# Whole runs, on toy valleys
# --------------------------------------------------------------------------

_GEOTRANSFORM = (500000.0, 30.0, 0.0, 4500000.0, 0.0, -30.0)


def _write(path, array, data_type):
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(32615)
    ds = gdal.GetDriverByName("GTiff").Create(str(path), array.shape[1], array.shape[0], 1, data_type)
    ds.SetGeoTransform(_GEOTRANSFORM)
    ds.SetProjection(srs.ExportToWkt())
    ds.GetRasterBand(1).WriteArray(array)
    ds = None


def _kernel_valley(folder):
    """A valley whose stream runs east along row 10 of a 21 x 20 grid, its sides rising 0.5 m a cell and its
    rating curves rising along it, with land cover and Manning's n for velocity; its settings."""
    rows, cols = np.mgrid[0:21, 0:20]
    _write(folder / "dem.tif", (100.0 + 0.5 * np.abs(rows - 10) + 0.02 * cols).astype(np.float32), gdal.GDT_Float32)
    _write(folder / "land.tif", np.ones((21, 20), np.uint8), gdal.GDT_Byte)
    (folder / "mannings.txt").write_text("LC_ID\tDescription\tManning_n\n1\tGrass\t0.05\n", encoding="utf-8")
    columns = np.arange(2, 18)
    pd.DataFrame({"COMID": np.where(columns < 10, 1, 2), "Row": 10, "Col": columns, "Elev": 100.0 + 0.02 * columns,
                  "QBaseflow": 5.0, "Slope": 0.001, "q_1": 10.0, "q_2": 20.0, "q_3": 40.0, "t_1": 70.0,
                  "t_2": 200.0, "t_3": 260.0, "wse_1": 101.0 + 0.02 * columns, "wse_2": 102.0 + 0.02 * columns,
                  "wse_3": 102.5 + 0.02 * columns, "v_1": 1.0, "v_2": 2.0, "v_3": 2.5}).to_parquet(folder / "vdt.parquet")
    pd.DataFrame({"COMID": [1, 2], "q": [14.0, 16.0]}).to_csv(folder / "flows.csv", index=False)
    return {"DEM_File": folder / "dem.tif", "Print_VDT_Database": folder / "vdt.parquet",
            "COMID_Flow_File": folder / "flows.csv", "Make_Output_GPKG": False, "TW_MultFact": 1.0,
            "LU_Raster_SameRes": folder / "land.tif", "LU_Manning_n": folder / "mannings.txt"}


def _fldpln_valley(folder):
    """The kernel valley's inputs, with flow directions, a stream table and a library built on its DEM, for the
    FLDPLN mapper."""
    inputs = _kernel_valley(folder)
    fdr = np.zeros((21, 20), np.uint8)
    fdr[10, :19] = 2  # east
    _write(folder / "flowdir.tif", fdr, gdal.GDT_Byte)
    pd.DataFrame({"start_pixel": [202, 210], "end_pixel": [209, 217], "length": [8, 8], "stream_id": [1, 2]}
                 ).to_parquet(folder / "stream_info.parquet")
    fldpln.build_fldpln_library(dem=str(folder / "dem.tif"), filled_dem=str(folder / "dem.tif"),
                                stream_info_file=str(folder / "stream_info.parquet"),
                                flow_direction_file=str(folder / "flowdir.tif"),
                                library_file=str(folder / "library.parquet"), pbar=False, max_reach_length=90.0)
    return {**inputs, "mapper": "Curve2Flood-FLDPLNpy", "Flow_Direction_File": folder / "flowdir.tif",
            "Stream_Info_File": folder / "stream_info.parquet", "FLDPLN_Library": folder / "library.parquet"}


def _run(folder, inputs, monkeypatch, together=True, **settings):
    """Map ``inputs`` with ``settings`` into ``folder``: the flood, depth, WSE and velocity rasters."""
    folder.mkdir()
    monkeypatch.setattr(core, "_MAP_SIMULATIONS_TOGETHER", together)
    names = ["flood", "depth", "wse", "velocity"]
    outputs = dict(zip(["OutFLD", "OutDEP", "OutWSE", "OutVEL"], [folder / f"{name}.tif" for name in names]))
    Curve2Flood_MainFunction(args={**inputs, **outputs, **settings}, quiet=True)
    return [gdal.Open(str(outputs[key])).ReadAsArray() for key in outputs]


@pytest.mark.parametrize("valley", [_kernel_valley, _fldpln_valley])
def test_a_stochastic_map_is_its_simulations_mapped_as_flow_events(tmp_path, monkeypatch, valley):
    """Mapped together, the simulations give the rasters their flows give mapped one at a time as a deterministic
    run's events: the share of them that floods each cell, and the largest depth, WSE and velocity."""
    inputs = valley(tmp_path)
    settings = {"Model_Type": "Stochastic", "Stochastic_Simulations": 71, "Stochastic_Flow_Sigma": 0.4,
                "Stochastic_Reach_Sigma": 0.3}
    together = _run(tmp_path / "together", inputs, monkeypatch, **settings)
    alone = _run(tmp_path / "alone", inputs, monkeypatch, together=False, **settings)
    for name, a, b in zip(["flood", "depth", "wse", "velocity"], together, alone):
        assert np.array_equal(a, b, equal_nan=True), name
    flood = together[0]
    assert ((flood > 0) & (flood < 100)).any() and (flood == 100).any()


@pytest.mark.parametrize("valley", [_kernel_valley, _fldpln_valley])
def test_without_errors_every_simulation_is_the_deterministic_map(tmp_path, monkeypatch, valley):
    inputs = valley(tmp_path)
    stochastic_map = _run(tmp_path / "stochastic", inputs, monkeypatch, Model_Type="Stochastic",
                          Stochastic_Simulations=5, Stochastic_Flow_Sigma=0.0, Stochastic_Reach_Sigma=0.0)
    deterministic = _run(tmp_path / "deterministic", inputs, monkeypatch)
    for name, a, b in zip(["flood", "depth", "wse", "velocity"], stochastic_map, deterministic):
        assert np.array_equal(a, b, equal_nan=True), name


@pytest.mark.parametrize("layout", ["pixel listed twice", "library keyed by FSP"])
def test_simulations_whose_walk_cannot_be_shared_take_segment_depths_own(tmp_path, layout):
    rng = np.random.default_rng(9)
    fdr, stream_info, vdt, pixels, segment = _reach_inputs(rng)
    table = {"FSP": pixels, "FPP": pixels, "DTF": np.zeros(pixels.size, np.float32),
             "fill": np.zeros(pixels.size, np.float32)}
    if layout == "pixel listed twice":
        vdt = pl.concat([vdt, vdt.head(1).with_columns(pl.col("Elev") + 0.5)])
        table["segment"] = segment
    fldpln_library.save_library(table, tmp_path / "library.parquet")
    sources = mapping.library_sources(str(tmp_path / "library.parquet"), fdr.size)
    flows = stochastic.simulation_flows({7: 40.0, 9: 12.0}, 8, 0.6, 0.5, 1)
    together = simulate_vdt(vdt, flows.reach_ids, flows.flows, 1.0)
    dofs = mapping.simulation_segment_depths(together, vdt, fdr, stream_info, sources)
    for s in range(8):
        alone = mapping.segment_depths(calculate_interpolated_vdt(vdt, flows.event(s), 1.0), fdr, stream_info,
                                       sources)
        assert np.array_equal(dofs[s], alone, equal_nan=True), s


def test_the_multi_point_mapper_maps_its_simulations_as_flow_events(tmp_path, monkeypatch):
    inputs = _kernel_valley(tmp_path)
    flood, depth, _, _ = _run(tmp_path / "multi", inputs, monkeypatch, mapper="Curve2Flood-Multi-Point Interpolation",
                              Model_Type="Stochastic", Stochastic_Simulations=6, Stochastic_Flow_Sigma=0.5)
    assert (flood[10, 2:18] == 100).all() and ((flood > 0) & (flood < 100)).any()
    assert (np.isnan(depth) | (depth == -9999) | (depth > 0)).all()


def test_a_curve_file_s_simulations_are_mapped_as_flow_events(tmp_path, monkeypatch):
    """Without a VDT database, each simulation's stream cells come from the curve file's power laws."""
    inputs = _kernel_valley(tmp_path)
    columns = np.arange(2, 18)
    pd.DataFrame({"COMID": np.where(columns < 10, 1, 2), "Row": 10, "Col": columns, "BaseElev": 100.0 + 0.02 * columns,
                  "QMax": 60.0, "Slope": 0.001, "depth_a": 0.3, "depth_b": 0.6, "tw_a": 20.0, "tw_b": 0.5,
                  "vel_a": 0.5, "vel_b": 0.3}).to_csv(tmp_path / "curves.csv", index=False)
    del inputs["Print_VDT_Database"]
    inputs["Print_Curve_File"] = tmp_path / "curves.csv"
    settings = {"Model_Type": "Stochastic", "Stochastic_Simulations": 9, "Stochastic_Flow_Sigma": 0.5}
    together = _run(tmp_path / "together", inputs, monkeypatch, **settings)
    alone = _run(tmp_path / "alone", inputs, monkeypatch, together=False, **settings)
    for name, a, b in zip(["flood", "depth", "wse", "velocity"], together, alone):
        assert np.array_equal(a, b, equal_nan=True), name
    assert ((together[0] > 0) & (together[0] < 100)).any()


def test_a_batch_maps_a_stochastic_run_as_alone_beside_a_deterministic_one_on_its_library(tmp_path, monkeypatch):
    inputs = _fldpln_valley(tmp_path)
    settings = {"Model_Type": "Stochastic", "Stochastic_Simulations": 20}
    stochastic_alone = _run(tmp_path / "stochastic", inputs, monkeypatch, **settings)
    deterministic_alone = _run(tmp_path / "deterministic", inputs, monkeypatch)
    (tmp_path / "batch").mkdir()
    runs = [{**inputs, **settings, "OutFLD": tmp_path / "batch" / "stochastic.tif"},
            {**inputs, "OutFLD": tmp_path / "batch" / "deterministic.tif"}]
    Curve2Flood_Batch(runs, quiet=True)
    assert np.array_equal(gdal.Open(str(tmp_path / "batch" / "stochastic.tif")).ReadAsArray(), stochastic_alone[0])
    assert np.array_equal(gdal.Open(str(tmp_path / "batch" / "deterministic.tif")).ReadAsArray(),
                          deterministic_alone[0])
