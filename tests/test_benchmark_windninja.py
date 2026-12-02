"""Unit tests for the Big Southern Butte WindNinja benchmark pipeline."""
from __future__ import annotations

import json
import math
import sqlite3
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _make_fake_bsb_sqlite(db_path: Path) -> Path:
    con = sqlite3.connect(db_path)
    con.executescript(
        """
        CREATE TABLE PLOT_LOCATION (
            Plot_id text NOT NULL,
            Datalogger_id text DEFAULT NULL,
            Longitude double NOT NULL,
            Latitude double NOT NULL,
            PRIMARY KEY (Plot_id)
        );
        CREATE TABLE MEAN_FLOW_OBS (
            Plot_id text NOT NULL,
            Date_time text NOT NULL,
            Wind_speed double DEFAULT NULL,
            Wind_gust double DEFAULT NULL,
            Wind_dir double DEFAULT NULL,
            Quality text DEFAULT NULL,
            Sensor_qual text DEFAULT NULL,
            PRIMARY KEY (Plot_id, Date_time)
        );
        """
    )
    # Campaign 3-m stations have Datalogger_id LIKE 'bsb_%'.
    # Include a regional INL mesonet station (Datalogger_id=None, positive lon typo)
    # like 'ROV' in the real bsb.sqlite to ensure it is excluded.
    stations = [
        ("R2", "bsb_02", -113.070, 43.365),     # flat SW reference sensor
        ("TSW4", "bsb_14", -113.040, 43.388),   # SW windward slope
        ("R15", "bsb_15", -113.022, 43.396),    # summit / ridgetop
        ("R28", "bsb_48", -113.005, 43.408),    # NE lee slope
        ("ROV", None, 113.350, 43.600),         # non-campaign regional tower
    ]
    con.executemany("INSERT INTO PLOT_LOCATION VALUES (?, ?, ?, ?)", stations)

    rows = []
    # Window 1 (2010-06-20 14:00..14:09): 18.0 mph = 8.0467 m/s (>= 6.0 m/s -> neutral!)
    # Window 2 (2010-06-20 18:00..18:09): 9.0 mph = 4.0234 m/s (< 6.0 m/s -> must reject!
    #   Catches any bug that forgets the mph -> m/s conversion.)
    # Window 3 (2010-06-21 15:00..15:09): 20.0 mph = 8.9408 m/s from NW (315 deg), with one
    #   bad Quality='BAD' sample that must be ignored.
    for sec_idx in range(20):
        mm, ss = divmod(sec_idx * 30 + 1, 60)
        ts1 = f"2010-06-20 14:{mm:02d}:{ss:02d}"
        for pid, spd_mph, wdir in [
            ("R2", 18.0, 225.0),
            ("TSW4", 21.0, 228.0),
            ("R15", 29.0, 225.0),
            ("R28", 7.0, 60.0),
            ("ROV", 25.0, 225.0),
        ]:
            rows.append((pid, ts1, spd_mph, spd_mph + 3.0, wdir, "OK", "Unknown"))

        ts2 = f"2010-06-20 18:{mm:02d}:{ss:02d}"
        for pid in ("R2", "TSW4", "R15", "R28"):
            rows.append((pid, ts2, 9.0, 11.0, 220.0, "OK", "Unknown"))

        ts3 = f"2010-06-21 15:{mm:02d}:{ss:02d}"
        qual = "BAD" if sec_idx == 0 else "OK"
        spd = 999.0 if sec_idx == 0 else 20.0
        for pid, s_mph, wdir in [
            ("R2", spd, 315.0),
            ("TSW4", 18.0 if qual == "OK" else 999.0, 310.0),
            ("R15", 31.0 if qual == "OK" else 999.0, 315.0),
            ("R28", 12.0 if qual == "OK" else 999.0, 300.0),
        ]:
            rows.append((pid, ts3, s_mph, s_mph + 2.0, wdir, qual, "Unknown"))

    con.executemany("INSERT INTO MEAN_FLOW_OBS VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
    con.commit()
    con.close()
    return db_path


def test_load_bsb_sqlite_mph_conversion_and_filtering(tmp_path: Path):
    from tools import benchmark_windninja as bw

    db = _make_fake_bsb_sqlite(tmp_path / "bsb.sqlite")
    stations, events = bw.extract_neutral_events(
        db,
        ref_station="R2",
        min_ref_speed_mps=6.0,
        max_dir_std_deg=15.0,
        n_events=10,
        min_gap_hours=2.0,
    )
    # Non-campaign ROV and reference station R2 must not be in evaluation target stations.
    target_ids = [s["plot_id"] for s in stations if not s["is_ref"]]
    assert set(target_ids) == {"TSW4", "R15", "R28"}
    assert "ROV" not in {s["plot_id"] for s in stations}

    # Window 2 (9.0 mph = 4.02 m/s) must be rejected; Windows 1 and 3 must pass.
    assert len(events) == 2
    ev0 = next(e for e in events if e["window_start"].startswith("2010-06-20 14:00"))
    assert math.isclose(ev0["ref_speed_mps"], 18.0 * bw.MPH_TO_MPS, rel_tol=1e-4)
    assert math.isclose(ev0["ref_dir_deg"], 225.0, abs_tol=0.2)
    assert "R2" not in ev0["obs"]
    assert math.isclose(ev0["obs"]["R15"]["speed_mps"], 29.0 * bw.MPH_TO_MPS, rel_tol=1e-4)

    # Bad Quality sample (999 mph) in Window 3 must have been ignored.
    ev1 = next(e for e in events if e["window_start"].startswith("2010-06-21 15:00"))
    assert math.isclose(ev1["ref_speed_mps"], 20.0 * bw.MPH_TO_MPS, rel_tol=1e-4)


def test_log_profile_3m_scaling_is_exact_on_flat_ground():
    from windsurrogate.config import load_config
    from windsurrogate.foamcase import inflow_profile
    from tools import benchmark_windninja as bw

    cfg = load_config()
    z0 = 0.03
    u_r2_3m = 8.5
    uref_100m = bw.uref_from_ref_obs(cfg, u_r2_3m, z_obs=3.0, z0_ref=z0, z0_area=z0)
    u_10m = float(inflow_profile(cfg, z0, np.array([10.0]))[0][0]) * (uref_100m / cfg["flow"]["Uref"])
    factor = bw.log_height_factor(z_from=10.0, z_to=3.0, z0=np.array([z0]))[0]
    assert math.isclose(u_10m * factor, u_r2_3m, rel_tol=1e-5)


def test_windninja_cfg_and_arc_ascii_sampling(tmp_path: Path):
    from tools import benchmark_windninja as bw

    cfg_com = bw.format_windninja_cfg(
        elevation_file=Path("/tmp/bsb.tif"),
        output_path=Path("/tmp/out"),
        speed_mps=8.2,
        direction_deg=230.0,
        solver="com",
        num_threads=8,
        mesh_res_m=50.0,
    )
    assert "momentum_flag = false" in cfg_com
    assert "number_of_iterations" not in cfg_com
    assert "input_direction = 230.00" in cfg_com
    assert "wind_direction" not in cfg_com
    assert "non_neutral_stability" not in cfg_com
    assert "input_wind_height = 3.0" in cfg_com
    assert "output_wind_height = 3.0" in cfg_com

    cfg_cfd = bw.format_windninja_cfg(
        elevation_file=Path("/tmp/bsb.tif"),
        output_path=Path("/tmp/out"),
        speed_mps=8.2,
        direction_deg=230.0,
        solver="cfd",
        num_threads=24,
        mesh_res_m=50.0,
        cfd_iters=300,
    )
    assert "momentum_flag = true" in cfg_cfd
    assert "number_of_iterations = 300" in cfg_cfd
    assert "input_direction = 230.00" in cfg_cfd
    assert "wind_direction" not in cfg_cfd
    assert "non_neutral_stability" not in cfg_cfd

    # Synthetic 4x4 Arc/Info ASCII raster: xllcorner=100, yllcorner=200, cellsize=50 -> top=400.
    vel_asc = tmp_path / "case_vel.asc"
    ang_asc = tmp_path / "case_ang.asc"
    header = "ncols 4\nnrows 4\nxllcorner 100.0\nyllcorner 200.0\ncellsize 50.0\nNODATA_value -9999\n"
    vel_asc.write_text(header + "\n".join(["10 10 10 10"] * 4) + "\n")
    ang_asc.write_text(header + "\n".join(["270 270 270 270"] * 4) + "\n")

    spd_grid, meta = bw.read_arc_ascii(vel_asc)
    ang_grid, _ = bw.read_arc_ascii(ang_asc)
    u_e, v_n = bw.speed_dir_to_uv(spd_grid, ang_grid)
    u_pts = bw.sample_grid_bilinear(u_e, meta, np.array([200.0]), np.array([300.0]))
    v_pts = bw.sample_grid_bilinear(v_n, meta, np.array([200.0]), np.array([300.0]))
    # Wind from 270 deg (West) blows towards +East: u_east = +10, v_north = 0.
    assert math.isclose(float(u_pts[0]), 10.0, abs_tol=1e-4)
    assert math.isclose(float(v_pts[0]), 0.0, abs_tol=1e-4)


def test_topographic_zones_flip_between_west_and_east_wind():
    from tools import benchmark_windninja as bw

    # 20 x 20 km grid at 50 m with an 800 m Gaussian cone at (0, 0).
    dx = 50.0
    x = np.arange(-10000.0 + 25.0, 10000.0, dx)
    y = np.arange(10000.0 - 25.0, -10000.0, -dx)
    xx, yy = np.meshgrid(x, y)
    dem = 1500.0 + 800.0 * np.exp(-(xx**2 + yy**2) / (2.0 * 1800.0**2))
    meta = dict(x0=-10000.0, y0=10000.0, res=dx)

    pts_e = np.array([-2000.0, 0.0, 2000.0, -8500.0])   # W slope, summit, E slope, outer plain
    pts_n = np.array([0.0, 0.0, 0.0, 0.0])

    z_west = bw.classify_station_zones(dem, meta, pts_e, pts_n, wind_from_deg=270.0)
    assert list(z_west) == ["windward", "ridgetop", "lee", "plain"]

    z_east = bw.classify_station_zones(dem, meta, pts_e, pts_n, wind_from_deg=90.0)
    assert list(z_east) == ["lee", "ridgetop", "windward", "plain"]


def test_leakage_guard_detects_nearby_training_case(tmp_path: Path):
    from tools import benchmark_windninja as bw

    cases = tmp_path / "cases.jsonl"
    # Test case right on BSB + train case 40 km away -> clean.
    cases.write_text(
        json.dumps({"id": "c1", "split": "test", "lat": 43.396, "lon": -113.022}) + "\n"
        + json.dumps({"id": "c2", "split": "train", "lat": 43.800, "lon": -113.022}) + "\n"
    )
    info = bw.check_no_leakage(cases, lat=43.396, lon=-113.022, min_train_dist_km=20.0)
    assert info["nearest_train_km"] > 40.0

    # Add a train case 5 km away -> must raise ValueError.
    with open(cases, "a") as fh:
        fh.write(json.dumps({"id": "c3", "split": "train", "lat": 43.420, "lon": -113.022}) + "\n")
    try:
        bw.check_no_leakage(cases, lat=43.396, lon=-113.022, min_train_dist_km=20.0)
    except ValueError as exc:
        assert "leakage" in str(exc).lower()
    else:
        raise AssertionError("expected ValueError on nearby training case")


def test_separate_reports_against_com_and_cfd(tmp_path: Path):
    from tools import benchmark_windninja as bw

    dx = 100.0
    n = 100
    x = -5000.0 + dx * (np.arange(n) + 0.5)
    y = 5000.0 - dx * (np.arange(n) + 0.5)
    xx, yy = np.meshgrid(x, y)
    dem = 1500.0 + 800.0 * np.exp(-(xx**2 + yy**2) / (2.0 * 1500.0**2))
    np.savez_compressed(
        tmp_path / "bsb_master.npz",
        dem=dem.astype(np.float32),
        logz0=np.full_like(dem, np.log10(0.03), dtype=np.float32),
        x0=-5000.0,
        y0=5000.0,
        res=dx,
        crs="EPSG:32612",
        eval_bbox=np.array([-5000.0, -5000.0, 5000.0, 5000.0]),
    )

    stations = [
        {"plot_id": "R2", "e": -4500.0, "n": 0.0, "lat": 43.396, "lon": -113.08, "is_ref": True},
        {"plot_id": "W1", "e": -1600.0, "n": 0.0, "lat": 43.396, "lon": -113.04, "is_ref": False},
        {"plot_id": "TOP", "e": 0.0, "n": 0.0, "lat": 43.396, "lon": -113.02, "is_ref": False},
        {"plot_id": "LEE", "e": 1600.0, "n": 0.0, "lat": 43.396, "lon": -113.00, "is_ref": False},
    ]
    events = []
    for k in range(6):
        events.append({
            "event_id": f"ev_{k:02d}",
            "window_start": f"2010-07-0{k+1} 15:00:00",
            "ref_speed_mps": 8.0,
            "ref_dir_deg": 270.0,
            "obs": {
                "W1": {"speed_mps": 9.0, "dir_deg": 270.0, "u_east": 9.0, "v_north": 0.0},
                "TOP": {"speed_mps": 13.0, "dir_deg": 270.0, "u_east": 13.0, "v_north": 0.0},
                "LEE": {"speed_mps": 3.0, "dir_deg": 90.0, "u_east": -3.0, "v_north": 0.0},
            },
        })
    (tmp_path / "events.json").write_text(json.dumps({"stations": stations, "events": events}))

    for model_name, lee_u, wall_s in [("surrogate", -2.6, 2.5), ("com", 8.5, 12.0), ("cfd", -2.8, 900.0)]:
        mdir = tmp_path / "predictions" / model_name
        mdir.mkdir(parents=True, exist_ok=True)
        for k, ev in enumerate(events):
            u_map = np.full((n, n), 8.0, np.float32)
            v_map = np.zeros((n, n), np.float32)
            np.savez_compressed(
                mdir / f"{ev['event_id']}.npz",
                event_id=ev["event_id"],
                station_ids=np.array(["W1", "TOP", "LEE"]),
                u_east=np.array([9.1, 12.8, lee_u + 0.05 * (k - 3)], np.float32),
                v_north=np.array([0.1, -0.1, 0.2], np.float32),
                wall_seconds=float(wall_s),
                u_grid=(u_map if k == 0 else np.empty((0, 0), np.float32)),
                v_grid=(v_map if k == 0 else np.empty((0, 0), np.float32)),
                grid_bounds=np.array([-5000.0, -5000.0, 5000.0, 5000.0]),
            )

    out_rep = tmp_path / "report"
    summary = bw.generate_reports(tmp_path, out_rep, bootstrap_samples=200, seed=0)
    assert (out_rep / "metrics_vs_com.json").exists()
    assert (out_rep / "metrics_vs_cfd.json").exists()
    assert (out_rep / "bsb_surrogate_vs_com.png").exists()
    assert (out_rep / "bsb_surrogate_vs_cfd.png").exists()
    assert (out_rep / "bsb_pareto_runtime.png").exists()

    vs_com = summary["surrogate_vs_com"]
    vs_cfd = summary["surrogate_vs_cfd"]
    # Surrogate must beat WindNinja-COM decisively on the lee station (negative delta_rmse).
    assert vs_com["zones"]["lee"]["delta_rmse_speed"]["mean"] < -4.0
    assert vs_com["zones"]["lee"]["delta_rmse_speed"]["ci95_high"] < -3.0
    # Surrogate is hundreds of times faster than WindNinja-CFD.
    assert vs_cfd["runtime"]["speedup_x"] > 300.0


def test_build_apptainer_cmd_mounts_foam_user_and_prefers_of22(tmp_path: Path):
    from tools import benchmark_windninja as bw

    sif = tmp_path / "windninja.sif"
    sif.write_text("")
    work = tmp_path / "work"
    work.mkdir()

    # Without foam_user directory alongside the SIF.
    cmd_plain = bw.build_apptainer_cmd("apptainer", sif, work)
    assert "--cleanenv" in cmd_plain and "--no-home" in cmd_plain
    assert "-B" in cmd_plain and f"{work}:/work" in cmd_plain
    assert not any(":/foam_user" in a for a in cmd_plain)
    inner = cmd_plain[-1]
    assert "FOAM_INST_DIR=/opt/src/OpenFOAM" in inner
    assert inner.index("/opt/src/OpenFOAM/OpenFOAM-2.2.0/etc/bashrc") < inner.index("/opt/openfoam4/etc/bashrc")

    # With foam_user/{lib,bin} alongside the SIF -> bind-mounted and exported after OpenFOAM bashrc.
    fu = tmp_path / "foam_user"
    (fu / "lib").mkdir(parents=True)
    (fu / "bin").mkdir(parents=True)
    cmd_fu = bw.build_apptainer_cmd("apptainer", sif, work)
    assert f"{fu}:/foam_user" in cmd_fu
    inner_fu = cmd_fu[-1]
    assert "FOAM_USER_LIBBIN=/foam_user/lib" in inner_fu
    assert "/foam_user/lib" in inner_fu and "/foam_user/bin" in inner_fu
    assert inner_fu.index("source \"$b\"") < inner_fu.index("FOAM_USER_LIBBIN=/foam_user/lib")
