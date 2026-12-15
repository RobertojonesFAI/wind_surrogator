"""Execution and convergence monitoring for v2 steady & transient Boussinesq cases."""
from __future__ import annotations

import re
import subprocess
import time
from pathlib import Path

import numpy as np

from ..foamcase import run
from ..postprocess import _tail_lines, probe_convergence
from ..runner import parse_checkmesh
from .foamcase import set_non_orth_v2, solver_name


def probe_temp_convergence(case_dir: Path, window: int = 200) -> dict:
    """Max change of probed T [K] over the last `window` iterations."""
    files = sorted(Path(case_dir).glob("postProcessing/probes/*/T"))
    if not files:
        return {}
    rows = []
    for line in _tail_lines(files[-1], window + 20):
        if line.startswith("#") or not line.strip():
            continue
        rows.append(np.array(line.split(), dtype=float))
    if len(rows) < 3:
        return {}
    n = min(len(r) for r in rows)
    a = np.array([r[:n] for r in rows])
    t, v = a[:, 0], a[:, 1:]
    j = min(int(np.searchsorted(t, t[-1] - window)), len(t) - 2)
    change = np.abs(v[-1] - v[j])
    return dict(
        probe_T_max_change=float(change.max()),
        probe_T_p95_change=float(np.percentile(change, 95)),
        probe_T_window=float(t[-1] - t[j]),
    )


def parse_v2_log(log: Path) -> dict:
    """Parse steady or transient Boussinesq OpenFOAM log."""
    txt = log.read_text(errors="replace") if log.exists() else ""
    m_conv = re.search(r"SIMPLE solution converged in (\d+) iterations", txt)
    times = re.findall(r"^Time = ([0-9.eE+-]+)", txt, flags=re.M)
    res = {}
    for name in ("Ux", "Uy", "Uz", "T", "p_rgh", "k", "epsilon", "omega"):
        r = re.findall(rf"Solving for {name}, Initial residual = ([0-9.eE+-]+)", txt)
        if r:
            res[name] = float(r[-1])
    cos = re.findall(r"Courant Number mean:\s*[0-9.eE+-]+\s+max:\s*([0-9.eE+-]+)", txt)
    ct = re.findall(r"ExecutionTime = ([0-9.]+) s", txt)
    diverged = (
        ("nan" in txt.lower() and "floating point exception" in txt.lower())
        or "FOAM FATAL" in txt
        or "sigFpe" in txt
    )
    return dict(
        residual_converged=m_conv is not None,
        last_time=float(times[-1]) if times else 0.0,
        n_steps=len(times),
        final_residuals=res,
        max_courant=float(max(float(c) for c in cos)) if cos else None,
        solver_seconds=float(ct[-1]) if ct else None,
        diverged=diverged,
    )


def _run_monitored_v2(cmd: str, case_dir: Path, env: dict, cfg, timeout_s: float) -> tuple[bool, Path]:
    """Run solver (steady or transient), stopping steady runs early on U & T probe convergence."""
    s = cfg["solver"]
    mode = s.get("mode", "steady")
    app = solver_name(cfg)
    log_path = case_dir / f"log.{app}"

    tol_u = float(s.get("conv_tol", 3e-3))
    tol_t = float(s.get("conv_tol_T", 5e-2))
    window = int(s.get("conv_window", 200))
    min_iter = int(s.get("min_iter", 400))
    poll = float(s.get("conv_poll_seconds", 10))
    uref = float(cfg["flow"]["Uref"])

    with open(log_path, "w") as log:
        proc = subprocess.Popen(
            cmd,
            cwd=case_dir,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            shell=True,
            executable="/bin/bash",
        )
        t0, stopped = time.time(), False
        while proc.poll() is None:
            time.sleep(poll)
            if time.time() - t0 > timeout_s:
                proc.kill()
                raise TimeoutError(f"{app} exceeded {timeout_s / 3600:.2f} h")
            if mode != "steady" or stopped:
                continue
            cu = probe_convergence(case_dir, uref, window=window)
            ct = probe_temp_convergence(case_dir, window=window)
            if (
                cu.get("probe_window", 0) >= window
                and cu.get("probe_last_iter", 0) >= min_iter
                and cu["probe_max_change"] < tol_u
                and ct.get("probe_T_max_change", 0.0) < tol_t
            ):
                cd = case_dir / "system/controlDict"
                cd.write_text(cd.read_text().replace("stopAt          endTime;", "stopAt          writeNow;"))
                stopped = True

    if proc.returncode != 0:
        tail = log_path.read_text(errors="replace")[-3500:]
        raise RuntimeError(f"{cmd} failed with code {proc.returncode}\n{tail}")
    return stopped, log_path


def run_v2_case(cfg, case_dir: Path, env: dict, safe: bool = False, timeout_s: float | None = None) -> dict:
    """Check mesh, optionally decompose/MPI-run/reconstruct, and return run diagnostics."""
    s = cfg["solver"]
    app = solver_name(cfg)
    mode = s.get("mode", "steady")
    nproc = int(s.get("procs_per_case", 1))
    timeout = float(timeout_s if timeout_s is not None else float(s.get("timeout_hours", 4.0)) * 3600.0)

    info: dict = {"solver": app, "mode": mode, "procs": nproc, "safe_mode": safe}
    run(["checkMesh", "-constant", "-noTopology"], case_dir, env, case_dir / "log.checkMesh")
    info.update(parse_checkmesh(case_dir / "log.checkMesh"))

    if s.get("non_orth_correctors", "auto") == "auto":
        n_corr = 1 if info.get("max_non_orth", 0.0) > 50.0 else 0
        if safe:
            n_corr = 2 if info.get("max_non_orth", 0.0) > 50.0 else 1
        set_non_orth_v2(cfg, case_dir, n_corr, safe=safe)
        info["non_orth_correctors"] = n_corr

    t0 = time.time()
    if nproc > 1:
        run(["decomposePar", "-force"], case_dir, env, case_dir / "log.decomposePar")
        stopped, log_path = _run_monitored_v2(f"mpirun -np {nproc} {app} -parallel", case_dir, env, cfg, timeout)
        run(["reconstructPar", "-latestTime"], case_dir, env, case_dir / "log.reconstructPar")
    else:
        stopped, log_path = _run_monitored_v2(app, case_dir, env, cfg, timeout)
    info["wall_seconds"] = round(time.time() - t0, 2)
    info.update(parse_v2_log(log_path))

    if mode == "steady":
        cu = probe_convergence(case_dir, float(cfg["flow"]["Uref"]), window=int(s.get("conv_window", 200)))
        ct = probe_temp_convergence(case_dir, window=int(s.get("conv_window", 200)))
        info.update(cu)
        info.update(ct)
        info["converged"] = bool(stopped) or (
            cu.get("probe_max_change", 1.0) < float(s.get("conv_tol", 3e-3))
            and ct.get("probe_T_max_change", 1.0) < float(s.get("conv_tol_T", 5e-2))
        )
    else:
        info["converged"] = not info.get("diverged", False) and info.get("last_time", 0.0) >= 0.99 * float(
            s.get("end_time_s", 0.0)
        )
    return info
