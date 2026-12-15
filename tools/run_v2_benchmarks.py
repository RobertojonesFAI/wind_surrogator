#!/usr/bin/env python3
"""Run Phase F1 analytical & canonical benchmarks for wind_surrogator v2.

Examples:
    python tools/run_v2_benchmarks.py --suite sponge_decay,flat --out-dir runs/v2_f1
    python tools/run_v2_benchmarks.py --suite agnesi,schar --procs 4 --out-dir runs/v2_f1
    python tools/run_v2_benchmarks.py --suite hunt_snyder,durran_jump --procs 8 --out-dir runs/v2_f1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from windsurrogate.v2.benchmarks import ALL_BENCHMARKS, run_benchmark_suite  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run wind_surrogator v2 Phase F1 benchmarks.")
    ap.add_argument(
        "--suite",
        default=",".join(ALL_BENCHMARKS),
        help=f"Comma-separated benchmark names from: {', '.join(ALL_BENCHMARKS)}",
    )
    ap.add_argument("--out-dir", required=True, help="Directory for summary.json and diagnostic PNGs")
    ap.add_argument("--work-dir", default=None, help="Fast scratch directory for OpenFOAM cases")
    ap.add_argument("--config", action="append", default=None, help="Optional extra v2 YAML config(s)")
    ap.add_argument("--set", action="append", default=[], help="Optional key=val overrides")
    ap.add_argument("--procs", type=int, default=4, help="MPI ranks per case (default: 4)")
    args = ap.parse_args(argv)

    suite = [s.strip() for s in args.suite.split(",") if s.strip()]
    summary = run_benchmark_suite(
        suite=suite,
        out_dir=args.out_dir,
        config_paths=args.config,
        overrides=args.set,
        procs=args.procs,
        work_dir=args.work_dir,
    )
    print(f"F1 suite finished: all_passed={summary['all_passed']} -> {Path(args.out_dir) / 'summary.json'}")
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
