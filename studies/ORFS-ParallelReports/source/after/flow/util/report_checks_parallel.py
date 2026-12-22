#!/usr/bin/env python3
"""
Precompute verbose report_checks fragments in a separate OpenROAD process.

The parent report_metrics.tcl concatenates these fragments in the same order as
the in-process path. This is intended to overlap serial report generation with
other final_report work without changing the report text by default.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path


def _env_required(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"Required environment variable '{name}' is not set")
    return value


def _env_enabled(name: str) -> bool:
    value = os.environ.get(name, "").strip()
    return value not in ("", "0")


def _override_threads(openroad_args: list[str], threads: int) -> list[str]:
    args = list(openroad_args)
    if "-threads" in args:
        idx = args.index("-threads")
        if idx + 1 < len(args):
            args[idx + 1] = str(threads)
        else:
            args.append(str(threads))
        return args
    return args + ["-threads", str(threads)]


def _select_threads(requested_threads: int, num_cores: int) -> int:
    if requested_threads == -1:
        return min(num_cores, 16)
    if requested_threads <= 0:
        raise RuntimeError(
            f"--threads must be -1 (auto) or a positive integer (got {requested_threads})"
        )
    return requested_threads


def _prepare_output_dir(path: Path) -> None:
    if path.is_symlink():
        raise RuntimeError(f"Output directory '{path}' must not be a symlink")
    if path.exists() and not path.is_dir():
        raise RuntimeError(f"Output directory '{path}' exists but is not a directory")
    path.mkdir(parents=True, exist_ok=True)


def _remove_previous_fragment(path: Path) -> None:
    if path.is_symlink():
        raise RuntimeError(f"Output fragment '{path}' must not be a symlink")
    if path.exists():
        path.unlink()


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Run report_checks in a separate OpenROAD process.")
    ap.add_argument("--odb", required=True, help="ODB filename relative to RESULTS_DIR.")
    ap.add_argument("--sdc", required=True, help="SDC filename relative to RESULTS_DIR.")
    ap.add_argument("--spef", required=True, help="SPEF path, absolute or relative to cwd/RESULTS_DIR.")
    ap.add_argument("--out-dir", required=True, help="Directory for report fragment outputs.")
    ap.add_argument(
        "--threads",
        type=int,
        default=-1,
        help="OpenROAD -threads value for the subprocess (-1 = auto).",
    )
    args = ap.parse_args(argv)

    openroad_exe = Path(_env_required("OPENROAD_EXE"))
    if not openroad_exe.is_file():
        raise RuntimeError(f"OPENROAD_EXE '{openroad_exe}' does not exist")

    scripts_dir = Path(_env_required("SCRIPTS_DIR"))
    checks_tcl = scripts_dir / "report_checks_parallel.tcl"
    if not checks_tcl.is_file():
        raise RuntimeError(f"Report-checks Tcl script '{checks_tcl}' not found")

    base_cwd = Path.cwd()
    results_dir = Path(_env_required("RESULTS_DIR"))
    if not results_dir.is_absolute():
        results_dir = (base_cwd / results_dir).resolve()

    spef_path = Path(args.spef)
    if not spef_path.is_absolute():
        base_candidate = (base_cwd / spef_path).resolve()
        results_candidate = (results_dir / args.spef).resolve()
        if base_candidate.exists():
            spef_path = base_candidate
        elif results_candidate.exists():
            spef_path = results_candidate
        elif _env_enabled("REPORT_CHECKS_WAIT_FOR_SPEF"):
            if spef_path.parent == Path(".") and not args.spef.startswith("."):
                spef_path = results_candidate
            else:
                spef_path = base_candidate
        else:
            spef_path = results_candidate
    if not spef_path.exists() and not _env_enabled("REPORT_CHECKS_WAIT_FOR_SPEF"):
        raise RuntimeError(f"SPEF path '{spef_path}' does not exist")

    try:
        num_cores = int(os.environ.get("NUM_CORES", "1"))
    except ValueError:
        num_cores = 1
    num_cores = max(1, num_cores)

    threads = _select_threads(args.threads, num_cores)

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = Path(os.path.abspath(base_cwd / out_dir))
    _prepare_output_dir(out_dir)

    for key in (
        "path_delay_min",
        "path_delay_max",
        "unconstrained",
        "reg_to_reg_max",
        "reg_to_reg_min",
    ):
        for path in (out_dir / f"{key}.rpt", out_dir / f"{key}.rpt.tmp"):
            _remove_previous_fragment(path)

    env = dict(os.environ)
    env["REPORT_CHECKS_ODB"] = args.odb
    env["REPORT_CHECKS_SDC"] = args.sdc
    env["REPORT_CHECKS_SPEF"] = str(spef_path)
    env["REPORT_CHECKS_OUT_DIR"] = str(out_dir)

    base_openroad_args = shlex.split(os.environ.get("OPENROAD_ARGS", ""))
    openroad_args = _override_threads(base_openroad_args, threads)
    cmd = [str(openroad_exe), "-exit"] + openroad_args + [str(checks_tcl)]
    return subprocess.run(cmd, env=env, cwd=str(base_cwd), check=False).returncode


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except Exception as e:
        print(f"[report_checks_parallel] Error: {e}", file=sys.stderr)
        raise
