#!/usr/bin/env python3
"""
Run report_power in a separate OpenROAD subprocess and emit a Tcl snippet that
recreates the resulting power metrics in the parent OpenROAD process.

This is intended to be launched asynchronously from final_report.tcl so the
power-report wall time overlaps with the rest of report_metrics().
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any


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
        return min(num_cores, 32)
    if requested_threads <= 0:
        raise RuntimeError(
            f"--threads must be -1 (auto) or a positive integer (got {requested_threads})"
        )
    return requested_threads


def _resolve_output_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return Path(os.path.abspath(path))


def _ensure_output_target(path: Path, label: str) -> None:
    if path.is_symlink():
        raise RuntimeError(f"{label} '{path}' must not be a symlink")
    if path.exists() and path.is_dir():
        raise RuntimeError(f"{label} '{path}' exists but is a directory")
    path.parent.mkdir(parents=True, exist_ok=True)


def _remove_previous_output(path: Path, label: str) -> None:
    _ensure_output_target(path, label)
    if path.exists():
        path.unlink()


def _read_metrics(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text())
    except Exception as e:
        raise RuntimeError(f"Failed to read metrics JSON '{path}': {e}") from e


def _tcl_float_literal(value: Any) -> str:
    if isinstance(value, bool):
        raise RuntimeError("Power metric value must be numeric (got bool)")
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise RuntimeError(f"Power metric value must be finite (got {value})")
        return format(value, ".17g")
    raise RuntimeError(f"Power metric value must be numeric (got {type(value).__name__})")


def _write_failure_outputs(report_path: Path, tcl_path: Path, message: str) -> None:
    _ensure_output_target(report_path, "Failure report output")
    _ensure_output_target(tcl_path, "Failure Tcl output")
    report_path.write_text(f"[report_power_parallel] Error: {message}\n")
    escaped = message.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")
    tcl_path.write_text(f"error {{{escaped}}}\n")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Run report_power in a separate OpenROAD process.")
    ap.add_argument("--odb", required=True, help="ODB filename (relative to RESULTS_DIR).")
    ap.add_argument("--sdc", required=True, help="SDC filename (relative to RESULTS_DIR).")
    ap.add_argument("--spef", required=True, help="SPEF path (absolute or relative).")
    ap.add_argument("--emit-report", required=True, help="Final report fragment path.")
    ap.add_argument("--emit-tcl", required=True, help="Final Tcl metrics fragment path.")
    ap.add_argument(
        "--threads",
        type=int,
        default=-1,
        help="OpenROAD -threads value for the subprocess (-1 = auto).",
    )
    args = ap.parse_args(argv)

    report_out = _resolve_output_path(Path(args.emit_report))
    tcl_out = _resolve_output_path(Path(args.emit_tcl))

    try:
        if report_out == tcl_out:
            raise RuntimeError("--emit-report and --emit-tcl must be different paths")

        openroad_exe = Path(_env_required("OPENROAD_EXE"))
        if not openroad_exe.is_file():
            raise RuntimeError(f"OPENROAD_EXE '{openroad_exe}' does not exist")

        scripts_dir = Path(_env_required("SCRIPTS_DIR"))
        power_tcl = scripts_dir / "report_power_single.tcl"
        if not power_tcl.is_file():
            raise RuntimeError(f"Power Tcl script '{power_tcl}' not found")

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
            elif _env_enabled("REPORT_POWER_WAIT_FOR_SPEF"):
                if spef_path.parent == Path(".") and not args.spef.startswith("."):
                    spef_path = results_candidate
                else:
                    spef_path = base_candidate
            else:
                spef_path = results_candidate
        if not spef_path.exists() and not _env_enabled("REPORT_POWER_WAIT_FOR_SPEF"):
            raise RuntimeError(f"SPEF path '{spef_path}' does not exist")

        try:
            num_cores = int(os.environ.get("NUM_CORES", "1"))
        except ValueError:
            num_cores = 1
        num_cores = max(1, num_cores)

        threads = _select_threads(args.threads, num_cores)

        base_openroad_args = shlex.split(os.environ.get("OPENROAD_ARGS", ""))
        openroad_args = _override_threads(base_openroad_args, threads)

        tmp_dir = report_out.parent
        metrics_json_tmp = tmp_dir / f".{report_out.stem}.metrics.json.tmp"
        report_tmp = tmp_dir / f".{report_out.name}.tmp"
        tcl_tmp = tcl_out.parent / f".{tcl_out.name}.tmp"

        for label, path in (
            ("Metrics JSON temporary output", metrics_json_tmp),
            ("Report temporary output", report_tmp),
            ("Tcl temporary output", tcl_tmp),
            ("Report output", report_out),
            ("Tcl output", tcl_out),
        ):
            _remove_previous_output(path, label)

        env = dict(os.environ)
        env["REPORT_POWER_ODB"] = args.odb
        env["REPORT_POWER_SDC"] = args.sdc
        env["REPORT_POWER_SPEF"] = str(spef_path)
        env["REPORT_POWER_REPORT"] = str(report_tmp)
        env["REPORT_POWER_METRICS_JSON"] = str(metrics_json_tmp)

        cmd = (
            [str(openroad_exe), "-exit"]
            + openroad_args
            + [str(power_tcl)]
        )
        rc = subprocess.run(cmd, env=env, cwd=str(base_cwd), check=False).returncode
        if rc != 0:
            raise RuntimeError(f"OpenROAD report_power subprocess failed (rc={rc})")

        metrics = _read_metrics(metrics_json_tmp)
        power_metrics = {
            key: value
            for key, value in metrics.items()
            if key.startswith("power__")
        }
        if not power_metrics:
            raise RuntimeError("No power__* metrics found in report_power subprocess output")
        for key, value in power_metrics.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise RuntimeError(
                    f"Power metric '{key}' must be numeric, got {type(value).__name__}"
                )
            if isinstance(value, float) and not math.isfinite(value):
                raise RuntimeError(f"Power metric '{key}' must be finite, got {value}")

        tcl_tmp.parent.mkdir(parents=True, exist_ok=True)
        lines = ["# Autogenerated by flow/util/report_power_parallel.py; do not edit."]
        # Preserve report_power_metric emission order so the parent metrics JSON
        # stays byte-stable against the in-process report_metrics path.
        for key in power_metrics:
            lines.append(f'utl::metric_float "{key}" {_tcl_float_literal(power_metrics[key])}')
        tcl_tmp.write_text("\n".join(lines) + "\n")

        report_tmp.replace(report_out)
        tcl_tmp.replace(tcl_out)

        if metrics_json_tmp.exists():
            metrics_json_tmp.unlink()
        return 0
    except Exception as e:
        _write_failure_outputs(report_out, tcl_out, f"report_power_parallel failed: {e}")
        raise


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except Exception as e:
        print(f"[report_power_parallel] Error: {e}", file=sys.stderr)
        raise
