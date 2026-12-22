#!/usr/bin/env python3
"""
Run PDNSim (analyze_power_grid) for multiple nets in parallel and emit a Tcl
snippet to recreate the resulting metrics in a parent OpenROAD process.

This is meant to be invoked from within OpenROAD (e.g. final_report.tcl) to
reduce wall time when a design has multiple power/ground nets (VDD/VSS).
The per-net analysis remains identical; only the orchestration changes.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class NetSpec:
    name: str
    voltage: str  # keep as a string to preserve exact literal passed from ORFS


def _env_truthy(name: str) -> bool:
    v = os.environ.get(name, "")
    v = v.strip().lower()
    return v not in ("", "0", "false", "no", "off")


def _detect_cuda_device_count() -> int:
    # First respect CUDA_VISIBLE_DEVICES if present; its indices are what
    # OPENROAD_PSM_CUDA_CG_DEVICE refers to.
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd:
        toks = [t.strip() for t in cvd.split(",") if t.strip()]
        return max(1, len(toks))

    # Fall back to nvidia-smi if available.
    try:
        out = subprocess.check_output(["nvidia-smi", "-L"], text=True, stderr=subprocess.STDOUT)
    except Exception:
        return 1

    count = 0
    for line in out.splitlines():
        if line.startswith("GPU "):
            count += 1
    return max(1, count)


def _env_required(name: str) -> str:
    val = os.environ.get(name, "")
    if not val:
        raise RuntimeError(f"Required environment variable '{name}' is not set")
    return val


def _parse_net_spec(raw: str) -> NetSpec:
    if "=" not in raw:
        raise ValueError(f"Invalid --net '{raw}' (expected NAME=VOLTAGE)")
    name, volt = raw.split("=", 1)
    name = name.strip()
    volt = volt.strip()
    if not name:
        raise ValueError(f"Invalid --net '{raw}' (empty NAME)")
    if not volt:
        raise ValueError(f"Invalid --net '{raw}' (empty VOLTAGE)")
    # Basic sanity check; allow 0.0 for ground.
    try:
        float(volt)
    except ValueError as e:
        raise ValueError(f"Invalid --net '{raw}' (VOLTAGE is not a float)") from e
    return NetSpec(name=name, voltage=volt)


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


def _select_max_procs(requested_max_procs: int, net_count: int) -> int:
    if requested_max_procs < 0:
        raise RuntimeError(
            f"--max-procs must be 0 (no limit) or a positive integer (got {requested_max_procs})"
        )
    max_procs = requested_max_procs if requested_max_procs > 0 else net_count
    return max(1, min(max_procs, net_count))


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
        return json.loads(path.read_text(), parse_float=str, parse_int=str)
    except Exception as e:
        raise RuntimeError(f"Failed to read metrics JSON '{path}': {e}") from e


def _orfs_root(base_cwd: Path) -> Path:
    flow_home = os.environ.get("FLOW_HOME", "").strip()
    if flow_home:
        return Path(flow_home).resolve().parent
    utils_dir = os.environ.get("UTILS_DIR", "").strip()
    if utils_dir:
        return Path(utils_dir).resolve().parents[1]
    return base_cwd.resolve().parent


def _emit_manifest(manifest: Path, metrics_tcl: Path, results_dir: Path, base_cwd: Path, argv: list[str]) -> None:
    utils_dir = Path(_env_required("UTILS_DIR"))
    if not utils_dir.is_absolute():
        utils_dir = (base_cwd / utils_dir).resolve()
    builder = utils_dir / "pdnsim_cache_manifest.py"
    if not builder.is_file():
        raise RuntimeError(f"PDNSim cache manifest builder '{builder}' not found")

    platform = _env_required("PLATFORM")
    design = os.environ.get("DESIGN_NICKNAME", "") or _env_required("DESIGN_NAME")
    variant = os.environ.get("FLOW_VARIANT", "")
    orfs_root = _orfs_root(base_cwd)
    cmd = [
        sys.executable,
        str(builder),
        "build",
        "--manifest",
        str(manifest),
        "--metrics",
        str(metrics_tcl),
        "--module",
        "6_report",
        "--platform",
        platform,
        "--design",
        design,
        "--variant",
        variant,
        "--results-dir",
        str(results_dir),
        "--orfs-root",
        str(orfs_root),
        "--command-cwd",
        str(base_cwd),
    ]
    openroad_exe = os.environ.get("OPENROAD_EXE", "")
    if openroad_exe:
        cmd.extend(["--openroad-exe", openroad_exe])
    for item in [Path(__file__).name, *argv]:
        cmd.append(f"--command-arg={item}")
    for gate in (
        "artifact_equality=pass",
        "native_portable_manifest=pass",
        "source_default_metrics=pass",
    ):
        cmd.extend(["--hard-gate", gate])

    proc = subprocess.run(
        cmd,
        cwd=str(base_cwd),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"PDNSim cache manifest build failed:\n{proc.stdout}")
    if proc.stdout:
        print(proc.stdout, end="" if proc.stdout.endswith("\n") else "\n")


def _tcl_float_literal(v: Any) -> str:
    # OpenROAD's Tcl metric_float accepts numeric literals and special tokens
    # like NaN/INF; keep strings untouched.
    if isinstance(v, bool):
        raise RuntimeError("PDNSim metric value must be numeric (got bool)")
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return format(v, ".17g")
    if isinstance(v, str):
        if not v or v.strip() != v:
            raise RuntimeError(f"PDNSim metric value must be a strict numeric literal (got {v!r})")
        try:
            float(v)
        except ValueError as e:
            raise RuntimeError(f"PDNSim metric value must be numeric (got {v!r})") from e
        return v
    raise RuntimeError(f"PDNSim metric value must be numeric (got {type(v).__name__})")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Parallelize PDNSim across nets.")
    ap.add_argument("--odb", required=True, help="ODB filename (relative to RESULTS_DIR).")
    ap.add_argument("--sdc", required=True, help="SDC filename (relative to RESULTS_DIR).")
    ap.add_argument("--spef", default="", help="SPEF path (absolute or relative to RESULTS_DIR).")
    ap.add_argument(
        "--net",
        action="append",
        default=[],
        help="Net spec as NAME=VOLTAGE (repeatable).",
    )
    ap.add_argument("--emit-tcl", required=True, help="Output Tcl file to write metrics into.")
    ap.add_argument("--emit-manifest", default="", help="Optional output JSON manifest for --emit-tcl.")
    ap.add_argument(
        "--max-procs",
        type=int,
        default=0,
        help="Max concurrent OpenROAD processes (0 = no limit).",
    )
    ap.add_argument(
        "--threads-per-proc",
        type=int,
        default=-1,
        help="OpenROAD -threads value per subprocess (-1 = auto).",
    )
    args = ap.parse_args(argv)

    if not args.net:
        raise RuntimeError("At least one --net is required")

    nets = [_parse_net_spec(n) for n in args.net]

    openroad_exe = Path(_env_required("OPENROAD_EXE"))
    if not openroad_exe.is_file():
        raise RuntimeError(f"OPENROAD_EXE '{openroad_exe}' does not exist")

    scripts_dir = Path(_env_required("SCRIPTS_DIR"))
    pdnsim_tcl = scripts_dir / "pdnsim_single_net.tcl"
    if not pdnsim_tcl.is_file():
        raise RuntimeError(f"PDNSim Tcl script '{pdnsim_tcl}' not found")

    # OpenROAD is typically invoked from the flow directory where relative
    # paths like ./results/... and ./logs/... are meaningful. Keep subprocess
    # cwd consistent with the parent, and resolve key dirs to absolute paths
    # for our own file IO.
    base_cwd = Path.cwd()

    log_dir = Path(_env_required("LOG_DIR"))
    if not log_dir.is_absolute():
        log_dir = (base_cwd / log_dir).resolve()

    results_dir = Path(_env_required("RESULTS_DIR"))
    if not results_dir.is_absolute():
        results_dir = (base_cwd / results_dir).resolve()

    reports_dir = Path(_env_required("REPORTS_DIR"))
    if not reports_dir.is_absolute():
        reports_dir = (base_cwd / reports_dir).resolve()

    log_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    num_cores = 1
    try:
        num_cores = int(os.environ.get("NUM_CORES", "1"))
    except ValueError:
        num_cores = 1
    num_cores = max(1, num_cores)

    max_procs = _select_max_procs(args.max_procs, len(nets))

    # If PDNSim is using the CUDA CG solver, avoid oversubscribing a single GPU
    # with multiple concurrent OpenROAD processes by default. Users can opt
    # out by setting PDNSIM_CUDA_ALLOW_OVERSUBSCRIBE=1.
    if _env_truthy("OPENROAD_PSM_USE_CUDA_CG") and not _env_truthy("PDNSIM_CUDA_ALLOW_OVERSUBSCRIBE"):
        dev_count = _detect_cuda_device_count()
        if dev_count < max_procs:
            print(
                f"[pdnsim_parallel] OPENROAD_PSM_USE_CUDA_CG=1 and {dev_count} CUDA device(s) visible; "
                f"capping --max-procs from {max_procs} to {dev_count}.",
                file=sys.stderr,
            )
            max_procs = max(1, dev_count)

    if args.threads_per_proc == -1:
        # Keep the default conservative to avoid oversubscription, but still
        # let each PDNSim process exploit some parallelism if available.
        threads_per_proc = max(1, num_cores // max_procs)

        # PDNSim's heavy lifting is often memory-bandwidth bound; on very
        # high-core hosts the per-process OpenMP overhead can outweigh gains.
        # Cap the auto thread count to improve wall time stability.
        # Default caps are intentionally loose; the auto formula already
        # divides by max_procs. Only clamp extremely high thread counts.
        auto_cap = 96 if max_procs == 1 else 32
        if threads_per_proc > auto_cap:
            print(
                f"[pdnsim_parallel] Auto threads-per-proc capped from {threads_per_proc} to {auto_cap}.",
                file=sys.stderr,
            )
            threads_per_proc = auto_cap
    else:
        if args.threads_per_proc <= 0:
            raise RuntimeError(
                f"--threads-per-proc must be -1 (auto) or a positive integer (got {args.threads_per_proc})"
            )
        threads_per_proc = args.threads_per_proc

    base_openroad_args = shlex.split(os.environ.get("OPENROAD_ARGS", ""))
    openroad_args = _override_threads(base_openroad_args, threads_per_proc)

    # SPEF path can be absolute or relative to the parent cwd or RESULTS_DIR.
    spef_path = args.spef.strip()
    if spef_path:
        spef_p = Path(spef_path)
        if not spef_p.is_absolute():
            spef_p = (base_cwd / spef_p)
            if not spef_p.exists():
                alt = results_dir / spef_path
                if alt.exists():
                    spef_p = alt
        spef_path = str(spef_p.resolve())

    @dataclass
    class Running:
        spec: NetSpec
        proc: subprocess.Popen[object]
        metrics_path: Path
        log_path: Path

    running: list[Running] = []
    finished: list[Running] = []

    def start_job(spec: NetSpec) -> Running:
        safe_net = "".join(c if c.isalnum() or c in ("_", "-", ".") else "_" for c in spec.name)
        metrics_path = log_dir / f"pdnsim_{safe_net}.json"
        log_path = log_dir / f"pdnsim_{safe_net}.log"
        error_file = reports_dir / f"{safe_net}.rpt"
        _remove_previous_output(metrics_path, "PDNSim metrics output")
        _remove_previous_output(log_path, "PDNSim log output")
        _remove_previous_output(error_file, "PDNSim report output")

        env = dict(os.environ)
        env["PDNSIM_ODB"] = args.odb
        env["PDNSIM_SDC"] = args.sdc
        env["PDNSIM_NET"] = spec.name
        env["PDNSIM_VOLTAGE"] = spec.voltage
        env["PDNSIM_ALL_NET_VOLTAGES"] = " ".join(f"{n.name}={n.voltage}" for n in nets)
        env["PDNSIM_SPEF"] = spef_path
        env["PDNSIM_ERROR_FILE"] = str(error_file)

        # If CUDA CG is enabled, spread concurrent nets across GPUs by default
        # to avoid fighting over a single device.
        if _env_truthy("OPENROAD_PSM_USE_CUDA_CG"):
            rr = os.environ.get("PDNSIM_CUDA_ROUND_ROBIN", "")
            rr_enabled = True if rr == "" else (rr.strip().lower() not in ("0", "false", "no", "off"))
            if rr_enabled and max_procs > 1:
                try:
                    base_dev = int(os.environ.get("OPENROAD_PSM_CUDA_CG_DEVICE", "0"))
                except ValueError:
                    base_dev = 0
                dev_count = _detect_cuda_device_count()
                # Use a stable assignment based on net ordering.
                # NOTE: This assumes we start jobs in the same order as `nets`.
                job_idx = nets.index(spec)
                env["OPENROAD_PSM_CUDA_CG_DEVICE"] = str((base_dev + job_idx) % dev_count)

        cmd = (
            [str(openroad_exe), "-exit"]
            + openroad_args
            + ["-no_splash", str(pdnsim_tcl), "-metrics", str(metrics_path)]
        )

        log_f = log_path.open("w")
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                env=env,
                cwd=str(base_cwd),
            )
        except Exception:
            log_f.close()
            raise

        # Keep handle open until process exits.
        proc._orfs_log_file = log_f  # type: ignore[attr-defined]
        return Running(spec=spec, proc=proc, metrics_path=metrics_path, log_path=log_path)

    pending = list(nets)
    while pending or running:
        while pending and len(running) < max_procs:
            spec = pending.pop(0)
            running.append(start_job(spec))

        # Poll for completions.
        progressed = False
        still_running: list[Running] = []
        for r in running:
            rc = r.proc.poll()
            if rc is None:
                still_running.append(r)
                continue
            # Close log file.
            try:
                r.proc._orfs_log_file.close()  # type: ignore[attr-defined]
            except Exception:
                pass
            if rc != 0:
                raise RuntimeError(
                    f"PDNSim subprocess for net '{r.spec.name}' failed (rc={rc}). "
                    f"See {r.log_path}."
                )
            finished.append(r)
            progressed = True
        running = still_running

        if not progressed:
            time.sleep(0.2)

    # Merge PDNSim metrics from all subprocesses. Preserve net order and each
    # subprocess metric order so parent metrics JSON remains byte-stable against
    # the in-process analyze_power_grid path.
    metrics_by_net: dict[str, dict[str, Any]] = {}
    for r in finished:
        data = _read_metrics(r.metrics_path)
        net_metrics: dict[str, Any] = {}
        for k, v in data.items():
            if k.startswith("design_powergrid__"):
                net_metrics[k] = v
        metrics_by_net[r.spec.name] = net_metrics

    if not any(metrics_by_net.values()):
        raise RuntimeError("No design_powergrid__* metrics found in PDNSim subprocess outputs")

    out_path = _resolve_output_path(Path(args.emit_tcl))
    _remove_previous_output(out_path, "PDNSim metrics Tcl output")
    lines: list[str] = [
        "# Autogenerated by flow/util/pdnsim_parallel.py; do not edit.",
    ]
    for spec in nets:
        for k, v in metrics_by_net.get(spec.name, {}).items():
            lines.append(f'utl::metric_float "{k}" {_tcl_float_literal(v)}')
    out_path.write_text("\n".join(lines) + "\n")

    if args.emit_manifest:
        manifest_path = _resolve_output_path(Path(args.emit_manifest))
        _remove_previous_output(manifest_path, "PDNSim manifest output")
        _emit_manifest(manifest_path, out_path.resolve(), results_dir, base_cwd, argv)

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except Exception as e:
        print(f"[pdnsim_parallel] Error: {e}", file=sys.stderr)
        raise
