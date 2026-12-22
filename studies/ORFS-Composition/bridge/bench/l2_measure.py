#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
from collections import OrderedDict
from pathlib import Path
from statistics import mean, median, stdev
from typing import Any


SCHEMA = "gpu-boyd.l2.measurement.v0"

TOTAL_RE = re.compile(r"^Total\s+(?P<seconds>\d+)\s+(?P<mem>\d+)\s*$")
STAGE_RE = re.compile(
    r"^(?P<stage>[0-9]_[0-9A-Za-z_]+)\s+(?P<ext>\.[A-Za-z0-9_]+)?\s+"
    r"(?P<seconds>\d+)\s+(?P<mem>\d+)\s+(?P<sha>[0-9a-f]{20}|N/A)"
)
ELAPSED_RE = re.compile(
    r"Elapsed time:\s*(?P<wall>\d+:\d+(?::\d+)?(?:\.\d+)?)\[h:\]min:sec\.\s*"
    r"CPU time:\s*user\s*(?P<user>[-+0-9.]+)\s+sys\s*(?P<sys>[-+0-9.]+)"
    r"(?:\s+\((?P<cpu_pct>\d+)%\))?"
    r"(?:\.\s*Peak memory:\s*(?P<mem>\d+)KB)?"
)
TOOK_DRT_RE = re.compile(r"Took (?P<seconds>\d+) seconds: detailed_route\b")
TOOK_REPAIR_TIMING_RE = re.compile(r"Took (?P<seconds>\d+) seconds: repair_timing\b")
DRT_GUIDES_RE = re.compile(r"\[INFO DRT-0157\] Number of guides:\s+(?P<count>\d+)")
DRT_ITER_RE = re.compile(r"\[INFO DRT-0195\] Start (?P<label>.+?)\.")
DRT_VIOL_RE = re.compile(r"\[INFO DRT-0199\]\s+Number of violations = (?P<count>\d+)\.")
ANT_NET_RE = re.compile(r"\[INFO ANT-0002\] Found (?P<count>\d+) net violations\.")
ANT_PIN_RE = re.compile(r"\[INFO ANT-0001\] Found (?P<count>\d+) pin violations\.")
GRT_ANT_FOUND_RE = re.compile(r"\[INFO GRT-0012\] Found (?P<count>\d+) antenna violations")
GRT_ANT_INSERTED_RE = re.compile(r"\[INFO GRT-0015\] Inserted (?P<count>\d+) diodes")
ERROR_RE = re.compile(r"\[(?:ERROR|FATAL) [^\]]+\]|Cannot find net|Fatal|ERROR")
REPAIR_TIMING_ROW_RE = re.compile(
    r"^\s*(?P<iter>final|\d+[+*]?)\s*\|\s*"
    r"(?P<removed>\d+)\s*\|\s*"
    r"(?P<resized>\d+)\s*\|\s*"
    r"(?P<inserted>\d+)\s*\|\s*"
    r"(?P<cloned>\d+)\s*\|\s*"
    r"(?P<pin_swaps>\d+)\s*\|\s*"
    r"(?P<area>[+-]?[0-9.]+)%\s*\|\s*"
    r"(?P<wns>[+-]?[0-9.]+)\s*\|\s*"
    r"(?P<sttns>[+-]?[0-9.]+)\s*\|\s*"
    r"(?P<entns>[+-]?[0-9.]+)\s*\|\s*"
    r"(?P<violating_endpoints>\d+)\s*\|"
)

STAGE_LOG_TO_METRIC = {
    "2_1_floorplan": "floorplan",
    "3_2_place_iop": "globalplace_io",
    "3_3_place_gp_skip_io": "globalplace_skip_io",
    "3_4_place_resized": "placeopt",
    "3_5_place_dp": "detailedplace",
    "4_1_cts": "cts",
    "5_1_grt": "globalroute",
    "5_2_route": "detailedroute",
    "5_3_fillcell": "fillcell",
    "6_1_merge": "finish_merge",
    "6_report": "finish",
}

TIMING_TRAJECTORY_STAGES = (
    "floorplan",
    "globalplace",
    "placeopt",
    "detailedplace",
    "cts",
    "globalroute",
    "finish",
)

TIMING_TRAJECTORY_QOR_KEYS = tuple(
    f"{stage}__timing__{field}"
    for stage in TIMING_TRAJECTORY_STAGES
    for field in (
        "setup__ws",
        "setup__tns",
        "hold__ws",
        "hold__tns",
        "drv__setup_violation_count",
        "drv__hold_violation_count",
    )
)

QOR_KEYS = (
    *TIMING_TRAJECTORY_QOR_KEYS,
    "globalroute__timing__clock__slack",
    "finish__power__total",
    "finish__design__instance__area",
    "globalroute__route__wirelength__estimated",
    "detailedroute__route__wirelength",
    "detailedroute__route__vias",
    "detailedroute__route__drc_errors",
    "globalroute__antenna__violating__nets",
    "globalroute__antenna__violating__pins",
    "globalroute__antenna_diodes_count",
    "detailedroute__antenna__violating__nets",
    "detailedroute__antenna__violating__pins",
    "detailedroute__antenna_diodes_count",
)

COMPARE_METRICS = (
    "make_elapsed_floor_seconds",
    "metadata_total_elapsed_seconds",
    "stage_wall_fractional_seconds_total",
    "stage_cpu_seconds_total",
    "stage_4_1_cts_floor_seconds",
    "stage_5_1_grt_floor_seconds",
    "stage_5_2_route_floor_seconds",
    "raw_detailed_route_seconds",
    "post_raw_detailed_route_floor_seconds",
    "drt_guides",
    "drt_optimization_iterations",
    "drt_final_violations",
    "drt_max_violations",
    "cts_repair_timing_resized",
    "cts_repair_timing_inserted_buffers",
    "cts_repair_timing_pin_swaps",
    "globalroute_repair_timing_resized",
    "globalroute_repair_timing_inserted_buffers",
    "globalroute_repair_timing_pin_swaps",
    "antenna_inserted_diodes_total",
    "post_cts_estimate_parasitics_count",
    "post_cts_detailed_placement_count",
    "post_cts_check_placement_count",
    "post_cts_report_wns_count",
    "post_cts_report_wns_min_count",
    "post_cts_report_tns_count",
    "post_cts_report_tns_min_count",
)

POST_CTS_HOOK_COMMANDS = OrderedDict(
    [
        ("estimate_parasitics_placement", "estimate_parasitics -placement"),
        ("detailed_placement", "detailed_placement"),
        ("check_placement_verbose", "check_placement -verbose"),
        ("report_wns", "report_wns"),
        ("report_wns_min", "report_wns -min"),
        ("report_tns", "report_tns"),
        ("report_tns_min", "report_tns -min"),
    ]
)
POST_CTS_HOOK_COMMAND_TO_KEY = {command: key for key, command in POST_CTS_HOOK_COMMANDS.items()}
TCL_SOURCE_RE = re.compile(r"^\s*source\s+(?:\{(?P<braced>[^}]*)\}|(?P<plain>\S+))\s*$")


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _maybe_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return float(int(value))
    if isinstance(value, int | float):
        return float(value)
    return None


def _duration_seconds(value: str) -> float:
    parts = value.split(":")
    if len(parts) == 2:
        minutes, seconds = parts
        return int(minutes) * 60 + float(seconds)
    if len(parts) == 3:
        hours, minutes, seconds = parts
        return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    raise ValueError(f"unsupported duration: {value}")


def _stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "values": [], "mean": None, "median": None, "stdev": None, "min": None, "max": None}
    sigma = stdev(values) if len(values) >= 2 else None
    ci95 = 1.96 * sigma / math.sqrt(len(values)) if sigma is not None else None
    return {
        "n": len(values),
        "values": values,
        "mean": mean(values),
        "median": median(values),
        "stdev": sigma,
        "min": min(values),
        "max": max(values),
        "ci95_mean": ci95,
        "deterministic": len(set(values)) == 1,
    }


def _safe_delta_percent(base: float | None, value: float | None) -> float | None:
    if base is None or value is None or base == 0.0:
        return None
    return (value - base) / base * 100.0


def _run_sort_key(path: Path) -> tuple[int, str]:
    match = re.match(r"run_(\d+)_", path.name)
    if match:
        return (int(match.group(1)), path.name)
    return (10**9, path.name)


def parse_make_log(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = {
        "make_elapsed_floor_seconds": None,
        "make_peak_mem_mb": None,
        "stage_floor_seconds": {},
        "raw_detailed_route_seconds": None,
        "drt_guides": None,
        "errors": [],
    }
    if not path.exists():
        return data
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.rstrip()
        if match := TOTAL_RE.match(line):
            data["make_elapsed_floor_seconds"] = int(match.group("seconds"))
            data["make_peak_mem_mb"] = int(match.group("mem"))
        if match := STAGE_RE.match(line):
            data["stage_floor_seconds"][match.group("stage")] = {
                "elapsed_seconds": int(match.group("seconds")),
                "peak_mem_mb": int(match.group("mem")),
                "sha1_prefix": match.group("sha"),
            }
        if match := TOOK_DRT_RE.search(line):
            data["raw_detailed_route_seconds"] = int(match.group("seconds"))
        if match := DRT_GUIDES_RE.search(line):
            data["drt_guides"] = int(match.group("count"))
        if ERROR_RE.search(line):
            data["errors"].append(line.strip())
    return data


def parse_stage_log(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = {
        "path": str(path),
        "elapsed_seconds": None,
        "cpu_user_seconds": None,
        "cpu_sys_seconds": None,
        "cpu_total_seconds": None,
        "cpu_percent": None,
        "peak_memory_kb": None,
        "drt_iteration_labels": [],
        "drt_violation_trajectory": [],
        "drt_guides": None,
        "raw_detailed_route_seconds": None,
        "repair_timing_seconds": [],
        "repair_timing_rows": [],
        "antenna_net_violations": [],
        "antenna_pin_violations": [],
        "antenna_found_violations": [],
        "antenna_inserted_diodes": [],
        "op_counts": {
            "estimate_parasitics": 0,
            "detailed_placement": 0,
            "check_placement": 0,
            "report_wns": 0,
            "report_tns": 0,
        },
        "errors": [],
    }
    if not path.exists():
        return data
    in_repair_timing = False
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.rstrip()
        if match := ELAPSED_RE.search(line):
            user = float(match.group("user"))
            sys = float(match.group("sys"))
            data["elapsed_seconds"] = _duration_seconds(match.group("wall"))
            data["cpu_user_seconds"] = user
            data["cpu_sys_seconds"] = sys
            data["cpu_total_seconds"] = user + sys
            data["cpu_percent"] = int(match.group("cpu_pct")) if match.group("cpu_pct") else None
            data["peak_memory_kb"] = int(match.group("mem")) if match.group("mem") else None
        if match := DRT_ITER_RE.search(line):
            data["drt_iteration_labels"].append(match.group("label"))
        if match := DRT_VIOL_RE.search(line):
            data["drt_violation_trajectory"].append(int(match.group("count")))
        if match := DRT_GUIDES_RE.search(line):
            data["drt_guides"] = int(match.group("count"))
        if match := TOOK_DRT_RE.search(line):
            data["raw_detailed_route_seconds"] = int(match.group("seconds"))
        if match := TOOK_REPAIR_TIMING_RE.search(line):
            data["repair_timing_seconds"].append(int(match.group("seconds")))
        if line.startswith("repair_timing "):
            in_repair_timing = True
        if in_repair_timing and (match := REPAIR_TIMING_ROW_RE.match(line)):
            data["repair_timing_rows"].append(
                {
                    "iter": match.group("iter"),
                    "removed_buffers": int(match.group("removed")),
                    "resized_gates": int(match.group("resized")),
                    "inserted_buffers": int(match.group("inserted")),
                    "cloned_gates": int(match.group("cloned")),
                    "pin_swaps": int(match.group("pin_swaps")),
                    "area_percent": float(match.group("area")),
                    "wns": float(match.group("wns")),
                    "setup_tns": float(match.group("sttns")),
                    "endpoint_tns": float(match.group("entns")),
                    "violating_endpoints": int(match.group("violating_endpoints")),
                }
            )
        if match := ANT_NET_RE.search(line):
            data["antenna_net_violations"].append(int(match.group("count")))
        if match := ANT_PIN_RE.search(line):
            data["antenna_pin_violations"].append(int(match.group("count")))
        if match := GRT_ANT_FOUND_RE.search(line):
            data["antenna_found_violations"].append(int(match.group("count")))
        if match := GRT_ANT_INSERTED_RE.search(line):
            data["antenna_inserted_diodes"].append(int(match.group("count")))
        for op in data["op_counts"]:
            if re.search(rf"(^|\s){re.escape(op)}(\s|$)", line):
                data["op_counts"][op] += 1
        if ERROR_RE.search(line):
            data["errors"].append(line.strip())
    rows = data["repair_timing_rows"]
    if rows:
        data["repair_timing_start"] = rows[0]
        data["repair_timing_end"] = rows[-1]
    return data


def _literal_tcl_source_path(line: str, base_dir: Path) -> Path | None:
    match = TCL_SOURCE_RE.match(line)
    if not match:
        return None
    raw_path = match.group("braced") or match.group("plain") or ""
    if "$" in raw_path or "[" in raw_path:
        return None
    path = Path(raw_path)
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def _empty_post_cts_hook_counts() -> dict[str, int]:
    return {key: 0 for key in POST_CTS_HOOK_COMMANDS}


def parse_post_cts_hook(path: Path | None, *, seen: set[Path] | None = None) -> dict[str, Any]:
    data: dict[str, Any] = {
        "path": str(path) if path is not None else None,
        "exists": False,
        "counts": _empty_post_cts_hook_counts(),
        "sources": [],
        "missing_sources": [],
        "errors": [],
    }
    if path is None:
        return data
    path = path.resolve()
    data["path"] = str(path)
    if not path.exists():
        data["missing_sources"].append(str(path))
        data["errors"].append(f"missing_post_cts_hook:{path}")
        return data

    seen = set() if seen is None else seen
    if path in seen:
        data["errors"].append(f"recursive_post_cts_hook_source:{path}")
        return data
    seen.add(path)
    data["exists"] = True
    data["sources"].append(str(path))
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        normalized = " ".join(line.split())
        if normalized in POST_CTS_HOOK_COMMAND_TO_KEY:
            data["counts"][POST_CTS_HOOK_COMMAND_TO_KEY[normalized]] += 1
            continue
        source_path = _literal_tcl_source_path(raw_line, path.parent)
        if source_path is None:
            continue
        child = parse_post_cts_hook(source_path, seen=seen)
        for key, count in child.get("counts", {}).items():
            data["counts"][key] = data["counts"].get(key, 0) + int(count)
        data["sources"].extend(child.get("sources", []))
        data["missing_sources"].extend(child.get("missing_sources", []))
        data["errors"].extend(child.get("errors", []))
    seen.remove(path)
    return data


def _make_var_value(make_vars: list[Any], key: str) -> str | None:
    prefix = f"{key}="
    for item in make_vars:
        text = str(item)
        if text.startswith(prefix):
            return text[len(prefix) :]
    return None


def _stage_name_from_log(path: Path) -> str:
    stem = path.stem
    return STAGE_LOG_TO_METRIC.get(stem, stem)


def _metadata_stage_metrics(metadata: dict[str, Any]) -> dict[str, dict[str, float]]:
    stage_metrics: dict[str, dict[str, float]] = {}
    for key, value in metadata.items():
        numeric = _maybe_number(value)
        if numeric is None:
            continue
        if key.endswith("__cpu__total"):
            stage = key.removesuffix("__cpu__total")
            stage_metrics.setdefault(stage, {})["cpu_total_seconds"] = numeric
        elif key.endswith("__elapsed_seconds"):
            stage = key.removesuffix("__elapsed_seconds")
            stage_metrics.setdefault(stage, {})["elapsed_seconds"] = numeric
    return stage_metrics


def _metadata_timing_trajectory(metadata: dict[str, Any]) -> dict[str, dict[str, float]]:
    trajectory: dict[str, dict[str, float]] = OrderedDict()
    for stage in TIMING_TRAJECTORY_STAGES:
        keys = {
            "setup_wns": f"{stage}__timing__setup__ws",
            "setup_tns": f"{stage}__timing__setup__tns",
            "hold_wns": f"{stage}__timing__hold__ws",
            "hold_tns": f"{stage}__timing__hold__tns",
            "setup_violations": f"{stage}__timing__drv__setup_violation_count",
            "hold_violations": f"{stage}__timing__drv__hold_violation_count",
        }
        values = {name: _maybe_number(metadata.get(key)) for name, key in keys.items()}
        present = {name: value for name, value in values.items() if value is not None}
        if present:
            trajectory[stage] = present
    return trajectory


def _metadata_drt_trajectory(metadata: dict[str, Any]) -> dict[str, Any]:
    drc_pairs: list[tuple[int, float]] = []
    wl_pairs: list[tuple[int, float]] = []
    for key, value in metadata.items():
        numeric = _maybe_number(value)
        if numeric is None:
            continue
        if match := re.match(r"detailedroute__route__drc_errors__iter__(\d+)$", key):
            drc_pairs.append((int(match.group(1)), numeric))
        if match := re.match(r"detailedroute__route__wirelength__iter__(\d+)$", key):
            wl_pairs.append((int(match.group(1)), numeric))
    drc = [value for _, value in sorted(drc_pairs)]
    wirelength = [value for _, value in sorted(wl_pairs)]
    return {
        "drc_errors": drc,
        "wirelength": wirelength,
        "iterations": len(drc) if drc else None,
        "final_drc_errors": drc[-1] if drc else _maybe_number(metadata.get("detailedroute__route__drc_errors")),
    }


def _last_number(values: list[Any]) -> float | None:
    if not values:
        return None
    numeric = _maybe_number(values[-1])
    return numeric


def summarize_run(run_dir: Path) -> dict[str, Any]:
    manifest = _load_json(run_dir / "manifest.json")
    design = manifest.get("design", {})
    post_cts_hook_value = _make_var_value(design.get("make_vars", []), "POST_CTS_TCL")
    post_cts_hook = parse_post_cts_hook(Path(post_cts_hook_value) if post_cts_hook_value else None)
    metadata_path = run_dir / "metadata.json"
    metadata = _load_json(metadata_path) if metadata_path.exists() else {}
    make = parse_make_log(run_dir / "make.log")
    stage_metrics = _metadata_stage_metrics(metadata)
    stage_logs: dict[str, Any] = {}
    for log_path in sorted(run_dir.glob("[0-9]_*[A-Za-z].log")):
        parsed = parse_stage_log(log_path)
        stage = _stage_name_from_log(log_path)
        stage_logs[stage] = parsed
        metrics = stage_metrics.setdefault(stage, {})
        if "elapsed_seconds" not in metrics or stage == "detailedroute":
            if parsed.get("elapsed_seconds") is not None:
                metrics["elapsed_seconds"] = float(parsed["elapsed_seconds"])
        if "cpu_total_seconds" not in metrics or stage == "detailedroute":
            if parsed.get("cpu_total_seconds") is not None:
                metrics["cpu_total_seconds"] = float(parsed["cpu_total_seconds"])
    for floor_stage, floor_data in make.get("stage_floor_seconds", {}).items():
        stage_metrics.setdefault(floor_stage, {})["floor_elapsed_seconds"] = float(floor_data["elapsed_seconds"])

    drt_log = stage_logs.get("detailedroute", {})
    cts_log = stage_logs.get("cts", {})
    grt_log = stage_logs.get("globalroute", {})
    drt_metadata = _metadata_drt_trajectory(metadata)
    drt_trajectory = drt_log.get("drt_violation_trajectory") or drt_metadata.get("drc_errors") or []
    cts_end = (cts_log.get("repair_timing_end") or {}) if isinstance(cts_log, dict) else {}
    grt_end = (grt_log.get("repair_timing_end") or {}) if isinstance(grt_log, dict) else {}
    hook_counts = post_cts_hook.get("counts", _empty_post_cts_hook_counts())
    stage_cpu_total = sum(
        value
        for metrics in stage_metrics.values()
        for value in [_maybe_number(metrics.get("cpu_total_seconds"))]
        if value is not None
    )
    stage_wall_total = sum(
        value
        for metrics in stage_metrics.values()
        for value in [_maybe_number(metrics.get("elapsed_seconds"))]
        if value is not None
    )
    antenna_inserted_total = sum(drt_log.get("antenna_inserted_diodes", []) if isinstance(drt_log, dict) else []) + sum(
        grt_log.get("antenna_inserted_diodes", []) if isinstance(grt_log, dict) else []
    )
    if antenna_inserted_total == 0:
        antenna_inserted_total = int(
            (_maybe_number(metadata.get("globalroute__antenna_diodes_count")) or 0)
            + (_maybe_number(metadata.get("detailedroute__antenna_diodes_count")) or 0)
        )
    work_proxies = {
        "drt_optimization_iterations": len(drt_log.get("drt_iteration_labels", [])) if isinstance(drt_log, dict) else 0,
        "drt_violation_trajectory": drt_trajectory,
        "drt_final_violations": _last_number(drt_trajectory),
        "drt_max_violations": max(drt_trajectory) if drt_trajectory else None,
        "drt_guides": drt_log.get("drt_guides") or make.get("drt_guides"),
        "cts_repair_timing_rows": len(cts_log.get("repair_timing_rows", [])) if isinstance(cts_log, dict) else 0,
        "cts_repair_timing_resized": cts_end.get("resized_gates"),
        "cts_repair_timing_inserted_buffers": cts_end.get("inserted_buffers"),
        "cts_repair_timing_pin_swaps": cts_end.get("pin_swaps"),
        "cts_repair_timing_start": cts_log.get("repair_timing_start") if isinstance(cts_log, dict) else None,
        "cts_repair_timing_end": cts_end or None,
        "globalroute_repair_timing_rows": len(grt_log.get("repair_timing_rows", [])) if isinstance(grt_log, dict) else 0,
        "globalroute_repair_timing_resized": grt_end.get("resized_gates"),
        "globalroute_repair_timing_inserted_buffers": grt_end.get("inserted_buffers"),
        "globalroute_repair_timing_pin_swaps": grt_end.get("pin_swaps"),
        "globalroute_repair_timing_start": grt_log.get("repair_timing_start") if isinstance(grt_log, dict) else None,
        "globalroute_repair_timing_end": grt_end or None,
        "antenna_net_violations": drt_log.get("antenna_net_violations", []) if isinstance(drt_log, dict) else [],
        "antenna_pin_violations": drt_log.get("antenna_pin_violations", []) if isinstance(drt_log, dict) else [],
        "antenna_inserted_diodes_total": antenna_inserted_total,
        "post_cts_hook": post_cts_hook,
        "post_cts_estimate_parasitics_count": hook_counts.get("estimate_parasitics_placement", 0),
        "post_cts_detailed_placement_count": hook_counts.get("detailed_placement", 0),
        "post_cts_check_placement_count": hook_counts.get("check_placement_verbose", 0),
        "post_cts_report_wns_count": hook_counts.get("report_wns", 0) + hook_counts.get("report_wns_min", 0),
        "post_cts_report_wns_min_count": hook_counts.get("report_wns_min", 0),
        "post_cts_report_tns_count": hook_counts.get("report_tns", 0) + hook_counts.get("report_tns_min", 0),
        "post_cts_report_tns_min_count": hook_counts.get("report_tns_min", 0),
    }
    stage_5_2_route_floor_seconds = (make.get("stage_floor_seconds", {}).get("5_2_route") or {}).get(
        "elapsed_seconds"
    )
    raw_detailed_route_seconds = drt_log.get("raw_detailed_route_seconds") or make.get("raw_detailed_route_seconds")
    post_raw_detailed_route_floor_seconds = None
    if stage_5_2_route_floor_seconds is not None and raw_detailed_route_seconds is not None:
        post_raw_detailed_route_floor_seconds = float(stage_5_2_route_floor_seconds) - float(raw_detailed_route_seconds)

    numeric = {
        "make_elapsed_floor_seconds": make.get("make_elapsed_floor_seconds"),
        "metadata_total_elapsed_seconds": _maybe_number(metadata.get("total_elapsed_seconds")),
        "stage_wall_fractional_seconds_total": stage_wall_total,
        "stage_cpu_seconds_total": stage_cpu_total,
        "stage_4_1_cts_floor_seconds": (make.get("stage_floor_seconds", {}).get("4_1_cts") or {}).get("elapsed_seconds"),
        "stage_5_1_grt_floor_seconds": (make.get("stage_floor_seconds", {}).get("5_1_grt") or {}).get("elapsed_seconds"),
        "stage_5_2_route_floor_seconds": stage_5_2_route_floor_seconds,
        "raw_detailed_route_seconds": raw_detailed_route_seconds,
        "post_raw_detailed_route_floor_seconds": post_raw_detailed_route_floor_seconds,
        "drt_guides": work_proxies["drt_guides"],
        "drt_optimization_iterations": work_proxies["drt_optimization_iterations"],
        "drt_final_violations": work_proxies["drt_final_violations"],
        "drt_max_violations": work_proxies["drt_max_violations"],
        "cts_repair_timing_resized": work_proxies["cts_repair_timing_resized"],
        "cts_repair_timing_inserted_buffers": work_proxies["cts_repair_timing_inserted_buffers"],
        "cts_repair_timing_pin_swaps": work_proxies["cts_repair_timing_pin_swaps"],
        "globalroute_repair_timing_resized": work_proxies["globalroute_repair_timing_resized"],
        "globalroute_repair_timing_inserted_buffers": work_proxies["globalroute_repair_timing_inserted_buffers"],
        "globalroute_repair_timing_pin_swaps": work_proxies["globalroute_repair_timing_pin_swaps"],
        "antenna_inserted_diodes_total": work_proxies["antenna_inserted_diodes_total"],
        "post_cts_estimate_parasitics_count": work_proxies["post_cts_estimate_parasitics_count"],
        "post_cts_detailed_placement_count": work_proxies["post_cts_detailed_placement_count"],
        "post_cts_check_placement_count": work_proxies["post_cts_check_placement_count"],
        "post_cts_report_wns_count": work_proxies["post_cts_report_wns_count"],
        "post_cts_report_wns_min_count": work_proxies["post_cts_report_wns_min_count"],
        "post_cts_report_tns_count": work_proxies["post_cts_report_tns_count"],
        "post_cts_report_tns_min_count": work_proxies["post_cts_report_tns_min_count"],
    }
    return {
        "run": run_dir.name,
        "run_dir": str(run_dir),
        "variant": design.get("variant"),
        "repeat": design.get("repeat"),
        "run_index": design.get("run_index"),
        "platform": design.get("platform"),
        "design": design.get("name"),
        "threads": design.get("threads"),
        "make_vars": design.get("make_vars", []),
        "measurement_isolation": manifest.get("measurement_isolation"),
        "runtime": numeric,
        "stage_metrics": stage_metrics,
        "timing_trajectory": _metadata_timing_trajectory(metadata),
        "drt_trajectory": drt_metadata,
        "work_proxies": work_proxies,
        "qor": {key: metadata.get(key) for key in QOR_KEYS if key in metadata},
        "errors": make.get("errors", [])
        + [error for stage in stage_logs.values() for error in stage.get("errors", [])],
        "post_cts_hook_errors": post_cts_hook.get("errors", []),
    }


def _variant_summary(runs: list[dict[str, Any]]) -> dict[str, Any]:
    runtime: dict[str, Any] = {}
    for metric in COMPARE_METRICS:
        values = [
            value
            for run in runs
            for value in [_maybe_number((run.get("runtime") or {}).get(metric))]
            if value is not None
        ]
        runtime[metric] = _stats(values)
    qor: dict[str, Any] = {}
    for key in QOR_KEYS:
        values = [run.get("qor", {}).get(key) for run in runs if key in run.get("qor", {})]
        numeric = [_maybe_number(value) for value in values]
        numeric_values = [value for value in numeric if value is not None]
        qor[key] = {
            "values": values,
            "deterministic": bool(values) and len(set(json.dumps(value, sort_keys=True) for value in values)) == 1,
            "median": median(numeric_values) if numeric_values and len(numeric_values) == len(values) else None,
        }
    return {
        "runs": runs,
        "runtime": runtime,
        "qor": qor,
    }


def _compare_metric(
    baseline: dict[str, Any],
    variant: dict[str, Any],
    metric: str,
    *,
    k_sigma: float,
    floor_seconds: float,
    runtime_noise: dict[str, Any] | None = None,
) -> dict[str, Any]:
    base = baseline.get(metric, {})
    var = variant.get(metric, {})
    base_mean = base.get("mean")
    var_mean = var.get("mean")
    delta = None if base_mean is None or var_mean is None else var_mean - base_mean
    sigma_base = base.get("stdev")
    sigma_var = var.get("stdev")
    se = None
    if sigma_base is not None and sigma_var is not None and base.get("n", 0) and var.get("n", 0):
        se = math.sqrt((sigma_base**2 / base["n"]) + (sigma_var**2 / var["n"]))
    ci95_delta = 1.96 * se if se is not None else None
    noise_sigma = None
    noise_source = "archive_repeats"
    if runtime_noise and metric in runtime_noise:
        noise_sigma = runtime_noise[metric].get("stdev")
        noise_source = runtime_noise[metric].get("source", "baseline")
    threshold = None
    gate_verdict = "insufficient_noise_baseline"
    if delta is not None and noise_sigma is not None:
        floor = floor_seconds if metric == "make_elapsed_floor_seconds" else 0.0
        threshold = max(k_sigma * noise_sigma, floor)
        if abs(delta) > threshold:
            gate_verdict = "speedup" if delta < 0 else "regression"
        else:
            gate_verdict = "within_noise"
    return {
        "baseline": base,
        "variant": var,
        "delta": delta,
        "delta_percent": _safe_delta_percent(base_mean, var_mean),
        "standard_error_delta": se,
        "ci95_delta": ci95_delta,
        "gate": {
            "k_sigma": k_sigma,
            "floor_seconds": floor_seconds if metric == "make_elapsed_floor_seconds" else 0.0,
            "noise_sigma": noise_sigma,
            "noise_source": noise_source if noise_sigma is not None else None,
            "threshold_seconds": threshold,
            "verdict": gate_verdict,
        },
    }


def compare_variants(
    baseline_summary: dict[str, Any],
    variant_summary: dict[str, Any],
    *,
    k_sigma: float,
    floor_seconds: float,
    runtime_noise: dict[str, Any] | None = None,
) -> dict[str, Any]:
    runtime = {
        metric: _compare_metric(
            baseline_summary["runtime"],
            variant_summary["runtime"],
            metric,
            k_sigma=k_sigma,
            floor_seconds=floor_seconds,
            runtime_noise=runtime_noise,
        )
        for metric in COMPARE_METRICS
    }
    _apply_runtime_corroboration(runtime)
    qor = {}
    for key in QOR_KEYS:
        base = baseline_summary["qor"].get(key, {})
        var = variant_summary["qor"].get(key, {})
        base_med = base.get("median")
        var_med = var.get("median")
        qor[key] = {
            "baseline": base,
            "variant": var,
            "delta": None if base_med is None or var_med is None else var_med - base_med,
            "delta_percent": _safe_delta_percent(base_med, var_med),
        }
    return {"runtime": runtime, "qor": qor}


def _apply_runtime_corroboration(runtime: dict[str, Any]) -> None:
    wall_gate = ((runtime.get("make_elapsed_floor_seconds") or {}).get("gate") or {})
    verdict = wall_gate.get("verdict")
    if verdict not in {"speedup", "regression"}:
        return
    cpu_gate = ((runtime.get("stage_cpu_seconds_total") or {}).get("gate") or {})
    cpu_verdict = cpu_gate.get("verdict")
    if verdict == "speedup" and cpu_verdict == "regression":
        wall_gate["verdict"] = "wall_speedup_cpu_time_contradicts"
        wall_gate["corroboration"] = "stage CPU-time is a noise-gated regression"
        return
    if verdict == "regression" and cpu_verdict == "speedup":
        wall_gate["verdict"] = "wall_regression_cpu_time_contradicts"
        wall_gate["corroboration"] = "stage CPU-time is a noise-gated speedup"
        return
    work_metrics = (
        "drt_optimization_iterations",
        "drt_final_violations",
        "drt_max_violations",
        "cts_repair_timing_resized",
        "cts_repair_timing_inserted_buffers",
        "cts_repair_timing_pin_swaps",
        "globalroute_repair_timing_resized",
        "globalroute_repair_timing_inserted_buffers",
        "globalroute_repair_timing_pin_swaps",
        "antenna_inserted_diodes_total",
        "post_cts_estimate_parasitics_count",
        "post_cts_detailed_placement_count",
        "post_cts_check_placement_count",
        "post_cts_report_wns_count",
        "post_cts_report_tns_count",
    )
    deltas = [
        _maybe_number((runtime.get(metric) or {}).get("delta"))
        for metric in work_metrics
        if (runtime.get(metric) or {}).get("delta") is not None
    ]
    if verdict == "speedup" and not any(delta < 0 for delta in deltas):
        wall_gate["verdict"] = "wall_speedup_uncorroborated"
        wall_gate["corroboration"] = "no deterministic work-proxy decreased"
    elif verdict == "regression" and not any(delta > 0 for delta in deltas):
        wall_gate["verdict"] = "wall_regression_uncorroborated"
        wall_gate["corroboration"] = "no deterministic work-proxy increased"


def summarize_archive(
    archive_root: Path,
    *,
    k_sigma: float = 3.0,
    floor_seconds: float = 1.0,
    runtime_noise: dict[str, Any] | None = None,
) -> dict[str, Any]:
    run_dirs = [
        path
        for path in sorted(archive_root.iterdir(), key=_run_sort_key)
        if path.is_dir() and path.name.startswith("run_") and (path / "manifest.json").exists()
    ]
    if not run_dirs:
        raise ValueError(f"No run_* directories with manifest.json found under {archive_root}")
    runs = [summarize_run(run_dir) for run_dir in run_dirs]
    grouped: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
    for run in runs:
        grouped.setdefault(str(run.get("variant")), []).append(run)
    variant_summaries = {name: _variant_summary(items) for name, items in grouped.items()}
    baseline_name = next(iter(grouped))
    comparisons = []
    for name in list(grouped.keys())[1:]:
        comparisons.append(
            {
                "baseline_variant": baseline_name,
                "variant": name,
                **compare_variants(
                    variant_summaries[baseline_name],
                    variant_summaries[name],
                    k_sigma=k_sigma,
                    floor_seconds=floor_seconds,
                    runtime_noise=runtime_noise,
                ),
            }
        )
    first = runs[0]
    return {
        "archive_root": str(archive_root),
        "platform": first.get("platform"),
        "design": first.get("design"),
        "threads": first.get("threads"),
        "baseline_variant": baseline_name,
        "variants": variant_summaries,
        "comparisons": comparisons,
    }


def _load_noise(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    payload = _load_json(path)
    by_design = payload.get("runtime_noise_by_design")
    if isinstance(by_design, dict):
        return by_design
    return payload


def _noise_for_archive(noise: dict[str, Any] | None, archive: dict[str, Any]) -> dict[str, Any] | None:
    if not noise:
        return None
    design_key = f"{archive.get('platform')}/{archive.get('design')}"
    if design_key in noise and isinstance(noise[design_key], dict):
        return noise[design_key]
    return noise if any(metric in noise for metric in COMPARE_METRICS) else None


def _current_speedup_archives(root: Path, current_speedups: Path) -> list[Path]:
    payload = _load_json(current_speedups)
    archives: list[Path] = []
    seen: set[Path] = set()
    for row in payload.get("rows", []):
        archive_root = row.get("archive_root") if isinstance(row, dict) else None
        if not archive_root:
            continue
        path = Path(archive_root)
        if not path.is_absolute():
            path = root / path
        if path in seen or not path.exists():
            continue
        seen.add(path)
        archives.append(path)
    return archives


def build_summary(
    root: Path,
    archives: list[Path],
    *,
    current_speedups: Path | None = None,
    baseline_noise: Path | None = None,
    k_sigma: float = 3.0,
    floor_seconds: float = 1.0,
) -> dict[str, Any]:
    if current_speedups is not None:
        archives.extend(_current_speedup_archives(root, current_speedups))
    unique_archives: list[Path] = []
    seen: set[Path] = set()
    for archive in archives:
        path = archive if archive.is_absolute() else root / archive
        if path in seen:
            continue
        seen.add(path)
        unique_archives.append(path)
    noise = _load_noise(baseline_noise)
    archive_summaries = []
    skipped = []
    for archive in unique_archives:
        try:
            preliminary = summarize_archive(archive, k_sigma=k_sigma, floor_seconds=floor_seconds)
            archive_summaries.append(
                summarize_archive(
                    archive,
                    k_sigma=k_sigma,
                    floor_seconds=floor_seconds,
                    runtime_noise=_noise_for_archive(noise, preliminary),
                )
            )
        except Exception as exc:
            skipped.append({"archive_root": str(archive), "error": str(exc)})
    return {
        "schema": SCHEMA,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        "k_sigma": k_sigma,
        "floor_seconds": floor_seconds,
        "archives": archive_summaries,
        "skipped": skipped,
    }


def build_runtime_noise(summary: dict[str, Any]) -> dict[str, Any]:
    by_design: dict[str, dict[str, Any]] = {}
    for archive in summary.get("archives", []):
        design_key = f"{archive.get('platform')}/{archive.get('design')}"
        if design_key == "None/None":
            continue
        metric_values: dict[str, list[float]] = {metric: [] for metric in COMPARE_METRICS}
        for variant_summary in (archive.get("variants") or {}).values():
            for run in variant_summary.get("runs", []):
                runtime = run.get("runtime") or {}
                for metric in COMPARE_METRICS:
                    value = _maybe_number(runtime.get(metric))
                    if value is not None:
                        metric_values[metric].append(value)
        design_noise = by_design.setdefault(design_key, {})
        for metric, values in metric_values.items():
            if len(values) < 2:
                continue
            stats = _stats(values)
            design_noise[metric] = {
                "source": archive.get("archive_root"),
                "n": stats["n"],
                "mean": stats["mean"],
                "median": stats["median"],
                "stdev": stats["stdev"],
                "min": stats["min"],
                "max": stats["max"],
            }
    return {
        "schema": "gpu-boyd.l2.runtime-noise.v0",
        "generated_at_utc": summary.get("generated_at_utc"),
        "runtime_noise_by_design": by_design,
    }


def write_markdown(summary: dict[str, Any], path: Path) -> None:
    lines = [
        "# L2 Measurement Summary",
        "",
        f"Generated: `{summary.get('generated_at_utc')}`",
        "",
        "| Archive | Variant | full wall delta | gate | CPU delta | DRT iters delta | DRT final viol delta | DRC |",
        "|---|---|---:|---|---:|---:|---:|---:|",
    ]
    for archive in summary.get("archives", []):
        for comparison in archive.get("comparisons", []):
            runtime = comparison.get("runtime", {})
            wall = runtime.get("make_elapsed_floor_seconds", {})
            cpu = runtime.get("stage_cpu_seconds_total", {})
            drt_iter = runtime.get("drt_optimization_iterations", {})
            drt_viol = runtime.get("drt_final_violations", {})
            drc = (comparison.get("qor", {}).get("detailedroute__route__drc_errors", {}) or {}).get("variant", {}).get(
                "median"
            )
            lines.append(
                "| {archive} | {variant} | {wall} | {gate} | {cpu} | {iters} | {viol} | {drc} |".format(
                    archive=archive.get("archive_root"),
                    variant=comparison.get("variant"),
                    wall=_fmt_delta(wall),
                    gate=(wall.get("gate") or {}).get("verdict"),
                    cpu=_fmt_delta(cpu),
                    iters=_fmt_delta(drt_iter),
                    viol=_fmt_delta(drt_viol),
                    drc="" if drc is None else drc,
                )
            )
    if summary.get("skipped"):
        lines.extend(["", "## Skipped", ""])
        for item in summary["skipped"]:
            lines.append(f"- `{item.get('archive_root')}`: {item.get('error')}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _fmt_delta(item: dict[str, Any]) -> str:
    delta = item.get("delta")
    ci = item.get("ci95_delta")
    if delta is None:
        return ""
    if ci is None:
        return f"{delta:.3g}"
    return f"{delta:.3g} +/- {ci:.3g}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--archive", type=Path, action="append", default=[])
    parser.add_argument("--current-speedups", type=Path)
    parser.add_argument("--baseline-noise", type=Path)
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--md-out", type=Path)
    parser.add_argument("--noise-json-out", type=Path)
    parser.add_argument("--k-sigma", type=float, default=3.0)
    parser.add_argument("--floor-seconds", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    summary = build_summary(
        root,
        list(args.archive),
        current_speedups=args.current_speedups,
        baseline_noise=args.baseline_noise,
        k_sigma=args.k_sigma,
        floor_seconds=args.floor_seconds,
    )
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        write_markdown(summary, args.md_out)
    if args.noise_json_out:
        args.noise_json_out.parent.mkdir(parents=True, exist_ok=True)
        args.noise_json_out.write_text(
            json.dumps(build_runtime_noise(summary), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
