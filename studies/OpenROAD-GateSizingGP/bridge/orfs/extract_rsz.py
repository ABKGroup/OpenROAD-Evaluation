#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shlex
import statistics
import sys
import time
from typing import Any, Iterable

BRIDGE_DIR = Path(__file__).resolve().parents[1]
if str(BRIDGE_DIR) not in sys.path:
    sys.path.insert(0, str(BRIDGE_DIR))

from orfs.common import openroad_shas, write_json


DEFAULT_FIELDS = "slew cap input_pins net fanout"


TRANSITION_BY_RISING = {True: "rise", False: "fall"}


def load_report_checks(path: str | Path) -> dict[str, Any]:
    text = Path(path).read_text().strip()
    if not text:
        raise ValueError(f"{path} is empty")
    first_json = text.find("{")
    if first_json > 0:
        text = text[first_json:]
    return json.loads(text)


def extract_operating_points(report: dict[str, Any], path_keys: Iterable[str] = ("source_path",)) -> list[dict[str, Any]]:
    """Reduce report_checks JSON paths to same-instance cell-arc operating points.

    OpenSTA's JSON path report lists timing points in traversal order. A combinational cell arc
    appears as two adjacent entries with the same instance and cell. The output entry carries
    the driver's effective load capacitance when the report was emitted with capacitance fields.
    """

    points: list[dict[str, Any]] = []
    checks = report.get("checks", [])
    if not isinstance(checks, list):
        return points
    for check_index, check in enumerate(checks):
        if not isinstance(check, dict):
            continue
        for path_key in path_keys:
            entries = check.get(path_key, [])
            if not isinstance(entries, list):
                continue
            for entry_index in range(len(entries) - 1):
                src = entries[entry_index]
                dst = entries[entry_index + 1]
                if not isinstance(src, dict) or not isinstance(dst, dict):
                    continue
                if not _same_cell_arc(src, dst):
                    continue
                input_slew = _optional_float(src.get("slew"))
                output_slew = _optional_float(dst.get("slew"))
                load_cap = _optional_float(dst.get("capacitance"))
                src_arrival = _optional_float(src.get("arrival"))
                dst_arrival = _optional_float(dst.get("arrival"))
                if input_slew is None or output_slew is None or load_cap is None:
                    continue
                arc_delay = None
                if src_arrival is not None and dst_arrival is not None:
                    arc_delay = dst_arrival - src_arrival
                successor_net_delay = None
                successor = entries[entry_index + 2] if entry_index + 2 < len(entries) else None
                if isinstance(successor, dict) and successor.get("net") == dst.get("net"):
                    successor_arrival = _optional_float(successor.get("arrival"))
                    if successor_arrival is not None and dst_arrival is not None:
                        successor_net_delay = max(0.0, successor_arrival - dst_arrival)
                point = {
                    "check_index": check_index,
                    "path_key": path_key,
                    "path_type": check.get("path_type"),
                    "path_group": check.get("path_group"),
                    "endpoint": check.get("endpoint"),
                    "slack": _optional_float(check.get("slack")),
                    "entry_index": entry_index,
                    "instance": dst.get("instance"),
                    "cell": dst.get("cell"),
                    "from_pin": _leaf_pin_name(str(src.get("pin", ""))),
                    "to_pin": _leaf_pin_name(str(dst.get("pin", ""))),
                    "input_slew": input_slew,
                    "load_capacitance": load_cap,
                    "output_slew": output_slew,
                    "arc_delay": arc_delay,
                    "input_arrival": src_arrival,
                    "output_arrival": dst_arrival,
                }
                if successor_net_delay is not None:
                    point.update(
                        {
                            "successor_net_delay": successor_net_delay,
                            "successor_instance": successor.get("instance"),
                            "successor_cell": successor.get("cell"),
                            "successor_pin": _leaf_pin_name(str(successor.get("pin", ""))),
                            "successor_entry_index": entry_index + 2,
                        }
                    )
                points.append(point)
    return points


def extract_timing_path_operating_points(
    paths: Iterable[Any],
    design: Any,
    path_type: str = "max",
) -> list[dict[str, Any]]:
    """Reduce openroad.Timing paths to transition-aware data-path cell arcs.

    openroad.Timing includes launch clock propagation before the source register. For a
    reg-to-reg path, start collecting after the launch sequential arc and skip that sequential
    arc itself. For primary-input paths, collect from the start.
    """

    points: list[dict[str, Any]] = []
    for path_index, path in enumerate(paths):
        arcs = list(getattr(path, "arcs", []))
        has_launch_sequential_arc = any(_is_same_instance_sequential_arc(design, arc) for arc in arcs)
        data_active = not has_launch_sequential_arc
        for arc_index, arc in enumerate(arcs):
            master = getattr(arc, "master", None)
            from_iterm = getattr(arc, "from_iterm", None)
            to_iterm = getattr(arc, "to_iterm", None)
            if master is None or from_iterm is None or to_iterm is None:
                continue
            from_inst = _iterm_inst(from_iterm)
            to_inst = _iterm_inst(to_iterm)
            if from_inst is None or to_inst is None or _db_name(from_inst) != _db_name(to_inst):
                continue
            if _is_sequential_master(design, master):
                data_active = True
                continue
            if not data_active:
                continue
            prev_slew = _previous_pin_slew(arcs, arc_index, from_iterm)
            output_slew = _optional_float(getattr(arc, "slew", None))
            load_cap = _optional_float(getattr(arc, "load", None))
            arc_delay = _optional_float(getattr(arc, "delay", None))
            if prev_slew is None or output_slew is None or load_cap is None or load_cap <= 0.0:
                continue
            point = {
                "check_index": path_index,
                "path_key": "timing_paths",
                "point_source": "openroad.Timing.getTimingPaths",
                "path_type": path_type,
                "path_group": getattr(path, "path_group", None),
                "endpoint": _pin_name(getattr(path, "end_iterm", None), getattr(path, "end_bterm", None)),
                "slack": _optional_float(getattr(path, "slack", None)),
                "entry_index": arc_index,
                "instance": _db_name(to_inst),
                "cell": _db_name(master),
                "from_pin": _mterm_name(from_iterm),
                "to_pin": _mterm_name(to_iterm),
                "transition": TRANSITION_BY_RISING.get(bool(getattr(arc, "is_rising", False))),
                "input_slew": prev_slew,
                "load_capacitance": load_cap,
                "output_slew": output_slew,
                "arc_delay": arc_delay,
            }
            successor_net = _successor_net_arc(arcs, arc_index, to_iterm)
            if successor_net is not None:
                successor_delay = _optional_float(getattr(successor_net, "delay", None))
                if successor_delay is not None and successor_delay >= 0.0:
                    successor_iterm = getattr(successor_net, "to_iterm", None)
                    successor_inst = _iterm_inst(successor_iterm)
                    point.update(
                        {
                            "successor_net_delay": successor_delay,
                            "successor_instance": _db_name(successor_inst),
                            "successor_pin": _mterm_name(successor_iterm),
                            "successor_entry_index": arc_index + 1,
                        }
                    )
            points.append(point)
    return points


def summarize_operating_points(points: list[dict[str, Any]]) -> dict[str, Any]:
    by_cell: dict[str, int] = {}
    by_arc: dict[str, int] = {}
    by_transition: dict[str, int] = {}
    for point in points:
        cell = str(point.get("cell"))
        arc = f"{cell}/{point.get('from_pin')}->{point.get('to_pin')}"
        by_cell[cell] = by_cell.get(cell, 0) + 1
        by_arc[arc] = by_arc.get(arc, 0) + 1
        transition = point.get("transition")
        if transition:
            by_transition[str(transition)] = by_transition.get(str(transition), 0) + 1
    return {
        "point_count": len(points),
        "input_slew": _numeric_summary(point.get("input_slew") for point in points),
        "load_capacitance": _numeric_summary(point.get("load_capacitance") for point in points),
        "output_slew": _numeric_summary(point.get("output_slew") for point in points),
        "arc_delay": _numeric_summary(point.get("arc_delay") for point in points),
        "successor_net_delay": _numeric_summary(point.get("successor_net_delay") for point in points),
        "transition_counts": dict(sorted(by_transition.items())),
        "top_cells": _top_counts(by_cell),
        "top_arcs": _top_counts(by_arc),
    }


def summarize_liberty_coverage(points: list[dict[str, Any]], liberty_paths: Iterable[str | Path]) -> dict[str, Any]:
    from solvers.liberty import extract_library_units, extract_nldm_tables, parse_liberty_file

    tables_by_arc: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    liberty_list = [Path(path) for path in liberty_paths]
    parsed_library_count = 0
    table_count = 0
    for liberty_path in liberty_list:
        root = parse_liberty_file(liberty_path)
        units_by_library = extract_library_units(root)
        parsed_library_count += len(units_by_library)
        for table in extract_nldm_tables(root):
            if not _is_slew_cap_table(table):
                continue
            units = units_by_library.get(table.library)
            if units is None or units.time_unit_seconds is None or units.capacitance_unit_farads is None:
                continue
            key = (table.cell, table.related_pin or "", table.pin)
            tables_by_arc.setdefault(key, []).append(
                {
                    "table_id": table.table_id,
                    "table_kind": table.table_kind,
                    "index_1_min": float(table.index_1[0]),
                    "index_1_max": float(table.index_1[-1]),
                    "index_2_min": float(table.index_2[0]),
                    "index_2_max": float(table.index_2[-1]),
                    "time_unit_seconds": units.time_unit_seconds,
                    "capacitance_unit_farads": units.capacitance_unit_farads,
                }
            )
            table_count += 1

    matched_points = 0
    in_range_points = 0
    total_table_matches = 0
    table_match_counts: list[int] = []
    slew_lib_values: list[float] = []
    cap_lib_values: list[float] = []
    log_axis_distances: list[float] = []
    table_kind_counts: dict[str, int] = {}
    unmatched_examples: list[dict[str, Any]] = []
    out_of_range_examples: list[dict[str, Any]] = []
    for point in points:
        key = (str(point.get("cell")), str(point.get("from_pin")), str(point.get("to_pin")))
        matches = tables_by_arc.get(key, [])
        if not matches:
            if len(unmatched_examples) < 20:
                unmatched_examples.append({"cell": key[0], "from_pin": key[1], "to_pin": key[2]})
            continue
        matched_points += 1
        total_table_matches += len(matches)
        table_match_counts.append(len(matches))
        input_slew = _optional_float(point.get("input_slew"))
        load_cap = _optional_float(point.get("load_capacitance"))
        point_in_range = False
        first_converted = False
        for table in matches:
            table_kind_counts[table["table_kind"]] = table_kind_counts.get(table["table_kind"], 0) + 1
            if input_slew is None or load_cap is None:
                continue
            slew_lib = input_slew / table["time_unit_seconds"]
            cap_lib = load_cap / table["capacitance_unit_farads"]
            if not first_converted:
                slew_lib_values.append(slew_lib)
                cap_lib_values.append(cap_lib)
                first_converted = True
            inside = (
                table["index_1_min"] <= slew_lib <= table["index_1_max"]
                and table["index_2_min"] <= cap_lib <= table["index_2_max"]
            )
            point_in_range = point_in_range or inside
            log_axis_distances.append(
                max(
                    _log_range_distance(slew_lib, table["index_1_min"], table["index_1_max"]),
                    _log_range_distance(cap_lib, table["index_2_min"], table["index_2_max"]),
                )
            )
            if not inside and len(out_of_range_examples) < 20:
                out_of_range_examples.append(
                    {
                        "cell": key[0],
                        "from_pin": key[1],
                        "to_pin": key[2],
                        "table_id": table["table_id"],
                        "input_slew_library_units": slew_lib,
                        "load_capacitance_library_units": cap_lib,
                        "index_1_range": [table["index_1_min"], table["index_1_max"]],
                        "index_2_range": [table["index_2_min"], table["index_2_max"]],
                    }
                )
        if point_in_range:
            in_range_points += 1

    return {
        "liberty_files": [str(path) for path in liberty_list],
        "library_count": parsed_library_count,
        "slew_cap_table_count": table_count,
        "arc_key_count": len(tables_by_arc),
        "point_count": len(points),
        "matched_point_count": matched_points,
        "unmatched_point_count": len(points) - matched_points,
        "in_axis_range_point_count": in_range_points,
        "out_of_axis_range_point_count": matched_points - in_range_points,
        "table_match_count_total": total_table_matches,
        "table_matches_per_point": _numeric_summary(table_match_counts),
        "input_slew_library_units": _numeric_summary(slew_lib_values),
        "load_capacitance_library_units": _numeric_summary(cap_lib_values),
        "log_axis_range_distance": _numeric_summary(log_axis_distances),
        "table_kind_counts": dict(sorted(table_kind_counts.items())),
        "unmatched_examples": unmatched_examples,
        "out_of_range_examples": out_of_range_examples,
    }


def collect_cell_master_metadata(design: Any) -> dict[str, Any]:
    block = design.getBlock()
    if block is None:
        return {"cell_count": 0, "cells": {}}
    db = block.getDataBase()
    cells: dict[str, dict[str, Any]] = {}
    try:
        libs = list(db.getLibs())
    except Exception:
        libs = []
    for lib in libs:
        try:
            masters = list(lib.getMasters())
        except Exception:
            continue
        for master in masters:
            name = _db_name(master)
            if not name:
                continue
            cells[name] = _master_metadata(master)
    return {"cell_count": len(cells), "cells": cells}


def summarize_checks(report: dict[str, Any]) -> dict[str, Any]:
    checks = report.get("checks", [])
    if not isinstance(checks, list):
        return {"check_count": 0}
    slacks = [_optional_float(check.get("slack")) for check in checks if isinstance(check, dict)]
    path_lengths = [
        len(check.get("source_path", []))
        for check in checks
        if isinstance(check, dict) and isinstance(check.get("source_path", []), list)
    ]
    return {
        "check_count": len(checks),
        "slack": _numeric_summary(slacks),
        "source_path_length": _numeric_summary(path_lengths),
    }


def _is_slew_cap_table(table: Any) -> bool:
    return table.axis_1_variable == "input_net_transition" and table.axis_2_variable in {
        "total_output_net_capacitance",
        "related_out_total_output_net_capacitance",
    }


def _log_range_distance(value: float, lo: float, hi: float) -> float:
    if value <= 0 or lo <= 0 or hi <= 0:
        return float("inf")
    if lo <= value <= hi:
        return 0.0
    if value < lo:
        return math.log(lo / value)
    return math.log(value / hi)


def _same_cell_arc(src: dict[str, Any], dst: dict[str, Any]) -> bool:
    return (
        src.get("instance")
        and src.get("instance") == dst.get("instance")
        and src.get("cell")
        and src.get("cell") == dst.get("cell")
        and src.get("pin") != dst.get("pin")
    )


def _db_name(obj: Any) -> str | None:
    if obj is None:
        return None
    for name in ("getName", "getConstName"):
        try:
            return str(getattr(obj, name)())
        except Exception:
            continue
    return None


def _master_metadata(master: Any) -> dict[str, Any]:
    return {
        "site_name": _master_site_name(master),
        "width_dbu": _optional_int_from_call(master, "getWidth"),
        "height_dbu": _optional_int_from_call(master, "getHeight"),
        "is_core": _optional_bool_from_call(master, "isCore"),
        "type": _master_type_name(master),
    }


def _master_site_name(master: Any) -> str | None:
    try:
        site = master.getSite()
    except Exception:
        return None
    return _db_name(site)


def _master_type_name(master: Any) -> str | None:
    try:
        master_type = master.getType()
    except Exception:
        return None
    name = _db_name(master_type)
    if name is not None:
        return name
    return str(master_type)


def _optional_int_from_call(obj: Any, method: str) -> int | None:
    try:
        return int(getattr(obj, method)())
    except Exception:
        return None


def _optional_bool_from_call(obj: Any, method: str) -> bool | None:
    try:
        return bool(getattr(obj, method)())
    except Exception:
        return None


def _iterm_inst(iterm: Any) -> Any | None:
    try:
        return iterm.getInst()
    except Exception:
        return None


def _mterm_name(iterm: Any) -> str | None:
    try:
        return str(iterm.getMTerm().getName())
    except Exception:
        name = _db_name(iterm)
        return _leaf_pin_name(name or "") if name else None


def _pin_name(iterm: Any, bterm: Any) -> str | None:
    if iterm is not None:
        return _db_name(iterm)
    if bterm is not None:
        return _db_name(bterm)
    return None


def _is_sequential_master(design: Any, master: Any) -> bool:
    try:
        return bool(design.isSequential(master))
    except Exception:
        return False


def _is_same_instance_sequential_arc(design: Any, arc: Any) -> bool:
    master = getattr(arc, "master", None)
    from_iterm = getattr(arc, "from_iterm", None)
    to_iterm = getattr(arc, "to_iterm", None)
    if master is None or from_iterm is None or to_iterm is None or not _is_sequential_master(design, master):
        return False
    from_inst = _iterm_inst(from_iterm)
    to_inst = _iterm_inst(to_iterm)
    return from_inst is not None and to_inst is not None and _db_name(from_inst) == _db_name(to_inst)


def _same_iterm(lhs: Any, rhs: Any) -> bool:
    return lhs is not None and rhs is not None and _db_name(lhs) == _db_name(rhs)


def _previous_pin_slew(arcs: list[Any], arc_index: int, from_iterm: Any) -> float | None:
    if arc_index <= 0:
        return None
    prev_arc = arcs[arc_index - 1]
    if _same_iterm(getattr(prev_arc, "to_iterm", None), from_iterm):
        return _optional_float(getattr(prev_arc, "slew", None))
    for idx in range(arc_index - 1, -1, -1):
        prev_arc = arcs[idx]
        if _same_iterm(getattr(prev_arc, "to_iterm", None), from_iterm):
            return _optional_float(getattr(prev_arc, "slew", None))
    return None


def _successor_net_arc(arcs: list[Any], arc_index: int, to_iterm: Any) -> Any | None:
    if arc_index + 1 >= len(arcs):
        return None
    next_arc = arcs[arc_index + 1]
    if not _same_iterm(getattr(next_arc, "from_iterm", None), to_iterm):
        return None
    next_to_iterm = getattr(next_arc, "to_iterm", None)
    if next_to_iterm is None:
        return None
    from_inst = _iterm_inst(to_iterm)
    to_inst = _iterm_inst(next_to_iterm)
    if from_inst is None or to_inst is None:
        return None
    if _db_name(from_inst) == _db_name(to_inst):
        return None
    return next_arc


def _leaf_pin_name(pin_path: str) -> str:
    if "/" not in pin_path:
        return pin_path
    return pin_path.rsplit("/", 1)[-1]


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _numeric_summary(values: Iterable[Any]) -> dict[str, Any]:
    nums = [float(value) for value in values if value is not None]
    if not nums:
        return {"count": 0}
    nums.sort()
    return {
        "count": len(nums),
        "min": nums[0],
        "median": statistics.median(nums),
        "p95": _percentile(nums, 95.0),
        "max": nums[-1],
    }


def _percentile(sorted_values: list[float], percentile: float) -> float:
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (len(sorted_values) - 1) * percentile / 100.0
    lo = int(rank)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = rank - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def _top_counts(counts: dict[str, int], limit: int = 20) -> list[dict[str, Any]]:
    return [
        {"name": name, "count": count}
        for name, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:limit]
    ]


def _env_default(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def _env_list(name: str) -> list[str]:
    value = os.environ.get(name)
    return [] if value in (None, "") else shlex.split(value)


def _flow_liberty_files() -> list[str]:
    corners = _env_list("CORNERS")
    if corners:
        paths: list[str] = []
        for corner in corners:
            paths.extend(_env_list(f"{corner.upper()}_LIB_FILES"))
        return paths
    return _env_list("LIB_FILES")


def _default_output_path(filename: str) -> Path:
    reports_dir = os.environ.get("REPORTS_DIR")
    if reports_dir:
        return Path(reports_dir) / filename
    return Path(filename)


def _tcl_word(value: str | Path) -> str:
    text = str(value)
    return "{" + text.replace("\\", "\\\\").replace("}", "\\}") + "}"


def _run_tcl(design: Any, command: str) -> str:
    result = design.evalTclString(command)
    return "" if result is None else str(result)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract M3 rsz timing operating points from OpenSTA paths.")
    parser.add_argument("--odb", default=_env_default("GPU_BOYD_RSZ_ODB", "4_cts.odb"))
    parser.add_argument("--sdc", default=_env_default("GPU_BOYD_RSZ_SDC", "4_cts.sdc"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(_env_default("GPU_BOYD_RSZ_OUT", str(_default_output_path("gpu_boyd_rsz_operating_points.json")))),
    )
    parser.add_argument(
        "--report-checks-out",
        type=Path,
        default=Path(
            _env_default("GPU_BOYD_RSZ_REPORT_CHECKS_OUT", str(_default_output_path("gpu_boyd_rsz_report_checks.json")))
        ),
    )
    parser.add_argument("--path-delay", choices=["min", "max", "min_max"], default=_env_default("GPU_BOYD_RSZ_PATH_DELAY", "max"))
    parser.add_argument("--endpoint-count", type=int, default=int(_env_default("GPU_BOYD_RSZ_ENDPOINT_COUNT", "20")))
    parser.add_argument(
        "--point-source",
        choices=["report_checks", "timing_paths"],
        default=_env_default("GPU_BOYD_RSZ_POINT_SOURCE", "report_checks"),
    )
    parser.add_argument("--fields", default=_env_default("GPU_BOYD_RSZ_FIELDS", DEFAULT_FIELDS))
    parser.add_argument(
        "--parasitics",
        choices=["none", "placement", "global_routing"],
        default=_env_default("GPU_BOYD_RSZ_PARASITICS", "placement"),
    )
    parser.add_argument(
        "--propagated-clocks",
        action=argparse.BooleanOptionalAction,
        default=_env_default("GPU_BOYD_RSZ_PROPAGATED_CLOCKS", "1") not in {"0", "false", "False"},
    )
    parser.add_argument(
        "--unique-paths-to-endpoint",
        action=argparse.BooleanOptionalAction,
        default=_env_default("GPU_BOYD_RSZ_UNIQUE_PATHS_TO_ENDPOINT", "1") not in {"0", "false", "False"},
    )
    parser.add_argument(
        "--annotate-liberty",
        action=argparse.BooleanOptionalAction,
        default=_env_default("GPU_BOYD_RSZ_ANNOTATE_LIBERTY", "1") not in {"0", "false", "False"},
    )
    parser.add_argument("--liberty-files", default=_env_default("GPU_BOYD_RSZ_LIBERTY_FILES", ""))
    return parser


def _timing_path_delay_enum(openroad: Any, path_delay: str) -> Any:
    if path_delay == "max":
        return openroad.Timing.Max
    if path_delay == "min":
        return openroad.Timing.Min
    raise ValueError("timing_paths point source supports path_delay min or max, not min_max")


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    import openroad

    start = time.perf_counter()
    tech = openroad.Tech()
    design = openroad.Design(tech)
    scripts_dir = Path(os.environ["SCRIPTS_DIR"])
    results_dir = Path(os.environ["RESULTS_DIR"])

    _run_tcl(design, f"source {_tcl_word(scripts_dir / 'load.tcl')}")
    _run_tcl(design, f"load_design {_tcl_word(args.odb)} {_tcl_word(args.sdc)}")
    if args.propagated_clocks:
        _run_tcl(design, "set_propagated_clock [all_clocks]")
    if args.parasitics != "none":
        _run_tcl(design, f"estimate_parasitics -{args.parasitics}")

    args.report_checks_out.parent.mkdir(parents=True, exist_ok=True)
    report_cmd = [
        "report_checks",
        "-path_delay",
        args.path_delay,
        "-format",
        "json",
        "-fields",
        _tcl_word(args.fields),
        "-endpoint_path_count",
        str(args.endpoint_count),
    ]
    if args.unique_paths_to_endpoint:
        report_cmd.append("-unique_paths_to_endpoint")
    report_cmd.extend([">", _tcl_word(args.report_checks_out.resolve())])
    _run_tcl(design, " ".join(report_cmd))

    report = load_report_checks(args.report_checks_out)
    if args.point_source == "timing_paths":
        import openroad

        timing = openroad.Timing(design)
        timing_paths = list(
            timing.getTimingPaths(
                _timing_path_delay_enum(openroad, args.path_delay),
                args.endpoint_count,
                1.0e30,
            )
        )
        points = extract_timing_path_operating_points(timing_paths, design, path_type=args.path_delay)
        timing_path_summary = {
            "path_count": len(timing_paths),
            "arc_count": _numeric_summary(len(list(getattr(path, "arcs", []))) for path in timing_paths),
            "slack": _numeric_summary(getattr(path, "slack", None) for path in timing_paths),
            "logic_depth": _numeric_summary(getattr(path, "logic_depth", None) for path in timing_paths),
        }
    else:
        points = extract_operating_points(report)
        timing_path_summary = None
    liberty_files = shlex.split(args.liberty_files) if args.liberty_files else _flow_liberty_files()
    liberty_coverage = None
    if args.annotate_liberty and liberty_files:
        liberty_coverage = summarize_liberty_coverage(points, liberty_files)
    elapsed = time.perf_counter() - start

    block = design.getBlock()
    inst_count = len(list(block.getInsts())) if block is not None else 0
    payload = {
        "schema": "gpu-boyd.rsz.operating-points.v1",
        "design": {
            "platform": os.environ.get("PLATFORM"),
            "design_name": os.environ.get("DESIGN_NAME"),
            "design_nickname": os.environ.get("DESIGN_NICKNAME"),
            "flow_variant": os.environ.get("FLOW_VARIANT"),
            "results_dir": str(results_dir),
            "odb": str((results_dir / args.odb).resolve()) if not Path(args.odb).is_absolute() else str(Path(args.odb).resolve()),
            "sdc": str((results_dir / args.sdc).resolve()) if not Path(args.sdc).is_absolute() else str(Path(args.sdc).resolve()),
            "instance_count": inst_count,
        },
        "report_checks": {
            "path": str(args.report_checks_out.resolve()),
            "path_delay": args.path_delay,
            "endpoint_count": args.endpoint_count,
            "fields": args.fields.split(),
            "unique_paths_to_endpoint": args.unique_paths_to_endpoint,
            "summary": summarize_checks(report),
        },
        "point_source": args.point_source,
        "timing_paths": {
            "summary": timing_path_summary,
        },
        "timing_context": {
            "parasitics": args.parasitics,
            "propagated_clocks": args.propagated_clocks,
        },
        "operating_points": {
            "summary": summarize_operating_points(points),
            "points": points,
        },
        "liberty_coverage": liberty_coverage,
        "openroad_cell_masters": collect_cell_master_metadata(design),
        "elapsed_seconds": elapsed,
        "git": openroad_shas(),
    }
    write_json(args.out, payload)
    print(json.dumps({"out": str(args.out), "point_count": len(points), "elapsed_seconds": elapsed}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
