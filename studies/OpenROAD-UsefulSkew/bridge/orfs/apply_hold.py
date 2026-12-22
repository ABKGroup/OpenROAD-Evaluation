#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Iterable

import numpy as np

BRIDGE_DIR = Path(__file__).resolve().parents[1]
if str(BRIDGE_DIR) not in sys.path:
    sys.path.insert(0, str(BRIDGE_DIR))

from orfs.common import load_design_from_odb, openroad_shas, write_json


APPLY_SCHEMA = "gpu-boyd.m4.hold-apply.v0"
LP_SOLUTION_SCHEMA = "gpu-boyd.lp.solution.v1"
TIME_UNIT_SECONDS = 1.0e-12


@dataclass(frozen=True)
class HoldEco:
    candidate_index: int
    key: str
    instance: str
    pin: str | None
    delay_ps: float
    buffer_count: int
    load_pins: tuple[str, ...]
    source_path_count: int


def load_solution_x(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as data:
        schema = str(data["schema"])
        if schema != LP_SOLUTION_SCHEMA:
            raise ValueError(f"Unsupported solution schema {schema!r}")
        success = bool(np.asarray(data["success"]).item())
        if not success:
            raise ValueError(f"Solution {path} is not successful")
        return np.asarray(data["x"], dtype=float)


def load_l1_solution_x(path: Path, *, backend: str) -> np.ndarray:
    payload = json.loads(path.read_text(encoding="utf-8"))
    matches = [
        row
        for row in payload.get("raw_results", [])
        if row.get("backend") == backend and row.get("success") and not row.get("warmup")
    ]
    if not matches:
        raise ValueError(f"No successful non-warmup {backend!r} solution found in {path}")
    x = matches[0].get("x")
    if x is None:
        raise ValueError(f"{path} does not include solution vectors; rerun L1 with --include-solution")
    return np.asarray(x, dtype=float)


def load_operating_points(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_hold_ecos(
    problem: Any,
    x: np.ndarray,
    min_payload: dict[str, Any],
    *,
    hold_margin_ps: float | None,
    buffer_delay_ps: float,
    min_selected_delay_ps: float,
    max_buffers_per_candidate: int,
    max_total_buffers: int | None = None,
) -> tuple[list[HoldEco], dict[str, Any]]:
    if x.shape[0] < problem.n_vars:
        raise ValueError(f"Solution length {x.shape[0]} is shorter than problem variable count {problem.n_vars}")
    if buffer_delay_ps <= 0.0:
        raise ValueError("buffer_delay_ps must be positive")
    if max_buffers_per_candidate <= 0:
        raise ValueError("max_buffers_per_candidate must be positive")
    if hold_margin_ps is None:
        hold_margin_ps = float(problem.metadata.get("parameters", {}).get("hold_margin_ps", 0.0))

    candidate_rows = problem.metadata.get("candidates", [])
    load_pins_by_key, source_counts_by_key = _successor_loads_by_candidate(min_payload, hold_margin_ps=hold_margin_ps)
    ecos: list[HoldEco] = []
    rejected: dict[str, int] = {}
    total_buffers = 0
    for row in sorted(candidate_rows, key=lambda item: int(item["index"])):
        index = int(row["index"])
        delay_ps = float(x[index])
        if not math.isfinite(delay_ps) or delay_ps < min_selected_delay_ps:
            _count(rejected, "below_delay_threshold")
            continue
        key = str(row["key"])
        load_pins = tuple(sorted(load_pins_by_key.get(key, ())))
        if not load_pins:
            _count(rejected, "no_sampled_successor_load")
            continue
        count = max(1, int(math.ceil(delay_ps / buffer_delay_ps)))
        count = min(count, max_buffers_per_candidate)
        if max_total_buffers is not None and total_buffers + count > max_total_buffers:
            _count(rejected, "max_total_buffers")
            continue
        total_buffers += count
        ecos.append(
            HoldEco(
                candidate_index=index,
                key=key,
                instance=str(row["instance"]),
                pin=row.get("pin"),
                delay_ps=delay_ps,
                buffer_count=count,
                load_pins=load_pins,
                source_path_count=source_counts_by_key.get(key, 0),
            )
        )
    summary = {
        "selected_candidate_count": len(ecos),
        "planned_buffer_count": total_buffers,
        "rejected_candidate_counts": dict(sorted(rejected.items())),
        "selected_delay_ps": _numeric_summary(eco.delay_ps for eco in ecos),
        "planned_buffer_count_per_candidate": _numeric_summary(eco.buffer_count for eco in ecos),
        "load_pin_count_per_candidate": _numeric_summary(len(eco.load_pins) for eco in ecos),
    }
    return ecos, summary


def _successor_loads_by_candidate(
    min_payload: dict[str, Any],
    *,
    hold_margin_ps: float,
) -> tuple[dict[str, set[str]], dict[str, int]]:
    loads_by_key: dict[str, set[str]] = {}
    path_indices_by_key: dict[str, set[int]] = {}
    points = min_payload.get("operating_points", {}).get("points", [])
    for point in points if isinstance(points, list) else []:
        if not isinstance(point, dict):
            continue
        slack = _optional_float(point.get("slack"))
        if slack is None or slack / TIME_UNIT_SECONDS >= hold_margin_ps:
            continue
        key = _candidate_key(point)
        if key is None:
            continue
        successor_instance = point.get("successor_instance")
        successor_pin = point.get("successor_pin")
        if not successor_instance or not successor_pin:
            continue
        loads_by_key.setdefault(key, set()).add(_report_pin_path(successor_instance, successor_pin))
        try:
            check_index = int(point.get("check_index"))
        except (TypeError, ValueError):
            continue
        path_indices_by_key.setdefault(key, set()).add(check_index)
    return loads_by_key, {key: len(indices) for key, indices in path_indices_by_key.items()}


def _report_pin_path(instance: Any, pin: Any) -> str:
    return f"{_unescape_report_name(str(instance))}/{_unescape_report_name(str(pin))}"


def _unescape_report_name(value: str) -> str:
    return value.replace("\\[", "[").replace("\\]", "]")


def _candidate_key(point: dict[str, Any]) -> str | None:
    inst = point.get("instance")
    pin = point.get("to_pin")
    if not inst:
        return None
    return f"{inst}/{pin}" if pin else str(inst)


def write_insert_buffer_tcl(
    path: Path,
    ecos: list[HoldEco],
    *,
    buffer_cell: str,
    run_post_checks: bool,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Generated by gpu-boyd bridge/orfs/apply_hold.py.",
        "# Source after CTS on a loaded design. The hook is opt-in and mutates the in-memory ODB.",
        f"set ::gpu_boyd_m4hold_expected_buffers {sum(eco.buffer_count for eco in ecos)}",
        "set ::gpu_boyd_m4hold_inserted_buffers 0",
        "set ::gpu_boyd_m4hold_failed_inserts 0",
    ]
    for eco in ecos:
        load_list = " ".join(_tcl_brace(pin) for pin in eco.load_pins)
        for repeat in range(eco.buffer_count):
            stem = f"gpu_boyd_hold_{eco.candidate_index}_{repeat}"
            lines.extend(
                [
                    f"# candidate {eco.candidate_index}: {eco.key}, delay_ps={eco.delay_ps:.6g}",
                    "if {[catch {",
                    "  insert_buffer"
                    f" -load_pins [list {load_list}]"
                    f" -buffer_cell {_tcl_brace(buffer_cell)}"
                    f" -buffer_name {_tcl_brace(stem)}"
                    f" -net_name {_tcl_brace(stem + '_net')}",
                    "} ::gpu_boyd_m4hold_msg]} {",
                    f"  puts \"gpu-boyd m4hold: insert failed for candidate {eco.candidate_index}: $::gpu_boyd_m4hold_msg\"",
                    "  incr ::gpu_boyd_m4hold_failed_inserts",
                    "} else {",
                    "  incr ::gpu_boyd_m4hold_inserted_buffers",
                    "}",
                ]
            )
    lines.extend(
        [
            'puts "gpu-boyd m4hold: inserted $::gpu_boyd_m4hold_inserted_buffers / $::gpu_boyd_m4hold_expected_buffers planned hold buffers"',
            "if { $::gpu_boyd_m4hold_failed_inserts != 0 } {",
            '  error "gpu-boyd m4hold insert failures: $::gpu_boyd_m4hold_failed_inserts"',
            "}",
        ]
    )
    if run_post_checks:
        lines.extend(
            [
                "estimate_parasitics -placement",
                "detailed_placement",
                "check_placement -verbose",
                "report_wns",
                "report_wns -min",
                "report_tns",
                "report_tns -min",
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def apply_tcl_to_odb(
    *,
    odb_path: Path,
    sdc_path: Path,
    tcl_path: Path,
    out_odb: Path,
    liberty_paths: list[Path] | None = None,
    source_before_apply: list[Path] | None = None,
) -> dict[str, Any]:
    design = load_design_from_odb(odb_path)
    commands = []
    for liberty_path in liberty_paths or []:
        commands.append(f"read_liberty {_tcl_brace(str(liberty_path.resolve()))}")
    commands.append(f"read_sdc {_tcl_brace(str(sdc_path.resolve()))}")
    for pre_tcl in source_before_apply or []:
        commands.append(f"source {_tcl_brace(str(pre_tcl.resolve()))}")
    commands.extend(
        [
            "estimate_parasitics -placement",
            f"source {_tcl_brace(str(tcl_path.resolve()))}",
            f"write_db {_tcl_brace(str(out_odb.resolve()))}",
        ]
    )
    results = []
    for command in commands:
        start = time.perf_counter()
        try:
            result = design.evalTclString(command)
            record = {"command": command, "ok": True, "result": result, "elapsed_seconds": time.perf_counter() - start}
            if command.startswith("source ") and Path(command.removeprefix("source ").strip("{}")) == tcl_path.resolve():
                record.update(_hold_tcl_status(design))
                record["ok"] = bool(record.get("ok")) and int(record.get("failed_inserts", 0)) == 0
            results.append(record)
        except Exception as exc:
            results.append({"command": command, "ok": False, "error": str(exc), "elapsed_seconds": time.perf_counter() - start})
            break
    return {
        "ok": all(item["ok"] for item in results),
        "commands": results,
        "out_odb": str(out_odb) if all(item["ok"] for item in results) else None,
    }


def _hold_tcl_status(design: Any) -> dict[str, Any]:
    status: dict[str, Any] = {}
    for tcl_name, key in (
        ("::gpu_boyd_m4hold_expected_buffers", "expected_buffers"),
        ("::gpu_boyd_m4hold_inserted_buffers", "inserted_buffers"),
        ("::gpu_boyd_m4hold_failed_inserts", "failed_inserts"),
    ):
        try:
            value = design.evalTclString(f"expr {{[info exists {tcl_name}] ? ${tcl_name} : -1}}")
            status[key] = int(str(value).strip())
        except Exception as exc:
            status[f"{key}_error"] = str(exc)
    if {"expected_buffers", "inserted_buffers"} <= set(status):
        status["insert_count_matches"] = status["expected_buffers"] == status["inserted_buffers"]
    return status


def _tcl_brace(value: str) -> str:
    return "{" + value.replace("\\", "\\\\").replace("}", "\\}") + "}"


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _count(values: dict[str, int], key: str) -> None:
    values[key] = int(values.get(key, 0)) + 1


def _numeric_summary(values: Iterable[Any]) -> dict[str, Any]:
    nums = [float(value) for value in values if value is not None]
    if not nums:
        return {"count": 0}
    nums.sort()
    return {
        "count": len(nums),
        "min": nums[0],
        "median": float(np.median(nums)),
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


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plan/apply M4 hold LP selected delays as insert_buffer Tcl.")
    parser.add_argument("--lp", type=Path)
    solution_group = parser.add_mutually_exclusive_group()
    solution_group.add_argument("--solution", type=Path, help="Compact LP solution .npz")
    solution_group.add_argument("--l1-results-json", type=Path, help="L1 results.json containing solution vectors")
    parser.add_argument("--l1-backend", default="scipy-highs", help="Backend to select from --l1-results-json")
    parser.add_argument("--min-operating-points", type=Path)
    parser.add_argument("--hold-margin-ps", type=float)
    parser.add_argument("--buffer-cell")
    parser.add_argument("--buffer-delay-ps", type=float)
    parser.add_argument("--min-selected-delay-ps", type=float, default=1.0e-6)
    parser.add_argument("--max-buffers-per-candidate", type=int, default=4)
    parser.add_argument("--max-total-buffers", type=int)
    parser.add_argument("--out-tcl", type=Path)
    parser.add_argument("--apply-existing-tcl", type=Path, help="Only source an existing Tcl hook inside OpenROAD")
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--run-post-checks", action="store_true", help="Append placement/timing checks to generated Tcl")
    parser.add_argument("--odb", type=Path, help="Loaded and mutated only when provided with --sdc and --out-odb")
    parser.add_argument("--sdc", type=Path)
    parser.add_argument("--out-odb", type=Path)
    parser.add_argument("--liberty", action="append", type=Path, default=[], help="Liberty file to read before applying Tcl")
    parser.add_argument(
        "--source-before-apply",
        action="append",
        type=Path,
        default=[],
        help="Tcl file to source after SDC and before applying the generated Tcl",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.apply_existing_tcl is not None:
        if not (args.odb and args.sdc and args.out_odb):
            raise ValueError("--odb, --sdc, and --out-odb are required with --apply-existing-tcl")
        apply_result = apply_tcl_to_odb(
            odb_path=args.odb,
            sdc_path=args.sdc,
            tcl_path=args.apply_existing_tcl,
            out_odb=args.out_odb,
            liberty_paths=args.liberty,
            source_before_apply=args.source_before_apply,
        )
        report = {
            "schema": APPLY_SCHEMA,
            "git": openroad_shas(),
            "sources": {"tcl": str(args.apply_existing_tcl)},
            "parameters": {"apply_existing_tcl": True},
            "summary": {},
            "ecos": [],
            "tcl": str(args.apply_existing_tcl),
            "apply_result": apply_result,
        }
        write_json(args.report, report)
        print(json.dumps({"report": str(args.report), "apply_ok": apply_result.get("ok")}, sort_keys=True))
        return 0 if apply_result.get("ok") else 1

    missing = [
        name
        for name, value in {
            "--lp": args.lp,
            "--min-operating-points": args.min_operating_points,
            "--buffer-cell": args.buffer_cell,
            "--buffer-delay-ps": args.buffer_delay_ps,
            "--out-tcl": args.out_tcl,
        }.items()
        if value is None
    ]
    if missing:
        raise ValueError(f"Missing required planning arguments: {', '.join(missing)}")
    if not (args.solution or args.l1_results_json):
        raise ValueError("One of --solution or --l1-results-json is required for planning")

    from solvers.canon import load_lp

    if args.solution:
        x = load_solution_x(args.solution)
        solution_source = str(args.solution)
    else:
        x = load_l1_solution_x(args.l1_results_json, backend=args.l1_backend)
        solution_source = f"{args.l1_results_json}:{args.l1_backend}"
    problem = load_lp(args.lp)
    min_payload = load_operating_points(args.min_operating_points)
    ecos, summary = build_hold_ecos(
        problem,
        x,
        min_payload,
        hold_margin_ps=args.hold_margin_ps,
        buffer_delay_ps=args.buffer_delay_ps,
        min_selected_delay_ps=args.min_selected_delay_ps,
        max_buffers_per_candidate=args.max_buffers_per_candidate,
        max_total_buffers=args.max_total_buffers,
    )
    write_insert_buffer_tcl(args.out_tcl, ecos, buffer_cell=args.buffer_cell, run_post_checks=args.run_post_checks)

    apply_result = None
    if args.odb or args.sdc or args.out_odb:
        if not (args.odb and args.sdc and args.out_odb):
            raise ValueError("--odb, --sdc, and --out-odb must be provided together for in-memory apply")
        apply_result = apply_tcl_to_odb(
            odb_path=args.odb,
            sdc_path=args.sdc,
            tcl_path=args.out_tcl,
            out_odb=args.out_odb,
            liberty_paths=args.liberty,
            source_before_apply=args.source_before_apply,
        )

    report = {
        "schema": APPLY_SCHEMA,
        "sources": {
            "lp": str(args.lp),
            "solution": solution_source,
            "min_operating_points": str(args.min_operating_points),
        },
        "git": openroad_shas(),
        "parameters": {
            "hold_margin_ps": args.hold_margin_ps,
            "buffer_cell": args.buffer_cell,
            "buffer_delay_ps": args.buffer_delay_ps,
            "min_selected_delay_ps": args.min_selected_delay_ps,
            "max_buffers_per_candidate": args.max_buffers_per_candidate,
            "max_total_buffers": args.max_total_buffers,
            "run_post_checks": args.run_post_checks,
        },
        "summary": summary,
        "ecos": [
            {
                "candidate_index": eco.candidate_index,
                "key": eco.key,
                "instance": eco.instance,
                "pin": eco.pin,
                "delay_ps": eco.delay_ps,
                "buffer_count": eco.buffer_count,
                "load_pins": list(eco.load_pins),
                "source_path_count": eco.source_path_count,
            }
            for eco in ecos
        ],
        "tcl": str(args.out_tcl),
        "apply_result": apply_result,
    }
    write_json(args.report, report)
    print(json.dumps({"report": str(args.report), **summary}, sort_keys=True))
    return 0 if apply_result is None or apply_result.get("ok") else 1


if __name__ == "__main__":
    _exit_code = main()
    if _exit_code:
        raise SystemExit(_exit_code)
