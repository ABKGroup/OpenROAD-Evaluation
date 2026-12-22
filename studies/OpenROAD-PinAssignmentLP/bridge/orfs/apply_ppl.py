#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from typing import Any, Iterable

import numpy as np

BRIDGE_DIR = Path(__file__).resolve().parents[1]
if str(BRIDGE_DIR) not in sys.path:
    sys.path.insert(0, str(BRIDGE_DIR))

from orfs.common import load_design_from_odb, openroad_shas, write_json
from solvers.canon import load_lp


APPLY_SCHEMA = "gpu-boyd.m5.ppl-apply.v0"
LP_SOLUTION_SCHEMA = "gpu-boyd.lp.solution.v1"


@dataclass(frozen=True)
class PplPlacement:
    pin: str
    slot: str
    layer: str
    x_dbu: int | None
    y_dbu: int | None
    x_um: float
    y_um: float
    value: float
    cost: float
    stock_slot: str | None


def load_payload(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_solution_x(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as data:
        schema = str(data["schema"])
        if schema != LP_SOLUTION_SCHEMA:
            raise ValueError(f"Unsupported solution schema {schema!r}")
        if not bool(np.asarray(data["success"]).item()):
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


def build_ppl_placements(
    *,
    payload: dict[str, Any],
    problem: Any,
    x: np.ndarray,
    tol: float,
    allow_fractional: bool = False,
) -> tuple[list[PplPlacement], dict[str, Any]]:
    if x.shape[0] < problem.n_vars:
        raise ValueError(f"Solution length {x.shape[0]} is shorter than problem variable count {problem.n_vars}")
    variables = list(problem.metadata.get("variables", []))
    if len(variables) != problem.n_vars:
        raise ValueError("LP metadata variable count does not match problem size")
    slot_by_name = {str(slot["name"]): slot for slot in payload.get("slots", []) if isinstance(slot, dict)}
    pin_names = [_pin_name(pin) for pin in payload.get("pins", [])]
    stock_slot_by_pin = payload.get("stock_assignment", {}).get("slot_by_pin", {})
    hpwl_cost_by_pin_slot = {
        (str(record.get("pin")), str(record.get("slot"))): float(record["hpwl_cost"])
        for record in payload.get("costs", [])
        if isinstance(record, dict)
        and record.get("hpwl_cost") is not None
        and record.get("pin") is not None
        and record.get("slot") is not None
    }

    selected_by_pin: dict[str, list[dict[str, Any]]] = {pin: [] for pin in pin_names}
    for variable in variables:
        idx = int(variable["index"])
        value = float(x[idx])
        if value <= tol:
            continue
        pin = str(variable["pin"])
        selected_by_pin.setdefault(pin, []).append(
            {
                "slot": str(variable["slot"]),
                "value": value,
                "cost": float(variable["cost"]),
                "index": idx,
            }
        )

    placements: list[PplPlacement] = []
    fractional_pins: list[str] = []
    missing_pins: list[str] = []
    for pin in pin_names:
        rows = sorted(selected_by_pin.get(pin, []), key=lambda row: (-row["value"], row["cost"], row["slot"]))
        if not rows:
            missing_pins.append(pin)
            continue
        if len(rows) > 1 or abs(float(rows[0]["value"]) - 1.0) > max(tol, 1.0e-7):
            fractional_pins.append(pin)
            if not allow_fractional:
                continue
        row = rows[0]
        slot = slot_by_name.get(row["slot"])
        if slot is None:
            raise ValueError(f"Selected slot {row['slot']!r} is missing from payload")
        layer = str(slot.get("layer", ""))
        if not layer:
            raise ValueError(f"Selected slot {row['slot']!r} has no layer")
        x_um, y_um = _slot_location_um(slot, payload)
        placements.append(
            PplPlacement(
                pin=pin,
                slot=row["slot"],
                layer=layer,
                x_dbu=_optional_int(slot.get("x_dbu")),
                y_dbu=_optional_int(slot.get("y_dbu")),
                x_um=x_um,
                y_um=y_um,
                value=float(row["value"]),
                cost=float(row["cost"]),
                stock_slot=stock_slot_by_pin.get(pin),
            )
        )

    if missing_pins:
        raise ValueError(f"Solution did not assign {len(missing_pins)} pin(s): {missing_pins[:10]}")
    if fractional_pins and not allow_fractional:
        raise ValueError(f"Solution is fractional for {len(fractional_pins)} pin(s): {fractional_pins[:10]}")

    changed = [placement for placement in placements if placement.stock_slot and placement.stock_slot != placement.slot]
    hpwl_objective = None
    stock_hpwl_objective = None
    if hpwl_cost_by_pin_slot:
        hpwl_objective = sum(
            hpwl_cost_by_pin_slot.get((placement.pin, placement.slot), placement.cost)
            for placement in placements
        )
        stock_hpwl_objective = sum(
            hpwl_cost_by_pin_slot[(pin, slot)]
            for pin, slot in stock_slot_by_pin.items()
            if (pin, slot) in hpwl_cost_by_pin_slot
        )
    summary = {
        "pin_count": len(pin_names),
        "placement_count": len(placements),
        "fractional_pin_count": len(fractional_pins),
        "fractional_pins": fractional_pins[:50],
        "changed_assignment_count_vs_stock": len(changed),
        "changed_assignments_vs_stock": [
            {"pin": placement.pin, "stock_slot": placement.stock_slot, "selected_slot": placement.slot}
            for placement in changed[:50]
        ],
        "objective": float(problem.c @ x[: problem.n_vars]),
        "stock_objective": payload.get("stock_assignment", {}).get("objective"),
    }
    if summary["stock_objective"] is not None:
        summary["objective_delta_vs_stock"] = float(summary["objective"]) - float(summary["stock_objective"])
    if hpwl_objective is not None:
        summary["hpwl_objective"] = float(hpwl_objective)
        summary["stock_hpwl_objective"] = float(stock_hpwl_objective)
        summary["hpwl_objective_delta_vs_stock"] = float(hpwl_objective) - float(stock_hpwl_objective)
    return placements, summary


def write_place_pin_tcl(path: Path, placements: Iterable[PplPlacement], *, placed_status: bool) -> None:
    rows = sorted(placements, key=lambda item: (_edge_sort_key(item), item.y_um, item.x_um, item.pin))
    lines = [
        "# Generated by gpu-boyd bridge/orfs/apply_ppl.py.",
        "# Source on a loaded design before downstream placement. This hook is opt-in.",
        f"set ::gpu_boyd_m5ppl_expected_pins {len(rows)}",
        "set ::gpu_boyd_m5ppl_placed_pins 0",
        "set ::gpu_boyd_m5ppl_failed_pins 0",
    ]
    current_edge = None
    for placement in rows:
        edge = _placement_edge(placement)
        if edge != current_edge:
            lines.append(f"# Edge: {edge.upper()}")
            current_edge = edge
        command = (
            "place_pin"
            f" -pin_name {_tcl_brace(placement.pin)}"
            f" -layer {_tcl_brace(placement.layer)}"
            f" -location [list {placement.x_um:.12g} {placement.y_um:.12g}]"
            " -force_to_die_boundary"
        )
        if placed_status:
            command += " -placed_status"
        lines.extend(
            [
                f"if {{[catch {{{command}}} ::gpu_boyd_m5ppl_msg]}} {{",
                f"  puts \"gpu-boyd m5ppl: place_pin failed for {_tcl_escape_double(placement.pin)}: $::gpu_boyd_m5ppl_msg\"",
                "  incr ::gpu_boyd_m5ppl_failed_pins",
                "} else {",
                "  incr ::gpu_boyd_m5ppl_placed_pins",
                "}",
            ]
        )
    lines.extend(
        [
            'puts "gpu-boyd m5ppl: placed $::gpu_boyd_m5ppl_placed_pins / $::gpu_boyd_m5ppl_expected_pins planned IO pins"',
            "if { $::gpu_boyd_m5ppl_failed_pins != 0 } {",
            '  error "gpu-boyd m5ppl place_pin failures: $::gpu_boyd_m5ppl_failed_pins"',
            "}",
            "if { ![all_pins_placed] } {",
            '  error "gpu-boyd m5ppl: all_pins_placed returned false"',
            "}",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def apply_tcl_to_odb(*, odb_path: Path, tcl_path: Path, out_odb: Path, placements: list[PplPlacement]) -> dict[str, Any]:
    design = load_design_from_odb(odb_path)
    commands = [
        f"source {_tcl_brace(str(tcl_path.resolve()))}",
        "all_pins_placed",
        f"write_db {_tcl_brace(str(out_odb.resolve()))}",
    ]
    results: list[dict[str, Any]] = []
    for command in commands:
        start = time.perf_counter()
        try:
            result = design.evalTclString(command)
            record = {"command": command, "ok": True, "result": result, "elapsed_seconds": time.perf_counter() - start}
            if command.startswith("source "):
                record.update(_ppl_tcl_status(design))
                record["ok"] = (
                    bool(record.get("ok"))
                    and int(record.get("expected_pins", -1)) == len(placements)
                    and int(record.get("placed_pins", -1)) == len(placements)
                    and int(record.get("failed_pins", -1)) == 0
                )
            if command == "all_pins_placed":
                record["ok"] = str(result).strip() == "1"
            results.append(record)
        except Exception as exc:
            results.append({"command": command, "ok": False, "error": str(exc), "elapsed_seconds": time.perf_counter() - start})
            break

    location_check = _check_bterm_locations(design, placements)
    return {
        "ok": all(item["ok"] for item in results) and location_check["ok"],
        "commands": results,
        "location_check": location_check,
        "out_odb": str(out_odb) if all(item["ok"] for item in results) and location_check["ok"] else None,
    }


def _check_bterm_locations(design: Any, placements: list[PplPlacement]) -> dict[str, Any]:
    block = design.getBlock()
    dbu_per_micron = int(block.getDbUnitsPerMicron())
    mismatches: list[dict[str, Any]] = []
    missing: list[str] = []
    for placement in placements:
        bterm = block.findBTerm(placement.pin)
        if bterm is None:
            missing.append(placement.pin)
            continue
        point = _bterm_point(bterm)
        if point is None:
            mismatches.append({"pin": placement.pin, "reason": "missing_bterm_point"})
            continue
        target_x = placement.x_dbu if placement.x_dbu is not None else int(round(placement.x_um * dbu_per_micron))
        target_y = placement.y_dbu if placement.y_dbu is not None else int(round(placement.y_um * dbu_per_micron))
        if point != (target_x, target_y):
            mismatches.append(
                {
                    "pin": placement.pin,
                    "expected": {"x": target_x, "y": target_y},
                    "actual": {"x": point[0], "y": point[1]},
                }
            )
    return {
        "ok": not missing and not mismatches,
        "missing_pin_count": len(missing),
        "missing_pins": missing[:20],
        "mismatch_count": len(mismatches),
        "mismatches": mismatches[:20],
    }


def _ppl_tcl_status(design: Any) -> dict[str, Any]:
    status: dict[str, Any] = {}
    for tcl_name, key in (
        ("::gpu_boyd_m5ppl_expected_pins", "expected_pins"),
        ("::gpu_boyd_m5ppl_placed_pins", "placed_pins"),
        ("::gpu_boyd_m5ppl_failed_pins", "failed_pins"),
    ):
        try:
            value = design.evalTclString(f"expr {{[info exists {tcl_name}] ? ${tcl_name} : -1}}")
            status[key] = int(str(value).strip())
        except Exception as exc:
            status[f"{key}_error"] = str(exc)
    if {"expected_pins", "placed_pins"} <= set(status):
        status["place_count_matches"] = status["expected_pins"] == status["placed_pins"]
    return status


def _bterm_point(bterm: Any) -> tuple[int, int] | None:
    rects: list[tuple[int, int, int, int]] = []
    for bpin in _safe_iter(_safe_call(bterm, "getBPins")):
        for box in _safe_iter(_safe_call(bpin, "getBoxes")):
            rect = _box_tuple(box)
            if rect is not None:
                rects.append(rect)
        rect = _box_tuple(_safe_call(bpin, "getBBox"))
        if rect is not None:
            rects.append(rect)
    rect = _box_tuple(_safe_call(bterm, "getBBox"))
    if rect is not None:
        rects.append(rect)
    if not rects:
        return None
    xs: list[int] = []
    ys: list[int] = []
    for x0, y0, x1, y1 in rects:
        xs.extend([x0, x1])
        ys.extend([y0, y1])
    return (min(xs) + max(xs)) // 2, (min(ys) + max(ys)) // 2


def _box_tuple(obj: Any) -> tuple[int, int, int, int] | None:
    if obj is None:
        return None
    values = [_safe_call(obj, name) for name in ("xMin", "yMin", "xMax", "yMax")]
    if all(value is not None for value in values):
        return tuple(int(value) for value in values)  # type: ignore[return-value]
    return None


def _safe_call(obj: Any, name: str) -> Any:
    if obj is None:
        return None
    method = getattr(obj, name, None)
    if method is None:
        return None
    try:
        return method()
    except Exception:
        return None


def _safe_iter(value: Any) -> list[Any]:
    if value is None:
        return []
    try:
        return list(value)
    except TypeError:
        return []


def _pin_name(item: Any) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        return str(item.get("name", ""))
    return ""


def _slot_location_um(slot: dict[str, Any], payload: dict[str, Any]) -> tuple[float, float]:
    if "x_um" in slot and "y_um" in slot:
        return float(slot["x_um"]), float(slot["y_um"])
    dbu_per_micron = float(payload.get("design", {}).get("dbu_per_micron", 1.0))
    if "x_dbu" in slot and "y_dbu" in slot:
        return float(slot["x_dbu"]) / dbu_per_micron, float(slot["y_dbu"]) / dbu_per_micron
    raise ValueError(f"Slot {slot.get('name')!r} is missing x/y location")


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    return int(value)


def _placement_edge(placement: PplPlacement) -> str:
    return str(placement.slot).split("_", 4)[2] if str(placement.slot).startswith("slot_") else ""


def _edge_sort_key(placement: PplPlacement) -> tuple[int, str]:
    edge = _placement_edge(placement)
    order = {"bottom": 0, "right": 1, "top": 2, "left": 3}
    return order.get(edge, 4), edge


def _tcl_brace(value: str) -> str:
    return "{" + value.replace("\\", "\\\\").replace("}", "\\}") + "}"


def _tcl_escape_double(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("[", "\\[").replace("]", "\\]")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plan/apply an M5 PPL LP assignment as place_pin Tcl.")
    parser.add_argument("--payload", type=Path, required=True, help="PPL assignment input payload with slot geometry.")
    parser.add_argument("--lp", type=Path, required=True, help="PPL LP artifact.")
    solution_group = parser.add_mutually_exclusive_group(required=True)
    solution_group.add_argument("--solution", type=Path, help="Compact LP solution .npz")
    solution_group.add_argument("--l1-results-json", type=Path, help="L1 results.json containing solution vectors")
    parser.add_argument("--l1-backend", default="scipy-highs", help="Backend to select from --l1-results-json")
    parser.add_argument("--out-tcl", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--tol", type=float, default=1.0e-6)
    parser.add_argument("--allow-fractional", action="store_true")
    parser.add_argument("--placed-status", action="store_true", help="Add -placed_status to generated place_pin commands.")
    parser.add_argument("--odb", type=Path, help="Input ODB to mutate in memory.")
    parser.add_argument("--out-odb", type=Path, help="Output ODB after sourcing generated Tcl.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if (args.odb is None) != (args.out_odb is None):
        raise ValueError("--odb and --out-odb must be provided together")

    payload = load_payload(args.payload)
    problem = load_lp(args.lp)
    if args.solution:
        x = load_solution_x(args.solution)
        solution_source = str(args.solution)
    else:
        x = load_l1_solution_x(args.l1_results_json, backend=args.l1_backend)
        solution_source = f"{args.l1_results_json}:{args.l1_backend}"

    placements, summary = build_ppl_placements(
        payload=payload,
        problem=problem,
        x=x,
        tol=args.tol,
        allow_fractional=args.allow_fractional,
    )
    write_place_pin_tcl(args.out_tcl, placements, placed_status=args.placed_status)

    apply_result = None
    if args.odb is not None and args.out_odb is not None:
        apply_result = apply_tcl_to_odb(
            odb_path=args.odb,
            tcl_path=args.out_tcl,
            out_odb=args.out_odb,
            placements=placements,
        )

    report = {
        "schema": APPLY_SCHEMA,
        "sources": {
            "payload": str(args.payload),
            "lp": str(args.lp),
            "solution": solution_source,
        },
        "git": openroad_shas(),
        "parameters": {
            "tol": args.tol,
            "allow_fractional": args.allow_fractional,
            "placed_status": args.placed_status,
        },
        "summary": summary,
        "placements": [
            {
                "pin": placement.pin,
                "slot": placement.slot,
                "stock_slot": placement.stock_slot,
                "layer": placement.layer,
                "x_um": placement.x_um,
                "y_um": placement.y_um,
                "x_dbu": placement.x_dbu,
                "y_dbu": placement.y_dbu,
                "value": placement.value,
                "cost": placement.cost,
            }
            for placement in placements
        ],
        "tcl": str(args.out_tcl),
        "apply_result": apply_result,
    }
    write_json(args.report, report)
    print(json.dumps({"report": str(args.report), **summary}, sort_keys=True))
    return 0 if apply_result is None or apply_result.get("ok") else 1


if __name__ == "__main__":
    main()
