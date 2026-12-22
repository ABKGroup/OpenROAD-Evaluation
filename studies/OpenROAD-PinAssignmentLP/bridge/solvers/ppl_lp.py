from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy import sparse

from solvers.canon import LPProblem, save_lp


SCHEMA = "gpu-boyd.m5.ppl-lp.v0"


@dataclass(frozen=True)
class Pin:
    name: str
    index: int


@dataclass(frozen=True)
class Slot:
    name: str
    index: int
    capacity: float = 1.0
    mirror_slot: str | None = None


@dataclass(frozen=True)
class Variable:
    index: int
    pin: str
    slot: str
    cost: float


def load_payload(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def build_ppl_assignment_lp(payload: dict[str, Any]) -> tuple[LPProblem, dict[str, Any]]:
    """Build a continuous assignment LP for IO pin placement.

    The supported v0 model covers side/layer/exclusion restrictions through candidate generation
    and optional mirrored-pin pairs through linear equality rows.  It is intended as the M5 PPL
    measure-only formulation seam; an OpenROAD extractor can feed the same schema later.
    """

    pins = _pins(payload)
    slots = _slots(payload)
    pin_by_name = {pin.name: pin for pin in pins}
    slot_by_name = {slot.name: slot for slot in slots}
    if len(pin_by_name) != len(pins):
        raise ValueError("pin names must be unique")
    if len(slot_by_name) != len(slots):
        raise ValueError("slot names must be unique")

    costs = _cost_map(payload, pins, slots)
    allowed_by_pin = _allowed_slots_by_pin(payload, pins, slots, costs)
    variables: list[Variable] = []
    var_by_pin_slot: dict[tuple[str, str], int] = {}
    for pin in pins:
        for slot in slots:
            key = (pin.name, slot.name)
            cost = costs.get(key)
            if cost is None or not np.isfinite(cost) or slot.name not in allowed_by_pin[pin.name]:
                continue
            var_by_pin_slot[key] = len(variables)
            variables.append(Variable(index=len(variables), pin=pin.name, slot=slot.name, cost=float(cost)))

    eq_rows: list[int] = []
    eq_cols: list[int] = []
    eq_data: list[float] = []
    eq_rhs: list[float] = []
    row_metadata: list[dict[str, Any]] = []
    row = 0

    for pin in pins:
        for variable in variables:
            if variable.pin != pin.name:
                continue
            eq_rows.append(row)
            eq_cols.append(variable.index)
            eq_data.append(1.0)
        eq_rhs.append(1.0)
        row_metadata.append({"kind": "pin_assignment", "pin": pin.name})
        row += 1

    mirror_pairs = _mirror_pairs(payload)
    mirror_slot = {slot.name: slot.mirror_slot for slot in slots if slot.mirror_slot}
    for pair_index, (pin_a, pin_b) in enumerate(mirror_pairs):
        if pin_a not in pin_by_name or pin_b not in pin_by_name:
            raise ValueError(f"mirrored pin pair references unknown pin: {pin_a!r}, {pin_b!r}")
        for slot in slots:
            mirrored = mirror_slot.get(slot.name)
            terms: list[tuple[int, float]] = []
            left = var_by_pin_slot.get((pin_a, slot.name))
            if left is not None:
                terms.append((left, 1.0))
            if mirrored is not None:
                right = var_by_pin_slot.get((pin_b, mirrored))
                if right is not None:
                    terms.append((right, -1.0))
            if not terms:
                continue
            for col, value in terms:
                eq_rows.append(row)
                eq_cols.append(col)
                eq_data.append(value)
            eq_rhs.append(0.0)
            row_metadata.append(
                {
                    "kind": "mirrored_pin_pair",
                    "pair_index": pair_index,
                    "pin_a": pin_a,
                    "pin_b": pin_b,
                    "slot_a": slot.name,
                    "slot_b": mirrored,
                }
            )
            row += 1

    a_eq = (
        sparse.csr_matrix((eq_data, (eq_rows, eq_cols)), shape=(row, len(variables)))
        if row
        else None
    )
    b_eq = np.asarray(eq_rhs, dtype=float) if row else None

    ub_rows: list[int] = []
    ub_cols: list[int] = []
    ub_data: list[float] = []
    ub_rhs: list[float] = []
    ub_row_metadata: list[dict[str, Any]] = []
    ub_row = 0
    for slot in slots:
        for variable in variables:
            if variable.slot != slot.name:
                continue
            ub_rows.append(ub_row)
            ub_cols.append(variable.index)
            ub_data.append(1.0)
        ub_rhs.append(float(slot.capacity))
        ub_row_metadata.append({"kind": "slot_capacity", "slot": slot.name, "capacity": float(slot.capacity)})
        ub_row += 1

    a_ub = (
        sparse.csr_matrix((ub_data, (ub_rows, ub_cols)), shape=(ub_row, len(variables)))
        if ub_row
        else None
    )
    b_ub = np.asarray(ub_rhs, dtype=float) if ub_row else None

    infeasible_pins = [pin.name for pin in pins if not any(v.pin == pin.name for v in variables)]
    metadata = {
        "schema": SCHEMA,
        "type": "io_pin_assignment_lp",
        "design": payload.get("design", {}),
        "parameters": {
            "continuous_relaxation": True,
            "slot_capacity_default": 1.0,
        },
        "counts": {
            "pin_count": len(pins),
            "slot_count": len(slots),
            "variable_count": len(variables),
            "pin_assignment_row_count": len(pins),
            "slot_capacity_row_count": len(slots),
            "mirrored_pair_count": len(mirror_pairs),
            "mirrored_pair_row_count": sum(1 for item in row_metadata if item.get("kind") == "mirrored_pin_pair"),
            "infeasible_pin_count": len(infeasible_pins),
        },
        "pins": [{"name": pin.name, "index": pin.index} for pin in pins],
        "slots": [
            {
                "name": slot.name,
                "index": slot.index,
                "capacity": slot.capacity,
                "mirror_slot": slot.mirror_slot,
            }
            for slot in slots
        ],
        "variables": [variable.__dict__ for variable in variables],
        "allowed_slot_counts": {pin.name: len(allowed_by_pin[pin.name]) for pin in pins},
        "infeasible_pins": infeasible_pins,
        "row_metadata": row_metadata,
        "ub_row_metadata": ub_row_metadata,
        "constraints": {
            "mirrored_pin_pairs": [{"pin_a": pin_a, "pin_b": pin_b} for pin_a, pin_b in mirror_pairs],
        },
    }
    problem = LPProblem(
        name=_problem_name(payload),
        c=np.asarray([variable.cost for variable in variables], dtype=float),
        a_ub=a_ub,
        b_ub=b_ub,
        a_eq=a_eq,
        b_eq=b_eq,
        lb=np.zeros(len(variables), dtype=float),
        ub=np.ones(len(variables), dtype=float),
        metadata=metadata,
    )
    return problem, metadata


def summarize_solution(problem: LPProblem, x: np.ndarray, *, tol: float = 1.0e-6) -> dict[str, Any]:
    x = np.asarray(x, dtype=float).reshape(problem.n_vars)
    variables = problem.metadata.get("variables", [])
    pins = problem.metadata.get("pins", [])
    slots = problem.metadata.get("slots", [])
    pin_mass = {pin["name"]: 0.0 for pin in pins}
    slot_usage = {slot["name"]: 0.0 for slot in slots}
    selected_by_pin: dict[str, list[dict[str, Any]]] = {pin["name"]: [] for pin in pins}
    for variable in variables:
        idx = int(variable["index"])
        value = float(x[idx])
        pin = str(variable["pin"])
        slot = str(variable["slot"])
        pin_mass[pin] = pin_mass.get(pin, 0.0) + value
        slot_usage[slot] = slot_usage.get(slot, 0.0) + value
        if value > tol:
            selected_by_pin.setdefault(pin, []).append(
                {
                    "slot": slot,
                    "value": value,
                    "cost": float(variable["cost"]),
                }
            )

    pin_residuals = [value - 1.0 for value in pin_mass.values()]
    slot_excesses = []
    capacity_by_slot = {slot["name"]: float(slot.get("capacity", 1.0)) for slot in slots}
    for slot, usage in slot_usage.items():
        slot_excesses.append(usage - capacity_by_slot.get(slot, 1.0))

    eq_residuals = _row_residuals(problem.a_eq, problem.b_eq, x)
    ub_residuals = _row_residuals(problem.a_ub, problem.b_ub, x)
    assignments = {
        pin: sorted(items, key=lambda item: (-item["value"], item["cost"], item["slot"]))
        for pin, items in selected_by_pin.items()
        if items
    }
    fractional_pins = [
        pin
        for pin, items in assignments.items()
        if len(items) > 1 or (items and abs(items[0]["value"] - 1.0) > tol)
    ]
    return {
        "objective": float(problem.c @ x),
        "assigned_pin_count": len(assignments),
        "fractional_pin_count": len(fractional_pins),
        "fractional_pins": fractional_pins[:50],
        "assignments": assignments,
        "pin_assignment_residual": _numeric_summary(pin_residuals),
        "slot_capacity_excess": _numeric_summary(slot_excesses),
        "eq_lhs_minus_rhs": _numeric_summary(eq_residuals),
        "ub_lhs_minus_rhs": _numeric_summary(ub_residuals),
    }


def _pins(payload: dict[str, Any]) -> list[Pin]:
    raw = payload.get("pins", [])
    if not isinstance(raw, list) or not raw:
        raise ValueError("payload must contain a non-empty pins list")
    pins = []
    for idx, item in enumerate(raw):
        if isinstance(item, str):
            name = item
        elif isinstance(item, dict):
            name = str(item.get("name", ""))
        else:
            name = ""
        if not name:
            raise ValueError(f"pin {idx} is missing name")
        pins.append(Pin(name=name, index=idx))
    return pins


def _slots(payload: dict[str, Any]) -> list[Slot]:
    raw = payload.get("slots", [])
    if not isinstance(raw, list) or not raw:
        raise ValueError("payload must contain a non-empty slots list")
    slots = []
    for idx, item in enumerate(raw):
        if isinstance(item, str):
            name = item
            capacity = 1.0
            mirror = None
        elif isinstance(item, dict):
            name = str(item.get("name", ""))
            capacity = float(item.get("capacity", 1.0))
            mirror = item.get("mirror_slot")
            mirror = str(mirror) if mirror not in (None, "") else None
        else:
            name = ""
            capacity = 1.0
            mirror = None
        if not name:
            raise ValueError(f"slot {idx} is missing name")
        if capacity < 0.0:
            raise ValueError(f"slot {name!r} has negative capacity")
        slots.append(Slot(name=name, index=idx, capacity=capacity, mirror_slot=mirror))
    slot_names = {slot.name for slot in slots}
    for slot in slots:
        if slot.mirror_slot is not None and slot.mirror_slot not in slot_names:
            raise ValueError(f"slot {slot.name!r} mirrors unknown slot {slot.mirror_slot!r}")
    return slots


def _cost_map(payload: dict[str, Any], pins: list[Pin], slots: list[Slot]) -> dict[tuple[str, str], float]:
    pin_names = [pin.name for pin in pins]
    slot_names = [slot.name for slot in slots]
    costs: dict[tuple[str, str], float] = {}
    if "cost_matrix" in payload:
        matrix = np.asarray(payload["cost_matrix"], dtype=float)
        if matrix.shape != (len(pins), len(slots)):
            raise ValueError(
                f"cost_matrix shape {matrix.shape} does not match pins/slots {(len(pins), len(slots))}"
            )
        for pin_idx, pin in enumerate(pin_names):
            for slot_idx, slot in enumerate(slot_names):
                value = float(matrix[pin_idx, slot_idx])
                if np.isfinite(value):
                    costs[(pin, slot)] = value
    for record in payload.get("costs", []):
        if not isinstance(record, dict):
            continue
        pin = str(record.get("pin", ""))
        slot = str(record.get("slot", ""))
        if pin not in pin_names or slot not in slot_names:
            raise ValueError(f"cost record references unknown pin/slot: {record}")
        costs[(pin, slot)] = float(record["cost"])
    return costs


def _allowed_slots_by_pin(
    payload: dict[str, Any],
    pins: list[Pin],
    slots: list[Slot],
    costs: dict[tuple[str, str], float],
) -> dict[str, set[str]]:
    slot_names = {slot.name for slot in slots}
    raw_allowed = payload.get("constraints", {}).get("allowed_slots_by_pin", {})
    excluded = set(str(item) for item in payload.get("constraints", {}).get("excluded_slots", []))
    if excluded - slot_names:
        raise ValueError(f"excluded_slots references unknown slots: {sorted(excluded - slot_names)}")
    allowed = {}
    for pin in pins:
        finite_cost_slots = {slot for p, slot in costs if p == pin.name}
        raw = raw_allowed.get(pin.name)
        if raw is not None:
            requested = set(str(item) for item in raw)
            unknown = requested - slot_names
            if unknown:
                raise ValueError(f"allowed_slots_by_pin[{pin.name!r}] references unknown slots: {sorted(unknown)}")
            finite_cost_slots &= requested
        allowed[pin.name] = finite_cost_slots - excluded
    return allowed


def _mirror_pairs(payload: dict[str, Any]) -> list[tuple[str, str]]:
    raw = payload.get("constraints", {}).get("mirrored_pin_pairs", [])
    pairs = []
    for item in raw:
        if isinstance(item, dict):
            pin_a = str(item.get("pin_a", item.get("a", "")))
            pin_b = str(item.get("pin_b", item.get("b", "")))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            pin_a, pin_b = str(item[0]), str(item[1])
        else:
            raise ValueError(f"Unsupported mirrored_pin_pairs item: {item!r}")
        if not pin_a or not pin_b:
            raise ValueError(f"Mirrored pin pair is missing pin name: {item!r}")
        pairs.append((pin_a, pin_b))
    return pairs


def _row_residuals(matrix: sparse.csr_matrix | None, rhs: np.ndarray | None, x: np.ndarray) -> list[float]:
    if matrix is None or rhs is None:
        return []
    activity = np.asarray(matrix @ x, dtype=float)
    return [float(lhs - bound) for lhs, bound in zip(activity, rhs, strict=True)]


def _numeric_summary(values: Iterable[float]) -> dict[str, float | int | None]:
    seq = [float(value) for value in values]
    if not seq:
        return {"count": 0, "min": None, "median": None, "max": None, "sum": None}
    arr = np.asarray(seq, dtype=float)
    return {
        "count": int(arr.size),
        "min": float(np.min(arr)),
        "median": float(np.median(arr)),
        "max": float(np.max(arr)),
        "sum": float(np.sum(arr)),
    }


def _problem_name(payload: dict[str, Any]) -> str:
    design = payload.get("design", {})
    platform = str(design.get("platform", "unknown"))
    design_name = str(design.get("design_name", design.get("name", "unknown")))
    label = str(payload.get("label", "ppl-assignment"))
    return f"{platform}-{design_name}-{label}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build an M5 PPL IO-pin assignment LP artifact.")
    parser.add_argument("--input", type=Path, required=True, help="PPL assignment JSON payload.")
    parser.add_argument("--out-lp", type=Path, required=True, help="Output gpu-boyd.lp.v1 .npz path.")
    parser.add_argument("--out-json", type=Path, required=True, help="Output formulation summary JSON.")
    args = parser.parse_args(argv)

    payload = load_payload(args.input)
    problem, summary = build_ppl_assignment_lp(payload)
    save_lp(problem, args.out_lp)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps({"problem": problem.summary(), **summary}, indent=2, sort_keys=True) + "\n")
    print(json.dumps(problem.summary(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
