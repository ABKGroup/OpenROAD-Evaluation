#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from typing import Any, Iterable

BRIDGE_DIR = Path(__file__).resolve().parents[1]
if str(BRIDGE_DIR) not in sys.path:
    sys.path.insert(0, str(BRIDGE_DIR))

from orfs.common import load_design_from_odb, openroad_shas, write_json
from solvers.canon import save_lp
from solvers.ppl_lp import build_ppl_assignment_lp


SCHEMA = "gpu-boyd.m5.ppl-extract.v0"
IGNORED_NET_TYPES = {"POWER", "GROUND"}


@dataclass(frozen=True)
class Point:
    x: int
    y: int


@dataclass(frozen=True)
class Rect:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def center(self) -> Point:
        return Point((self.x0 + self.x1) // 2, (self.y0 + self.y1) // 2)


@dataclass(frozen=True)
class ExtractedPin:
    name: str
    net_name: str
    io_type: str
    sig_type: str
    layer: str
    edge: str
    point: Point
    fixed_net_points: tuple[Point, ...]
    mirrored_pin: str | None = None


@dataclass(frozen=True)
class ExtractedSlot:
    name: str
    source_pin: str
    layer: str
    edge: str
    point: Point
    mirror_slot: str | None = None


def infer_edge(point: Point, die: Rect) -> str:
    distances = {
        "left": abs(point.x - die.x0),
        "right": abs(die.x1 - point.x),
        "bottom": abs(point.y - die.y0),
        "top": abs(die.y1 - point.y),
    }
    return min(distances.items(), key=lambda item: (item[1], item[0]))[0]


def hpwl(points: Iterable[Point]) -> int:
    items = list(points)
    if len(items) < 2:
        return 0
    xs = [point.x for point in items]
    ys = [point.y for point in items]
    return (max(xs) - min(xs)) + (max(ys) - min(ys))


def hpwl_cost_for_slot(pin: ExtractedPin, slot: ExtractedSlot, *, dbu_per_cost_unit: float) -> float:
    return hpwl((*pin.fixed_net_points, slot.point)) / dbu_per_cost_unit


def build_payload(
    pins: list[ExtractedPin],
    slots: list[ExtractedSlot],
    *,
    platform: str,
    design_name: str,
    label: str,
    source_odb: str,
    dbu_per_micron: int,
    die: Rect,
    cost_unit: str = "micron",
    same_layer_only: bool = False,
    same_edge_only: bool = False,
    max_candidate_slots_per_pin: int | None = None,
    stock_change_penalty: float = 0.0,
    elapsed_seconds: float | None = None,
) -> dict[str, Any]:
    if cost_unit not in {"dbu", "micron"}:
        raise ValueError("cost_unit must be 'dbu' or 'micron'")
    if max_candidate_slots_per_pin is not None and max_candidate_slots_per_pin <= 0:
        raise ValueError("max_candidate_slots_per_pin must be positive when provided")
    if stock_change_penalty < 0.0:
        raise ValueError("stock_change_penalty must be nonnegative")
    dbu_per_cost_unit = 1.0 if cost_unit == "dbu" else float(dbu_per_micron)

    costs: list[dict[str, Any]] = []
    allowed_slots_by_pin: dict[str, list[str]] = {}
    stock_slot_by_pin = {slot.source_pin: slot.name for slot in slots}
    stock_objective = 0.0
    stock_costs: dict[str, float] = {}
    total_candidate_slots_before_cap = 0
    dropped_candidate_slots = 0

    for pin in pins:
        candidate_slots, candidate_count_before_cap = candidate_slots_for_pin(
            pin,
            slots,
            same_layer_only=same_layer_only,
            same_edge_only=same_edge_only,
            max_candidate_slots_per_pin=max_candidate_slots_per_pin,
            stock_slot_name=stock_slot_by_pin.get(pin.name),
        )
        total_candidate_slots_before_cap += candidate_count_before_cap
        dropped_candidate_slots += max(0, candidate_count_before_cap - len(candidate_slots))
        allowed: list[str] = []
        for slot in candidate_slots:
            hpwl_cost = hpwl_cost_for_slot(pin, slot, dbu_per_cost_unit=dbu_per_cost_unit)
            penalty = 0.0 if stock_slot_by_pin.get(pin.name) == slot.name else stock_change_penalty
            cost = hpwl_cost + penalty
            costs.append(
                {
                    "pin": pin.name,
                    "slot": slot.name,
                    "cost": cost,
                    "hpwl_cost": hpwl_cost,
                    "stock_change_penalty": penalty,
                }
            )
            allowed.append(slot.name)
            if stock_slot_by_pin.get(pin.name) == slot.name:
                stock_costs[pin.name] = cost
                stock_objective += cost
        if len(allowed) != len(slots):
            allowed_slots_by_pin[pin.name] = allowed

    mirrored_pin_pairs = _unique_mirror_pairs(pins)
    constraints: dict[str, Any] = {"mirrored_pin_pairs": mirrored_pin_pairs}
    if allowed_slots_by_pin:
        constraints["allowed_slots_by_pin"] = allowed_slots_by_pin

    return {
        "schema": SCHEMA,
        "label": label,
        "design": {
            "platform": platform,
            "design_name": design_name,
            "source_odb": source_odb,
            "dbu_per_micron": dbu_per_micron,
            "die_area_dbu": {"x0": die.x0, "y0": die.y0, "x1": die.x1, "y1": die.y1},
            "die_area_um": {
                "x0": die.x0 / dbu_per_micron,
                "y0": die.y0 / dbu_per_micron,
                "x1": die.x1 / dbu_per_micron,
                "y1": die.y1 / dbu_per_micron,
            },
            "git": openroad_shas(),
        },
        "pins": [
            {
                "name": pin.name,
                "net": pin.net_name,
                "io_type": pin.io_type,
                "sig_type": pin.sig_type,
                "layer": pin.layer,
                "edge": pin.edge,
                "x_dbu": pin.point.x,
                "y_dbu": pin.point.y,
                "x_um": pin.point.x / dbu_per_micron,
                "y_um": pin.point.y / dbu_per_micron,
                "fixed_net_point_count": len(pin.fixed_net_points),
                "mirrored_pin": pin.mirrored_pin,
            }
            for pin in pins
        ],
        "slots": [
            {
                "name": slot.name,
                "source_pin": slot.source_pin,
                "layer": slot.layer,
                "edge": slot.edge,
                "x_dbu": slot.point.x,
                "y_dbu": slot.point.y,
                "x_um": slot.point.x / dbu_per_micron,
                "y_um": slot.point.y / dbu_per_micron,
                "capacity": 1.0,
                "mirror_slot": slot.mirror_slot,
            }
            for slot in slots
        ],
        "costs": costs,
        "constraints": constraints,
        "stock_assignment": {
            "objective": stock_objective,
            "cost_unit": cost_unit,
            "slot_by_pin": stock_slot_by_pin,
            "cost_by_pin": stock_costs,
        },
        "extraction": {
            "cost_model": (
                "Per-pin net HPWL with the candidate IO slot substituted for the current BTerm "
                "location; all instance pins and other BTerms are held fixed. Optional stock-change "
                "penalty is added to non-stock candidate slots."
            ),
            "slot_source": "current placed BTerm locations from source_odb",
            "candidate_policy": {
                "same_layer_only": same_layer_only,
                "same_edge_only": same_edge_only,
                "max_candidate_slots_per_pin": max_candidate_slots_per_pin,
                "selection": (
                    "stock slot forced for feasibility; remaining slots ranked by Manhattan "
                    "distance from the current pin location before HPWL cost evaluation"
                    if max_candidate_slots_per_pin is not None
                    else "all slots passing layer/edge filters"
                ),
                "total_candidate_slots_before_cap": total_candidate_slots_before_cap,
                "dropped_candidate_slots": dropped_candidate_slots,
                "stock_change_penalty": stock_change_penalty,
            },
            "cost_unit": cost_unit,
            "pin_count": len(pins),
            "slot_count": len(slots),
            "cost_count": len(costs),
            "mirrored_pin_pair_count": len(mirrored_pin_pairs),
            "elapsed_seconds": elapsed_seconds,
        },
    }


def extract_from_odb(
    odb_path: Path,
    *,
    platform: str,
    design_name: str,
    label: str,
    cost_unit: str,
    same_layer_only: bool,
    same_edge_only: bool,
    max_candidate_slots_per_pin: int | None,
    stock_change_penalty: float,
) -> dict[str, Any]:
    start = time.perf_counter()
    design = load_design_from_odb(odb_path)
    block = design.getBlock()
    if block is None:
        raise RuntimeError(f"No block in ODB {odb_path}")
    dbu_per_micron = int(block.getDbUnitsPerMicron())
    die = rect_from_odb(block.getDieArea())

    pins: list[ExtractedPin] = []
    bterms = sorted(_safe_iter(block.getBTerms()), key=lambda bterm: str(bterm.getName()))
    for bterm in bterms:
        pin = _extract_pin(bterm, die)
        if pin is not None:
            pins.append(pin)
    if not pins:
        raise RuntimeError(f"No placed signal BTerms found in ODB {odb_path}")

    slots = _make_slots(pins, die)
    return build_payload(
        pins,
        slots,
        platform=platform,
        design_name=design_name,
        label=label,
        source_odb=str(odb_path),
        dbu_per_micron=dbu_per_micron,
        die=die,
        cost_unit=cost_unit,
        same_layer_only=same_layer_only,
        same_edge_only=same_edge_only,
        max_candidate_slots_per_pin=max_candidate_slots_per_pin,
        stock_change_penalty=stock_change_penalty,
        elapsed_seconds=time.perf_counter() - start,
    )


def rect_from_odb(obj: Any) -> Rect:
    return Rect(int(obj.xMin()), int(obj.yMin()), int(obj.xMax()), int(obj.yMax()))


def candidate_slots_for_pin(
    pin: ExtractedPin,
    slots: list[ExtractedSlot],
    *,
    same_layer_only: bool,
    same_edge_only: bool,
    max_candidate_slots_per_pin: int | None,
    stock_slot_name: str | None,
) -> tuple[list[ExtractedSlot], int]:
    candidates = [
        slot
        for slot in slots
        if (not same_layer_only or slot.layer == pin.layer)
        and (not same_edge_only or slot.edge == pin.edge)
    ]
    if max_candidate_slots_per_pin is None or len(candidates) <= max_candidate_slots_per_pin:
        return candidates, len(candidates)

    stock_slot = next((slot for slot in candidates if slot.name == stock_slot_name), None)
    target_count = max_candidate_slots_per_pin
    ranked = sorted(candidates, key=lambda slot: (_slot_distance(pin, slot), slot.name))
    selected: list[ExtractedSlot] = []
    seen: set[str] = set()
    if stock_slot is not None:
        selected.append(stock_slot)
        seen.add(stock_slot.name)
    for slot in ranked:
        if len(selected) >= target_count:
            break
        if slot.name in seen:
            continue
        selected.append(slot)
        seen.add(slot.name)
    return sorted(selected, key=lambda slot: slot.name), len(candidates)


def _slot_distance(pin: ExtractedPin, slot: ExtractedSlot) -> int:
    return abs(pin.point.x - slot.point.x) + abs(pin.point.y - slot.point.y)


def _extract_pin(bterm: Any, die: Rect) -> ExtractedPin | None:
    sig_type = _safe_str(_safe_call(bterm, "getSigType")) or ""
    if sig_type.upper() in IGNORED_NET_TYPES:
        return None
    net = _safe_call(bterm, "getNet")
    if net is None:
        return None
    point = _bterm_point(bterm)
    if point is None:
        return None
    layer = _bterm_layer(bterm) or ""
    mirrored = None
    if _safe_bool(_safe_call(bterm, "hasMirroredBTerm")):
        mirror_bterm = _safe_call(bterm, "getMirroredBTerm")
        mirrored = _safe_str(_safe_call(mirror_bterm, "getName"))
    return ExtractedPin(
        name=str(bterm.getName()),
        net_name=str(net.getName()),
        io_type=_safe_str(_safe_call(bterm, "getIoType")) or "",
        sig_type=sig_type,
        layer=layer,
        edge=infer_edge(point, die),
        point=point,
        fixed_net_points=tuple(_net_fixed_points(net, exclude_bterm_name=str(bterm.getName()))),
        mirrored_pin=mirrored,
    )


def _make_slots(pins: list[ExtractedPin], die: Rect) -> list[ExtractedSlot]:
    slots: list[ExtractedSlot] = []
    for index, pin in enumerate(pins):
        slots.append(
            ExtractedSlot(
                name=f"slot_{index:04d}_{pin.edge}_{pin.layer}_{_sanitize_slot_source(pin.name)}",
                source_pin=pin.name,
                layer=pin.layer,
                edge=pin.edge,
                point=pin.point,
            )
        )
    mirror_by_name = _infer_mirror_slots(slots, die)
    return [
        ExtractedSlot(
            name=slot.name,
            source_pin=slot.source_pin,
            layer=slot.layer,
            edge=slot.edge,
            point=slot.point,
            mirror_slot=mirror_by_name.get(slot.name),
        )
        for slot in slots
    ]


def _infer_mirror_slots(slots: list[ExtractedSlot], die: Rect) -> dict[str, str]:
    by_name = {slot.name: slot for slot in slots}
    result: dict[str, str] = {}
    for slot in slots:
        if slot.edge in {"left", "right"}:
            target_edge = "right" if slot.edge == "left" else "left"
            target = Point(die.x1 if slot.edge == "left" else die.x0, slot.point.y)
        elif slot.edge in {"bottom", "top"}:
            target_edge = "top" if slot.edge == "bottom" else "bottom"
            target = Point(slot.point.x, die.y1 if slot.edge == "bottom" else die.y0)
        else:
            continue
        candidates = [candidate for candidate in slots if candidate.edge == target_edge and candidate.layer == slot.layer]
        if not candidates:
            candidates = [candidate for candidate in slots if candidate.edge == target_edge]
        if not candidates:
            continue
        mirror = min(
            candidates,
            key=lambda candidate: (
                abs(candidate.point.x - target.x) + abs(candidate.point.y - target.y),
                candidate.name,
            ),
        )
        if mirror.name in by_name:
            result[slot.name] = mirror.name
    return result


def _unique_mirror_pairs(pins: list[ExtractedPin]) -> list[dict[str, str]]:
    pin_names = {pin.name for pin in pins}
    pairs: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for pin in pins:
        if pin.mirrored_pin is None or pin.mirrored_pin not in pin_names:
            continue
        key = tuple(sorted((pin.name, pin.mirrored_pin)))
        if key in seen:
            continue
        seen.add(key)
        pairs.append({"pin_a": key[0], "pin_b": key[1]})
    return pairs


def _net_fixed_points(net: Any, *, exclude_bterm_name: str) -> list[Point]:
    points: list[Point] = []
    for iterm in _safe_iter(_safe_call(net, "getITerms")):
        point = _iterm_point(iterm)
        if point is not None:
            points.append(point)
    for bterm in _safe_iter(_safe_call(net, "getBTerms")):
        name = _safe_str(_safe_call(bterm, "getName"))
        if name == exclude_bterm_name:
            continue
        point = _bterm_point(bterm)
        if point is not None:
            points.append(point)
    return points


def _iterm_point(iterm: Any) -> Point | None:
    avg = _safe_call(iterm, "getAvgXY")
    if isinstance(avg, (list, tuple)) and len(avg) >= 3 and bool(avg[0]):
        return Point(int(avg[1]), int(avg[2]))
    box = _safe_call(iterm, "getBBox")
    rect = _rect_or_none(box)
    if rect is not None:
        return rect.center
    inst = _safe_call(iterm, "getInst")
    box = _safe_call(inst, "getBBox")
    rect = _rect_or_none(box)
    if rect is not None:
        return rect.center
    loc = _safe_call(inst, "getLocation")
    if isinstance(loc, (list, tuple)) and len(loc) >= 2:
        return Point(int(loc[0]), int(loc[1]))
    return None


def _bterm_point(bterm: Any) -> Point | None:
    boxes = _bterm_boxes(bterm)
    if boxes:
        xs: list[int] = []
        ys: list[int] = []
        for rect in boxes:
            xs.extend([rect.x0, rect.x1])
            ys.extend([rect.y0, rect.y1])
        return Point((min(xs) + max(xs)) // 2, (min(ys) + max(ys)) // 2)
    rect = _rect_or_none(_safe_call(bterm, "getBBox"))
    return None if rect is None else rect.center


def _bterm_layer(bterm: Any) -> str | None:
    for box in _raw_bterm_boxes(bterm):
        layer = _safe_call(box, "getTechLayer")
        name = _safe_str(_safe_call(layer, "getName"))
        if name:
            return name
    return None


def _bterm_boxes(bterm: Any) -> list[Rect]:
    return [rect for rect in (_rect_or_none(box) for box in _raw_bterm_boxes(bterm)) if rect is not None]


def _raw_bterm_boxes(bterm: Any) -> list[Any]:
    boxes: list[Any] = []
    direct_box = _safe_call(bterm, "getBBox")
    if direct_box is not None:
        boxes.append(direct_box)
    for bpin in _safe_iter(_safe_call(bterm, "getBPins")):
        bpin_box = _safe_call(bpin, "getBBox")
        if bpin_box is not None:
            boxes.append(bpin_box)
        boxes.extend(_safe_iter(_safe_call(bpin, "getBoxes")))
    boxes.extend(_safe_iter(_safe_call(bterm, "getBoxes")))
    return boxes


def _rect_or_none(obj: Any) -> Rect | None:
    if obj is None:
        return None
    if isinstance(obj, Rect):
        return obj
    methods = ("xMin", "yMin", "xMax", "yMax")
    values = [_safe_call(obj, name) for name in methods]
    if all(value is not None for value in values):
        rect = Rect(*(int(value) for value in values))
        if rect.x0 == rect.x1 and rect.y0 == rect.y1:
            return None
        return rect
    if isinstance(obj, (list, tuple)) and len(obj) >= 4:
        return Rect(int(obj[0]), int(obj[1]), int(obj[2]), int(obj[3]))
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


def _safe_str(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def _safe_bool(value: Any) -> bool:
    try:
        return bool(value)
    except Exception:
        return False


def _sanitize_slot_source(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in name)[:80]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract an M5 PPL IO-pin assignment LP from a placed IO ODB.")
    parser.add_argument("--odb", required=True, type=Path, help="Input ODB after place_pins.")
    parser.add_argument("--out-input", required=True, type=Path, help="Output PPL assignment JSON payload.")
    parser.add_argument("--out-lp", required=True, type=Path, help="Output gpu-boyd.lp.v1 artifact.")
    parser.add_argument("--out-json", required=True, type=Path, help="Output extraction/formulation summary.")
    parser.add_argument("--platform", default="unknown")
    parser.add_argument("--design-name", default="unknown")
    parser.add_argument("--label", default="ppl-real-assignment")
    parser.add_argument("--cost-unit", choices=("micron", "dbu"), default="micron")
    parser.add_argument("--same-layer-only", action="store_true")
    parser.add_argument("--same-edge-only", action="store_true")
    parser.add_argument(
        "--max-candidate-slots-per-pin",
        type=int,
        default=None,
        help=(
            "Optional per-pin candidate cap. The current stock slot is retained when it "
            "passes the layer/edge filters; remaining candidates are nearest current slots."
        ),
    )
    parser.add_argument(
        "--stock-change-penalty",
        type=float,
        default=0.0,
        help=(
            "Optional additive objective penalty, in --cost-unit units, for assigning a pin to "
            "any non-stock slot. The stock slot remains zero-penalty."
        ),
    )
    args = parser.parse_args(argv)

    payload = extract_from_odb(
        args.odb,
        platform=args.platform,
        design_name=args.design_name,
        label=args.label,
        cost_unit=args.cost_unit,
        same_layer_only=args.same_layer_only,
        same_edge_only=args.same_edge_only,
        max_candidate_slots_per_pin=args.max_candidate_slots_per_pin,
        stock_change_penalty=args.stock_change_penalty,
    )
    problem, summary = build_ppl_assignment_lp(payload)
    write_json(args.out_input, payload)
    save_lp(problem, args.out_lp)
    write_json(
        args.out_json,
        {
            "payload_schema": SCHEMA,
            "problem": problem.summary(),
            **summary,
            "stock_assignment": payload["stock_assignment"],
            "extraction": payload["extraction"],
        },
    )
    print(
        json.dumps(
            {
                "schema": problem.summary()["schema"],
                "name": problem.name,
                "n_vars": problem.n_vars,
                "n_rows": problem.n_rows,
                "nnz": problem.nnz,
                "pin_count": summary["counts"]["pin_count"],
                "slot_count": summary["counts"]["slot_count"],
                "stock_objective": payload["stock_assignment"]["objective"],
                "cost_unit": payload["stock_assignment"]["cost_unit"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    main()
