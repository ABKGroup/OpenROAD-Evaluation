#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from typing import Any

BRIDGE_DIR = Path(__file__).resolve().parents[1]
if str(BRIDGE_DIR) not in sys.path:
    sys.path.insert(0, str(BRIDGE_DIR))

import numpy as np

from orfs.common import write_json
from solvers.canon import load_lp


@dataclass(frozen=True, order=True)
class GuideBox:
    x0: int
    y0: int
    x1: int
    y1: int
    layer: str


def load_npz(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def scalar_bool(value: Any) -> bool:
    return bool(np.asarray(value).item())


def scalar_str(value: Any) -> str:
    return str(np.asarray(value).item())


def grid_step(grid: np.ndarray) -> int:
    values = np.asarray(grid, dtype=np.int64)
    if values.size < 2:
        return 1
    diffs = np.diff(values)
    positive = diffs[diffs > 0]
    if positive.size == 0:
        return 1
    return int(round(float(np.median(positive))))


def grid_boundary(grid: np.ndarray, idx: int) -> int:
    values = np.asarray(grid, dtype=np.int64)
    if values.size == 0:
        raise ValueError("GCell grid boundary array is empty")
    if idx < 0:
        step = grid_step(values)
        return int(values[0] + idx * step)
    if idx < values.size:
        return int(values[idx])
    step = grid_step(values)
    return int(values[-1] + (idx - values.size + 1) * step)


def gcell_box(x_grid: np.ndarray, y_grid: np.ndarray, gx: int, gy: int, layer: str) -> GuideBox:
    return GuideBox(
        grid_boundary(x_grid, gx),
        grid_boundary(y_grid, gy),
        grid_boundary(x_grid, gx + 1),
        grid_boundary(y_grid, gy + 1),
        layer,
    )


def expand_guide_box(
    box: GuideBox,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    margin_gcells: int,
) -> GuideBox:
    if margin_gcells <= 0:
        return box
    x_values = np.asarray(x_grid, dtype=np.int64)
    y_values = np.asarray(y_grid, dtype=np.int64)
    x_min = grid_boundary(x_values, 0)
    y_min = grid_boundary(y_values, 0)
    x_max = grid_boundary(x_values, int(x_values.size))
    y_max = grid_boundary(y_values, int(y_values.size))
    x_margin = margin_gcells * grid_step(x_values)
    y_margin = margin_gcells * grid_step(y_values)
    return GuideBox(
        max(x_min, int(box.x0) - x_margin),
        max(y_min, int(box.y0) - y_margin),
        min(x_max, int(box.x1) + x_margin),
        min(y_max, int(box.y1) + y_margin),
        box.layer,
    )


def edge_span_box(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    direction: str,
    gx: int,
    gy: int,
    layer: str,
) -> GuideBox:
    if direction == "H":
        return GuideBox(
            grid_boundary(x_grid, gx),
            grid_boundary(y_grid, gy),
            grid_boundary(x_grid, gx + 2),
            grid_boundary(y_grid, gy + 1),
            layer,
        )
    if direction == "V":
        return GuideBox(
            grid_boundary(x_grid, gx),
            grid_boundary(y_grid, gy),
            grid_boundary(x_grid, gx + 1),
            grid_boundary(y_grid, gy + 2),
            layer,
        )
    raise ValueError(f"Unsupported edge direction {direction!r}")


def select_direction_layer(layers: list[dict[str, Any]], direction: str) -> str:
    matches = [layer for layer in layers if str(layer.get("direction")) == direction]
    positive = [layer for layer in matches if float(layer.get("capacity_sum", 0.0)) > 0.0]
    candidates = positive or matches
    if not candidates:
        raise ValueError(f"No routing layer found for direction {direction!r}")
    best = sorted(candidates, key=lambda layer: int(layer.get("routing_level", 0)))[0]
    return str(best["name"])


def select_layers(
    metadata: dict[str, Any],
    *,
    horizontal_layer: str | None = None,
    vertical_layer: str | None = None,
    local_layer: str | None = None,
) -> dict[str, str]:
    layers = list(metadata.get("layers", []))
    h_layer = horizontal_layer or select_direction_layer(layers, "HORIZONTAL")
    v_layer = vertical_layer or select_direction_layer(layers, "VERTICAL")
    if local_layer is None:
        selected = [layer for layer in layers if str(layer.get("name")) in {h_layer, v_layer}]
        if selected:
            local = str(sorted(selected, key=lambda layer: int(layer.get("routing_level", 0)))[0]["name"])
        else:
            local = v_layer
    else:
        local = local_layer
    return {"H": h_layer, "V": v_layer, "local": local}


def candidate_edges(maps: dict[str, Any], candidate_idx: int) -> np.ndarray:
    indptr = np.asarray(maps["candidate_edge_indptr"], dtype=np.int64)
    indices = np.asarray(maps["candidate_edge_indices"], dtype=np.int64)
    return indices[indptr[candidate_idx] : indptr[candidate_idx + 1]]


def candidate_pin_gcells(maps: dict[str, Any], net_idx: int) -> list[tuple[int, int]]:
    pin_net = np.asarray(maps["pin_net"], dtype=np.int64)
    pin_gx = np.asarray(maps["pin_gx"], dtype=np.int64)
    pin_gy = np.asarray(maps["pin_gy"], dtype=np.int64)
    cells = [(int(gx), int(gy)) for gx, gy in zip(pin_gx[pin_net == net_idx], pin_gy[pin_net == net_idx])]
    seen: set[tuple[int, int]] = set()
    unique: list[tuple[int, int]] = []
    for cell in cells:
        if cell not in seen:
            seen.add(cell)
            unique.append(cell)
    return unique


def parse_layer_list(value: str | None) -> tuple[str, ...]:
    if value is None:
        return ()
    layers = tuple(layer.strip() for layer in value.split(",") if layer.strip())
    if not layers:
        raise ValueError("Layer list must contain at least one non-empty layer name")
    return layers


def parse_name_filter(value: str | None) -> tuple[str, ...]:
    if value is None:
        return ()
    names: list[str] = []
    seen: set[str] = set()
    for raw_name in value.split(","):
        name = raw_name.strip()
        if not name or name in seen:
            continue
        names.append(name)
        seen.add(name)
    if not names:
        raise ValueError("Candidate-name filter must contain at least one non-empty name")
    return tuple(names)


def parse_guide_file(path: Path) -> dict[str, list[GuideBox]]:
    guides: dict[str, list[GuideBox]] = {}
    current_net: str | None = None
    in_boxes = False
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if current_net is None:
            if line in {"(", ")"}:
                raise ValueError(f"{path}:{line_number}: expected net name, got {line!r}")
            current_net = line
            guides.setdefault(current_net, [])
            continue
        if not in_boxes:
            if line != "(":
                raise ValueError(f"{path}:{line_number}: expected '(' after net {current_net!r}")
            in_boxes = True
            continue
        if line == ")":
            current_net = None
            in_boxes = False
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"{path}:{line_number}: expected guide box 'x0 y0 x1 y1 layer'")
        try:
            x0, y0, x1, y1 = (int(parts[idx]) for idx in range(4))
        except ValueError as exc:
            raise ValueError(f"{path}:{line_number}: guide coordinates must be integers") from exc
        if x1 < x0 or y1 < y0:
            raise ValueError(f"{path}:{line_number}: guide box has inverted coordinates")
        guides[current_net].append(GuideBox(x0, y0, x1, y1, parts[4]))
    if current_net is not None:
        raise ValueError(f"{path}: unterminated guide block for net {current_net!r}")
    return guides


def boxes_overlap(a: GuideBox, b: GuideBox, *, layer_sensitive: bool = False) -> bool:
    if layer_sensitive and a.layer != b.layer:
        return False
    return max(a.x0, b.x0) < min(a.x1, b.x1) and max(a.y0, b.y0) < min(a.y1, b.y1)


def select_union_boxes(
    generated_boxes: list[GuideBox],
    source_boxes: list[GuideBox],
    *,
    mode: str,
    layer_sensitive: bool = False,
) -> list[GuideBox]:
    if mode == "all":
        return list(source_boxes)
    if mode == "overlap":
        return [
            source_box
            for source_box in source_boxes
            if any(boxes_overlap(source_box, generated_box, layer_sensitive=layer_sensitive) for generated_box in generated_boxes)
        ]
    raise ValueError(f"Unsupported union guide mode {mode!r}")


def pin_access_boxes(
    maps: dict[str, Any],
    net_idx: int,
    layers: tuple[str, ...],
) -> list[GuideBox]:
    x_grid = np.asarray(maps["x_grid"], dtype=np.int64)
    y_grid = np.asarray(maps["y_grid"], dtype=np.int64)
    boxes: list[GuideBox] = []
    for gx, gy in candidate_pin_gcells(maps, net_idx):
        for layer in layers:
            boxes.append(gcell_box(x_grid, y_grid, gx, gy, layer))
    return boxes


def boxes_for_candidate(
    maps: dict[str, Any],
    candidate_idx: int,
    *,
    layer_names: dict[str, str],
    include_endpoint_boxes: bool,
    pin_access_layers: tuple[str, ...] = (),
    guide_margin_gcells: int = 0,
) -> list[GuideBox]:
    x_grid = np.asarray(maps["x_grid"], dtype=np.int64)
    y_grid = np.asarray(maps["y_grid"], dtype=np.int64)
    candidate_net = np.asarray(maps["candidate_net"], dtype=np.int64)
    edge_direction = np.asarray(maps["edge_direction"]).astype(str)
    edge_x = np.asarray(maps["edge_x"], dtype=np.int64)
    edge_y = np.asarray(maps["edge_y"], dtype=np.int64)

    edge_ids = candidate_edges(maps, candidate_idx)
    boxes: list[GuideBox] = []
    net_idx = int(candidate_net[candidate_idx])
    if edge_ids.size == 0:
        for gx, gy in candidate_pin_gcells(maps, net_idx):
            boxes.append(gcell_box(x_grid, y_grid, gx, gy, layer_names["local"]))
        boxes.extend(pin_access_boxes(maps, net_idx, pin_access_layers))
        return sorted(set(boxes))

    boxes.extend(pin_access_boxes(maps, net_idx, pin_access_layers))
    for edge_id_value in edge_ids:
        edge_id = int(edge_id_value)
        direction = str(edge_direction[edge_id])
        if direction not in {"H", "V"}:
            continue
        gx = int(edge_x[edge_id])
        gy = int(edge_y[edge_id])
        layer = layer_names[direction]
        span_box = edge_span_box(x_grid, y_grid, direction, gx, gy, layer)
        boxes.append(expand_guide_box(span_box, x_grid, y_grid, guide_margin_gcells))
        if include_endpoint_boxes:
            boxes.append(gcell_box(x_grid, y_grid, gx, gy, layer))
            if direction == "H":
                boxes.append(gcell_box(x_grid, y_grid, gx + 1, gy, layer))
            else:
                boxes.append(gcell_box(x_grid, y_grid, gx, gy + 1, layer))
    return sorted(set(boxes))


def try_merge_boxes(a: GuideBox, b: GuideBox) -> GuideBox | None:
    if a.layer != b.layer:
        return None
    if a.y0 == b.y0 and a.y1 == b.y1 and max(a.x0, b.x0) <= min(a.x1, b.x1):
        return GuideBox(min(a.x0, b.x0), a.y0, max(a.x1, b.x1), a.y1, a.layer)
    if a.x0 == b.x0 and a.x1 == b.x1 and max(a.y0, b.y0) <= min(a.y1, b.y1):
        return GuideBox(a.x0, min(a.y0, b.y0), a.x1, max(a.y1, b.y1), a.layer)
    return None


def merge_guide_boxes(boxes: list[GuideBox]) -> list[GuideBox]:
    merged = sorted(set(boxes))
    while True:
        for i, first in enumerate(merged):
            for j in range(i + 1, len(merged)):
                joined = try_merge_boxes(first, merged[j])
                if joined is None:
                    continue
                next_boxes = merged[:i] + merged[i + 1 : j] + merged[j + 1 :] + [joined]
                merged = sorted(set(next_boxes))
                break
            else:
                continue
            break
        else:
            return merged


def choose_candidates(
    maps: dict[str, Any],
    route_x: np.ndarray,
    *,
    min_confidence: float,
) -> tuple[list[int | None], dict[str, Any]]:
    candidate_net = np.asarray(maps["candidate_net"], dtype=np.int64)
    candidate_local = np.asarray(maps["candidate_local_index"], dtype=np.int64)
    candidate_cost = np.asarray(maps["candidate_cost"], dtype=float)
    net_names = np.asarray(maps["net_names"]).astype(str)
    if route_x.shape[0] != candidate_net.shape[0]:
        raise ValueError("Route solution length does not match candidate count")

    by_net: list[list[int]] = [[] for _ in range(net_names.shape[0])]
    for idx, net_idx_value in enumerate(candidate_net):
        by_net[int(net_idx_value)].append(idx)

    selected: list[int | None] = []
    confidences: list[float] = []
    skipped: list[str] = []
    for net_idx, candidate_indices in enumerate(by_net):
        if not candidate_indices:
            selected.append(None)
            skipped.append(str(net_names[net_idx]))
            continue
        best_idx = min(
            candidate_indices,
            key=lambda idx: (
                -float(route_x[idx]),
                float(candidate_cost[idx]),
                int(candidate_local[idx]),
                idx,
            ),
        )
        confidence = float(route_x[best_idx])
        confidences.append(confidence)
        if confidence < min_confidence:
            selected.append(None)
            skipped.append(str(net_names[net_idx]))
        else:
            selected.append(best_idx)

    fractional = int(((route_x > 1e-6) & (route_x < 1.0 - 1e-6)).sum())
    emitted_conf = [float(route_x[idx]) for idx in selected if idx is not None]
    report = {
        "nets_total": int(net_names.shape[0]),
        "nets_emitted": int(sum(idx is not None for idx in selected)),
        "nets_skipped": int(sum(idx is None for idx in selected)),
        "skipped_net_names_sample": skipped[:20],
        "fractional_route_variables": fractional,
        "max_candidate_value": float(np.max(route_x)) if route_x.size else 0.0,
        "min_selected_confidence": float(min(emitted_conf)) if emitted_conf else None,
        "mean_selected_confidence": float(np.mean(emitted_conf)) if emitted_conf else None,
        "min_best_confidence": float(min(confidences)) if confidences else None,
    }
    return selected, report


def filter_selected_candidates_by_name(
    maps: dict[str, Any],
    selected: list[int | None],
    allowed_names: tuple[str, ...],
) -> tuple[list[int | None], dict[str, Any]]:
    allowed = set(allowed_names)
    if not allowed:
        return list(selected), {
            "enabled": False,
            "allowed_names": [],
            "nets_before_filter": int(sum(candidate_idx is not None for candidate_idx in selected)),
            "nets_after_filter": int(sum(candidate_idx is not None for candidate_idx in selected)),
            "nets_skipped_by_filter": 0,
            "skipped_candidates_sample": [],
        }

    candidate_name = np.asarray(maps["candidate_name"]).astype(str)
    net_names = np.asarray(maps["net_names"]).astype(str)
    filtered: list[int | None] = []
    skipped: list[dict[str, Any]] = []
    for net_idx, candidate_idx in enumerate(selected):
        if candidate_idx is None:
            filtered.append(None)
            continue
        name = str(candidate_name[int(candidate_idx)])
        if name in allowed:
            filtered.append(int(candidate_idx))
            continue
        filtered.append(None)
        skipped.append(
            {
                "net": str(net_names[net_idx]),
                "candidate_index": int(candidate_idx),
                "candidate_name": name,
            }
        )

    return filtered, {
        "enabled": True,
        "allowed_names": list(allowed_names),
        "nets_before_filter": int(sum(candidate_idx is not None for candidate_idx in selected)),
        "nets_after_filter": int(sum(candidate_idx is not None for candidate_idx in filtered)),
        "nets_skipped_by_filter": len(skipped),
        "skipped_candidates_sample": skipped[:20],
    }


def filter_selected_candidates_by_top_benefit(
    maps: dict[str, Any],
    selected: list[int | None],
    *,
    reference_candidate_name: str,
    max_overlays: int,
    max_lp_raw_boxes: int | None = None,
    layer_names: dict[str, str] | None = None,
    include_endpoint_boxes: bool = True,
    pin_access_layers: tuple[str, ...] = (),
    guide_margin_gcells: int = 0,
) -> tuple[list[int | None], dict[str, Any]]:
    if max_lp_raw_boxes is not None and layer_names is None:
        raise ValueError("layer_names is required when max_lp_raw_boxes is set")
    candidate_net = np.asarray(maps["candidate_net"], dtype=np.int64)
    candidate_name = np.asarray(maps["candidate_name"]).astype(str)
    candidate_cost = np.asarray(maps["candidate_cost"], dtype=float)
    net_names = np.asarray(maps["net_names"]).astype(str)

    reference_by_net: dict[int, tuple[int, float]] = {}
    for candidate_idx, net_idx_value in enumerate(candidate_net):
        if str(candidate_name[candidate_idx]) != reference_candidate_name:
            continue
        net_idx = int(net_idx_value)
        cost = float(candidate_cost[candidate_idx])
        current = reference_by_net.get(net_idx)
        if current is None or cost < current[1] or (cost == current[1] and candidate_idx < current[0]):
            reference_by_net[net_idx] = (candidate_idx, cost)

    skipped_no_reference = 0
    skipped_reference_selected = 0
    skipped_nonpositive = 0
    skipped_lp_raw_boxes = 0
    skipped_lp_raw_boxes_sample: list[dict[str, Any]] = []
    positive: list[dict[str, Any]] = []
    for net_idx, candidate_idx in enumerate(selected):
        if candidate_idx is None:
            continue
        candidate_idx = int(candidate_idx)
        name = str(candidate_name[candidate_idx])
        if name == reference_candidate_name:
            skipped_reference_selected += 1
            continue
        reference = reference_by_net.get(net_idx)
        if reference is None:
            skipped_no_reference += 1
            continue
        reference_idx, reference_cost = reference
        selected_cost = float(candidate_cost[candidate_idx])
        benefit = reference_cost - selected_cost
        if benefit <= 0.0:
            skipped_nonpositive += 1
            continue
        lp_raw_boxes = None
        if max_lp_raw_boxes is not None:
            assert layer_names is not None
            lp_raw_boxes = len(
                boxes_for_candidate(
                    maps,
                    candidate_idx,
                    layer_names=layer_names,
                    include_endpoint_boxes=include_endpoint_boxes,
                    pin_access_layers=pin_access_layers,
                    guide_margin_gcells=guide_margin_gcells,
                )
            )
            if lp_raw_boxes > max_lp_raw_boxes:
                skipped_lp_raw_boxes += 1
                if len(skipped_lp_raw_boxes_sample) < 20:
                    skipped_lp_raw_boxes_sample.append(
                        {
                            "net": str(net_names[net_idx]),
                            "candidate_index": candidate_idx,
                            "candidate_name": name,
                            "benefit": float(benefit),
                            "lp_raw_guide_boxes": int(lp_raw_boxes),
                        }
                    )
                continue
        positive.append(
            {
                "net_index": int(net_idx),
                "net": str(net_names[net_idx]),
                "candidate_index": candidate_idx,
                "candidate_name": name,
                "selected_cost": selected_cost,
                "reference_candidate_index": int(reference_idx),
                "reference_cost": reference_cost,
                "benefit": float(benefit),
                **({"lp_raw_guide_boxes": int(lp_raw_boxes)} if lp_raw_boxes is not None else {}),
            }
        )

    positive.sort(key=lambda item: (-float(item["benefit"]), str(item["net"]), int(item["candidate_index"])))
    keep = {int(item["net_index"]) for item in positive[:max_overlays]}
    filtered = [int(candidate_idx) if candidate_idx is not None and net_idx in keep else None for net_idx, candidate_idx in enumerate(selected)]
    emitted = positive[:max_overlays]

    report = {
        "enabled": True,
        "reference_candidate_name": reference_candidate_name,
        "max_overlays": int(max_overlays),
        "max_lp_raw_boxes": max_lp_raw_boxes,
        "positive_candidates": len(positive),
        "emitted_overlay_nets": len(emitted),
        "benefit_sum_all_positive": float(sum(float(item["benefit"]) for item in positive)),
        "benefit_sum_emitted": float(sum(float(item["benefit"]) for item in emitted)),
        "benefit_min_emitted": float(min(float(item["benefit"]) for item in emitted)) if emitted else None,
        "skipped_no_reference": skipped_no_reference,
        "skipped_reference_selected": skipped_reference_selected,
        "skipped_nonpositive": skipped_nonpositive,
        "skipped_lp_raw_boxes": skipped_lp_raw_boxes,
        "skipped_lp_raw_boxes_sample": skipped_lp_raw_boxes_sample,
        "overlay_sample": [
            {key: value for key, value in item.items() if key != "net_index"} for item in emitted[:20]
        ],
    }
    return filtered, report


def rounded_usage_report(problem: Any, maps: dict[str, Any], selected: list[int | None]) -> dict[str, Any]:
    route_vars = int(problem.metadata["route_variables"])
    rounded_x = np.zeros(route_vars, dtype=float)
    for candidate_idx in selected:
        if candidate_idx is not None:
            rounded_x[int(candidate_idx)] = 1.0

    route_cost = float(problem.c[:route_vars] @ rounded_x)
    if problem.a_ub is None or problem.b_ub is None or problem.a_ub.shape[0] == 0:
        return {
            "rounded_route_cost": route_cost,
            "capacity_rows": 0,
            "total_usage": 0.0,
            "total_overflow": 0.0,
            "max_overflow": 0.0,
            "max_utilization": 0.0,
            "overflow_row_count": 0,
        }

    route_matrix = problem.a_ub[:, :route_vars]
    usage = np.asarray(route_matrix @ rounded_x, dtype=float).reshape(-1)
    capacity = np.asarray(problem.b_ub, dtype=float)
    overflow = np.maximum(0.0, usage - capacity)
    utilization = np.divide(usage, capacity, out=np.zeros_like(usage), where=capacity > 0.0)
    capacity_edge_ids = np.asarray(maps["capacity_edge_ids"], dtype=np.int64)
    top_overflow_rows = np.argsort(-overflow)[:10]
    top_overflows = [
        {
            "row": int(row),
            "edge_id": int(capacity_edge_ids[row]) if row < capacity_edge_ids.shape[0] else None,
            "usage": float(usage[row]),
            "capacity": float(capacity[row]),
            "overflow": float(overflow[row]),
            "utilization": float(utilization[row]),
        }
        for row in top_overflow_rows
        if overflow[row] > 1e-9
    ]
    return {
        "rounded_route_cost": route_cost,
        "capacity_rows": int(problem.a_ub.shape[0]),
        "total_usage": float(usage.sum()),
        "total_overflow": float(overflow.sum()),
        "max_overflow": float(overflow.max()) if overflow.size else 0.0,
        "max_utilization": float(utilization.max()) if utilization.size else 0.0,
        "overflow_row_count": int((overflow > 1e-9).sum()),
        "top_overflows": top_overflows,
    }


def build_candidate_groups(maps: dict[str, Any]) -> list[list[int]]:
    candidate_net = np.asarray(maps["candidate_net"], dtype=np.int64)
    net_names = np.asarray(maps["net_names"]).astype(str)
    groups: list[list[int]] = [[] for _ in range(net_names.shape[0])]
    for idx, net_idx_value in enumerate(candidate_net):
        groups[int(net_idx_value)].append(idx)
    return groups


def add_sparse_column(
    matrix: Any,
    usage: np.ndarray,
    column: int,
    *,
    scale: float = 1.0,
) -> None:
    start = int(matrix.indptr[column])
    end = int(matrix.indptr[column + 1])
    if start == end:
        return
    np.add.at(usage, matrix.indices[start:end], scale * matrix.data[start:end])


def sparse_column_delta(matrix: Any, current_idx: int | None, alt_idx: int) -> tuple[np.ndarray, np.ndarray]:
    row_parts: list[np.ndarray] = []
    value_parts: list[np.ndarray] = []
    if current_idx is not None:
        cur_start = int(matrix.indptr[current_idx])
        cur_end = int(matrix.indptr[current_idx + 1])
        if cur_start != cur_end:
            row_parts.append(matrix.indices[cur_start:cur_end])
            value_parts.append(-matrix.data[cur_start:cur_end])
    alt_start = int(matrix.indptr[alt_idx])
    alt_end = int(matrix.indptr[alt_idx + 1])
    if alt_start != alt_end:
        row_parts.append(matrix.indices[alt_start:alt_end])
        value_parts.append(matrix.data[alt_start:alt_end])
    if not row_parts:
        return np.asarray([], dtype=np.int64), np.asarray([], dtype=float)

    rows = np.concatenate(row_parts).astype(np.int64, copy=False)
    values = np.concatenate(value_parts).astype(float, copy=False)
    unique_rows, inverse = np.unique(rows, return_inverse=True)
    delta = np.zeros(unique_rows.shape[0], dtype=float)
    np.add.at(delta, inverse, values)
    nonzero = np.abs(delta) > 1e-12
    return unique_rows[nonzero], delta[nonzero]


def repair_overflow(
    problem: Any,
    maps: dict[str, Any],
    selected: list[int | None],
    *,
    max_iterations: int = 100,
    tolerance: float = 1e-9,
) -> tuple[list[int | None], dict[str, Any]]:
    if problem.a_ub is None or problem.b_ub is None or problem.a_ub.shape[0] == 0:
        return selected, {
            "enabled": True,
            "status": "no_capacity_rows",
            "initial_total_overflow": 0.0,
            "final_total_overflow": 0.0,
            "iterations": 0,
            "changes": [],
        }

    route_vars = int(problem.metadata["route_variables"])
    route_matrix = problem.a_ub[:, :route_vars].tocsc()
    capacity = np.asarray(problem.b_ub, dtype=float)
    repaired = list(selected)
    usage = np.zeros(route_matrix.shape[0], dtype=float)
    for candidate_idx in repaired:
        if candidate_idx is not None:
            add_sparse_column(route_matrix, usage, int(candidate_idx))
    overflow = np.maximum(0.0, usage - capacity)
    initial_overflow = float(overflow.sum())
    if initial_overflow <= tolerance:
        return repaired, {
            "enabled": True,
            "status": "already_feasible",
            "initial_total_overflow": initial_overflow,
            "final_total_overflow": initial_overflow,
            "iterations": 0,
            "changes": [],
        }

    groups = build_candidate_groups(maps)
    net_names = np.asarray(maps["net_names"]).astype(str)
    candidate_name = np.asarray(maps["candidate_name"]).astype(str)
    candidate_cost = np.asarray(maps["candidate_cost"], dtype=float)
    changes: list[dict[str, Any]] = []

    for iteration in range(max_iterations):
        current_total = float(overflow.sum())
        if current_total <= tolerance:
            break

        best: dict[str, Any] | None = None
        for net_idx, candidate_indices in enumerate(groups):
            current_idx = repaired[net_idx]
            if current_idx is None:
                continue
            for alt_idx in candidate_indices:
                if alt_idx == current_idx:
                    continue
                rows, delta = sparse_column_delta(route_matrix, int(current_idx), int(alt_idx))
                if rows.size == 0:
                    continue
                old_overflow = float(overflow[rows].sum())
                if old_overflow <= tolerance:
                    continue
                new_overflow = np.maximum(0.0, usage[rows] + delta - capacity[rows])
                reduction = old_overflow - float(new_overflow.sum())
                if reduction <= tolerance:
                    continue
                cost_delta = float(candidate_cost[alt_idx] - candidate_cost[int(current_idx)])
                candidate = {
                    "net_idx": int(net_idx),
                    "from_candidate": int(current_idx),
                    "to_candidate": int(alt_idx),
                    "rows": rows,
                    "delta": delta,
                    "overflow_reduction": reduction,
                    "cost_delta": cost_delta,
                }
                if best is None:
                    best = candidate
                    continue
                best_key = (
                    -best["overflow_reduction"],
                    best["cost_delta"],
                    best["net_idx"],
                    best["to_candidate"],
                )
                candidate_key = (-reduction, cost_delta, int(net_idx), int(alt_idx))
                if candidate_key < best_key:
                    best = candidate

        if best is None:
            break

        usage[best["rows"]] += best["delta"]
        overflow = np.maximum(0.0, usage - capacity)
        repaired[best["net_idx"]] = best["to_candidate"]
        changes.append(
            {
                "iteration": iteration + 1,
                "net": str(net_names[best["net_idx"]]),
                "from_candidate": best["from_candidate"],
                "from_candidate_name": str(candidate_name[best["from_candidate"]]),
                "to_candidate": best["to_candidate"],
                "to_candidate_name": str(candidate_name[best["to_candidate"]]),
                "overflow_reduction": float(best["overflow_reduction"]),
                "cost_delta": float(best["cost_delta"]),
                "remaining_total_overflow": float(overflow.sum()),
            }
        )

    final_overflow = float(overflow.sum())
    status = "repaired" if final_overflow <= tolerance else "stalled"
    return repaired, {
        "enabled": True,
        "status": status,
        "initial_total_overflow": initial_overflow,
        "final_total_overflow": final_overflow,
        "iterations": len(changes),
        "changes": changes[:50],
        "changes_truncated": len(changes) > 50,
    }


def write_guide_file(
    path: Path,
    maps: dict[str, Any],
    selected: list[int | None],
    *,
    layer_names: dict[str, str],
    include_endpoint_boxes: bool,
    merge_boxes: bool = False,
    pin_access_layers: tuple[str, ...] = (),
    guide_margin_gcells: int = 0,
    union_guides: dict[str, list[GuideBox]] | None = None,
    union_guide_file: Path | None = None,
    union_guide_mode: str = "overlap",
    union_guide_layer_sensitive: bool = False,
    fallback_guides: dict[str, list[GuideBox]] | None = None,
    fallback_guide_file: Path | None = None,
    emit_all_fallback_guide_nets: bool = False,
    exact_source_guides: dict[str, list[GuideBox]] | None = None,
    exact_source_guide_file: Path | None = None,
    exact_source_candidate_names: tuple[str, ...] = (),
) -> dict[str, Any]:
    if union_guides is not None and union_guide_mode not in {"all", "overlap"}:
        raise ValueError("union_guide_mode must be 'all' or 'overlap'")
    path.parent.mkdir(parents=True, exist_ok=True)
    net_names = np.asarray(maps["net_names"]).astype(str)
    candidate_name = np.asarray(maps["candidate_name"]).astype(str)
    total_boxes = 0
    raw_total_boxes = 0
    lp_raw_total_boxes = 0
    union_raw_total_boxes = 0
    fallback_raw_total_boxes = 0
    fallback_extra_raw_total_boxes = 0
    exact_source_raw_total_boxes = 0
    union_source_boxes_considered = 0
    union_nets_with_additions = 0
    fallback_nets_emitted = 0
    fallback_extra_nets_emitted = 0
    exact_source_nets_emitted = 0
    max_boxes = 0
    emitted_candidates: list[dict[str, Any]] = []
    exact_source_candidate_set = set(exact_source_candidate_names)
    emitted_net_names: set[str] = set()
    with path.open("w", encoding="utf-8") as fout:
        for net_idx, candidate_idx in enumerate(selected):
            net_name = str(net_names[net_idx])
            if candidate_idx is None:
                if fallback_guides is None:
                    continue
                boxes = list(fallback_guides.get(net_name, []))
                if not boxes:
                    continue
                lp_raw_box_count = 0
                union_raw_box_count = 0
                fallback_raw_box_count = len(boxes)
                raw_box_count = fallback_raw_box_count
                fallback_nets_emitted += 1
                fallback_raw_total_boxes += fallback_raw_box_count
                source = "fallback-guide"
            else:
                selected_candidate_name = str(candidate_name[int(candidate_idx)])
                union_raw_box_count = 0
                fallback_raw_box_count = 0
                if exact_source_guides is not None and selected_candidate_name in exact_source_candidate_set:
                    boxes = list(exact_source_guides.get(net_name, []))
                    if not boxes:
                        raise ValueError(
                            f"Selected candidate {selected_candidate_name!r} for net {net_name!r} "
                            "has no boxes in exact source guide file"
                        )
                    lp_raw_box_count = 0
                    raw_box_count = len(boxes)
                    exact_source_nets_emitted += 1
                    exact_source_raw_total_boxes += raw_box_count
                    source = "exact-source-guide-candidate"
                else:
                    boxes = boxes_for_candidate(
                        maps,
                        int(candidate_idx),
                        layer_names=layer_names,
                        include_endpoint_boxes=include_endpoint_boxes,
                        pin_access_layers=pin_access_layers,
                        guide_margin_gcells=guide_margin_gcells,
                    )
                    lp_raw_box_count = len(boxes)
                    if union_guides is not None:
                        source_boxes = union_guides.get(net_name, [])
                        union_source_boxes_considered += len(source_boxes)
                        union_boxes = select_union_boxes(
                            boxes,
                            source_boxes,
                            mode=union_guide_mode,
                            layer_sensitive=union_guide_layer_sensitive,
                        )
                        union_raw_box_count = len(union_boxes)
                        if union_raw_box_count:
                            union_nets_with_additions += 1
                            boxes.extend(union_boxes)
                    raw_box_count = len(boxes)
                    if merge_boxes:
                        boxes = merge_guide_boxes(boxes)
                    source = "lp-candidate"
            if not boxes:
                continue
            emitted_net_names.add(net_name)
            lp_raw_total_boxes += lp_raw_box_count
            union_raw_total_boxes += union_raw_box_count
            raw_total_boxes += raw_box_count
            total_boxes += len(boxes)
            max_boxes = max(max_boxes, len(boxes))
            emitted_candidates.append(
                {
                    "source": source,
                    "net": net_name,
                    "candidate_index": int(candidate_idx) if candidate_idx is not None else None,
                    "candidate_name": str(candidate_name[candidate_idx]) if candidate_idx is not None else None,
                    "lp_raw_guide_boxes": lp_raw_box_count,
                    "union_raw_guide_boxes": union_raw_box_count,
                    "fallback_raw_guide_boxes": fallback_raw_box_count,
                    "raw_guide_boxes": raw_box_count,
                    "guide_boxes": len(boxes),
                }
            )
            fout.write(f"{net_names[net_idx]}\n(\n")
            for box in boxes:
                fout.write(f"{box.x0} {box.y0} {box.x1} {box.y1} {box.layer}\n")
            fout.write(")\n")
        if emit_all_fallback_guide_nets and fallback_guides is not None:
            for net_name in sorted(fallback_guides):
                if net_name in emitted_net_names:
                    continue
                boxes = list(fallback_guides.get(net_name, []))
                if not boxes:
                    continue
                fallback_raw_box_count = len(boxes)
                fallback_nets_emitted += 1
                fallback_extra_nets_emitted += 1
                fallback_raw_total_boxes += fallback_raw_box_count
                fallback_extra_raw_total_boxes += fallback_raw_box_count
                raw_total_boxes += fallback_raw_box_count
                total_boxes += len(boxes)
                max_boxes = max(max_boxes, len(boxes))
                emitted_candidates.append(
                    {
                        "source": "fallback-guide-extra",
                        "net": net_name,
                        "candidate_index": None,
                        "candidate_name": None,
                        "lp_raw_guide_boxes": 0,
                        "union_raw_guide_boxes": 0,
                        "fallback_raw_guide_boxes": fallback_raw_box_count,
                        "raw_guide_boxes": fallback_raw_box_count,
                        "guide_boxes": len(boxes),
                    }
                )
                fout.write(f"{net_name}\n(\n")
                for box in boxes:
                    fout.write(f"{box.x0} {box.y0} {box.x1} {box.y1} {box.layer}\n")
                fout.write(")\n")
    return {
        "guide_file": str(path),
        "merge_guide_boxes": bool(merge_boxes),
        "pin_access_layers": list(pin_access_layers),
        "guide_margin_gcells": int(guide_margin_gcells),
        "union_guide_file": str(union_guide_file) if union_guide_file is not None else None,
        "union_guide_mode": union_guide_mode if union_guides is not None else None,
        "union_guide_layer_sensitive": bool(union_guide_layer_sensitive) if union_guides is not None else None,
        "union_source_nets": len(union_guides) if union_guides is not None else 0,
        "union_source_boxes": sum(len(boxes) for boxes in union_guides.values()) if union_guides is not None else 0,
        "union_source_boxes_considered": union_source_boxes_considered,
        "fallback_guide_file": str(fallback_guide_file) if fallback_guide_file is not None else None,
        "fallback_source_nets": len(fallback_guides) if fallback_guides is not None else 0,
        "fallback_source_boxes": sum(len(boxes) for boxes in fallback_guides.values())
        if fallback_guides is not None
        else 0,
        "emit_all_fallback_guide_nets": bool(emit_all_fallback_guide_nets),
        "fallback_nets_emitted": fallback_nets_emitted,
        "fallback_extra_nets_emitted": fallback_extra_nets_emitted,
        "exact_source_guide_file": str(exact_source_guide_file) if exact_source_guide_file is not None else None,
        "exact_source_candidate_names": list(exact_source_candidate_names),
        "exact_source_nets": len(exact_source_guides) if exact_source_guides is not None else 0,
        "exact_source_boxes": sum(len(boxes) for boxes in exact_source_guides.values())
        if exact_source_guides is not None
        else 0,
        "exact_source_nets_emitted": exact_source_nets_emitted,
        "lp_raw_guide_boxes": lp_raw_total_boxes,
        "union_raw_guide_boxes": union_raw_total_boxes,
        "fallback_raw_guide_boxes": fallback_raw_total_boxes,
        "fallback_extra_raw_guide_boxes": fallback_extra_raw_total_boxes,
        "exact_source_raw_guide_boxes": exact_source_raw_total_boxes,
        "union_nets_with_additions": union_nets_with_additions,
        "raw_guide_boxes": raw_total_boxes,
        "guide_boxes": total_boxes,
        "max_guide_boxes_per_net": max_boxes,
        "emitted_candidates_sample": emitted_candidates[:20],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Round an M2 GRT MCF solution and emit OpenROAD guides.")
    parser.add_argument("--problem", required=True, type=Path, help="GRT LP .npz")
    parser.add_argument("--maps", required=True, type=Path, help="GRT maps .npz")
    parser.add_argument("--solution", required=True, type=Path, help="LP solution .npz")
    parser.add_argument("--guide-out", required=True, type=Path, help="Output OpenROAD guide file")
    parser.add_argument("--report", required=True, type=Path, help="Output rounding/apply report JSON")
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.999,
        help="Emit only nets whose selected candidate has at least this LP value",
    )
    parser.add_argument("--horizontal-layer", help="Override guide layer for horizontal edges")
    parser.add_argument("--vertical-layer", help="Override guide layer for vertical edges")
    parser.add_argument("--local-layer", help="Override guide layer for zero-edge local nets")
    parser.add_argument(
        "--no-edge-endpoint-boxes",
        action="store_true",
        help="Do not add one-gcell endpoint boxes next to edge-span guide boxes",
    )
    parser.add_argument(
        "--merge-guide-boxes",
        action="store_true",
        help="Merge adjacent or overlapping same-layer guide boxes per net before writing",
    )
    parser.add_argument(
        "--pin-access-layers",
        help="Comma-separated layers to add as one-gcell boxes at every pin gcell, e.g. metal1,metal2",
    )
    parser.add_argument(
        "--emit-candidate-names",
        help="Comma-separated candidate names to emit; selected nets with other candidate names are skipped",
    )
    parser.add_argument(
        "--top-benefit-reference-candidate-name",
        help="Emit only selected candidates whose route cost improves over this same-net reference candidate",
    )
    parser.add_argument(
        "--top-benefit-count",
        type=int,
        help="Maximum number of benefit-ranked overlay candidates to emit",
    )
    parser.add_argument(
        "--top-benefit-max-lp-raw-boxes",
        type=int,
        help=(
            "For top-benefit overlays, ignore selected LP candidates that would emit more than this "
            "many raw guide boxes before fallback/source-guide union."
        ),
    )
    parser.add_argument(
        "--guide-margin-gcells",
        type=int,
        default=0,
        help="Expand routed edge-span guide boxes by this many gcells in x/y before optional merging",
    )
    parser.add_argument(
        "--union-guide-file",
        type=Path,
        help="Opt-in diagnostic: also emit guide boxes parsed from this external OpenROAD guide file",
    )
    parser.add_argument(
        "--source-preserving-overlay-guide-file",
        type=Path,
        help=(
            "For emitted LP overlay candidates, also keep all same-net guide boxes from this source "
            "OpenROAD guide file. This is a semantic alias for --union-guide-file with "
            "--union-guide-mode all."
        ),
    )
    parser.add_argument(
        "--union-guide-mode",
        choices=("overlap", "all"),
        default="overlap",
        help="Select external guide boxes by same-net overlap with emitted boxes, or all same-net boxes",
    )
    parser.add_argument(
        "--union-guide-layer-sensitive",
        action="store_true",
        help="For --union-guide-mode overlap, require source/emitted guide boxes to overlap on the same layer",
    )
    parser.add_argument(
        "--fallback-guide-file-for-skipped",
        type=Path,
        help="Emit same-net boxes from this OpenROAD guide file for nets skipped by confidence or name filtering",
    )
    parser.add_argument(
        "--emit-all-fallback-guide-nets",
        action="store_true",
        help=(
            "Also emit fallback guide nets that are absent from the LP map, such as fanout-skipped "
            "nets needed by OpenROAD read_guides"
        ),
    )
    parser.add_argument(
        "--exact-source-guide-file-for-candidates",
        type=Path,
        help=(
            "Emit selected source-derived candidates from this OpenROAD guide file exactly instead of "
            "reconstructing guide boxes from their 2D edge set"
        ),
    )
    parser.add_argument(
        "--exact-source-guide-candidate-names",
        default="guide-file",
        help="Comma-separated selected candidate names that should use --exact-source-guide-file-for-candidates",
    )
    parser.add_argument(
        "--repair-overflow",
        action="store_true",
        help="Greedily switch rounded nets to alternate candidates when doing so reduces capacity overflow",
    )
    parser.add_argument(
        "--repair-overflow-max-iterations",
        type=int,
        default=100,
        help="Maximum net switches for --repair-overflow",
    )
    args = parser.parse_args()

    if not (0.0 <= args.min_confidence <= 1.0):
        parser.error("--min-confidence must be between 0 and 1")
    if args.guide_margin_gcells < 0:
        parser.error("--guide-margin-gcells must be non-negative")
    if (args.top_benefit_reference_candidate_name is None) != (args.top_benefit_count is None):
        parser.error("--top-benefit-reference-candidate-name and --top-benefit-count must be used together")
    if args.top_benefit_count is not None and args.top_benefit_count < 0:
        parser.error("--top-benefit-count must be non-negative")
    if args.top_benefit_max_lp_raw_boxes is not None and args.top_benefit_max_lp_raw_boxes < 0:
        parser.error("--top-benefit-max-lp-raw-boxes must be non-negative")

    start = time.perf_counter()
    problem = load_lp(args.problem)
    maps = load_npz(args.maps)
    solution = load_npz(args.solution)
    if not scalar_bool(solution["success"]):
        raise RuntimeError(f"Refusing to round unsuccessful solution {args.solution}")

    x = np.asarray(solution["x"], dtype=float)
    if x.shape[0] != problem.n_vars:
        raise ValueError(f"Solution length {x.shape[0]} does not match LP variable count {problem.n_vars}")
    route_vars = int(problem.metadata["route_variables"])
    route_x = x[:route_vars]
    layer_names = select_layers(
        problem.metadata,
        horizontal_layer=args.horizontal_layer,
        vertical_layer=args.vertical_layer,
        local_layer=args.local_layer,
    )
    try:
        pin_access_layers = parse_layer_list(args.pin_access_layers)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        allowed_candidate_names = parse_name_filter(args.emit_candidate_names)
    except ValueError as exc:
        parser.error(str(exc))
    union_guides = None
    union_guide_file = args.union_guide_file
    union_guide_mode = args.union_guide_mode
    source_preserving_overlay = {"enabled": False}
    if args.source_preserving_overlay_guide_file is not None:
        if args.union_guide_file is not None:
            parser.error("--source-preserving-overlay-guide-file cannot be combined with --union-guide-file")
        if not args.source_preserving_overlay_guide_file.is_file():
            parser.error(
                "--source-preserving-overlay-guide-file does not exist: "
                f"{args.source_preserving_overlay_guide_file}"
            )
        union_guide_file = args.source_preserving_overlay_guide_file
        union_guide_mode = "all"
        source_preserving_overlay = {
            "enabled": True,
            "guide_file": str(args.source_preserving_overlay_guide_file),
            "union_guide_mode": union_guide_mode,
        }
    if union_guide_file is not None:
        if not union_guide_file.is_file():
            parser.error(f"--union-guide-file does not exist: {union_guide_file}")
        union_guides = parse_guide_file(union_guide_file)
    fallback_guides = None
    if args.fallback_guide_file_for_skipped is not None:
        if not args.fallback_guide_file_for_skipped.is_file():
            parser.error(f"--fallback-guide-file-for-skipped does not exist: {args.fallback_guide_file_for_skipped}")
        fallback_guides = parse_guide_file(args.fallback_guide_file_for_skipped)
    exact_source_guides = None
    exact_source_candidate_names: tuple[str, ...] = ()
    if args.exact_source_guide_file_for_candidates is not None:
        if not args.exact_source_guide_file_for_candidates.is_file():
            parser.error(
                f"--exact-source-guide-file-for-candidates does not exist: "
                f"{args.exact_source_guide_file_for_candidates}"
            )
        try:
            exact_source_candidate_names = parse_name_filter(args.exact_source_guide_candidate_names)
        except ValueError as exc:
            parser.error(str(exc))
        exact_source_guides = parse_guide_file(args.exact_source_guide_file_for_candidates)
    selected, rounding = choose_candidates(maps, route_x, min_confidence=args.min_confidence)
    overflow_repair = {"enabled": False}
    if args.repair_overflow:
        if args.repair_overflow_max_iterations < 0:
            parser.error("--repair-overflow-max-iterations must be non-negative")
        selected, overflow_repair = repair_overflow(
            problem,
            maps,
            selected,
            max_iterations=args.repair_overflow_max_iterations,
        )
    top_benefit_overlay = {"enabled": False}
    if args.top_benefit_reference_candidate_name is not None:
        selected, top_benefit_overlay = filter_selected_candidates_by_top_benefit(
            maps,
            selected,
            reference_candidate_name=args.top_benefit_reference_candidate_name,
            max_overlays=int(args.top_benefit_count),
            max_lp_raw_boxes=args.top_benefit_max_lp_raw_boxes,
            layer_names=layer_names,
            include_endpoint_boxes=not args.no_edge_endpoint_boxes,
            pin_access_layers=pin_access_layers,
            guide_margin_gcells=args.guide_margin_gcells,
        )
    selected, candidate_name_filter = filter_selected_candidates_by_name(maps, selected, allowed_candidate_names)
    usage = rounded_usage_report(problem, maps, selected)
    guide = write_guide_file(
        args.guide_out,
        maps,
        selected,
        layer_names=layer_names,
        include_endpoint_boxes=not args.no_edge_endpoint_boxes,
        merge_boxes=args.merge_guide_boxes,
        pin_access_layers=pin_access_layers,
        guide_margin_gcells=args.guide_margin_gcells,
        union_guides=union_guides,
        union_guide_file=union_guide_file,
        union_guide_mode=union_guide_mode,
        union_guide_layer_sensitive=args.union_guide_layer_sensitive,
        fallback_guides=fallback_guides,
        fallback_guide_file=args.fallback_guide_file_for_skipped,
        emit_all_fallback_guide_nets=args.emit_all_fallback_guide_nets,
        exact_source_guides=exact_source_guides,
        exact_source_guide_file=args.exact_source_guide_file_for_candidates,
        exact_source_candidate_names=exact_source_candidate_names,
    )

    report = {
        "schema": "gpu-boyd.grt.apply.v0",
        "problem": str(args.problem),
        "maps": str(args.maps),
        "solution": str(args.solution),
        "solution_backend": scalar_str(solution["backend"]),
        "solution_status": scalar_str(solution["status"]),
        "solution_objective": float(np.asarray(solution["objective"]).item()),
        "route_variables": route_vars,
        "min_confidence": float(args.min_confidence),
        "layers": layer_names,
        "rounding": rounding,
        "top_benefit_overlay": top_benefit_overlay,
        "candidate_name_filter": candidate_name_filter,
        "overflow_repair": overflow_repair,
        "source_preserving_overlay": source_preserving_overlay,
        "usage": usage,
        "guide": guide,
        "created_unix": time.time(),
        "elapsed_seconds": time.perf_counter() - start,
    }
    write_json(args.report, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    rc = main()
    if rc:
        raise SystemExit(rc)
