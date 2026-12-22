#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any

BRIDGE_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = BRIDGE_DIR.parent
VENV_SITE = ROOT_DIR / "venv" / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
if VENV_SITE.exists() and str(VENV_SITE) not in sys.path:
    sys.path.insert(0, str(VENV_SITE))
if str(BRIDGE_DIR) not in sys.path:
    sys.path.insert(0, str(BRIDGE_DIR))

import numpy as np
from scipy import sparse

from orfs.common import load_design_from_odb, openroad_shas, write_json
from solvers.canon import LPProblem, save_lp


GRT_SCHEMA = "gpu-boyd.grt.mcf.v0"


@dataclass(frozen=True)
class PinInfo:
    name: str
    kind: str
    x_dbu: int
    y_dbu: int
    gx: int
    gy: int


@dataclass(frozen=True)
class NetInfo:
    index: int
    name: str
    pins: tuple[PinInfo, ...]


@dataclass(frozen=True)
class CandidateTree:
    net_index: int
    local_index: int
    name: str
    edge_ids: tuple[int, ...]
    cost: float


@dataclass(frozen=True)
class GuideBox:
    x0: int
    y0: int
    x1: int
    y1: int
    layer: str


@dataclass(frozen=True)
class GridGraph:
    x_grid: np.ndarray
    y_grid: np.ndarray
    edge_direction: np.ndarray
    edge_x: np.ndarray
    edge_y: np.ndarray
    edge_capacity: np.ndarray
    edge_capacity_exported: np.ndarray
    edge_length_microns: np.ndarray
    capacity_mode: str
    capacity_multiplier: float
    capacity_source: str
    layers: tuple[dict[str, Any], ...]

    @property
    def nx(self) -> int:
        return int(self.x_grid.shape[0])

    @property
    def ny(self) -> int:
        return int(self.y_grid.shape[0])

    @property
    def h_edge_count(self) -> int:
        return max(self.nx - 1, 0) * self.ny

    @property
    def edge_count(self) -> int:
        return int(self.edge_capacity.shape[0])


@dataclass(frozen=True)
class GuideGridIndex:
    x_cell_lowers: np.ndarray
    x_cell_uppers: np.ndarray
    y_cell_lowers: np.ndarray
    y_cell_uppers: np.ndarray
    x_edge_lowers: np.ndarray
    x_edge_uppers: np.ndarray
    y_edge_lowers: np.ndarray
    y_edge_uppers: np.ndarray


def h_edge_id(x: int, y: int, nx: int, ny: int) -> int:
    if not (0 <= x < nx - 1 and 0 <= y < ny):
        raise ValueError(f"Horizontal edge ({x}, {y}) outside {nx}x{ny} grid")
    return y * (nx - 1) + x


def v_edge_id(x: int, y: int, nx: int, ny: int) -> int:
    if not (0 <= x < nx and 0 <= y < ny - 1):
        raise ValueError(f"Vertical edge ({x}, {y}) outside {nx}x{ny} grid")
    return (nx - 1) * ny + y * nx + x


def manhattan_edge_ids(
    start: tuple[int, int],
    end: tuple[int, int],
    nx: int,
    ny: int,
    order: str,
) -> list[int]:
    if order not in {"hv", "vh"}:
        raise ValueError(f"Unsupported order {order!r}")
    sx, sy = start
    ex, ey = end
    if not (0 <= sx < nx and 0 <= ex < nx and 0 <= sy < ny and 0 <= ey < ny):
        raise ValueError(f"Path endpoints {start}->{end} outside {nx}x{ny} grid")

    edges: list[int] = []

    def add_h(y: int, x0: int, x1: int) -> None:
        lo, hi = sorted((x0, x1))
        for x in range(lo, hi):
            edges.append(h_edge_id(x, y, nx, ny))

    def add_v(x: int, y0: int, y1: int) -> None:
        lo, hi = sorted((y0, y1))
        for y in range(lo, hi):
            edges.append(v_edge_id(x, y, nx, ny))

    if order == "hv":
        add_h(sy, sx, ex)
        add_v(ex, sy, ey)
    else:
        add_v(sx, sy, ey)
        add_h(ey, sx, ex)
    return edges


def unique_points(points: list[tuple[int, int]]) -> list[tuple[int, int]]:
    seen: set[tuple[int, int]] = set()
    result: list[tuple[int, int]] = []
    for point in points:
        if point not in seen:
            seen.add(point)
            result.append(point)
    return result


def rectilinear_mst_pairs(points: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Return deterministic Prim MST edges over Manhattan distances."""

    if len(points) < 2:
        return []
    in_tree = {0}
    pairs: list[tuple[int, int]] = []
    while len(in_tree) < len(points):
        best: tuple[int, int, int, int] | None = None
        for src in sorted(in_tree):
            sx, sy = points[src]
            for dst, (dx, dy) in enumerate(points):
                if dst in in_tree:
                    continue
                dist = abs(sx - dx) + abs(sy - dy)
                key = (dist, src, dst, len(pairs))
                if best is None or key < best:
                    best = key
        if best is None:
            break
        _, src, dst, _ = best
        pairs.append((src, dst))
        in_tree.add(dst)
    return pairs


def dedupe_candidate_edges(edges: list[int]) -> tuple[int, ...]:
    return tuple(sorted(set(edges)))


def candidate_cost(edge_ids: tuple[int, ...], edge_lengths: np.ndarray) -> float:
    if not edge_ids:
        return 0.0
    return float(edge_lengths[np.asarray(edge_ids, dtype=np.int64)].sum())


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


def grid_boundary(values: np.ndarray, idx: int) -> int:
    grid = np.asarray(values, dtype=np.int64)
    if grid.size == 0:
        raise ValueError("GCell grid boundary array is empty")
    if idx < 0:
        step = int(round(float(np.median(np.diff(grid))))) if grid.size > 1 else 1
        return int(grid[0] + idx * step)
    if idx < grid.size:
        return int(grid[idx])
    if grid.size > 1:
        diffs = np.diff(grid)
        positive = diffs[diffs > 0]
        step = int(round(float(np.median(positive)))) if positive.size else 1
    else:
        step = 1
    return int(grid[-1] + (idx - grid.size + 1) * step)


def grid_upper_boundaries(values: np.ndarray) -> np.ndarray:
    grid = np.asarray(values, dtype=np.int64)
    if grid.size == 0:
        raise ValueError("GCell grid boundary array is empty")
    uppers = np.empty(grid.size, dtype=np.int64)
    if grid.size > 1:
        uppers[:-1] = grid[1:]
    uppers[-1] = grid_boundary(grid, grid.size)
    return uppers


def edge_span_upper_boundaries(values: np.ndarray) -> np.ndarray:
    grid = np.asarray(values, dtype=np.int64)
    if grid.size < 2:
        return np.asarray([], dtype=np.int64)
    uppers = np.empty(grid.size - 1, dtype=np.int64)
    if grid.size > 2:
        uppers[:-1] = grid[2:]
    uppers[-1] = grid_boundary(grid, grid.size)
    return uppers


def contained_index_range(lowers: np.ndarray, uppers: np.ndarray, lo: int, hi: int) -> tuple[int, int]:
    if lowers.size != uppers.size:
        raise ValueError("Lower and upper boundary arrays must have the same length")
    if lowers.size == 0:
        return 0, 0
    start = int(np.searchsorted(lowers, lo, side="left"))
    end = int(np.searchsorted(uppers, hi, side="right"))
    start = max(0, min(start, int(lowers.size)))
    end = max(0, min(end, int(lowers.size)))
    if end < start:
        return start, start
    return start, end


def build_guide_grid_index(graph: GridGraph) -> GuideGridIndex:
    return GuideGridIndex(
        x_cell_lowers=graph.x_grid,
        x_cell_uppers=grid_upper_boundaries(graph.x_grid),
        y_cell_lowers=graph.y_grid,
        y_cell_uppers=grid_upper_boundaries(graph.y_grid),
        x_edge_lowers=graph.x_grid[:-1],
        x_edge_uppers=edge_span_upper_boundaries(graph.x_grid),
        y_edge_lowers=graph.y_grid[:-1],
        y_edge_uppers=edge_span_upper_boundaries(graph.y_grid),
    )


def guide_box_edge_ids(
    box: GuideBox,
    graph: GridGraph,
    layer_directions: dict[str, str],
    grid_index: GuideGridIndex | None = None,
) -> tuple[int, ...]:
    index = grid_index if grid_index is not None else build_guide_grid_index(graph)
    direction = layer_directions.get(box.layer)
    edges: list[int] = []
    if direction == "HORIZONTAL":
        y_start, y_end = contained_index_range(
            index.y_cell_lowers,
            index.y_cell_uppers,
            box.y0,
            box.y1,
        )
        x_start, x_end = contained_index_range(
            index.x_edge_lowers,
            index.x_edge_uppers,
            box.x0,
            box.x1,
        )
        row_width = graph.nx - 1
        for y in range(y_start, y_end):
            start = y * row_width + x_start
            edges.extend(range(start, y * row_width + x_end))
    elif direction == "VERTICAL":
        x_start, x_end = contained_index_range(
            index.x_cell_lowers,
            index.x_cell_uppers,
            box.x0,
            box.x1,
        )
        y_start, y_end = contained_index_range(
            index.y_edge_lowers,
            index.y_edge_uppers,
            box.y0,
            box.y1,
        )
        h_count = graph.h_edge_count
        for y in range(y_start, y_end):
            start = h_count + y * graph.nx + x_start
            edges.extend(range(start, h_count + y * graph.nx + x_end))
    return dedupe_candidate_edges(edges)


def guide_candidate_edge_ids(boxes: list[GuideBox], graph: GridGraph) -> tuple[int, ...]:
    layer_directions = {str(layer["name"]): str(layer["direction"]) for layer in graph.layers}
    grid_index = build_guide_grid_index(graph)
    edges: list[int] = []
    for box in boxes:
        edges.extend(guide_box_edge_ids(box, graph, layer_directions, grid_index))
    return dedupe_candidate_edges(edges)


def hanan_steiner_points(
    points: list[tuple[int, int]],
    *,
    point_limit: int,
) -> list[tuple[int, int]]:
    terminals = set(points)
    xs = sorted({x for x, _ in points})
    ys = sorted({y for _, y in points})
    candidates = [
        (x, y)
        for x in xs
        for y in ys
        if (x, y) not in terminals
    ]
    candidates.sort(
        key=lambda point: (
            sum(abs(point[0] - x) + abs(point[1] - y) for x, y in points),
            point[0],
            point[1],
        )
    )
    if point_limit > 0:
        candidates = candidates[:point_limit]
    return candidates


def routed_mst_edges(
    points: list[tuple[int, int]],
    nx: int,
    ny: int,
    order: str,
) -> list[int]:
    edges: list[int] = []
    for src, dst in rectilinear_mst_pairs(points):
        edges.extend(manhattan_edge_ids(points[src], points[dst], nx, ny, order))
    return edges


def build_hanan_raw_candidates(
    points: list[tuple[int, int]],
    nx: int,
    ny: int,
    *,
    point_limit: int,
) -> list[tuple[str, list[int]]]:
    raw: list[tuple[str, list[int]]] = []
    for hub_idx, hub in enumerate(hanan_steiner_points(points, point_limit=point_limit)):
        routed_points = points + [hub]
        for order in ("hv", "vh"):
            raw.append(
                (
                    f"hanan{hub_idx}-{hub[0]}-{hub[1]}-{order}",
                    routed_mst_edges(routed_points, nx, ny, order),
                )
            )
    return raw


def build_candidate_trees_for_net(
    net_index: int,
    terminals: list[tuple[int, int]],
    nx: int,
    ny: int,
    edge_lengths: np.ndarray,
    candidate_limit: int,
    candidate_generator: str = "manhattan",
    hanan_point_limit: int = 16,
) -> list[CandidateTree]:
    if candidate_generator not in {"manhattan", "hanan"}:
        raise ValueError(f"Unsupported candidate generator {candidate_generator!r}")
    points = unique_points(terminals)
    if len(points) < 2:
        return []

    raw: list[tuple[str, list[int]]] = []
    if len(points) == 2:
        raw.append(("hv", manhattan_edge_ids(points[0], points[1], nx, ny, "hv")))
        raw.append(("vh", manhattan_edge_ids(points[0], points[1], nx, ny, "vh")))
    else:
        pairs = rectilinear_mst_pairs(points)
        if len(points) <= 3:
            masks = range(1 << len(pairs))
            for mask in masks:
                edges: list[int] = []
                pieces: list[str] = []
                for pair_idx, (src, dst) in enumerate(pairs):
                    order = "vh" if mask & (1 << pair_idx) else "hv"
                    pieces.append(order)
                    edges.extend(manhattan_edge_ids(points[src], points[dst], nx, ny, order))
                raw.append(("mst-" + "-".join(pieces), edges))
        else:
            for label, chooser in [
                ("mst-all-hv", lambda idx: "hv"),
                ("mst-all-vh", lambda idx: "vh"),
                ("mst-alt-hv", lambda idx: "hv" if idx % 2 == 0 else "vh"),
                ("mst-alt-vh", lambda idx: "vh" if idx % 2 == 0 else "hv"),
            ]:
                edges = []
                for pair_idx, (src, dst) in enumerate(pairs):
                    edges.extend(manhattan_edge_ids(points[src], points[dst], nx, ny, chooser(pair_idx)))
                raw.append((label, edges))

            median_x = int(round(float(np.median([p[0] for p in points]))))
            median_y = int(round(float(np.median([p[1] for p in points]))))
            hub = (max(0, min(nx - 1, median_x)), max(0, min(ny - 1, median_y)))
            for order in ("hv", "vh"):
                edges = []
                for point in points:
                    edges.extend(manhattan_edge_ids(hub, point, nx, ny, order))
                raw.append((f"median-star-{order}", edges))

    if candidate_generator == "hanan":
        raw.extend(build_hanan_raw_candidates(points, nx, ny, point_limit=hanan_point_limit))

    candidates: list[CandidateTree] = []
    seen: set[tuple[int, ...]] = set()
    for label, edges in raw:
        edge_ids = dedupe_candidate_edges(edges)
        if not edge_ids or edge_ids in seen:
            continue
        seen.add(edge_ids)
        candidates.append(
            CandidateTree(
                net_index=net_index,
                local_index=len(candidates),
                name=label,
                edge_ids=edge_ids,
                cost=candidate_cost(edge_ids, edge_lengths),
            )
        )
        if candidate_limit > 0 and len(candidates) >= candidate_limit:
            break
    return candidates


def build_mcf_lp(
    name: str,
    n_nets: int,
    edge_capacity: np.ndarray,
    candidates: list[CandidateTree],
    metadata: dict[str, Any],
    overflow_penalty: float | None,
) -> LPProblem:
    if n_nets <= 0:
        raise ValueError("At least one routed net is required")
    if not candidates:
        raise ValueError("At least one candidate tree is required")
    candidate_counts = np.zeros(n_nets, dtype=np.int64)
    for candidate in candidates:
        candidate_counts[candidate.net_index] += 1
    zero_candidate_nets = np.flatnonzero(candidate_counts == 0)
    if len(zero_candidate_nets):
        raise ValueError(f"Nets without candidates remain in LP: {zero_candidate_nets[:10].tolist()}")

    route_var_count = len(candidates)
    used_edges = sorted({edge for candidate in candidates for edge in candidate.edge_ids})
    edge_to_row = {edge: idx for idx, edge in enumerate(used_edges)}
    slack_count = len(used_edges) if overflow_penalty is not None else 0
    n_vars = route_var_count + slack_count

    c = np.zeros(n_vars, dtype=float)
    c[:route_var_count] = np.asarray([candidate.cost for candidate in candidates], dtype=float)
    if slack_count:
        c[route_var_count:] = float(overflow_penalty)

    eq_rows: list[int] = []
    eq_cols: list[int] = []
    eq_data: list[float] = []
    for var_idx, candidate in enumerate(candidates):
        eq_rows.append(candidate.net_index)
        eq_cols.append(var_idx)
        eq_data.append(1.0)
    a_eq = sparse.csr_matrix((eq_data, (eq_rows, eq_cols)), shape=(n_nets, n_vars))
    b_eq = np.ones(n_nets, dtype=float)

    ub_rows: list[int] = []
    ub_cols: list[int] = []
    ub_data: list[float] = []
    for var_idx, candidate in enumerate(candidates):
        for edge in candidate.edge_ids:
            ub_rows.append(edge_to_row[edge])
            ub_cols.append(var_idx)
            ub_data.append(1.0)
    if slack_count:
        for row in range(slack_count):
            ub_rows.append(row)
            ub_cols.append(route_var_count + row)
            ub_data.append(-1.0)
    a_ub = sparse.csr_matrix((ub_data, (ub_rows, ub_cols)), shape=(len(used_edges), n_vars))
    b_ub = edge_capacity[np.asarray(used_edges, dtype=np.int64)].astype(float, copy=True)

    lb = np.zeros(n_vars, dtype=float)
    ub = np.full(n_vars, np.inf, dtype=float)
    ub[:route_var_count] = 1.0

    lp_metadata = {
        **metadata,
        "type": "global_routing_candidate_mcf",
        "route_variables": route_var_count,
        "overflow_slack_variables": slack_count,
        "capacity_rows": len(used_edges),
        "used_edge_count": len(used_edges),
        "overflow_penalty": overflow_penalty,
    }
    return LPProblem(
        name=name,
        c=c,
        a_ub=a_ub,
        b_ub=b_ub,
        a_eq=a_eq,
        b_eq=b_eq,
        lb=lb,
        ub=ub,
        metadata=lp_metadata,
    )


def safe_sigtype(obj: Any) -> str:
    try:
        return str(obj.getSigType())
    except Exception:
        return ""


def rect_center(rect: Any) -> tuple[int, int]:
    return ((int(rect.xMin()) + int(rect.xMax())) // 2, (int(rect.yMin()) + int(rect.yMax())) // 2)


def point_to_gcell(grid: Any, x: int, y: int, nx: int, ny: int) -> tuple[int, int]:
    gx = int(grid.getXIdx(int(x)))
    gy = int(grid.getYIdx(int(y)))
    return max(0, min(nx - 1, gx)), max(0, min(ny - 1, gy))


def extract_pin_infos(net: Any, grid: Any, nx: int, ny: int) -> list[PinInfo]:
    pins: list[PinInfo] = []
    for iterm in net.getITerms():
        ok_x_y = iterm.getAvgXY()
        if not ok_x_y or not bool(ok_x_y[0]):
            continue
        x = int(ok_x_y[1])
        y = int(ok_x_y[2])
        gx, gy = point_to_gcell(grid, x, y, nx, ny)
        pins.append(PinInfo(str(iterm.getName()), "iterm", x, y, gx, gy))
    for bterm in net.getBTerms():
        bbox = bterm.getBBox()
        x, y = rect_center(bbox)
        gx, gy = point_to_gcell(grid, x, y, nx, ny)
        pins.append(PinInfo(str(bterm.getName()), "bterm", x, y, gx, gy))
    return pins


def has_guides(net: Any) -> bool:
    try:
        return any(True for _ in net.getGuides())
    except Exception:
        return False


def routing_layers(block: Any, min_layer: int | None, max_layer: int | None) -> list[Any]:
    min_level = int(block.getMinRoutingLayer()) if min_layer is None else int(min_layer)
    max_level = int(block.getMaxRoutingLayer()) if max_layer is None else int(max_layer)
    layers = []
    for layer in block.getDb().getTech().getLayers():
        level = int(layer.getRoutingLevel())
        direction = str(layer.getDirection())
        if min_level <= level <= max_level and direction in {"HORIZONTAL", "VERTICAL"}:
            layers.append(layer)
    return sorted(layers, key=lambda layer: int(layer.getRoutingLevel()))


def layer_capacity_target(layer_name: str, baseline: dict[str, Any]) -> tuple[float | None, str | None]:
    congestion = baseline.get("final_congestion_by_layer", {})
    final_resource = congestion.get(layer_name, {}).get("resource")
    if final_resource is not None:
        return float(final_resource), "log_final_resource"
    resources = baseline.get("routing_resources_by_layer", {})
    derated = resources.get(layer_name, {}).get("derated")
    if derated is not None:
        return float(derated), "log_derated_resource"
    return None, None


def apply_capacity_mode_to_layer(
    exported_capacity: np.ndarray,
    *,
    layer_name: str,
    capacity_mode: str,
    baseline: dict[str, Any],
    capacity_multiplier: float = 1.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    if capacity_multiplier <= 0.0:
        raise ValueError("capacity_multiplier must be positive")
    exported = np.asarray(exported_capacity, dtype=float)
    exported_sum = float(exported.sum())
    if capacity_mode == "odb-exported":
        used = exported.copy()
        info = {
            "capacity_mode": capacity_mode,
            "capacity_source": "odb_exported",
            "capacity_sum": exported_sum,
            "capacity_scale": 1.0,
            "capacity_multiplier": float(capacity_multiplier),
            "capacity_sum_before_multiplier": exported_sum,
            "target_capacity_sum": None,
        }
        if capacity_multiplier != 1.0:
            used *= float(capacity_multiplier)
            info["capacity_sum"] = float(used.sum())
        return used, info

    if capacity_mode != "log-derated-scale":
        raise ValueError(f"Unsupported capacity mode {capacity_mode!r}")

    target, source = layer_capacity_target(layer_name, baseline)
    if target is None:
        raise ValueError(
            f"--capacity-mode log-derated-scale requires FastRoute log resource data for layer {layer_name!r}"
        )
    if exported_sum == 0.0:
        if target != 0.0:
            raise ValueError(
                f"Layer {layer_name!r} has zero exported capacity but FastRoute reports {target} tracks"
            )
        scale = 1.0
    else:
        scale = target / exported_sum
    used = exported * scale
    info = {
        "capacity_mode": capacity_mode,
        "capacity_source": source,
        "capacity_sum": float(used.sum()),
        "capacity_scale": scale,
        "capacity_multiplier": float(capacity_multiplier),
        "capacity_sum_before_multiplier": float(used.sum()),
        "target_capacity_sum": target,
    }
    if capacity_multiplier != 1.0:
        used *= float(capacity_multiplier)
        info["capacity_sum"] = float(used.sum())
    return used, info


def parse_edge_capacity_csv(path: Path) -> dict[tuple[str, int], dict[tuple[int, int], dict[str, Any]]]:
    required = {
        "direction",
        "x",
        "y",
        "layer",
        "layer_name",
        "capacity",
        "reduction",
        "real_capacity",
        "usage",
        "overflow",
    }
    edges: dict[tuple[str, int], dict[tuple[int, int], dict[str, Any]]] = {}
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: empty edge-capacity CSV")
        missing = required.difference(reader.fieldnames)
        if missing:
            raise ValueError(f"{path}: missing columns: {', '.join(sorted(missing))}")
        for row_number, row in enumerate(reader, start=2):
            direction = str(row["direction"]).strip().upper()
            if direction not in {"H", "V"}:
                raise ValueError(f"{path}:{row_number}: direction must be H or V")
            try:
                x = int(row["x"])
                y = int(row["y"])
                layer = int(row["layer"])
                capacity = float(row["capacity"])
                reduction = float(row["reduction"])
                real_capacity = float(row["real_capacity"])
                usage = float(row["usage"])
                overflow = float(row["overflow"])
            except ValueError as exc:
                raise ValueError(f"{path}:{row_number}: numeric field parse failed") from exc
            key = (direction, layer)
            coord = (x, y)
            layer_edges = edges.setdefault(key, {})
            if coord in layer_edges:
                raise ValueError(f"{path}:{row_number}: duplicate {direction} edge {coord} on layer {layer}")
            layer_edges[coord] = {
                "layer_name": str(row["layer_name"]),
                "capacity": capacity,
                "reduction": reduction,
                "real_capacity": real_capacity,
                "usage": usage,
                "overflow": overflow,
            }
    return edges


def extract_grid_graph(
    block: Any,
    min_layer: int | None,
    max_layer: int | None,
    *,
    capacity_mode: str = "odb-exported",
    capacity_multiplier: float = 1.0,
    baseline: dict[str, Any] | None = None,
    edge_capacity_csv: dict[tuple[str, int], dict[tuple[int, int], dict[str, Any]]] | None = None,
) -> GridGraph:
    grid = block.getGCellGrid()
    if grid is None:
        raise RuntimeError("ODB block has no dbGCellGrid; run global_route first")
    x_grid = np.asarray(list(grid.getGridX()), dtype=np.int64)
    y_grid = np.asarray(list(grid.getGridY()), dtype=np.int64)
    nx = int(x_grid.shape[0])
    ny = int(y_grid.shape[0])
    if nx < 2 or ny < 2:
        raise RuntimeError(f"GCell grid is too small for routing extraction: {nx}x{ny}")

    h_count = (nx - 1) * ny
    v_count = nx * (ny - 1)
    edge_count = h_count + v_count
    capacity = np.zeros(edge_count, dtype=float)
    exported_capacity = np.zeros(edge_count, dtype=float)
    direction = np.empty(edge_count, dtype="U1")
    edge_x = np.zeros(edge_count, dtype=np.int64)
    edge_y = np.zeros(edge_count, dtype=np.int64)
    length = np.zeros(edge_count, dtype=float)
    dbu_per_micron = float(block.getDbUnitsPerMicron())

    for y in range(ny):
        for x in range(nx - 1):
            edge = h_edge_id(x, y, nx, ny)
            direction[edge] = "H"
            edge_x[edge] = x
            edge_y[edge] = y
            length[edge] = (float(x_grid[x + 1] - x_grid[x]) / dbu_per_micron) if dbu_per_micron else 1.0
    for y in range(ny - 1):
        for x in range(nx):
            edge = v_edge_id(x, y, nx, ny)
            direction[edge] = "V"
            edge_x[edge] = x
            edge_y[edge] = y
            length[edge] = (float(y_grid[y + 1] - y_grid[y]) / dbu_per_micron) if dbu_per_micron else 1.0

    layers_summary: list[dict[str, Any]] = []
    baseline_data = baseline or {}
    for layer in routing_layers(block, min_layer, max_layer):
        layer_name = str(layer.getName())
        layer_level = int(layer.getRoutingLevel())
        layer_direction = str(layer.getDirection())
        layer_edge_ids: list[int] = []
        layer_exported_caps: list[float] = []
        layer_coords: list[tuple[int, int]] = []
        if layer_direction == "HORIZONTAL":
            for y in range(ny):
                for x in range(nx - 1):
                    edge_id = h_edge_id(x, y, nx, ny)
                    cap = float(grid.getCapacity(layer, x, y))
                    layer_edge_ids.append(edge_id)
                    layer_exported_caps.append(cap)
                    layer_coords.append((x, y))
        elif layer_direction == "VERTICAL":
            for y in range(ny - 1):
                for x in range(nx):
                    edge_id = v_edge_id(x, y, nx, ny)
                    cap = float(grid.getCapacity(layer, x, y))
                    layer_edge_ids.append(edge_id)
                    layer_exported_caps.append(cap)
                    layer_coords.append((x, y))
        layer_edges = np.asarray(layer_edge_ids, dtype=np.int64)
        layer_exported = np.asarray(layer_exported_caps, dtype=float)
        if capacity_mode == "internal-edge-csv":
            if edge_capacity_csv is None:
                raise ValueError("--capacity-mode internal-edge-csv requires --edge-capacity-csv")
            direction_key = "H" if layer_direction == "HORIZONTAL" else "V"
            csv_layer = edge_capacity_csv.get((direction_key, layer_level))
            if csv_layer is None:
                raise ValueError(
                    f"Internal edge-capacity CSV has no {direction_key} rows for layer {layer_level} ({layer_name})"
                )
            missing_coords = [coord for coord in layer_coords if coord not in csv_layer]
            if missing_coords:
                preview = ", ".join(str(coord) for coord in missing_coords[:5])
                raise ValueError(
                    f"Internal edge-capacity CSV is missing {len(missing_coords)} {layer_name} edges: {preview}"
                )
            layer_internal = np.asarray([csv_layer[coord]["capacity"] for coord in layer_coords], dtype=float)
            capacity_sum_before_multiplier = float(layer_internal.sum())
            layer_used = layer_internal.copy()
            if capacity_multiplier != 1.0:
                layer_used *= float(capacity_multiplier)
            capacity_info = {
                "capacity_mode": capacity_mode,
                "capacity_source": "FastRoute internal per-edge cap CSV",
                "capacity_sum": float(layer_used.sum()),
                "capacity_scale": 1.0,
                "capacity_multiplier": float(capacity_multiplier),
                "capacity_sum_before_multiplier": capacity_sum_before_multiplier,
                "target_capacity_sum": None,
                "internal_csv_usage_sum": float(sum(csv_layer[coord]["usage"] for coord in layer_coords)),
                "internal_csv_reduction_sum": float(sum(csv_layer[coord]["reduction"] for coord in layer_coords)),
                "internal_csv_real_capacity_sum": float(
                    sum(csv_layer[coord]["real_capacity"] for coord in layer_coords)
                ),
                "internal_csv_overflow_sum": float(sum(csv_layer[coord]["overflow"] for coord in layer_coords)),
            }
        else:
            layer_used, capacity_info = apply_capacity_mode_to_layer(
                layer_exported,
                layer_name=layer_name,
                capacity_mode=capacity_mode,
                baseline=baseline_data,
                capacity_multiplier=capacity_multiplier,
            )
        exported_capacity[layer_edges] += layer_exported
        capacity[layer_edges] += layer_used
        layers_summary.append(
            {
                "name": layer_name,
                "routing_level": layer_level,
                "direction": layer_direction,
                "exported_capacity_sum": float(layer_exported.sum()),
                **capacity_info,
            }
        )

    if capacity_mode == "odb-exported":
        capacity_source = "dbGCellGrid.getCapacity summed by preferred routing direction"
    elif capacity_mode == "log-derated-scale":
        capacity_source = (
            "dbGCellGrid.getCapacity per layer, scaled to FastRoute log final resource "
            "totals to approximate derated internal capacities"
        )
    elif capacity_mode == "internal-edge-csv":
        capacity_source = "FastRoute internal per-edge cap CSV from write_global_route_edge_capacities"
    else:
        raise ValueError(f"Unsupported capacity mode {capacity_mode!r}")
    if capacity_multiplier != 1.0:
        capacity_source = (
            f"{capacity_source}; diagnostic capacity multiplier {capacity_multiplier:g} "
            "applied after capacity mode"
        )

    return GridGraph(
        x_grid=x_grid,
        y_grid=y_grid,
        edge_direction=direction,
        edge_x=edge_x,
        edge_y=edge_y,
        edge_capacity=capacity,
        edge_capacity_exported=exported_capacity,
        edge_length_microns=length,
        capacity_mode=capacity_mode,
        capacity_multiplier=float(capacity_multiplier),
        capacity_source=capacity_source,
        layers=tuple(layers_summary),
    )


def extract_signal_nets(
    block: Any,
    *,
    max_nets: int,
    max_pins: int,
    net_source: str = "signal",
    include_local_nets: bool = False,
) -> tuple[list[NetInfo], dict[str, Any]]:
    if net_source not in {"signal", "guides"}:
        raise ValueError(f"Unsupported net source {net_source!r}")
    grid = block.getGCellGrid()
    nx = len(grid.getGridX())
    ny = len(grid.getGridY())
    nets: list[NetInfo] = []
    counts = {
        "net_source": net_source,
        "include_local_nets": bool(include_local_nets),
        "db_nets_seen": 0,
        "non_signal_skipped": 0,
        "no_guides_skipped": 0,
        "fanout_skipped": 0,
        "small_or_collapsed_skipped": 0,
        "local_nets_included": 0,
        "pinless_skipped": 0,
    }
    for db_net in sorted(block.getNets(), key=lambda net: str(net.getName())):
        counts["db_nets_seen"] += 1
        if safe_sigtype(db_net) not in {"SIGNAL", "CLOCK"}:
            counts["non_signal_skipped"] += 1
            continue
        if net_source == "guides" and not has_guides(db_net):
            counts["no_guides_skipped"] += 1
            continue
        pins = extract_pin_infos(db_net, grid, nx, ny)
        if len(pins) < 2:
            counts["pinless_skipped"] += 1
            continue
        if max_pins > 0 and len(pins) > max_pins:
            counts["fanout_skipped"] += 1
            continue
        if len(unique_points([(pin.gx, pin.gy) for pin in pins])) < 2:
            if not include_local_nets:
                counts["small_or_collapsed_skipped"] += 1
                continue
            counts["local_nets_included"] += 1
        nets.append(NetInfo(len(nets), str(db_net.getName()), tuple(pins)))
        if max_nets > 0 and len(nets) >= max_nets:
            break
    return nets, counts


def build_all_candidates(
    nets: list[NetInfo],
    graph: GridGraph,
    candidate_limit: int,
    candidate_generator: str,
    hanan_point_limit: int,
) -> tuple[list[CandidateTree], dict[str, Any]]:
    candidates: list[CandidateTree] = []
    per_net_counts: list[int] = []
    per_net_manhattan_counts: list[int] = []
    per_net_hanan_counts: list[int] = []
    zero_candidate_nets: list[str] = []
    local_candidate_count = 0
    for net in nets:
        terminals = [(pin.gx, pin.gy) for pin in net.pins]
        if len(unique_points(terminals)) < 2:
            candidates.append(
                CandidateTree(
                    net_index=net.index,
                    local_index=0,
                    name="local",
                    edge_ids=(),
                    cost=0.0,
                )
            )
            local_candidate_count += 1
            per_net_counts.append(1)
            per_net_manhattan_counts.append(1)
            per_net_hanan_counts.append(0)
            continue
        manhattan_candidates = build_candidate_trees_for_net(
            net.index,
            terminals,
            graph.nx,
            graph.ny,
            graph.edge_length_microns,
            candidate_limit,
            candidate_generator="manhattan",
            hanan_point_limit=hanan_point_limit,
        )
        net_candidates = build_candidate_trees_for_net(
            net.index,
            terminals,
            graph.nx,
            graph.ny,
            graph.edge_length_microns,
            candidate_limit,
            candidate_generator=candidate_generator,
            hanan_point_limit=hanan_point_limit,
        )
        if not net_candidates:
            zero_candidate_nets.append(net.name)
            per_net_counts.append(0)
            per_net_manhattan_counts.append(0)
            per_net_hanan_counts.append(0)
            continue
        per_net_counts.append(len(net_candidates))
        per_net_manhattan_counts.append(len(manhattan_candidates))
        per_net_hanan_counts.append(max(0, len(net_candidates) - len(manhattan_candidates)))
        candidates.extend(net_candidates)
    stats = {
        "candidate_generator": candidate_generator,
        "candidate_limit": candidate_limit,
        "hanan_point_limit": hanan_point_limit,
        "candidate_variables": len(candidates),
        "local_candidate_variables": local_candidate_count,
        "zero_candidate_net_count": len(zero_candidate_nets),
        "zero_candidate_nets_sample": zero_candidate_nets[:20],
        "candidates_per_net_min": min(per_net_counts) if per_net_counts else 0,
        "candidates_per_net_mean": float(np.mean(per_net_counts)) if per_net_counts else 0.0,
        "candidates_per_net_max": max(per_net_counts) if per_net_counts else 0,
        "manhattan_candidates_per_net_mean": float(np.mean(per_net_manhattan_counts))
        if per_net_manhattan_counts
        else 0.0,
        "extra_hanan_candidates_per_net_mean": float(np.mean(per_net_hanan_counts))
        if per_net_hanan_counts
        else 0.0,
    }
    return candidates, stats


def add_guide_file_candidates(
    candidates: list[CandidateTree],
    nets: list[NetInfo],
    graph: GridGraph,
    guide_file: Path,
) -> tuple[list[CandidateTree], dict[str, Any]]:
    guides = parse_guide_file(guide_file)
    seen_by_net: dict[int, set[tuple[int, ...]]] = {}
    for candidate in candidates:
        seen_by_net.setdefault(candidate.net_index, set()).add(candidate.edge_ids)
    added: list[CandidateTree] = []
    nets_with_source_guides = 0
    empty_edge_nets = 0
    duplicate_nets = 0
    missing_source_nets = 0
    for net in nets:
        source_boxes = guides.get(net.name)
        if source_boxes is None:
            missing_source_nets += 1
            continue
        nets_with_source_guides += 1
        edge_ids = guide_candidate_edge_ids(source_boxes, graph)
        if not edge_ids:
            empty_edge_nets += 1
            continue
        if edge_ids in seen_by_net.setdefault(net.index, set()):
            duplicate_nets += 1
            continue
        seen_by_net[net.index].add(edge_ids)
        added.append(
            CandidateTree(
                net_index=net.index,
                local_index=0,
                name="guide-file",
                edge_ids=edge_ids,
                cost=candidate_cost(edge_ids, graph.edge_length_microns),
            )
        )
    return candidates + added, {
        "guide_candidate_file": str(guide_file),
        "guide_source_nets": len(guides),
        "guide_source_boxes": sum(len(boxes) for boxes in guides.values()),
        "guide_candidate_nets_with_source_guides": nets_with_source_guides,
        "guide_candidate_missing_source_nets": missing_source_nets,
        "guide_candidate_empty_edge_nets": empty_edge_nets,
        "guide_candidate_duplicate_nets": duplicate_nets,
        "guide_candidate_variables_added": len(added),
    }


def compact_nets_with_candidates(
    nets: list[NetInfo],
    candidates: list[CandidateTree],
) -> tuple[list[NetInfo], list[CandidateTree]]:
    has_candidate = {candidate.net_index for candidate in candidates}
    kept_old = [net.index for net in nets if net.index in has_candidate]
    remap = {old_idx: new_idx for new_idx, old_idx in enumerate(kept_old)}
    compact_nets = [
        NetInfo(remap[net.index], net.name, net.pins)
        for net in nets
        if net.index in remap
    ]
    local_counts: dict[int, int] = {}
    compact_candidates: list[CandidateTree] = []
    for candidate in candidates:
        if candidate.net_index not in remap:
            continue
        new_net = remap[candidate.net_index]
        local_idx = local_counts.get(new_net, 0)
        local_counts[new_net] = local_idx + 1
        compact_candidates.append(
            CandidateTree(
                net_index=new_net,
                local_index=local_idx,
                name=candidate.name,
                edge_ids=candidate.edge_ids,
                cost=candidate.cost,
            )
        )
    return compact_nets, compact_candidates


def parse_grt_log(log_path: Path | None) -> dict[str, Any]:
    if log_path is None or not log_path.exists():
        return {}
    text = log_path.read_text(errors="replace")
    result: dict[str, Any] = {"path": str(log_path)}
    match = re.search(r"\[INFO GRT-0018\] Total wirelength: ([0-9.]+) um", text)
    if match:
        result["total_wirelength_um"] = float(match.group(1))
    match = re.search(r"\[INFO GRT-0014\] Routed nets: (\d+)", text)
    if match:
        result["routed_nets"] = int(match.group(1))
    resources: dict[str, dict[str, Any]] = {}
    for match in re.finditer(
        r"^\s*(\S+)\s+(Horizontal|Vertical)\s+([0-9]+)\s+([0-9]+)\s+([0-9.]+)%",
        text,
        re.MULTILINE,
    ):
        layer = match.group(1)
        if layer.lower() == "layer":
            continue
        resources[layer] = {
            "direction": match.group(2),
            "original": int(match.group(3)),
            "derated": int(match.group(4)),
            "reduction_percent": float(match.group(5)),
        }
    if resources:
        result["routing_resources_by_layer"] = resources

    congestion: dict[str, dict[str, Any]] = {}
    for match in re.finditer(
        r"^\s*(\S+)\s+([0-9]+)\s+([0-9]+)\s+([0-9.]+)%\s+([0-9]+)\s*/\s*([0-9]+)\s*/\s*([0-9]+)",
        text,
        re.MULTILINE,
    ):
        name = match.group(1)
        if name.lower() == "layer":
            continue
        row = {
            "resource": int(match.group(2)),
            "demand": int(match.group(3)),
            "usage_percent": float(match.group(4)),
            "max_h_overflow": int(match.group(5)),
            "max_v_overflow": int(match.group(6)),
            "total_overflow": int(match.group(7)),
        }
        if name == "Total":
            result["final_congestion_total"] = row
        else:
            congestion[name] = row
    if congestion:
        result["final_congestion_by_layer"] = congestion
    match = re.search(r"Total\s+([0-9]+)\s+([0-9]+)\s+[0-9.]+%\s+([0-9]+)\s*/\s*([0-9]+)\s*/\s*([0-9]+)", text)
    if match and "final_congestion_total" not in result:
        result["final_congestion_total"] = {
            "resource": int(match.group(1)),
            "demand": int(match.group(2)),
            "max_h_overflow": int(match.group(3)),
            "max_v_overflow": int(match.group(4)),
            "total_overflow": int(match.group(5)),
        }
    return result


def capacity_audit(layers: tuple[dict[str, Any], ...], baseline: dict[str, Any]) -> dict[str, Any]:
    resources = baseline.get("routing_resources_by_layer", {})
    congestion = baseline.get("final_congestion_by_layer", {})
    rows: list[dict[str, Any]] = []
    totals = {
        "exported_capacity_sum": 0.0,
        "used_capacity_sum": 0.0,
        "log_original_sum": 0.0,
        "log_derated_sum": 0.0,
        "log_final_resource_sum": 0.0,
    }
    for layer in layers:
        name = str(layer["name"])
        exported = float(layer["exported_capacity_sum"])
        used = float(layer.get("capacity_sum", exported))
        resource = resources.get(name, {})
        final = congestion.get(name, {})
        original = resource.get("original")
        derated = resource.get("derated")
        final_resource = final.get("resource")
        row = {
            "name": name,
            "direction": layer["direction"],
            "capacity_mode": layer.get("capacity_mode"),
            "capacity_multiplier": layer.get("capacity_multiplier"),
            "exported_capacity_sum": exported,
            "used_capacity_sum": used,
            "used_capacity_sum_before_multiplier": layer.get("capacity_sum_before_multiplier"),
            "capacity_scale": layer.get("capacity_scale"),
            "target_capacity_sum": layer.get("target_capacity_sum"),
            "log_original": original,
            "log_derated": derated,
            "log_final_resource": final_resource,
            "export_minus_original": None if original is None else exported - float(original),
            "export_minus_derated": None if derated is None else exported - float(derated),
            "export_over_derated": None if derated in (None, 0) else exported / float(derated),
            "used_minus_derated": None if derated is None else used - float(derated),
            "used_over_derated": None if derated in (None, 0) else used / float(derated),
        }
        rows.append(row)
        totals["exported_capacity_sum"] += exported
        totals["used_capacity_sum"] += used
        if original is not None:
            totals["log_original_sum"] += float(original)
        if derated is not None:
            totals["log_derated_sum"] += float(derated)
        if final_resource is not None:
            totals["log_final_resource_sum"] += float(final_resource)
    totals["export_minus_derated_sum"] = totals["exported_capacity_sum"] - totals["log_derated_sum"]
    totals["export_over_derated_sum"] = (
        None
        if totals["log_derated_sum"] == 0
        else totals["exported_capacity_sum"] / totals["log_derated_sum"]
    )
    totals["used_minus_derated_sum"] = totals["used_capacity_sum"] - totals["log_derated_sum"]
    totals["used_over_derated_sum"] = (
        None if totals["log_derated_sum"] == 0 else totals["used_capacity_sum"] / totals["log_derated_sum"]
    )
    return {
        "source_note": (
            "FastRouteCore::updateDbCongestion writes cap+red to dbGCellGrid capacity, "
            "while reportResources/reportCongestion use the internal derated cap vectors. "
            "This audit quantifies that exported-ODB capacity mismatch."
        ),
        "layers": rows,
        "totals": totals,
    }


def write_maps_npz(
    path: Path,
    graph: GridGraph,
    nets: list[NetInfo],
    candidates: list[CandidateTree],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pin_net: list[int] = []
    pin_name: list[str] = []
    pin_kind: list[str] = []
    pin_x: list[int] = []
    pin_y: list[int] = []
    pin_gx: list[int] = []
    pin_gy: list[int] = []
    for net in nets:
        for pin in net.pins:
            pin_net.append(net.index)
            pin_name.append(pin.name)
            pin_kind.append(pin.kind)
            pin_x.append(pin.x_dbu)
            pin_y.append(pin.y_dbu)
            pin_gx.append(pin.gx)
            pin_gy.append(pin.gy)

    cand_edge_counts = np.asarray([len(candidate.edge_ids) for candidate in candidates], dtype=np.int64)
    cand_edge_indptr = np.zeros(len(candidates) + 1, dtype=np.int64)
    cand_edge_indptr[1:] = np.cumsum(cand_edge_counts)
    cand_edge_indices = np.asarray(
        [edge for candidate in candidates for edge in candidate.edge_ids],
        dtype=np.int64,
    )
    capacity_edge_ids = np.asarray(sorted(set(cand_edge_indices.tolist())), dtype=np.int64)

    np.savez_compressed(
        path,
        schema=np.asarray(GRT_SCHEMA),
        x_grid=graph.x_grid,
        y_grid=graph.y_grid,
        edge_direction=graph.edge_direction,
        edge_x=graph.edge_x,
        edge_y=graph.edge_y,
        edge_capacity=graph.edge_capacity,
        edge_capacity_exported=graph.edge_capacity_exported,
        edge_length_microns=graph.edge_length_microns,
        net_names=np.asarray([net.name for net in nets]),
        pin_net=np.asarray(pin_net, dtype=np.int64),
        pin_name=np.asarray(pin_name),
        pin_kind=np.asarray(pin_kind),
        pin_x_dbu=np.asarray(pin_x, dtype=np.int64),
        pin_y_dbu=np.asarray(pin_y, dtype=np.int64),
        pin_gx=np.asarray(pin_gx, dtype=np.int64),
        pin_gy=np.asarray(pin_gy, dtype=np.int64),
        candidate_net=np.asarray([candidate.net_index for candidate in candidates], dtype=np.int64),
        candidate_local_index=np.asarray([candidate.local_index for candidate in candidates], dtype=np.int64),
        candidate_name=np.asarray([candidate.name for candidate in candidates]),
        candidate_cost=np.asarray([candidate.cost for candidate in candidates], dtype=float),
        candidate_edge_indptr=cand_edge_indptr,
        candidate_edge_indices=cand_edge_indices,
        capacity_edge_ids=capacity_edge_ids,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract an M2 v0 global-routing candidate MCF LP from post-GRT ODB.")
    parser.add_argument("--odb", required=True, type=Path, help="Post-global-route ODB with dbGCellGrid congestion")
    parser.add_argument("--out", required=True, type=Path, help="Output LP .npz artifact")
    parser.add_argument("--maps", type=Path, help="Output GRT map/candidate .npz")
    parser.add_argument("--manifest", type=Path, help="Output JSON manifest")
    parser.add_argument("--grt-log", type=Path, help="Optional 5_1_grt.log to scrape FastRoute baseline totals")
    parser.add_argument("--max-nets", type=int, default=0, help="0 means all eligible signal/clock nets")
    parser.add_argument("--max-pins", type=int, default=64, help="Skip nets above this pin count; 0 means no cap")
    parser.add_argument(
        "--net-source",
        choices=("signal", "guides"),
        default="signal",
        help="Candidate net universe: all signal/clock dbNets, or only post-GRT dbNets with dbGuides",
    )
    parser.add_argument(
        "--include-local-nets",
        action="store_true",
        help=(
            "Include same-gcell guided/signal nets as zero-cost local LP variables instead "
            "of skipping them as collapsed nets"
        ),
    )
    parser.add_argument("--candidate-limit", type=int, default=8, help="Maximum candidates per net; 0 means no cap")
    parser.add_argument(
        "--candidate-generator",
        choices=("manhattan", "hanan"),
        default="manhattan",
        help="Candidate tree generator: deterministic Manhattan MST/elbows or Hanan-grid Steiner fallback",
    )
    parser.add_argument(
        "--hanan-point-limit",
        type=int,
        default=16,
        help="Maximum Hanan Steiner points considered per net when --candidate-generator hanan; 0 means no cap",
    )
    parser.add_argument(
        "--guide-candidate-file",
        type=Path,
        help=(
            "Opt-in diagnostic: add one extra 2D topology candidate per net by converting "
            "same-net boxes from this OpenROAD guide file into graph edges"
        ),
    )
    parser.add_argument("--overflow-penalty", type=float, default=1000000.0, help="LP cost per overflow track")
    parser.add_argument("--no-overflow-slacks", action="store_true", help="Build hard capacity rows without slacks")
    parser.add_argument(
        "--capacity-mode",
        choices=("odb-exported", "log-derated-scale", "internal-edge-csv"),
        default="odb-exported",
        help=(
            "Capacity source: raw ODB dbGCellGrid capacity, per-layer ODB capacities scaled "
            "to FastRoute log derated/final resources, or exact FastRoute per-edge caps "
            "from --edge-capacity-csv"
        ),
    )
    parser.add_argument(
        "--edge-capacity-csv",
        type=Path,
        help=(
            "CSV written by write_global_route_edge_capacities. Required when "
            "--capacity-mode internal-edge-csv is selected."
        ),
    )
    parser.add_argument(
        "--capacity-multiplier",
        type=float,
        default=1.0,
        help=(
            "Additional diagnostic multiplier applied after --capacity-mode. "
            "Use values below 1.0 only for measure-only tight-capacity certificate probes."
        ),
    )
    parser.add_argument("--min-layer", type=int, help="Override block min routing layer")
    parser.add_argument("--max-layer", type=int, help="Override block max routing layer")
    args = parser.parse_args()

    if args.max_nets < 0:
        parser.error("--max-nets must be >= 0")
    if args.max_pins < 0:
        parser.error("--max-pins must be >= 0")
    if args.candidate_limit < 0:
        parser.error("--candidate-limit must be >= 0")
    if args.hanan_point_limit < 0:
        parser.error("--hanan-point-limit must be >= 0")
    if args.overflow_penalty <= 0:
        parser.error("--overflow-penalty must be positive")
    if args.capacity_multiplier <= 0:
        parser.error("--capacity-multiplier must be positive")
    if args.guide_candidate_file is not None and not args.guide_candidate_file.is_file():
        parser.error(f"--guide-candidate-file does not exist: {args.guide_candidate_file}")
    if args.capacity_mode == "internal-edge-csv":
        if args.edge_capacity_csv is None:
            parser.error("--capacity-mode internal-edge-csv requires --edge-capacity-csv")
        if not args.edge_capacity_csv.is_file():
            parser.error(f"--edge-capacity-csv does not exist: {args.edge_capacity_csv}")
    elif args.edge_capacity_csv is not None:
        parser.error("--edge-capacity-csv is only valid with --capacity-mode internal-edge-csv")

    start = time.perf_counter()
    design = load_design_from_odb(args.odb)
    block = design.getBlock()
    if block is None:
        raise RuntimeError(f"No block found in {args.odb}")

    baseline = parse_grt_log(args.grt_log)
    edge_capacity_csv = None if args.edge_capacity_csv is None else parse_edge_capacity_csv(args.edge_capacity_csv)
    graph = extract_grid_graph(
        block,
        args.min_layer,
        args.max_layer,
        capacity_mode=args.capacity_mode,
        capacity_multiplier=args.capacity_multiplier,
        baseline=baseline,
        edge_capacity_csv=edge_capacity_csv,
    )
    raw_nets, net_counts = extract_signal_nets(
        block,
        max_nets=args.max_nets,
        max_pins=args.max_pins,
        net_source=args.net_source,
        include_local_nets=args.include_local_nets,
    )
    raw_candidates, candidate_stats = build_all_candidates(
        raw_nets,
        graph,
        args.candidate_limit,
        args.candidate_generator,
        args.hanan_point_limit,
    )
    if args.guide_candidate_file is not None:
        raw_candidates, guide_candidate_stats = add_guide_file_candidates(
            raw_candidates,
            raw_nets,
            graph,
            args.guide_candidate_file,
        )
        candidate_stats.update(guide_candidate_stats)
    nets, candidates = compact_nets_with_candidates(raw_nets, raw_candidates)
    if not nets:
        raise RuntimeError("No eligible nets with candidate trees were extracted")

    capacity_rows = sorted({edge for candidate in candidates for edge in candidate.edge_ids})
    metadata = {
        "schema": GRT_SCHEMA,
        "design": str(block.getName()),
        "odb": str(args.odb.resolve()),
        "grid": {
            "nx": graph.nx,
            "ny": graph.ny,
            "edge_count": graph.edge_count,
            "h_edge_count": graph.h_edge_count,
            "v_edge_count": graph.edge_count - graph.h_edge_count,
            "capacity_mode": graph.capacity_mode,
            "capacity_multiplier": graph.capacity_multiplier,
            "capacity_source": graph.capacity_source,
            "capacity_sum": float(graph.edge_capacity.sum()),
            "exported_capacity_sum": float(graph.edge_capacity_exported.sum()),
        },
        "layers": list(graph.layers),
        "nets": {
            "eligible_before_candidate_filter": len(raw_nets),
            "kept": len(nets),
            **net_counts,
        },
        "candidates": {
            **candidate_stats,
            "candidate_variables_after_filter": len(candidates),
            "capacity_edges_used": len(capacity_rows),
        },
        "baseline": baseline,
        "capacity_audit": capacity_audit(graph.layers, baseline),
        "git": openroad_shas(),
        "created_unix": time.time(),
        "extract_seconds": None,
    }
    lp = build_mcf_lp(
        name=f"grt_mcf_{block.getName()}_{len(nets)}n_{len(candidates)}c",
        n_nets=len(nets),
        edge_capacity=graph.edge_capacity,
        candidates=candidates,
        metadata=metadata,
        overflow_penalty=None if args.no_overflow_slacks else args.overflow_penalty,
    )
    lp.metadata["extract_seconds"] = time.perf_counter() - start
    save_lp(lp, args.out)
    if args.maps:
        write_maps_npz(args.maps, graph, nets, candidates)
    if args.manifest:
        manifest = {
            "problem": lp.summary(),
            "lp_artifact": str(args.out.resolve()),
            "maps_artifact": None if args.maps is None else str(args.maps.resolve()),
        }
        write_json(args.manifest, manifest)

    print(json.dumps(lp.summary(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    rc = main()
    if rc:
        raise SystemExit(rc)
