#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np

BRIDGE_DIR = Path(__file__).resolve().parents[1]
if str(BRIDGE_DIR) not in sys.path:
    sys.path.insert(0, str(BRIDGE_DIR))

from orfs.common import openroad_shas, write_json


DPL_MEASURE_SCHEMA = "gpu-boyd.dpl.measure.v0"
LP_SOLUTION_SCHEMA = "gpu-boyd.lp.solution.v1"


@dataclass(frozen=True)
class DPLMaps:
    cell_names: np.ndarray
    cell_x_site: np.ndarray
    cell_y_row: np.ndarray
    cell_width_sites: np.ndarray
    cell_effective_width_sites: np.ndarray
    segment_row: np.ndarray
    segment_x0_site: np.ndarray
    segment_x1_site: np.ndarray
    segment_capacity_sites: np.ndarray
    var_cell: np.ndarray
    var_segment: np.ndarray
    var_cost: np.ndarray
    var_nearest_x_site: np.ndarray
    capacity_row: np.ndarray | None = None
    capacity_x0_site: np.ndarray | None = None
    capacity_x1_site: np.ndarray | None = None
    capacity_capacity_sites: np.ndarray | None = None
    capacity_regions: np.ndarray | None = None
    var_interval_x0_site: np.ndarray | None = None
    var_interval_x1_site: np.ndarray | None = None
    var_capacity_indptr: np.ndarray | None = None
    var_capacity_indices: np.ndarray | None = None
    var_capacity_data: np.ndarray | None = None
    var_capacity_overlap_sites: np.ndarray | None = None


@dataclass(frozen=True)
class Assignment:
    cell_to_var: np.ndarray
    cell_to_segment: np.ndarray
    cell_target_x_site: np.ndarray
    remaining_capacity: np.ndarray
    fallback_count: int
    unassigned_cells: list[str]
    repair_stats: dict[str, Any] | None = None


@dataclass(frozen=True)
class Placement:
    cell_left_site: np.ndarray
    envelope_left_site: np.ndarray
    cell_row: np.ndarray
    dx_sites: np.ndarray
    dy_rows: np.ndarray
    displacement_site_rows: np.ndarray
    displacement_microns: np.ndarray
    segment_overflow_sites: np.ndarray
    clump_failures: list[int]
    clump_repair_stats: dict[str, Any] | None = None


def load_maps(path: Path) -> DPLMaps:
    with np.load(path, allow_pickle=False) as data:
        cell_names = data["cell_names"].astype(str)
        cell_x_site = np.asarray(data["cell_x_site"], dtype=float)
        cell_y_row = np.asarray(data["cell_y_row"], dtype=float)
        cell_width_sites = np.asarray(data["cell_width_sites"], dtype=np.int64)
        cell_effective_width_sites = np.asarray(data["cell_effective_width_sites"], dtype=np.int64)
        segment_row = np.asarray(data["segment_row"], dtype=np.int64)
        segment_x0_site = np.asarray(data["segment_x0_site"], dtype=np.int64)
        segment_x1_site = np.asarray(data["segment_x1_site"], dtype=np.int64)
        segment_capacity_sites = np.asarray(data["segment_capacity_sites"], dtype=np.int64)
        var_cell = np.asarray(data["var_cell"], dtype=np.int64)
        var_segment = np.asarray(data["var_segment"], dtype=np.int64)
        var_cost = np.asarray(data["var_cost"], dtype=float)
        var_nearest_x_site = np.asarray(data["var_nearest_x_site"], dtype=float)
        files = set(data.files)

        if "capacity_row" in files:
            capacity_row = np.asarray(data["capacity_row"], dtype=np.int64)
            capacity_x0_site = np.asarray(data["capacity_x0_site"], dtype=np.int64)
            capacity_x1_site = np.asarray(data["capacity_x1_site"], dtype=np.int64)
            capacity_capacity_sites = np.asarray(data["capacity_capacity_sites"], dtype=np.int64)
            capacity_regions = data["capacity_regions"].astype(str) if "capacity_regions" in files else None
        else:
            capacity_row = segment_row
            capacity_x0_site = segment_x0_site
            capacity_x1_site = segment_x1_site
            capacity_capacity_sites = segment_capacity_sites
            capacity_regions = data["segment_regions"].astype(str) if "segment_regions" in files else None

        if "var_capacity_indptr" in files:
            var_capacity_indptr = np.asarray(data["var_capacity_indptr"], dtype=np.int64)
            var_capacity_indices = np.asarray(data["var_capacity_indices"], dtype=np.int64)
            var_capacity_data = np.asarray(data["var_capacity_data"], dtype=float)
            var_capacity_overlap_sites = np.asarray(data["var_capacity_overlap_sites"], dtype=float)
        else:
            var_capacity_indptr = np.arange(len(var_cell) + 1, dtype=np.int64)
            var_capacity_indices = var_segment.copy()
            var_capacity_data = np.ones(len(var_cell), dtype=float)
            var_capacity_overlap_sites = cell_effective_width_sites[var_cell].astype(float)

        return DPLMaps(
            cell_names=cell_names,
            cell_x_site=cell_x_site,
            cell_y_row=cell_y_row,
            cell_width_sites=cell_width_sites,
            cell_effective_width_sites=cell_effective_width_sites,
            segment_row=segment_row,
            segment_x0_site=segment_x0_site,
            segment_x1_site=segment_x1_site,
            segment_capacity_sites=segment_capacity_sites,
            var_cell=var_cell,
            var_segment=var_segment,
            var_cost=var_cost,
            var_nearest_x_site=var_nearest_x_site,
            capacity_row=capacity_row,
            capacity_x0_site=capacity_x0_site,
            capacity_x1_site=capacity_x1_site,
            capacity_capacity_sites=capacity_capacity_sites,
            capacity_regions=capacity_regions,
            var_interval_x0_site=np.asarray(
                data["var_interval_x0_site"] if "var_interval_x0_site" in files else var_nearest_x_site,
                dtype=float,
            ),
            var_interval_x1_site=np.asarray(
                data["var_interval_x1_site"]
                if "var_interval_x1_site" in files
                else var_nearest_x_site + cell_effective_width_sites[var_cell],
                dtype=float,
            ),
            var_capacity_indptr=var_capacity_indptr,
            var_capacity_indices=var_capacity_indices,
            var_capacity_data=var_capacity_data,
            var_capacity_overlap_sites=var_capacity_overlap_sites,
        )


def capacity_row_arrays(maps: DPLMaps) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    row = maps.segment_row if maps.capacity_row is None else maps.capacity_row
    x0 = maps.segment_x0_site if maps.capacity_x0_site is None else maps.capacity_x0_site
    x1 = maps.segment_x1_site if maps.capacity_x1_site is None else maps.capacity_x1_site
    cap = maps.segment_capacity_sites if maps.capacity_capacity_sites is None else maps.capacity_capacity_sites
    return row, x0, x1, cap


def capacity_requirements_for_var(maps: DPLMaps, var_idx: int, cell_width: float) -> tuple[np.ndarray, np.ndarray]:
    if maps.var_capacity_indptr is None or maps.var_capacity_indices is None:
        return np.asarray([maps.var_segment[var_idx]], dtype=np.int64), np.asarray([cell_width], dtype=float)

    start = int(maps.var_capacity_indptr[var_idx])
    end = int(maps.var_capacity_indptr[var_idx + 1])
    indices = maps.var_capacity_indices[start:end]
    if maps.var_capacity_overlap_sites is not None:
        requirements = maps.var_capacity_overlap_sites[start:end]
    elif maps.var_capacity_data is not None:
        requirements = maps.var_capacity_data[start:end] * cell_width
    else:
        requirements = np.full(len(indices), cell_width, dtype=float)
    return indices, np.asarray(requirements, dtype=float)


def load_solution(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    if path.suffix == ".json":
        payload = json.loads(path.read_text())
        result = payload.get("result", payload)
        x = np.asarray(result.get("x", []), dtype=float)
        return x, result

    with np.load(path, allow_pickle=False) as data:
        schema = str(data["schema"])
        if schema != LP_SOLUTION_SCHEMA:
            raise ValueError(f"Unsupported solution schema {schema!r}")
        metadata = json.loads(str(data["metadata_json"]))
        return np.asarray(data["x"], dtype=float), metadata


def load_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(path.read_text())
    required = ["site_width_dbu", "row_height_dbu", "dbu_per_micron", "padding", "max_displacement"]
    missing = [key for key in required if key not in manifest]
    if missing:
        raise ValueError(f"Manifest is missing required keys: {', '.join(missing)}")
    return manifest


def parse_opendp_log(path: Path) -> dict[str, Any]:
    text = path.read_text(errors="replace")
    patterns = {
        "total_cells": r"Total cells:\s+([0-9]+)",
        "diamond_move_failure": r"Diamond Move Failure:\s+([0-9]+)",
        "total_placement_failures": r"Total Placement Failures:\s+([0-9]+)",
        "total_displacement_microns": r"total displacement\s+([0-9.]+)\s+u",
        "average_displacement_microns": r"average displacement\s+([0-9.]+)\s+u",
        "max_displacement_microns": r"max displacement\s+([0-9.]+)\s+u",
        "original_hpwl_microns": r"original HPWL\s+([0-9.]+)\s+u",
        "legalized_hpwl_microns": r"legalized HPWL\s+([0-9.]+)\s+u",
    }
    parsed: dict[str, Any] = {"log": str(path.resolve())}
    for key, pattern in patterns.items():
        match = re.search(pattern, text)
        if not match:
            continue
        value: Any = match.group(1)
        parsed[key] = int(value) if key.endswith("failure") or key == "total_cells" else float(value)
    return parsed


def candidate_indices_by_cell(maps: DPLMaps) -> list[np.ndarray]:
    order = np.argsort(maps.var_cell, kind="stable")
    sorted_cells = maps.var_cell[order]
    groups: list[np.ndarray] = []
    start = 0
    for cell_idx in range(len(maps.cell_names)):
        while start < len(order) and sorted_cells[start] < cell_idx:
            start += 1
        end = start
        while end < len(order) and sorted_cells[end] == cell_idx:
            end += 1
        groups.append(order[start:end])
        start = end
    return groups


def round_largest_fraction_with_capacity(
    x: np.ndarray,
    maps: DPLMaps,
    round_order: str = "confidence",
) -> Assignment:
    if round_order not in {"confidence", "wide_first", "low_confidence", "regret"}:
        raise ValueError(f"Unsupported DPL round order {round_order!r}")
    if len(x) != len(maps.var_cell):
        raise ValueError(f"Solution length {len(x)} does not match variable count {len(maps.var_cell)}")

    groups = candidate_indices_by_cell(maps)
    width = maps.cell_effective_width_sites
    _, _, _, capacity_sites = capacity_row_arrays(maps)
    remaining = capacity_sites.astype(float).copy()
    cell_to_var = np.full(len(maps.cell_names), -1, dtype=np.int64)
    cell_to_segment = np.full(len(maps.cell_names), -1, dtype=np.int64)
    cell_target = np.full(len(maps.cell_names), np.nan, dtype=float)
    confidence = np.zeros(len(maps.cell_names), dtype=float)
    regret = np.zeros(len(maps.cell_names), dtype=float)
    for cell_idx, vars_for_cell in enumerate(groups):
        if len(vars_for_cell):
            confidence[cell_idx] = float(np.max(x[vars_for_cell]) / max(width[cell_idx], 1))
            ranked_costs = np.sort(maps.var_cost[vars_for_cell])
            regret[cell_idx] = (
                float(ranked_costs[1] - ranked_costs[0]) if len(ranked_costs) > 1 else float("inf")
            )

    if round_order == "confidence":
        cell_order_key = lambda idx: (-confidence[idx], len(groups[idx]), -int(width[idx]), str(maps.cell_names[idx]))
    elif round_order == "wide_first":
        cell_order_key = lambda idx: (-int(width[idx]), len(groups[idx]), -confidence[idx], str(maps.cell_names[idx]))
    elif round_order == "low_confidence":
        cell_order_key = lambda idx: (confidence[idx], len(groups[idx]), -int(width[idx]), str(maps.cell_names[idx]))
    else:
        cell_order_key = lambda idx: (-regret[idx], -int(width[idx]), -confidence[idx], str(maps.cell_names[idx]))

    cell_order = sorted(range(len(maps.cell_names)), key=cell_order_key)

    fallback_count = 0
    unassigned: list[str] = []
    for cell_idx in cell_order:
        vars_for_cell = groups[cell_idx]
        if len(vars_for_cell) == 0:
            unassigned.append(str(maps.cell_names[cell_idx]))
            continue
        ranked = sorted(
            vars_for_cell,
            key=lambda var: (-float(x[var]), float(maps.var_cost[var]), int(maps.var_segment[var])),
        )
        chosen = -1
        for rank, var in enumerate(ranked):
            cap_indices, requirements = capacity_requirements_for_var(maps, int(var), float(width[cell_idx]))
            if np.all(remaining[cap_indices] + 1e-9 >= requirements):
                chosen = int(var)
                if rank > 0:
                    fallback_count += 1
                break
        if chosen < 0:
            unassigned.append(str(maps.cell_names[cell_idx]))
            continue
        segment = int(maps.var_segment[chosen])
        cell_to_var[cell_idx] = chosen
        cell_to_segment[cell_idx] = segment
        cell_target[cell_idx] = float(maps.var_nearest_x_site[chosen])
        cap_indices, requirements = capacity_requirements_for_var(maps, chosen, float(width[cell_idx]))
        remaining[cap_indices] -= requirements

    return Assignment(cell_to_var, cell_to_segment, cell_target, remaining, fallback_count, unassigned)


def repair_unassigned_with_augmenting_moves(
    x: np.ndarray,
    maps: DPLMaps,
    assignment: Assignment,
    *,
    depth: int,
    candidate_limit: int,
    blocker_limit: int,
    move_limit: int,
    node_limit: int,
) -> Assignment:
    if depth < 1:
        raise ValueError("repair depth must be at least 1")
    if candidate_limit < 1:
        raise ValueError("repair candidate limit must be at least 1")
    if blocker_limit < 1:
        raise ValueError("repair blocker limit must be at least 1")
    if move_limit < 1:
        raise ValueError("repair move limit must be at least 1")
    if node_limit < 1:
        raise ValueError("repair node limit must be at least 1")
    if len(x) != len(maps.var_cell):
        raise ValueError(f"Solution length {len(x)} does not match variable count {len(maps.var_cell)}")

    groups = candidate_indices_by_cell(maps)
    width = maps.cell_effective_width_sites
    cell_to_var = assignment.cell_to_var.copy()
    cell_to_segment = assignment.cell_to_segment.copy()
    cell_target = assignment.cell_target_x_site.copy()
    remaining = assignment.remaining_capacity.astype(float).copy()
    remaining[np.abs(remaining) < 1e-10] = 0.0

    req_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def var_requirements(var_idx: int) -> tuple[np.ndarray, np.ndarray]:
        cached = req_cache.get(var_idx)
        if cached is not None:
            return cached
        cell_idx = int(maps.var_cell[var_idx])
        req = capacity_requirements_for_var(maps, var_idx, float(width[cell_idx]))
        req_cache[var_idx] = req
        return req

    cap_to_cells: list[set[int]] = [set() for _ in range(len(remaining))]
    for cell_idx, var_idx in enumerate(cell_to_var):
        if var_idx < 0:
            continue
        cap_indices, requirements = var_requirements(int(var_idx))
        for cap_idx, required in zip(cap_indices, requirements, strict=True):
            if required > 1e-9:
                cap_to_cells[int(cap_idx)].add(cell_idx)

    ranked_vars_cache: dict[int, list[int]] = {}

    def ranked_vars_for_cell(cell_idx: int) -> list[int]:
        cached = ranked_vars_cache.get(cell_idx)
        if cached is not None:
            return cached
        vars_for_cell = groups[cell_idx]
        ranked = sorted(
            (int(var) for var in vars_for_cell),
            key=lambda var: (
                float(maps.var_cost[var]),
                -float(x[var]) / max(float(width[cell_idx]), 1.0),
                int(maps.var_segment[var]),
                float(maps.var_nearest_x_site[var]),
                var,
            ),
        )
        ranked_vars_cache[cell_idx] = ranked
        return ranked

    move_log: list[tuple[int, int, int, float]] = []
    stats: dict[str, Any] = {
        "enabled": True,
        "initial_unassigned": int(np.count_nonzero(cell_to_var < 0)),
        "attempted": 0,
        "repaired": 0,
        "failed": 0,
        "committed_moves": 0,
        "rolled_back_moves": 0,
        "recursive_calls": 0,
        "candidate_tests": 0,
        "blocker_tests": 0,
        "max_depth_used": 0,
        "depth_limit": int(depth),
        "candidate_limit": int(candidate_limit),
        "blocker_limit": int(blocker_limit),
        "move_limit": int(move_limit),
        "node_limit": int(node_limit),
    }
    active_node_count = 0

    def release_var(cell_idx: int, var_idx: int) -> None:
        cap_indices, requirements = var_requirements(var_idx)
        for cap_idx, required in zip(cap_indices, requirements, strict=True):
            remaining[int(cap_idx)] += float(required)
            cap_to_cells[int(cap_idx)].discard(cell_idx)

    def consume_var(cell_idx: int, var_idx: int) -> None:
        cap_indices, requirements = var_requirements(var_idx)
        for cap_idx, required in zip(cap_indices, requirements, strict=True):
            remaining[int(cap_idx)] -= float(required)
            cap_to_cells[int(cap_idx)].add(cell_idx)

    def assign_cell(cell_idx: int, var_idx: int) -> None:
        old_var = int(cell_to_var[cell_idx])
        if old_var == var_idx:
            return
        move_log.append((cell_idx, old_var, int(cell_to_segment[cell_idx]), float(cell_target[cell_idx])))
        if old_var >= 0:
            release_var(cell_idx, old_var)
        consume_var(cell_idx, var_idx)
        cell_to_var[cell_idx] = var_idx
        cell_to_segment[cell_idx] = int(maps.var_segment[var_idx])
        cell_target[cell_idx] = float(maps.var_nearest_x_site[var_idx])

    def rollback(mark: int) -> None:
        while len(move_log) > mark:
            cell_idx, old_var, old_segment, old_target = move_log.pop()
            current_var = int(cell_to_var[cell_idx])
            if current_var >= 0:
                release_var(cell_idx, current_var)
            if old_var >= 0:
                consume_var(cell_idx, old_var)
            cell_to_var[cell_idx] = old_var
            cell_to_segment[cell_idx] = old_segment
            cell_target[cell_idx] = old_target
            stats["rolled_back_moves"] += 1

    def release_for_cell(cell_idx: int) -> dict[int, float]:
        current_var = int(cell_to_var[cell_idx])
        if current_var < 0:
            return {}
        cap_indices, requirements = var_requirements(current_var)
        return {int(cap_idx): float(required) for cap_idx, required in zip(cap_indices, requirements, strict=True)}

    def shortages_for(cell_idx: int, var_idx: int) -> list[tuple[int, float]]:
        release = release_for_cell(cell_idx)
        cap_indices, requirements = var_requirements(var_idx)
        shortages: list[tuple[int, float]] = []
        for cap_idx, required in zip(cap_indices, requirements, strict=True):
            cap = int(cap_idx)
            available = float(remaining[cap]) + release.get(cap, 0.0)
            shortage = float(required) - available
            if shortage > 1e-9:
                shortages.append((cap, shortage))
        shortages.sort(key=lambda item: (-item[1], item[0]))
        return shortages

    def contribution(cell_idx: int, cap_idx: int) -> float:
        current_var = int(cell_to_var[cell_idx])
        if current_var < 0:
            return 0.0
        cap_indices, requirements = var_requirements(current_var)
        for cap, required in zip(cap_indices, requirements, strict=True):
            if int(cap) == cap_idx:
                return float(required)
        return 0.0

    def blocker_cells(cap_idx: int, visiting: set[int]) -> list[int]:
        cells = [cell_idx for cell_idx in cap_to_cells[cap_idx] if cell_idx not in visiting]
        cells.sort(
            key=lambda cell_idx: (
                -contribution(cell_idx, cap_idx),
                len(groups[cell_idx]),
                float(maps.var_cost[int(cell_to_var[cell_idx])]) if cell_to_var[cell_idx] >= 0 else 0.0,
                str(maps.cell_names[cell_idx]),
            )
        )
        return cells[:blocker_limit]

    def try_place(cell_idx: int, remaining_depth: int, visiting: set[int], must_move: bool) -> bool:
        nonlocal active_node_count
        if active_node_count >= node_limit:
            return False
        active_node_count += 1
        stats["recursive_calls"] += 1
        stats["max_depth_used"] = max(stats["max_depth_used"], depth - remaining_depth)
        current_var = int(cell_to_var[cell_idx])
        tried = 0
        for var_idx in ranked_vars_for_cell(cell_idx):
            if must_move and var_idx == current_var:
                continue
            if var_idx == current_var:
                continue
            tried += 1
            if tried > candidate_limit:
                break
            stats["candidate_tests"] += 1
            mark = len(move_log)
            moves_at_start = len(move_log)
            while len(move_log) - moves_at_start <= move_limit:
                shortages = shortages_for(cell_idx, var_idx)
                if not shortages:
                    assign_cell(cell_idx, var_idx)
                    return True
                if remaining_depth <= 0:
                    break

                cap_idx = shortages[0][0]
                moved_blocker = False
                for blocker in blocker_cells(cap_idx, visiting | {cell_idx}):
                    stats["blocker_tests"] += 1
                    blocker_mark = len(move_log)
                    if try_place(blocker, remaining_depth - 1, visiting | {cell_idx}, must_move=True):
                        moved_blocker = True
                        break
                    rollback(blocker_mark)
                if not moved_blocker:
                    break
            rollback(mark)
        return False

    initial_unassigned_indices = np.nonzero(cell_to_var < 0)[0].tolist()
    initial_unassigned_indices.sort(key=lambda idx: (-int(width[idx]), len(groups[idx]), str(maps.cell_names[idx])))

    committed_mark = len(move_log)
    for cell_idx in initial_unassigned_indices:
        if cell_to_var[cell_idx] >= 0:
            continue
        stats["attempted"] += 1
        mark = len(move_log)
        active_node_count = 0
        if try_place(cell_idx, depth, {cell_idx}, must_move=False):
            stats["repaired"] += 1
            stats["committed_moves"] += len(move_log) - mark
            committed_mark = len(move_log)
        else:
            rollback(mark)
            stats["failed"] += 1

    if len(move_log) < committed_mark:
        raise AssertionError("repair bookkeeping rolled back committed moves unexpectedly")

    unassigned = [str(maps.cell_names[idx]) for idx in np.nonzero(cell_to_var < 0)[0].tolist()]
    stats["final_unassigned"] = int(len(unassigned))
    stats["moved_assigned_cells"] = int(
        np.count_nonzero((assignment.cell_to_var >= 0) & (cell_to_var >= 0) & (assignment.cell_to_var != cell_to_var))
    )
    stats["assigned_new_cells"] = int(
        np.count_nonzero((assignment.cell_to_var < 0) & (cell_to_var >= 0))
    )
    remaining[np.abs(remaining) < 1e-9] = 0.0

    return Assignment(
        cell_to_var,
        cell_to_segment,
        cell_target,
        remaining,
        assignment.fallback_count,
        unassigned,
        stats,
    )


def fill_unassigned_by_segment_capacity(
    x: np.ndarray,
    maps: DPLMaps,
    assignment: Assignment,
    *,
    candidate_limit: int,
) -> Assignment:
    if candidate_limit < 1:
        raise ValueError("fill candidate limit must be at least 1")
    if len(x) != len(maps.var_cell):
        raise ValueError(f"Solution length {len(x)} does not match variable count {len(maps.var_cell)}")

    groups = candidate_indices_by_cell(maps)
    width = maps.cell_effective_width_sites
    cell_to_var = assignment.cell_to_var.copy()
    cell_to_segment = assignment.cell_to_segment.copy()
    cell_target = assignment.cell_target_x_site.copy()
    remaining = assignment.remaining_capacity.astype(float).copy()

    segment_usage = np.zeros(len(maps.segment_row), dtype=float)
    for cell_idx, segment_idx in enumerate(cell_to_segment):
        if segment_idx >= 0:
            segment_usage[int(segment_idx)] += float(width[cell_idx])

    fill_stats: dict[str, Any] = {
        "enabled": True,
        "initial_unassigned": int(np.count_nonzero(cell_to_var < 0)),
        "attempted": 0,
        "filled": 0,
        "failed": 0,
        "candidate_limit": int(candidate_limit),
    }
    unassigned_indices = np.nonzero(cell_to_var < 0)[0].tolist()
    unassigned_indices.sort(key=lambda idx: (-int(width[idx]), len(groups[idx]), str(maps.cell_names[idx])))

    for cell_idx in unassigned_indices:
        fill_stats["attempted"] += 1
        ranked = sorted(
            (int(var) for var in groups[cell_idx]),
            key=lambda var: (
                float(maps.var_cost[var]),
                -float(x[var]) / max(float(width[cell_idx]), 1.0),
                int(maps.var_segment[var]),
                float(maps.var_nearest_x_site[var]),
                var,
            ),
        )
        chosen = -1
        for rank, var_idx in enumerate(ranked):
            if rank >= candidate_limit:
                break
            segment_idx = int(maps.var_segment[var_idx])
            if segment_usage[segment_idx] + float(width[cell_idx]) <= float(maps.segment_capacity_sites[segment_idx]) + 1e-9:
                chosen = var_idx
                break
        if chosen < 0:
            fill_stats["failed"] += 1
            continue

        segment_idx = int(maps.var_segment[chosen])
        cell_to_var[cell_idx] = chosen
        cell_to_segment[cell_idx] = segment_idx
        cell_target[cell_idx] = float(maps.var_nearest_x_site[chosen])
        segment_usage[segment_idx] += float(width[cell_idx])
        cap_indices, requirements = capacity_requirements_for_var(maps, chosen, float(width[cell_idx]))
        remaining[cap_indices] -= requirements
        fill_stats["filled"] += 1

    unassigned = [str(maps.cell_names[idx]) for idx in np.nonzero(cell_to_var < 0)[0].tolist()]
    fill_stats["final_unassigned"] = int(len(unassigned))
    fill_stats["negative_capacity_rows_before_clump"] = int(np.count_nonzero(remaining < -1e-9))
    fill_stats["max_capacity_deficit_sites_before_clump"] = (
        float(np.max(np.maximum(-remaining, 0.0))) if len(remaining) else 0.0
    )

    repair_stats = dict(assignment.repair_stats) if assignment.repair_stats is not None else {"enabled": False}
    repair_stats["segment_fill"] = fill_stats

    return Assignment(
        cell_to_var,
        cell_to_segment,
        cell_target,
        remaining,
        assignment.fallback_count,
        unassigned,
        repair_stats,
    )


def release_assigned_cell(maps: DPLMaps, assignment: Assignment, cell_idx: int) -> Assignment:
    cell_to_var = assignment.cell_to_var.copy()
    cell_to_segment = assignment.cell_to_segment.copy()
    cell_target = assignment.cell_target_x_site.copy()
    remaining = assignment.remaining_capacity.astype(float).copy()
    old_var = int(cell_to_var[cell_idx])
    if old_var >= 0:
        cap_indices, requirements = capacity_requirements_for_var(
            maps, old_var, float(maps.cell_effective_width_sites[cell_idx])
        )
        remaining[cap_indices] += requirements
    cell_to_var[cell_idx] = -1
    cell_to_segment[cell_idx] = -1
    cell_target[cell_idx] = np.nan
    unassigned = [str(maps.cell_names[idx]) for idx in np.nonzero(cell_to_var < 0)[0].tolist()]
    return Assignment(
        cell_to_var,
        cell_to_segment,
        cell_target,
        remaining,
        assignment.fallback_count,
        unassigned,
        assignment.repair_stats,
    )


def repair_max_displacement_with_augmenting_moves(
    x: np.ndarray,
    maps: DPLMaps,
    manifest: dict[str, Any],
    assignment: Assignment,
    *,
    clump_order: str,
    clump_objective: str,
    threshold_microns: float | None,
    max_steps: int,
    scan_cells: int,
    depth: int,
    candidate_limit: int,
    blocker_limit: int,
    move_limit: int,
    node_limit: int,
    min_improvement_microns: float,
) -> Assignment:
    if max_steps < 1:
        raise ValueError("max-displacement repair steps must be at least 1")
    if scan_cells < 1:
        raise ValueError("max-displacement repair scan cell count must be at least 1")
    if min_improvement_microns < 0.0:
        raise ValueError("max-displacement repair minimum improvement must be non-negative")

    current = assignment
    base_repair_stats = dict(assignment.repair_stats) if assignment.repair_stats is not None else {}
    stats: dict[str, Any] = {
        "enabled": True,
        "threshold_microns": threshold_microns,
        "max_steps": int(max_steps),
        "scan_cells": int(scan_cells),
        "depth": int(depth),
        "candidate_limit": int(candidate_limit),
        "blocker_limit": int(blocker_limit),
        "move_limit": int(move_limit),
        "node_limit": int(node_limit),
        "min_improvement_microns": float(min_improvement_microns),
        "attempted_cells": 0,
        "accepted_moves": 0,
        "rejected_repairs": 0,
        "accepted_moves_sample": [],
    }

    def placement_metrics(candidate: Assignment) -> tuple[Placement, float, float]:
        placement = realize_clumped_placement(
            candidate, maps, manifest, clump_order=clump_order, clump_objective=clump_objective
        )
        finite = placement.displacement_microns[np.isfinite(placement.displacement_microns)]
        max_disp = float(np.max(finite)) if len(finite) else 0.0
        total_disp = float(np.sum(finite)) if len(finite) else 0.0
        return placement, max_disp, total_disp

    placement, current_max, current_total = placement_metrics(current)
    stats["initial_max_microns"] = current_max
    stats["initial_total_microns"] = current_total

    for step in range(max_steps):
        if threshold_microns is not None and current_max <= threshold_microns + 1e-9:
            stats["stop_reason"] = "threshold_met"
            break

        displacement = placement.displacement_microns
        order = np.argsort(np.nan_to_num(displacement, nan=-1.0))[::-1]
        accepted = False
        scanned = 0
        for cell_idx in order:
            if scanned >= scan_cells:
                break
            if not np.isfinite(displacement[cell_idx]) or current.cell_to_var[cell_idx] < 0:
                continue
            if threshold_microns is not None and displacement[cell_idx] <= threshold_microns + 1e-9:
                break
            if threshold_microns is None and displacement[cell_idx] < current_max - 1e-9:
                break
            scanned += 1
            stats["attempted_cells"] += 1

            released = release_assigned_cell(maps, current, int(cell_idx))
            repaired = repair_unassigned_with_augmenting_moves(
                x,
                maps,
                released,
                depth=depth,
                candidate_limit=candidate_limit,
                blocker_limit=blocker_limit,
                move_limit=move_limit,
                node_limit=node_limit,
            )
            if repaired.unassigned_cells:
                stats["rejected_repairs"] += 1
                continue

            candidate_placement, candidate_max, candidate_total = placement_metrics(repaired)
            if candidate_placement.clump_failures or np.count_nonzero(candidate_placement.segment_overflow_sites):
                stats["rejected_repairs"] += 1
                continue

            max_improved = candidate_max < current_max - min_improvement_microns
            total_improved = (
                abs(candidate_max - current_max) <= min_improvement_microns
                and candidate_total < current_total - min_improvement_microns
            )
            if not max_improved and not total_improved:
                stats["rejected_repairs"] += 1
                continue

            stats["accepted_moves"] += 1
            if len(stats["accepted_moves_sample"]) < 20:
                stats["accepted_moves_sample"].append(
                    {
                        "step": int(step),
                        "cell": str(maps.cell_names[cell_idx]),
                        "old_max_microns": current_max,
                        "new_max_microns": candidate_max,
                        "old_total_microns": current_total,
                        "new_total_microns": candidate_total,
                        "augmenting_repair": repaired.repair_stats,
                    }
                )
            current = repaired
            placement = candidate_placement
            current_max = candidate_max
            current_total = candidate_total
            accepted = True
            break

        if not accepted:
            stats["stop_reason"] = "no_improving_move"
            break
    else:
        stats["stop_reason"] = "step_limit"

    stats["final_max_microns"] = current_max
    stats["final_total_microns"] = current_total
    stats["final_unassigned"] = int(len(current.unassigned_cells))
    base_repair_stats["max_displacement_repair"] = stats
    return Assignment(
        current.cell_to_var,
        current.cell_to_segment,
        current.cell_target_x_site,
        current.remaining_capacity,
        current.fallback_count,
        current.unassigned_cells,
        base_repair_stats,
    )


def cluster_start(
    items: list[tuple[int, int, float]],
    x0: int,
    x1: int,
    objective: str = "mean",
) -> tuple[float, int]:
    if objective not in {"mean", "median", "midrange"}:
        raise ValueError(f"Unsupported DPL clump objective {objective!r}")
    offsets: list[int] = []
    total_width = 0
    for _, width, _ in items:
        offsets.append(total_width)
        total_width += width
    starts = np.asarray([target - offset for offset, (_, _, target) in zip(offsets, items, strict=True)], dtype=float)
    if objective == "mean":
        ideal = float(np.mean(starts))
    elif objective == "median":
        ideal = float(np.median(starts))
    else:
        ideal = float((np.min(starts) + np.max(starts)) / 2.0)
    return min(max(ideal, float(x0)), float(x1 - total_width)), total_width


def ordered_cell_indices(
    cell_indices: list[int],
    targets: np.ndarray,
    widths: np.ndarray,
    clump_order: str,
) -> list[int]:
    if clump_order == "target_left":
        order_key = lambda idx: (float(targets[idx]), str(idx))
    elif clump_order == "target_center":
        order_key = lambda idx: (float(targets[idx]) + 0.5 * float(widths[idx]), str(idx))
    else:
        raise ValueError(f"Unsupported DPL clump order {clump_order!r}")
    return sorted(cell_indices, key=order_key)


def clump_ordered_cells(
    ordered: list[int],
    targets: np.ndarray,
    widths: np.ndarray,
    x0: int,
    x1: int,
    objective: str = "mean",
) -> tuple[dict[int, int], bool]:
    if not ordered:
        return {}, True
    if int(np.sum(widths[ordered])) > x1 - x0:
        return {}, False

    def make_cluster(items: list[tuple[int, int, float]]) -> dict[str, Any]:
        start, total_width = cluster_start(items, x0, x1, objective=objective)
        return {"items": items, "start": start, "width": total_width}

    clusters: list[dict[str, Any]] = []
    for cell_idx in ordered:
        clusters.append(make_cluster([(cell_idx, int(widths[cell_idx]), float(targets[cell_idx]))]))
        while len(clusters) >= 2:
            left = clusters[-2]
            right = clusters[-1]
            if left["start"] + left["width"] <= right["start"] + 1e-9:
                break
            merged = make_cluster(left["items"] + right["items"])
            clusters[-2:] = [merged]

    continuous: dict[int, float] = {}
    for cluster in clusters:
        x = float(cluster["start"])
        for cell_idx, width, _ in cluster["items"]:
            continuous[cell_idx] = x
            x += width

    snapped: dict[int, int] = {}
    prev_end = x0
    for cell_idx in ordered:
        pos = max(int(math.floor(continuous[cell_idx] + 0.5)), prev_end)
        snapped[cell_idx] = pos
        prev_end = pos + int(widths[cell_idx])
    if prev_end > x1:
        next_start = x1
        for cell_idx in reversed(ordered):
            pos = min(snapped[cell_idx], next_start - int(widths[cell_idx]))
            snapped[cell_idx] = pos
            next_start = pos
    return snapped, min(snapped.values()) >= x0 and max(snapped[idx] + int(widths[idx]) for idx in ordered) <= x1


def segment_displacement_metrics(
    positions: dict[int, int],
    maps: DPLMaps,
    manifest: dict[str, Any],
    segment_idx: int,
) -> tuple[float, float]:
    pad_left = int(manifest["padding"]["left_sites"])
    site_width = float(manifest["site_width_dbu"])
    row_height = float(manifest["row_height_dbu"])
    dbu_per_micron = float(manifest["dbu_per_micron"])
    row = int(maps.segment_row[segment_idx])
    displacements = [
        (abs(float(left + pad_left) - float(maps.cell_x_site[cell_idx])) * site_width
         + abs(float(row) - float(maps.cell_y_row[cell_idx])) * row_height)
        / dbu_per_micron
        for cell_idx, left in positions.items()
    ]
    if not displacements:
        return 0.0, 0.0
    return float(np.max(displacements)), float(np.sum(displacements))


def repair_segment_order_by_adjacent_swaps(
    ordered: list[int],
    targets: np.ndarray,
    widths: np.ndarray,
    x0: int,
    x1: int,
    maps: DPLMaps,
    manifest: dict[str, Any],
    segment_idx: int,
    *,
    baseline_positions: dict[int, int],
    threshold_microns: float,
    objective: str,
    passes: int,
) -> tuple[dict[int, int], bool, dict[str, Any]]:
    if passes < 1:
        raise ValueError("clump order repair passes must be at least 1")

    best_order = ordered[:]
    best_positions = dict(baseline_positions)
    best_max, best_total = segment_displacement_metrics(best_positions, maps, manifest, segment_idx)
    stats: dict[str, Any] = {
        "segment": int(segment_idx),
        "initial_max_microns": best_max,
        "initial_total_microns": best_total,
        "objective": objective,
        "passes": int(passes),
        "accepted_swaps": 0,
    }

    candidate_positions, ok = clump_ordered_cells(best_order, targets, widths, x0, x1, objective=objective)
    if ok:
        candidate_max, candidate_total = segment_displacement_metrics(candidate_positions, maps, manifest, segment_idx)
        if candidate_max < best_max - 1e-9 or (
            abs(candidate_max - best_max) <= 1e-9 and candidate_total < best_total - 1e-9
        ):
            best_positions = candidate_positions
            best_max = candidate_max
            best_total = candidate_total

    for _ in range(passes):
        if best_max <= threshold_microns + 1e-9:
            stats["stop_reason"] = "threshold_met"
            break
        accepted = False
        for idx in range(len(best_order) - 1):
            candidate_order = best_order[:]
            candidate_order[idx], candidate_order[idx + 1] = candidate_order[idx + 1], candidate_order[idx]
            candidate_positions, ok = clump_ordered_cells(
                candidate_order, targets, widths, x0, x1, objective=objective
            )
            if not ok:
                continue
            candidate_max, candidate_total = segment_displacement_metrics(
                candidate_positions, maps, manifest, segment_idx
            )
            if candidate_max < best_max - 1e-9 or (
                abs(candidate_max - best_max) <= 1e-9 and candidate_total < best_total - 1e-9
            ):
                best_order = candidate_order
                best_positions = candidate_positions
                best_max = candidate_max
                best_total = candidate_total
                stats["accepted_swaps"] += 1
                accepted = True
                break
        if not accepted:
            stats["stop_reason"] = "no_improving_swap"
            break
    else:
        stats["stop_reason"] = "pass_limit"

    stats["final_max_microns"] = best_max
    stats["final_total_microns"] = best_total
    return best_positions, True, stats


def clump_segment(
    cell_indices: list[int],
    targets: np.ndarray,
    widths: np.ndarray,
    x0: int,
    x1: int,
    clump_order: str = "target_left",
    objective: str = "mean",
) -> tuple[dict[int, int], bool]:
    if not cell_indices:
        return {}, True
    if int(np.sum(widths[cell_indices])) > x1 - x0:
        return {}, False

    ordered = ordered_cell_indices(cell_indices, targets, widths, clump_order)
    return clump_ordered_cells(ordered, targets, widths, x0, x1, objective=objective)


def compute_capacity_overflow(maps: DPLMaps, envelope_left: np.ndarray, cell_row: np.ndarray) -> np.ndarray:
    capacity_row, capacity_x0, _, capacity_sites = capacity_row_arrays(maps)
    capacity_x1 = capacity_x0.astype(float) + capacity_sites.astype(float)
    used = np.zeros(len(capacity_row), dtype=float)
    by_row: dict[int, list[int]] = {}
    for cap_idx, row_idx in enumerate(capacity_row):
        by_row.setdefault(int(row_idx), []).append(cap_idx)

    for cell_idx, row_idx in enumerate(cell_row):
        if row_idx < 0 or not np.isfinite(envelope_left[cell_idx]):
            continue
        left = float(envelope_left[cell_idx])
        right = left + float(maps.cell_effective_width_sites[cell_idx])
        for cap_idx in by_row.get(int(row_idx), []):
            overlap = max(0.0, min(right, capacity_x1[cap_idx]) - max(left, float(capacity_x0[cap_idx])))
            if overlap > 0.0:
                used[cap_idx] += overlap
    return np.maximum(used - capacity_sites.astype(float), 0.0)


def target_displacement_arrays(
    assignment: Assignment,
    maps: DPLMaps,
    manifest: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    pad_left = int(manifest["padding"]["left_sites"])
    site_width = float(manifest["site_width_dbu"])
    row_height = float(manifest["row_height_dbu"])
    dbu_per_micron = float(manifest["dbu_per_micron"])

    assigned = (assignment.cell_to_segment >= 0) & np.isfinite(assignment.cell_target_x_site)
    target_left = assignment.cell_target_x_site + pad_left
    target_row = np.full(len(maps.cell_names), -1, dtype=np.int64)
    target_row[assigned] = maps.segment_row[assignment.cell_to_segment[assigned]]

    dx = np.full(len(maps.cell_names), np.nan, dtype=float)
    dy = np.full(len(maps.cell_names), np.nan, dtype=float)
    dx[assigned] = np.abs(target_left[assigned] - maps.cell_x_site[assigned])
    dy[assigned] = np.abs(target_row[assigned].astype(float) - maps.cell_y_row[assigned])
    displacement = (dx * site_width + dy * row_height) / dbu_per_micron
    return target_left, displacement


def realize_clumped_placement(
    assignment: Assignment,
    maps: DPLMaps,
    manifest: dict[str, Any],
    clump_order: str = "target_left",
    clump_objective: str = "mean",
    repair_clump_order: bool = False,
    repair_clump_threshold_microns: float | None = None,
    repair_clump_objective: str = "midrange",
    repair_clump_passes: int = 8,
) -> Placement:
    pad_left = int(manifest["padding"]["left_sites"])
    site_width = float(manifest["site_width_dbu"])
    row_height = float(manifest["row_height_dbu"])
    dbu_per_micron = float(manifest["dbu_per_micron"])

    envelope_left = np.full(len(maps.cell_names), np.nan, dtype=float)
    cell_left = np.full(len(maps.cell_names), np.nan, dtype=float)
    cell_row = np.full(len(maps.cell_names), -1, dtype=np.int64)
    clump_failures: list[int] = []
    clump_repair_stats: dict[str, Any] | None = None
    if repair_clump_order:
        clump_repair_stats = {
            "enabled": True,
            "threshold_microns": repair_clump_threshold_microns,
            "objective": repair_clump_objective,
            "passes": int(repair_clump_passes),
            "segments_examined": 0,
            "segments_repaired": 0,
            "accepted_swaps": 0,
            "segments_sample": [],
        }

    for segment_idx in range(len(maps.segment_row)):
        cell_indices = np.nonzero(assignment.cell_to_segment == segment_idx)[0].tolist()
        if not cell_indices:
            continue
        x0 = int(maps.segment_x0_site[segment_idx])
        x1 = int(maps.segment_x0_site[segment_idx] + maps.segment_capacity_sites[segment_idx])
        positions, ok = clump_segment(
            cell_indices,
            assignment.cell_target_x_site,
            maps.cell_effective_width_sites,
            x0,
            x1,
            clump_order=clump_order,
            objective=clump_objective,
        )
        if not ok:
            clump_failures.append(segment_idx)
            continue
        if repair_clump_order and repair_clump_threshold_microns is not None:
            initial_max, _ = segment_displacement_metrics(positions, maps, manifest, segment_idx)
            if initial_max > repair_clump_threshold_microns + 1e-9:
                assert clump_repair_stats is not None
                clump_repair_stats["segments_examined"] += 1
                ordered = ordered_cell_indices(
                    cell_indices, assignment.cell_target_x_site, maps.cell_effective_width_sites, clump_order
                )
                repaired_positions, repaired_ok, segment_stats = repair_segment_order_by_adjacent_swaps(
                    ordered,
                    assignment.cell_target_x_site,
                    maps.cell_effective_width_sites,
                    x0,
                    x1,
                    maps,
                    manifest,
                    segment_idx,
                    baseline_positions=positions,
                    threshold_microns=repair_clump_threshold_microns,
                    objective=repair_clump_objective,
                    passes=repair_clump_passes,
                )
                if repaired_ok:
                    positions = repaired_positions
                    clump_repair_stats["accepted_swaps"] += int(segment_stats["accepted_swaps"])
                    if segment_stats["final_max_microns"] < segment_stats["initial_max_microns"] - 1e-9:
                        clump_repair_stats["segments_repaired"] += 1
                    if len(clump_repair_stats["segments_sample"]) < 20:
                        clump_repair_stats["segments_sample"].append(segment_stats)
        for cell_idx, left in positions.items():
            envelope_left[cell_idx] = left
            cell_left[cell_idx] = left + pad_left
            cell_row[cell_idx] = int(maps.segment_row[segment_idx])

    assigned = cell_row >= 0
    dx = np.full(len(maps.cell_names), np.nan, dtype=float)
    dy = np.full(len(maps.cell_names), np.nan, dtype=float)
    dx[assigned] = np.abs(cell_left[assigned] - maps.cell_x_site[assigned])
    dy[assigned] = np.abs(cell_row[assigned].astype(float) - maps.cell_y_row[assigned])
    disp_site_rows = dx + dy
    disp_microns = (dx * site_width + dy * row_height) / dbu_per_micron

    overflow = compute_capacity_overflow(maps, envelope_left, cell_row)

    return Placement(
        cell_left,
        envelope_left,
        cell_row,
        dx,
        dy,
        disp_site_rows,
        disp_microns,
        overflow,
        clump_failures,
        clump_repair_stats,
    )


def summarize_measurement(
    placement: Placement,
    assignment: Assignment,
    maps: DPLMaps,
    manifest: dict[str, Any],
    round_order: str,
    clump_order: str,
    clump_objective: str,
) -> dict[str, Any]:
    assigned = placement.cell_row >= 0
    max_disp = manifest.get("max_displacement", {})
    max_x = float(max_disp.get("x_sites", np.inf))
    max_y = float(max_disp.get("y_rows", np.inf))
    exceeds = assigned & ((placement.dx_sites > max_x + 1e-9) | (placement.dy_rows > max_y + 1e-9))

    def safe_sum(values: np.ndarray) -> float:
        return float(np.nansum(values)) if values.size else 0.0

    def safe_mean(values: np.ndarray) -> float | None:
        finite = values[np.isfinite(values)]
        return None if len(finite) == 0 else float(np.mean(finite))

    def safe_max(values: np.ndarray) -> float | None:
        finite = values[np.isfinite(values)]
        return None if len(finite) == 0 else float(np.max(finite))

    chosen_vars = assignment.cell_to_var[assignment.cell_to_var >= 0]
    capacity_rows = capacity_row_arrays(maps)[0]
    target_left, target_displacement = target_displacement_arrays(assignment, maps, manifest)
    finite_delta = np.isfinite(placement.displacement_microns) & np.isfinite(target_displacement)
    clump_delta = np.full(len(maps.cell_names), np.nan, dtype=float)
    clump_delta[finite_delta] = placement.displacement_microns[finite_delta] - target_displacement[finite_delta]
    site_width = float(manifest["site_width_dbu"])
    dbu_per_micron = float(manifest["dbu_per_micron"])
    x_drift = np.full(len(maps.cell_names), np.nan, dtype=float)
    x_drift[finite_delta] = (
        np.abs(placement.cell_left_site[finite_delta] - target_left[finite_delta]) * site_width / dbu_per_micron
    )

    summary = {
        "schema": DPL_MEASURE_SCHEMA,
        "counts": {
            "cells": int(len(maps.cell_names)),
            "assigned_cells": int(np.count_nonzero(assigned)),
            "unassigned_cells": int(len(assignment.unassigned_cells)),
            "fallback_assignments": int(assignment.fallback_count),
            "segments": int(len(maps.segment_row)),
            "capacity_rows": int(len(capacity_rows)),
            "overflow_segments": int(np.count_nonzero(placement.segment_overflow_sites)),
            "overflow_capacity_rows": int(np.count_nonzero(placement.segment_overflow_sites)),
            "clump_failed_segments": int(len(placement.clump_failures)),
            "cells_exceeding_max_displacement": int(np.count_nonzero(exceeds)),
        },
        "assignment": {
            "round_order": round_order,
            "clump_order": clump_order,
            "clump_objective": clump_objective,
            "chosen_candidate_cost": float(np.sum(maps.var_cost[chosen_vars])) if len(chosen_vars) else 0.0,
            "unassigned_cells_sample": assignment.unassigned_cells[:20],
            "clump_failed_segments_sample": placement.clump_failures[:20],
            "max_segment_overflow_sites": float(np.max(placement.segment_overflow_sites))
            if len(placement.segment_overflow_sites)
            else 0.0,
            "max_capacity_overflow_sites": float(np.max(placement.segment_overflow_sites))
            if len(placement.segment_overflow_sites)
            else 0.0,
        },
        "displacement": {
            "total_site_rows": safe_sum(placement.displacement_site_rows),
            "mean_site_rows": safe_mean(placement.displacement_site_rows),
            "max_site_rows": safe_max(placement.displacement_site_rows),
            "total_microns": safe_sum(placement.displacement_microns),
            "mean_microns": safe_mean(placement.displacement_microns),
            "max_microns": safe_max(placement.displacement_microns),
        },
        "target_displacement": {
            "total_microns": safe_sum(target_displacement),
            "mean_microns": safe_mean(target_displacement),
            "max_microns": safe_max(target_displacement),
        },
        "clump_delta": {
            "total_microns": safe_sum(clump_delta),
            "mean_microns": safe_mean(clump_delta),
            "max_microns": safe_max(clump_delta),
            "x_drift_total_microns": safe_sum(x_drift),
            "x_drift_mean_microns": safe_mean(x_drift),
            "x_drift_max_microns": safe_max(x_drift),
            "cells_worse_than_target": int(np.count_nonzero(clump_delta[finite_delta] > 1e-9)),
            "cells_better_than_target": int(np.count_nonzero(clump_delta[finite_delta] < -1e-9)),
        },
    }
    repair_summary = dict(assignment.repair_stats) if assignment.repair_stats is not None else {}
    if placement.clump_repair_stats is not None:
        repair_summary["clump_order_repair"] = placement.clump_repair_stats
    if repair_summary:
        summary["repair"] = repair_summary
    return summary


def write_placements_npz(path: Path, maps: DPLMaps, assignment: Assignment, placement: Placement) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        schema=np.asarray(DPL_MEASURE_SCHEMA),
        cell_names=maps.cell_names,
        cell_to_var=assignment.cell_to_var,
        cell_to_segment=assignment.cell_to_segment,
        cell_left_site=placement.cell_left_site,
        envelope_left_site=placement.envelope_left_site,
        cell_row=placement.cell_row,
        dx_sites=placement.dx_sites,
        dy_rows=placement.dy_rows,
        displacement_site_rows=placement.displacement_site_rows,
        displacement_microns=placement.displacement_microns,
        segment_overflow_sites=placement.segment_overflow_sites,
        capacity_overflow_sites=placement.segment_overflow_sites,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Round and measure an M1 DPL transportation-LP solution without DB writes.")
    parser.add_argument("--maps", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--solution", required=True, type=Path, help="LP solution .npz or JSON with result.x")
    parser.add_argument("--heuristic-log", type=Path, help="Stock OpenDP 3_5_place_dp.log for comparison")
    parser.add_argument("--out", required=True, type=Path, help="Output measurement JSON")
    parser.add_argument("--placements-out", type=Path, help="Output rounded/clumped placement .npz")
    parser.add_argument(
        "--round-order",
        choices=("confidence", "wide_first", "low_confidence", "regret"),
        default="confidence",
        help="Deterministic cell ordering for largest-fraction capacity rounding.",
    )
    parser.add_argument(
        "--clump-order",
        choices=("target_left", "target_center"),
        default="target_left",
        help="Deterministic fixed-order key used by per-segment Abacus-style clumping.",
    )
    parser.add_argument(
        "--clump-objective",
        choices=("mean", "median", "midrange"),
        default="mean",
        help="Cluster start objective used by per-segment clumping.",
    )
    parser.add_argument(
        "--repair-unassigned",
        action="store_true",
        help="Run a bounded augmenting-path repair to assign cells blocked by greedy local-capacity rounding.",
    )
    parser.add_argument(
        "--repair-depth",
        type=int,
        default=3,
        help="Maximum recursive blocker-move depth for --repair-unassigned.",
    )
    parser.add_argument(
        "--repair-candidate-limit",
        type=int,
        default=60,
        help="Maximum alternate candidates tested per cell during --repair-unassigned.",
    )
    parser.add_argument(
        "--repair-blocker-limit",
        type=int,
        default=16,
        help="Maximum blocking cells tested per deficient capacity row during --repair-unassigned.",
    )
    parser.add_argument(
        "--repair-move-limit",
        type=int,
        default=64,
        help="Maximum blocker moves attempted while making room for one candidate during --repair-unassigned.",
    )
    parser.add_argument(
        "--repair-node-limit",
        type=int,
        default=5000,
        help="Maximum recursive search nodes per initially unassigned cell during --repair-unassigned.",
    )
    parser.add_argument(
        "--fill-unassigned-for-clump",
        action="store_true",
        help=(
            "Assign cells still unplaced after capacity rounding/repair to segment-feasible "
            "lowest-cost candidates, then rely on row clumping for final local legality."
        ),
    )
    parser.add_argument(
        "--fill-candidate-limit",
        type=int,
        default=60,
        help="Maximum candidates tested per cell for --fill-unassigned-for-clump.",
    )
    parser.add_argument(
        "--repair-max-displacement",
        action="store_true",
        help="Try bounded augmenting moves for currently assigned cells that dominate final max displacement.",
    )
    parser.add_argument(
        "--repair-max-threshold-microns",
        type=float,
        help="Stop max-displacement repair once the measured clumped max displacement is at or below this value.",
    )
    parser.add_argument(
        "--repair-max-steps",
        type=int,
        default=8,
        help="Maximum accepted max-displacement repair moves.",
    )
    parser.add_argument(
        "--repair-max-scan-cells",
        type=int,
        default=50,
        help="Maximum high-displacement cells scanned per max-displacement repair step.",
    )
    parser.add_argument(
        "--repair-max-depth",
        type=int,
        default=1,
        help="Recursive blocker-move depth for --repair-max-displacement.",
    )
    parser.add_argument(
        "--repair-max-node-limit",
        type=int,
        default=5000,
        help="Recursive search node limit per scanned cell for --repair-max-displacement.",
    )
    parser.add_argument(
        "--repair-max-min-improvement-microns",
        type=float,
        default=1e-9,
        help="Minimum max-displacement improvement required to accept a max repair move.",
    )
    parser.add_argument(
        "--repair-clump-order",
        action="store_true",
        help="Try adjacent swaps in high-displacement clumped row segments after assignment repair.",
    )
    parser.add_argument(
        "--repair-clump-threshold-microns",
        type=float,
        help="Only repair clumped segments whose local max displacement exceeds this value.",
    )
    parser.add_argument(
        "--repair-clump-objective",
        choices=("mean", "median", "midrange"),
        default="midrange",
        help="Cluster start objective used while trying clump-order adjacent swaps.",
    )
    parser.add_argument(
        "--repair-clump-passes",
        type=int,
        default=8,
        help="Maximum adjacent-swap passes per repaired segment.",
    )
    args = parser.parse_args(argv)

    start = time.perf_counter()
    maps = load_maps(args.maps)
    manifest = load_manifest(args.manifest)
    x, solution_metadata = load_solution(args.solution)
    assignment = round_largest_fraction_with_capacity(x, maps, round_order=args.round_order)
    if args.repair_unassigned:
        assignment = repair_unassigned_with_augmenting_moves(
            x,
            maps,
            assignment,
            depth=args.repair_depth,
            candidate_limit=args.repair_candidate_limit,
            blocker_limit=args.repair_blocker_limit,
            move_limit=args.repair_move_limit,
            node_limit=args.repair_node_limit,
        )
    if args.fill_unassigned_for_clump:
        assignment = fill_unassigned_by_segment_capacity(
            x,
            maps,
            assignment,
            candidate_limit=args.fill_candidate_limit,
        )
    if args.repair_max_displacement:
        assignment = repair_max_displacement_with_augmenting_moves(
            x,
            maps,
            manifest,
            assignment,
            clump_order=args.clump_order,
            clump_objective=args.clump_objective,
            threshold_microns=args.repair_max_threshold_microns,
            max_steps=args.repair_max_steps,
            scan_cells=args.repair_max_scan_cells,
            depth=args.repair_max_depth,
            candidate_limit=args.repair_candidate_limit,
            blocker_limit=args.repair_blocker_limit,
            move_limit=args.repair_move_limit,
            node_limit=args.repair_max_node_limit,
            min_improvement_microns=args.repair_max_min_improvement_microns,
        )
    placement = realize_clumped_placement(
        assignment,
        maps,
        manifest,
        clump_order=args.clump_order,
        clump_objective=args.clump_objective,
        repair_clump_order=args.repair_clump_order,
        repair_clump_threshold_microns=args.repair_clump_threshold_microns,
        repair_clump_objective=args.repair_clump_objective,
        repair_clump_passes=args.repair_clump_passes,
    )
    summary = summarize_measurement(
        placement, assignment, maps, manifest, args.round_order, args.clump_order, args.clump_objective
    )

    if args.heuristic_log:
        summary["heuristic"] = parse_opendp_log(args.heuristic_log)
        heuristic_total = summary["heuristic"].get("total_displacement_microns")
        if heuristic_total is not None:
            summary["comparison"] = {
                "total_displacement_delta_microns": summary["displacement"]["total_microns"] - heuristic_total,
                "total_displacement_ratio": summary["displacement"]["total_microns"] / heuristic_total
                if heuristic_total
                else None,
            }

    placements_path = args.placements_out or args.out.with_suffix(".placements.npz")
    write_placements_npz(placements_path, maps, assignment, placement)
    summary.update(
        {
            "maps": str(args.maps.resolve()),
            "manifest": str(args.manifest.resolve()),
            "solution": str(args.solution.resolve()),
            "placements": str(placements_path.resolve()),
            "solution_metadata": solution_metadata,
            "elapsed_seconds": time.perf_counter() - start,
            "git": openroad_shas(),
        }
    )
    write_json(args.out, summary)
    print(json.dumps({"out": str(args.out), "placements": str(placements_path), **summary["counts"]}, sort_keys=True))
    return 0 if summary["counts"]["unassigned_cells"] == 0 and summary["counts"]["clump_failed_segments"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
