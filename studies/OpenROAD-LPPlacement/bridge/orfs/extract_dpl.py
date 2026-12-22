#!/usr/bin/env python3
from __future__ import annotations

import argparse
import bisect
from dataclasses import dataclass
import heapq
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

BRIDGE_DIR = Path(__file__).resolve().parents[1]
if str(BRIDGE_DIR) not in sys.path:
    sys.path.insert(0, str(BRIDGE_DIR))

from orfs.common import openroad_shas, write_json


LP_SCHEMA = "gpu-boyd.lp.v1"
DPL_SCHEMA = "gpu-boyd.dpl.transport.v0"


@dataclass(frozen=True)
class Rect:
    x0: int
    y0: int
    x1: int
    y1: int

    def overlaps_y(self, y0: int, y1: int) -> bool:
        return self.y0 < y1 and y0 < self.y1

    def contains_midpoint(self, x0: int, x1: int, y0: int, y1: int) -> bool:
        mid_x = (x0 + x1) // 2
        mid_y = (y0 + y1) // 2
        return self.x0 <= mid_x < self.x1 and self.y0 <= mid_y < self.y1


@dataclass(frozen=True)
class RowInfo:
    index: int
    name: str
    x0_site: int
    x1_site: int
    y0: int
    y1: int
    site_width: int
    site_height: int
    orient: str


@dataclass(frozen=True)
class SegmentInfo:
    index: int
    row_index: int
    x0_site: int
    x1_site: int
    capacity_sites: int
    region: str | None


@dataclass(frozen=True)
class CellInfo:
    index: int
    name: str
    master: str
    x_site: float
    y_row: float
    width_sites: int
    effective_width_sites: int
    region: str | None


@dataclass(frozen=True)
class Candidate:
    cell_index: int
    segment_index: int
    cost: float
    nearest_x_site: float
    dx_sites: float
    dy_rows: float


@dataclass(frozen=True)
class CandidateMetrics:
    segment_index: int
    cost: float
    nearest_x_site: float
    dx_sites: float
    dy_rows: float


@dataclass(frozen=True)
class CapacityLinks:
    indptr: np.ndarray
    indices: np.ndarray
    data: np.ndarray
    overlap_sites: np.ndarray


def rect_from_odb(obj: Any) -> Rect:
    return Rect(int(obj.xMin()), int(obj.yMin()), int(obj.xMax()), int(obj.yMax()))


def floor_div(numer: int, denom: int) -> int:
    return math.floor(numer / denom)


def ceil_div(numer: int, denom: int) -> int:
    return math.ceil(numer / denom)


def subtract_interval(intervals: list[tuple[int, int]], cut0: int, cut1: int) -> list[tuple[int, int]]:
    if cut0 >= cut1:
        return intervals
    result: list[tuple[int, int]] = []
    for start, end in intervals:
        if cut1 <= start or end <= cut0:
            result.append((start, end))
            continue
        if start < cut0:
            result.append((start, max(start, cut0)))
        if cut1 < end:
            result.append((min(end, cut1), end))
    return [(start, end) for start, end in result if start < end]


def row_segments_after_obstacles(
    rows: list[RowInfo],
    obstacles: list[Rect],
    regions: dict[str, list[Rect]],
    core_x0: int,
    site_width: int,
    capacity_slack_sites: int,
) -> list[SegmentInfo]:
    segments: list[SegmentInfo] = []
    for row in rows:
        intervals = [(row.x0_site, row.x1_site)]
        for obstacle in obstacles:
            if not obstacle.overlaps_y(row.y0, row.y1):
                continue
            cut0 = floor_div(obstacle.x0 - core_x0, site_width)
            cut1 = ceil_div(obstacle.x1 - core_x0, site_width)
            intervals = subtract_interval(intervals, cut0, cut1)
            if not intervals:
                break

        for start, end in intervals:
            cuts = {start, end}
            for rects in regions.values():
                for rect in rects:
                    if not rect.overlaps_y(row.y0, row.y1):
                        continue
                    cuts.add(max(start, min(end, floor_div(rect.x0 - core_x0, site_width))))
                    cuts.add(max(start, min(end, ceil_div(rect.x1 - core_x0, site_width))))
            sorted_cuts = sorted(cuts)
            for left, right in zip(sorted_cuts, sorted_cuts[1:], strict=False):
                if right <= left:
                    continue
                region_name = None
                seg_x0_dbu = core_x0 + left * site_width
                seg_x1_dbu = core_x0 + right * site_width
                for name, rects in regions.items():
                    if any(rect.contains_midpoint(seg_x0_dbu, seg_x1_dbu, row.y0, row.y1) for rect in rects):
                        region_name = name
                        break
                capacity = right - left - capacity_slack_sites
                if capacity <= 0:
                    continue
                segments.append(
                    SegmentInfo(
                        index=len(segments),
                        row_index=row.index,
                        x0_site=left,
                        x1_site=right,
                        capacity_sites=capacity,
                        region=region_name,
                    )
                )
    return segments


def split_segments_into_bins(segments: list[SegmentInfo], bin_sites: int, min_bin_sites: int = 1) -> list[SegmentInfo]:
    if bin_sites <= 0:
        return segments
    effective_bin_sites = max(bin_sites, min_bin_sites, 1)
    binned: list[SegmentInfo] = []
    for segment in segments:
        usable_right = min(segment.x1_site, segment.x0_site + segment.capacity_sites)
        left = segment.x0_site
        while left < usable_right:
            right = min(usable_right, left + effective_bin_sites)
            capacity = right - left
            if capacity > 0:
                binned.append(
                    SegmentInfo(
                        index=len(binned),
                        row_index=segment.row_index,
                        x0_site=left,
                        x1_site=right,
                        capacity_sites=capacity,
                        region=segment.region,
                    )
                )
            left = right
    return binned


def build_transport_lp_arrays(
    name: str,
    cells: list[CellInfo],
    segments: list[SegmentInfo],
    candidates: list[Candidate],
    metadata: dict[str, Any],
    objective_mode: str = "cell_unweighted",
    capacity_segments: list[SegmentInfo] | None = None,
    capacity_links: CapacityLinks | None = None,
) -> dict[str, np.ndarray]:
    if objective_mode not in {"cell_unweighted", "width_weighted"}:
        raise ValueError(f"Unsupported DPL objective mode {objective_mode!r}")

    n_vars = len(candidates)
    cell_widths = np.asarray([cell.effective_width_sites for cell in cells], dtype=float)
    cap_segments = segments if capacity_segments is None else capacity_segments
    segment_caps = np.asarray([segment.capacity_sites for segment in cap_segments], dtype=float)
    links = capacity_links if capacity_links is not None else default_capacity_links(cells, candidates)
    if len(links.indptr) != n_vars + 1:
        raise ValueError("Capacity link indptr length must be n_vars + 1")

    eq_counts = np.zeros(len(cells), dtype=np.int64)
    ub_counts = np.zeros(len(cap_segments), dtype=np.int64)
    for cand in candidates:
        eq_counts[cand.cell_index] += 1
    for row_idx in links.indices:
        ub_counts[int(row_idx)] += 1

    a_eq_indptr = np.zeros(len(cells) + 1, dtype=np.int64)
    a_eq_indptr[1:] = np.cumsum(eq_counts)
    a_eq_indices = np.empty(n_vars, dtype=np.int64)
    a_eq_data = np.ones(n_vars, dtype=float)
    eq_offsets = a_eq_indptr[:-1].copy()

    a_ub_indptr = np.zeros(len(cap_segments) + 1, dtype=np.int64)
    a_ub_indptr[1:] = np.cumsum(ub_counts)
    a_ub_indices = np.empty(len(links.indices), dtype=np.int64)
    a_ub_data = np.empty(len(links.data), dtype=float)
    ub_offsets = a_ub_indptr[:-1].copy()

    c = np.empty(n_vars, dtype=float)
    for var_idx, cand in enumerate(candidates):
        eq_slot = eq_offsets[cand.cell_index]
        a_eq_indices[eq_slot] = var_idx
        eq_offsets[cand.cell_index] += 1

        if objective_mode == "cell_unweighted":
            c[var_idx] = cand.cost / max(cells[cand.cell_index].effective_width_sites, 1)
        else:
            c[var_idx] = cand.cost
        for link_idx in range(int(links.indptr[var_idx]), int(links.indptr[var_idx + 1])):
            cap_idx = int(links.indices[link_idx])
            ub_slot = ub_offsets[cap_idx]
            a_ub_indices[ub_slot] = var_idx
            a_ub_data[ub_slot] = float(links.data[link_idx])
            ub_offsets[cap_idx] += 1

    return {
        "schema": np.asarray(LP_SCHEMA),
        "name": np.asarray(name),
        "c": c,
        "b_ub": segment_caps,
        "b_eq": cell_widths,
        "lb": np.zeros(n_vars, dtype=float),
        "ub": np.asarray([cells[cand.cell_index].effective_width_sites for cand in candidates], dtype=float),
        "metadata_json": np.asarray(json.dumps(metadata, sort_keys=True)),
        "a_ub_shape": np.asarray([len(cap_segments), n_vars], dtype=np.int64),
        "a_ub_data": a_ub_data,
        "a_ub_indices": a_ub_indices,
        "a_ub_indptr": a_ub_indptr,
        "a_eq_shape": np.asarray([len(cells), n_vars], dtype=np.int64),
        "a_eq_data": a_eq_data,
        "a_eq_indices": a_eq_indices,
        "a_eq_indptr": a_eq_indptr,
    }


def default_capacity_links(cells: list[CellInfo], candidates: list[Candidate]) -> CapacityLinks:
    return CapacityLinks(
        indptr=np.arange(len(candidates) + 1, dtype=np.int64),
        indices=np.asarray([cand.segment_index for cand in candidates], dtype=np.int64),
        data=np.ones(len(candidates), dtype=float),
        overlap_sites=np.asarray([cells[cand.cell_index].effective_width_sites for cand in candidates], dtype=float),
    )


def build_candidate_capacity_links(
    cells: list[CellInfo],
    placement_segments: list[SegmentInfo],
    candidates: list[Candidate],
    capacity_segments: list[SegmentInfo],
) -> CapacityLinks:
    by_row: dict[int, tuple[list[SegmentInfo], list[float], list[float]]] = {}
    row_segments: dict[int, list[SegmentInfo]] = {}
    for segment in capacity_segments:
        row_segments.setdefault(segment.row_index, []).append(segment)
    for row_index, segments in row_segments.items():
        segments.sort(key=lambda seg: (seg.x0_site, seg.x0_site + seg.capacity_sites, seg.index))
        starts = [float(seg.x0_site) for seg in segments]
        ends = [float(seg.x0_site + seg.capacity_sites) for seg in segments]
        by_row[row_index] = (segments, starts, ends)

    indptr = np.zeros(len(candidates) + 1, dtype=np.int64)
    indices: list[int] = []
    data: list[float] = []
    overlaps: list[float] = []
    for var_idx, cand in enumerate(candidates):
        cell = cells[cand.cell_index]
        placement_segment = placement_segments[cand.segment_index]
        width = max(float(cell.effective_width_sites), 1.0)
        left = float(cand.nearest_x_site)
        right = left + width
        row_caps = by_row.get(placement_segment.row_index)
        if row_caps is None:
            raise ValueError(f"Candidate {var_idx} for cell {cell.name} has no capacity row")
        segments, starts, ends = row_caps
        cap_idx = bisect.bisect_right(ends, left)
        while cap_idx < len(segments) and starts[cap_idx] < right:
            cap = segments[cap_idx]
            cap_idx += 1
            if cell.region != cap.region:
                continue
            cap_left = float(cap.x0_site)
            cap_right = float(cap.x0_site + cap.capacity_sites)
            overlap = max(0.0, min(right, cap_right) - max(left, cap_left))
            if overlap <= 1e-9:
                continue
            indices.append(cap.index)
            data.append(overlap / width)
            overlaps.append(overlap)
        if len(indices) == indptr[var_idx]:
            raise ValueError(f"Candidate {var_idx} for cell {cell.name} has no capacity overlap")
        indptr[var_idx + 1] = len(indices)

    return CapacityLinks(
        indptr=indptr,
        indices=np.asarray(indices, dtype=np.int64),
        data=np.asarray(data, dtype=float),
        overlap_sites=np.asarray(overlaps, dtype=float),
    )


def map_segments_to_placement_domains(
    segments: list[SegmentInfo],
    placement_segments: list[SegmentInfo],
) -> dict[int, int]:
    by_row: dict[int, list[SegmentInfo]] = {}
    for placement in placement_segments:
        by_row.setdefault(placement.row_index, []).append(placement)

    mapping: dict[int, int] = {}
    for segment in segments:
        seg_right = segment.x0_site + segment.capacity_sites
        for placement in by_row.get(segment.row_index, []):
            placement_right = placement.x0_site + placement.capacity_sites
            if segment.region != placement.region:
                continue
            if placement.x0_site <= segment.x0_site and seg_right <= placement_right:
                mapping[segment.index] = placement.index
                break
        if segment.index not in mapping:
            raise ValueError(f"Candidate segment {segment.index} does not map to a placement domain")
    return mapping


def remap_candidates_to_placement_domains(
    candidates: list[Candidate],
    segment_to_placement: dict[int, int],
) -> list[Candidate]:
    return [
        Candidate(
            cell_index=candidate.cell_index,
            segment_index=segment_to_placement[candidate.segment_index],
            cost=candidate.cost,
            nearest_x_site=candidate.nearest_x_site,
            dx_sites=candidate.dx_sites,
            dy_rows=candidate.dy_rows,
        )
        for candidate in candidates
    ]


def write_lp_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def write_maps_npz(
    path: Path,
    cells: list[CellInfo],
    segments: list[SegmentInfo],
    candidates: list[Candidate],
    capacity_segments: list[SegmentInfo] | None = None,
    capacity_links: CapacityLinks | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cap_segments = segments if capacity_segments is None else capacity_segments
    links = capacity_links if capacity_links is not None else default_capacity_links(cells, candidates)
    np.savez_compressed(
        path,
        schema=np.asarray(DPL_SCHEMA),
        cell_names=np.asarray([cell.name for cell in cells]),
        cell_masters=np.asarray([cell.master for cell in cells]),
        cell_x_site=np.asarray([cell.x_site for cell in cells], dtype=float),
        cell_y_row=np.asarray([cell.y_row for cell in cells], dtype=float),
        cell_width_sites=np.asarray([cell.width_sites for cell in cells], dtype=np.int64),
        cell_effective_width_sites=np.asarray([cell.effective_width_sites for cell in cells], dtype=np.int64),
        cell_regions=np.asarray(["" if cell.region is None else cell.region for cell in cells]),
        segment_row=np.asarray([seg.row_index for seg in segments], dtype=np.int64),
        segment_x0_site=np.asarray([seg.x0_site for seg in segments], dtype=np.int64),
        segment_x1_site=np.asarray([seg.x1_site for seg in segments], dtype=np.int64),
        segment_capacity_sites=np.asarray([seg.capacity_sites for seg in segments], dtype=np.int64),
        segment_regions=np.asarray(["" if seg.region is None else seg.region for seg in segments]),
        capacity_row=np.asarray([seg.row_index for seg in cap_segments], dtype=np.int64),
        capacity_x0_site=np.asarray([seg.x0_site for seg in cap_segments], dtype=np.int64),
        capacity_x1_site=np.asarray([seg.x1_site for seg in cap_segments], dtype=np.int64),
        capacity_capacity_sites=np.asarray([seg.capacity_sites for seg in cap_segments], dtype=np.int64),
        capacity_regions=np.asarray(["" if seg.region is None else seg.region for seg in cap_segments]),
        var_cell=np.asarray([cand.cell_index for cand in candidates], dtype=np.int64),
        var_segment=np.asarray([cand.segment_index for cand in candidates], dtype=np.int64),
        var_cost=np.asarray([cand.cost for cand in candidates], dtype=float),
        var_nearest_x_site=np.asarray([cand.nearest_x_site for cand in candidates], dtype=float),
        var_interval_x0_site=np.asarray([cand.nearest_x_site for cand in candidates], dtype=float),
        var_interval_x1_site=np.asarray(
            [cand.nearest_x_site + cells[cand.cell_index].effective_width_sites for cand in candidates],
            dtype=float,
        ),
        var_dx_sites=np.asarray([cand.dx_sites for cand in candidates], dtype=float),
        var_dy_rows=np.asarray([cand.dy_rows for cand in candidates], dtype=float),
        var_capacity_indptr=links.indptr,
        var_capacity_indices=links.indices,
        var_capacity_data=links.data,
        var_capacity_overlap_sites=links.overlap_sites,
    )


def region_name_for_inst(inst: Any) -> str | None:
    region = inst.getRegion()
    if region is None:
        group = inst.getGroup()
        if group is not None:
            region = group.getRegion()
    return None if region is None else str(region.getName())


def extract_regions(block: Any) -> dict[str, list[Rect]]:
    regions: dict[str, list[Rect]] = {}
    if not hasattr(block, "getRegions"):
        return regions
    for region in block.getRegions():
        boxes = [rect_from_odb(box) for box in region.getBoundaries()]
        if boxes:
            regions[str(region.getName())] = boxes
    return regions


def build_rows(block: Any, core: Rect) -> tuple[list[RowInfo], int, int, list[str]]:
    rows = list(block.getRows())
    if not rows:
        raise RuntimeError("ODB block has no placement rows")
    site_widths = {int(row.getSite().getWidth()) for row in rows}
    if len(site_widths) != 1:
        raise RuntimeError(f"M1 v0 requires one site width; saw {sorted(site_widths)}")
    site_width = site_widths.pop()
    row_height = int(rows[0].getSite().getHeight())

    infos: list[RowInfo] = []
    skipped: list[str] = []
    logical_row_by_y: dict[int, int] = {}
    for row in sorted(rows, key=lambda r: (r.getBBox().yMin(), r.getBBox().xMin(), r.getName())):
        bbox = rect_from_odb(row.getBBox())
        height = bbox.y1 - bbox.y0
        if height != row_height:
            skipped.append(str(row.getName()))
            continue
        if bbox.y0 not in logical_row_by_y:
            logical_row_by_y[bbox.y0] = len(logical_row_by_y)
        x0_site = floor_div(bbox.x0 - core.x0, site_width)
        x1_site = floor_div(bbox.x1 - core.x0, site_width)
        infos.append(
            RowInfo(
                index=logical_row_by_y[bbox.y0],
                name=str(row.getName()),
                x0_site=x0_site,
                x1_site=x1_site,
                y0=bbox.y0,
                y1=bbox.y1,
                site_width=site_width,
                site_height=row_height,
                orient=str(row.getOrient()),
            )
        )
    if not infos:
        raise RuntimeError("No single-height rows remain after hybrid-row filtering")
    return infos, site_width, row_height, skipped


def nearest_row_index(rows: list[RowInfo], y_dbu: int) -> float:
    row_index_by_y = {row.y0: row.index for row in rows}
    unique_y = sorted(row_index_by_y)
    if len(unique_y) == 1:
        return 0.0
    first = unique_y[0]
    spacing_values = [unique_y[i + 1] - unique_y[i] for i in range(len(unique_y) - 1)]
    if len(set(spacing_values)) == 1 and spacing_values[0] > 0:
        return (y_dbu - first) / spacing_values[0]
    nearest_y = min(unique_y, key=lambda row_y: abs(row_y - y_dbu))
    return float(row_index_by_y[nearest_y])


def build_cells_and_obstacles(
    block: Any,
    rows: list[RowInfo],
    core: Rect,
    site_width: int,
    row_height: int,
    pad_left_sites: int,
    pad_right_sites: int,
) -> tuple[list[CellInfo], list[Rect], dict[str, int]]:
    cells: list[CellInfo] = []
    obstacles: list[Rect] = []
    counts = {
        "instances": 0,
        "movable_single_height": 0,
        "fixed_or_noncore_obstacles": 0,
        "multi_height_obstacles": 0,
        "unplaced_skipped": 0,
    }
    for inst in block.getInsts():
        counts["instances"] += 1
        master = inst.getMaster()
        if master is None:
            continue
        placed = bool(inst.isPlaced())
        is_movable_core = bool(inst.isCore() and master.isCoreAutoPlaceable() and not inst.isFixed())
        height = int(master.getHeight())
        width = int(master.getWidth())
        width_sites = ceil_div(width, site_width)
        if is_movable_core and placed and height == row_height:
            loc = inst.getLocation()
            x_site = (int(loc[0]) - core.x0) / site_width
            y_row = nearest_row_index(rows, int(loc[1]))
            cells.append(
                CellInfo(
                    index=len(cells),
                    name=str(inst.getName()),
                    master=str(master.getName()),
                    x_site=x_site,
                    y_row=y_row,
                    width_sites=width_sites,
                    effective_width_sites=width_sites + pad_left_sites + pad_right_sites,
                    region=region_name_for_inst(inst),
                )
            )
            counts["movable_single_height"] += 1
            continue

        if is_movable_core and not placed:
            counts["unplaced_skipped"] += 1
            continue

        if placed:
            bbox = rect_from_odb(inst.getBBox())
            padded = Rect(
                bbox.x0 - pad_left_sites * site_width,
                bbox.y0,
                bbox.x1 + pad_right_sites * site_width,
                bbox.y1,
            )
            obstacles.append(padded)
            if is_movable_core and height != row_height:
                counts["multi_height_obstacles"] += 1
            else:
                counts["fixed_or_noncore_obstacles"] += 1
    return cells, obstacles, counts


def add_blockages(block: Any, obstacles: list[Rect]) -> int:
    if not hasattr(block, "getBlockages"):
        return 0
    count = 0
    for blockage in block.getBlockages():
        if hasattr(blockage, "isSoft") and blockage.isSoft():
            continue
        obstacles.append(rect_from_odb(blockage.getBBox()))
        count += 1
    return count


def generate_candidates(
    cells: list[CellInfo],
    segments: list[SegmentInfo],
    max_disp_x_sites: float,
    max_disp_y_rows: float,
    candidate_cap: int,
    x_weight: float,
    y_weight: float,
    placement_segments: list[SegmentInfo] | None = None,
    candidate_segment_to_placement: dict[int, int] | None = None,
    allow_wide_anchors: bool = False,
) -> tuple[list[Candidate], dict[str, Any]]:
    if candidate_cap > 0:
        return generate_capped_candidates(
            cells,
            segments,
            max_disp_x_sites,
            max_disp_y_rows,
            candidate_cap,
            x_weight,
            y_weight,
            placement_segments,
            candidate_segment_to_placement,
            allow_wide_anchors,
        )

    candidates: list[Candidate] = []
    per_cell_counts: list[int] = []
    dropped_by_cap = 0
    zero_candidate_cells: list[str] = []
    for cell in cells:
        cell_candidates: list[Candidate] = []
        for segment in segments:
            placement_segment = None
            if placement_segments is not None and candidate_segment_to_placement is not None:
                placement_segment = placement_segments[candidate_segment_to_placement[segment.index]]
            metrics = candidate_metrics_for_segment(
                cell,
                segment,
                max_disp_x_sites,
                x_weight,
                y_weight,
                placement_segment,
                allow_wide_anchors,
            )
            if metrics is None or metrics.dy_rows > max_disp_y_rows:
                continue
            cell_candidates.append(
                Candidate(
                    cell.index,
                    metrics.segment_index,
                    metrics.cost,
                    metrics.nearest_x_site,
                    metrics.dx_sites,
                    metrics.dy_rows,
                )
            )

        cell_candidates.sort(key=lambda cand: (cand.cost, cand.dy_rows, cand.dx_sites, cand.segment_index))
        if candidate_cap > 0 and len(cell_candidates) > candidate_cap:
            dropped_by_cap += len(cell_candidates) - candidate_cap
            cell_candidates = cell_candidates[:candidate_cap]
        if not cell_candidates:
            zero_candidate_cells.append(cell.name)
        per_cell_counts.append(len(cell_candidates))
        candidates.extend(cell_candidates)

    stats = {
        "candidate_cap": candidate_cap,
        "candidate_variables": len(candidates),
        "candidate_dropped_by_cap": dropped_by_cap,
        "candidate_dropped_by_cap_exact": True,
        "candidate_truncated_cell_count": 0,
        "zero_candidate_cell_count": len(zero_candidate_cells),
        "zero_candidate_cells_sample": zero_candidate_cells[:20],
        "candidates_per_cell_min": min(per_cell_counts) if per_cell_counts else 0,
        "candidates_per_cell_mean": float(np.mean(per_cell_counts)) if per_cell_counts else 0.0,
        "candidates_per_cell_max": max(per_cell_counts) if per_cell_counts else 0,
    }
    return candidates, stats


def candidate_metrics_for_segment(
    cell: CellInfo,
    segment: SegmentInfo,
    max_disp_x_sites: float,
    x_weight: float,
    y_weight: float,
    placement_segment: SegmentInfo | None = None,
    allow_wide_anchor: bool = False,
) -> CandidateMetrics | None:
    if cell.region != segment.region:
        return None
    domain = segment if placement_segment is None else placement_segment
    if cell.region != domain.region:
        return None
    if domain.capacity_sites < cell.effective_width_sites:
        return None
    min_left = domain.x0_site
    usable_right = min(domain.x1_site, domain.x0_site + domain.capacity_sites)
    max_left = usable_right - cell.effective_width_sites
    if allow_wide_anchor:
        min_left = max(min_left, segment.x0_site)
        max_left = min(max_left, segment.x1_site - 1)
    if max_left < min_left:
        return None
    nearest_x = min(max(cell.x_site, min_left), max_left)
    dx = abs(nearest_x - cell.x_site)
    if dx > max_disp_x_sites:
        return None
    dy = abs(float(segment.row_index) - cell.y_row)
    cost = x_weight * dx + y_weight * dy
    return CandidateMetrics(segment.index, float(cost), float(nearest_x), float(dx), float(dy))


def generate_capped_candidates(
    cells: list[CellInfo],
    segments: list[SegmentInfo],
    max_disp_x_sites: float,
    max_disp_y_rows: float,
    candidate_cap: int,
    x_weight: float,
    y_weight: float,
    placement_segments: list[SegmentInfo] | None = None,
    candidate_segment_to_placement: dict[int, int] | None = None,
    allow_wide_anchors: bool = False,
) -> tuple[list[Candidate], dict[str, Any]]:
    by_row: dict[int, list[SegmentInfo]] = {}
    for segment in segments:
        by_row.setdefault(segment.row_index, []).append(segment)
    for row_segments in by_row.values():
        row_segments.sort(key=lambda seg: (seg.x0_site, seg.x1_site, seg.index))
    row_starts = {
        row_index: [segment.x0_site for segment in row_segments] for row_index, row_segments in by_row.items()
    }

    candidates: list[Candidate] = []
    per_cell_counts: list[int] = []
    dropped_lower_bound = 0
    truncated_cells = 0
    zero_candidate_cells: list[str] = []

    for cell in cells:
        heap: list[tuple[float, float, float, int, int, int, int]] = []
        enqueued: set[int] = set()

        def push_next(row_index: int, pos: int, direction: int) -> None:
            row_segments = by_row[row_index]
            while 0 <= pos < len(row_segments):
                segment = row_segments[pos]
                if direction < 0 and segment.x1_site < cell.x_site - max_disp_x_sites:
                    return
                if direction > 0 and segment.x0_site > cell.x_site + max_disp_x_sites + cell.effective_width_sites:
                    return
                if segment.index in enqueued:
                    pos += direction
                    continue
                placement_segment = None
                if placement_segments is not None and candidate_segment_to_placement is not None:
                    placement_segment = placement_segments[candidate_segment_to_placement[segment.index]]
                metrics = candidate_metrics_for_segment(
                    cell,
                    segment,
                    max_disp_x_sites,
                    x_weight,
                    y_weight,
                    placement_segment,
                    allow_wide_anchors,
                )
                if metrics is not None:
                    enqueued.add(segment.index)
                    heapq.heappush(
                        heap,
                        (
                            metrics.cost,
                            metrics.dy_rows,
                            metrics.dx_sites,
                            segment.index,
                            row_index,
                            pos,
                            direction,
                        ),
                    )
                    return
                pos += direction

        for row_index, row_segments in by_row.items():
            dy = abs(float(row_index) - cell.y_row)
            if dy > max_disp_y_rows:
                continue
            starts = row_starts[row_index]
            right_pos = bisect.bisect_left(starts, cell.x_site)
            push_next(row_index, right_pos - 1, -1)
            push_next(row_index, right_pos, 1)

        cell_candidates: list[Candidate] = []
        while heap and len(cell_candidates) < candidate_cap:
            cost, dy, dx, segment_index, row_index, pos, direction = heapq.heappop(heap)
            segment = segments[segment_index]
            placement_segment = None
            if placement_segments is not None and candidate_segment_to_placement is not None:
                placement_segment = placement_segments[candidate_segment_to_placement[segment.index]]
            metrics = candidate_metrics_for_segment(
                cell,
                segment,
                max_disp_x_sites,
                x_weight,
                y_weight,
                placement_segment,
                allow_wide_anchors,
            )
            if metrics is not None:
                cell_candidates.append(
                    Candidate(
                        cell.index,
                        metrics.segment_index,
                        metrics.cost,
                        metrics.nearest_x_site,
                        metrics.dx_sites,
                        metrics.dy_rows,
                    )
                )
            push_next(row_index, pos + direction, direction)

        if len(cell_candidates) == candidate_cap and heap:
            truncated_cells += 1
            dropped_lower_bound += 1
        if not cell_candidates:
            zero_candidate_cells.append(cell.name)
        per_cell_counts.append(len(cell_candidates))
        candidates.extend(cell_candidates)

    stats = {
        "candidate_cap": candidate_cap,
        "candidate_variables": len(candidates),
        "candidate_dropped_by_cap": dropped_lower_bound,
        "candidate_dropped_by_cap_exact": False,
        "candidate_truncated_cell_count": truncated_cells,
        "zero_candidate_cell_count": len(zero_candidate_cells),
        "zero_candidate_cells_sample": zero_candidate_cells[:20],
        "candidates_per_cell_min": min(per_cell_counts) if per_cell_counts else 0,
        "candidates_per_cell_mean": float(np.mean(per_cell_counts)) if per_cell_counts else 0.0,
        "candidates_per_cell_max": max(per_cell_counts) if per_cell_counts else 0,
    }
    return candidates, stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract an M1 v0 DPL transportation LP from a pre-DPL ODB.")
    parser.add_argument("--odb", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="Output LP .npz artifact")
    parser.add_argument("--maps", type=Path, help="Output DPL variable maps .npz")
    parser.add_argument("--manifest", type=Path, help="Output JSON manifest")
    parser.add_argument("--max-displacement-x-sites", type=float, default=500.0)
    parser.add_argument("--max-displacement-y-rows", type=float, default=100.0)
    parser.add_argument("--candidate-cap", type=int, default=60, help="0 means no cap")
    parser.add_argument(
        "--padding-sites",
        type=int,
        default=int(os.environ.get("CELL_PAD_IN_SITES_DETAIL_PLACEMENT", "0") or 0),
        help="Symmetric detail-placement padding in sites.",
    )
    parser.add_argument("--pad-left-sites", type=int)
    parser.add_argument("--pad-right-sites", type=int)
    parser.add_argument("--capacity-slack-sites", type=int, default=0)
    parser.add_argument(
        "--segment-bin-sites",
        type=int,
        default=0,
        help="Split each valid row segment into x-local bins of this many sites; 0 keeps maximal row runs.",
    )
    parser.add_argument(
        "--local-capacity-bin-sites",
        type=int,
        default=0,
        help=(
            "Keep placement domains as legal row runs, but add local capacity rows of this "
            "many sites charged by candidate interval overlap; 0 uses placement domains as capacity rows."
        ),
    )
    parser.add_argument(
        "--candidate-bin-sites",
        type=int,
        default=0,
        help=(
            "In local-capacity mode, sample candidate left-position anchors from bins of this many sites. "
            "0 preserves the default max(local capacity bin, max cell width) candidate bins."
        ),
    )
    parser.add_argument(
        "--objective-mode",
        choices=("cell_unweighted", "width_weighted"),
        default="cell_unweighted",
        help="cell_unweighted matches OpenDP's per-cell displacement report; width_weighted preserves the raw transport cost.",
    )
    parser.add_argument("--x-weight", type=float, default=1.0)
    parser.add_argument(
        "--y-weight",
        type=float,
        help="Vertical displacement weight. Defaults to row_height_dbu / site_width_dbu to match OpenDP DBU displacement.",
    )
    parser.add_argument("--allow-infeasible", action="store_true")
    args = parser.parse_args()

    if args.candidate_cap < 0:
        parser.error("--candidate-cap must be >= 0")
    if args.capacity_slack_sites < 0:
        parser.error("--capacity-slack-sites must be >= 0")
    if args.segment_bin_sites < 0:
        parser.error("--segment-bin-sites must be >= 0")
    if args.local_capacity_bin_sites < 0:
        parser.error("--local-capacity-bin-sites must be >= 0")
    if args.candidate_bin_sites < 0:
        parser.error("--candidate-bin-sites must be >= 0")
    if args.candidate_bin_sites > 0 and args.local_capacity_bin_sites <= 0:
        parser.error("--candidate-bin-sites requires --local-capacity-bin-sites")
    if args.segment_bin_sites > 0 and args.local_capacity_bin_sites > 0:
        parser.error("--segment-bin-sites and --local-capacity-bin-sites are mutually exclusive")

    pad_left = args.padding_sites if args.pad_left_sites is None else args.pad_left_sites
    pad_right = args.padding_sites if args.pad_right_sites is None else args.pad_right_sites

    import openroad

    start = time.perf_counter()
    tech = openroad.Tech()
    design = openroad.Design(tech)
    design.readDb(str(args.odb.resolve()))
    block = design.getBlock()
    if block is None:
        raise RuntimeError(f"No block found in {args.odb}")

    core = rect_from_odb(block.getCoreArea())
    rows, site_width, row_height, skipped_rows = build_rows(block, core)
    y_weight = args.y_weight if args.y_weight is not None else row_height / site_width
    regions = extract_regions(block)
    cells, obstacles, inst_counts = build_cells_and_obstacles(block, rows, core, site_width, row_height, pad_left, pad_right)
    blockage_count = add_blockages(block, obstacles)
    base_segments = row_segments_after_obstacles(rows, obstacles, regions, core.x0, site_width, args.capacity_slack_sites)
    max_cell_width = max((cell.effective_width_sites for cell in cells), default=1)
    if args.local_capacity_bin_sites > 0:
        segments = base_segments
        capacity_segments = split_segments_into_bins(base_segments, args.local_capacity_bin_sites, 1)
        requested_candidate_bin_sites = (
            args.candidate_bin_sites if args.candidate_bin_sites > 0 else args.local_capacity_bin_sites
        )
        candidate_min_bin_sites = 1 if args.candidate_bin_sites > 0 else max_cell_width
        candidate_segments = split_segments_into_bins(
            base_segments,
            requested_candidate_bin_sites,
            candidate_min_bin_sites,
        )
        candidate_segment_to_placement = map_segments_to_placement_domains(candidate_segments, segments)
        allow_wide_anchors = args.candidate_bin_sites > 0
        capacity_mode = "local_bins"
    else:
        segments = split_segments_into_bins(base_segments, args.segment_bin_sites, max_cell_width)
        capacity_segments = segments
        candidate_segments = segments
        candidate_segment_to_placement = None
        requested_candidate_bin_sites = args.segment_bin_sites
        candidate_min_bin_sites = max_cell_width
        allow_wide_anchors = False
        capacity_mode = "placement_segments"
    candidates, candidate_stats = generate_candidates(
        cells,
        candidate_segments,
        args.max_displacement_x_sites,
        args.max_displacement_y_rows,
        args.candidate_cap,
        args.x_weight,
        y_weight,
        segments if candidate_segment_to_placement is not None else None,
        candidate_segment_to_placement,
        allow_wide_anchors,
    )
    if candidate_segment_to_placement is not None:
        candidates = remap_candidates_to_placement_domains(candidates, candidate_segment_to_placement)
    capacity_links = (
        build_candidate_capacity_links(cells, segments, candidates, capacity_segments)
        if capacity_mode == "local_bins"
        else default_capacity_links(cells, candidates)
    )

    total_supply = int(sum(cell.effective_width_sites for cell in cells))
    total_capacity = int(sum(segment.capacity_sites for segment in capacity_segments))
    feasible_by_counts = (
        len(cells) > 0
        and len(segments) > 0
        and candidate_stats["zero_candidate_cell_count"] == 0
        and total_supply <= total_capacity
    )
    if not feasible_by_counts and not args.allow_infeasible:
        raise RuntimeError(
            "DPL LP candidate graph is structurally infeasible: "
            f"cells={len(cells)} segments={len(segments)} supply={total_supply} "
            f"capacity={total_capacity} zero_candidate_cells={candidate_stats['zero_candidate_cell_count']}; "
            "rerun with --allow-infeasible to archive the failing artifact"
        )

    name = f"dpl_{block.getName()}_{args.odb.stem}"
    metadata = {
        "schema": DPL_SCHEMA,
        "source": "bridge/orfs/extract_dpl.py",
        "odb": str(args.odb.resolve()),
        "block": str(block.getName()),
        "dbu_per_micron": int(block.getDbUnitsPerMicron()),
        "site_width_dbu": site_width,
        "row_height_dbu": row_height,
        "core": {"x0": core.x0, "y0": core.y0, "x1": core.x1, "y1": core.y1},
        "padding": {"left_sites": pad_left, "right_sites": pad_right},
        "max_displacement": {
            "x_sites": args.max_displacement_x_sites,
            "y_rows": args.max_displacement_y_rows,
        },
        "objective": {
            "x_weight": args.x_weight,
            "y_weight": y_weight,
            "unit": "site_width_scaled_dbu_manhattan",
            "mode": args.objective_mode,
            "flow_variable_unit": "site_width",
        },
        "segmentation": {
            "base_segments": len(base_segments),
            "segment_bin_sites_requested": args.segment_bin_sites,
            "segment_bin_sites_effective": max(args.segment_bin_sites, max_cell_width, 1)
            if args.segment_bin_sites > 0
            else 0,
            "candidate_segments": len(candidate_segments),
            "candidate_bin_sites_requested": args.candidate_bin_sites
            if args.local_capacity_bin_sites > 0
            else args.segment_bin_sites,
            "candidate_bin_sites_effective": max(requested_candidate_bin_sites, candidate_min_bin_sites, 1)
            if requested_candidate_bin_sites > 0
            else 0,
            "candidate_anchor_mode": "wide_cell_anchors" if allow_wide_anchors else "fit_within_candidate_segment",
            "local_capacity_bin_sites_requested": args.local_capacity_bin_sites,
            "local_capacity_bin_sites_effective": args.local_capacity_bin_sites
            if args.local_capacity_bin_sites > 0
            else 0,
            "capacity_mode": capacity_mode,
            "max_cell_width_sites": max_cell_width,
        },
        "counts": {
            **inst_counts,
            "rows": len({row.index for row in rows}),
            "row_fragments": len(rows),
            "skipped_hybrid_rows": len(skipped_rows),
            "segments": len(segments),
            "capacity_rows": len(capacity_segments),
            "regions": len(regions),
            "obstacles": len(obstacles),
            "hard_blockages": blockage_count,
            "total_supply_sites": total_supply,
            "total_capacity_sites": total_capacity,
            "structurally_feasible": feasible_by_counts,
        },
        "candidate_stats": candidate_stats,
        "git": openroad_shas(),
    }
    arrays = build_transport_lp_arrays(
        name,
        cells,
        segments,
        candidates,
        metadata,
        objective_mode=args.objective_mode,
        capacity_segments=capacity_segments,
        capacity_links=capacity_links,
    )
    write_lp_npz(args.out, arrays)

    maps_path = args.maps or args.out.with_suffix(".maps.npz")
    manifest_path = args.manifest or args.out.with_suffix(".manifest.json")
    write_maps_npz(maps_path, cells, segments, candidates, capacity_segments, capacity_links)
    manifest = {
        **metadata,
        "lp_artifact": str(args.out.resolve()),
        "maps_artifact": str(maps_path.resolve()),
        "manifest": str(manifest_path.resolve()),
        "elapsed_seconds": time.perf_counter() - start,
        "command": [sys.executable, *sys.argv],
    }
    write_json(manifest_path, manifest)

    print(
        json.dumps(
            {
                "lp": str(args.out),
                "maps": str(maps_path),
                "manifest": str(manifest_path),
                "cells": len(cells),
                "segments": len(segments),
                "candidate_segments": len(candidate_segments),
                "capacity_rows": len(capacity_segments),
                "variables": len(candidates),
                "rows": len(cells) + len(capacity_segments),
                "supply_sites": total_supply,
                "capacity_sites": total_capacity,
                "zero_candidate_cells": candidate_stats["zero_candidate_cell_count"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
