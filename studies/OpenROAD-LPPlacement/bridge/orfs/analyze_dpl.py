#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import shlex
import sys
import time
from typing import Any

import numpy as np

BRIDGE_DIR = Path(__file__).resolve().parents[1]
if str(BRIDGE_DIR) not in sys.path:
    sys.path.insert(0, str(BRIDGE_DIR))

from orfs.common import openroad_shas, write_json
from orfs.measure_dpl import DPLMaps, load_manifest, load_maps, parse_opendp_log


DPL_ANALYSIS_SCHEMA = "gpu-boyd.dpl.analysis.v0"
DPL_MEASURE_SCHEMA = "gpu-boyd.dpl.measure.v0"


@dataclass(frozen=True)
class PlacementArrays:
    source: str
    cell_left_site: np.ndarray
    envelope_left_site: np.ndarray
    cell_row: np.ndarray


@dataclass(frozen=True)
class SegmentScore:
    cell_to_segment: np.ndarray
    reason: np.ndarray
    segment_used_sites: np.ndarray
    segment_overflow_sites: np.ndarray
    in_candidate_graph: np.ndarray


@dataclass(frozen=True)
class DisplacementScore:
    dx_sites: np.ndarray
    dy_rows: np.ndarray
    displacement_microns: np.ndarray
    exceeds_max_displacement: np.ndarray


def finite_stats(values: np.ndarray) -> dict[str, float | None]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if len(finite) == 0:
        return {"total": 0.0, "mean": None, "max": None}
    return {
        "total": float(np.sum(finite)),
        "mean": float(np.mean(finite)),
        "max": float(np.max(finite)),
    }


def top_cells(
    maps: DPLMaps,
    values: np.ndarray,
    placement: PlacementArrays,
    limit: int,
    positive_only: bool = False,
) -> list[dict[str, Any]]:
    finite = np.isfinite(values)
    if positive_only:
        finite &= values > 0.0
    indices = np.nonzero(finite)[0]
    if len(indices) == 0:
        return []
    ranked = indices[np.argsort(values[indices])[::-1]][:limit]
    return [
        {
            "cell": str(maps.cell_names[idx]),
            "value": float(values[idx]),
            "initial_x_site": float(maps.cell_x_site[idx]),
            "initial_row": float(maps.cell_y_row[idx]),
            "placed_left_site": float(placement.cell_left_site[idx]),
            "placed_row": int(placement.cell_row[idx]),
            "width_sites": int(maps.cell_width_sites[idx]),
            "effective_width_sites": int(maps.cell_effective_width_sites[idx]),
        }
        for idx in ranked
    ]


def candidate_membership(maps: DPLMaps) -> set[tuple[int, int]]:
    return {(int(cell), int(segment)) for cell, segment in zip(maps.var_cell, maps.var_segment, strict=True)}


def score_segments(maps: DPLMaps, placement: PlacementArrays) -> SegmentScore:
    by_row: dict[int, list[int]] = {}
    for segment_idx, row in enumerate(maps.segment_row):
        by_row.setdefault(int(row), []).append(segment_idx)
    for segments in by_row.values():
        segments.sort(key=lambda idx: (int(maps.segment_x0_site[idx]), int(maps.segment_x1_site[idx]), idx))

    membership = candidate_membership(maps)
    cell_to_segment = np.full(len(maps.cell_names), -1, dtype=np.int64)
    reason = np.full(len(maps.cell_names), "unplaced", dtype=object)
    used = np.zeros(len(maps.segment_row), dtype=np.int64)
    in_candidates = np.zeros(len(maps.cell_names), dtype=bool)

    for cell_idx in range(len(maps.cell_names)):
        row = int(placement.cell_row[cell_idx])
        left = float(placement.envelope_left_site[cell_idx])
        width = int(maps.cell_effective_width_sites[cell_idx])
        if row < 0 or not math.isfinite(left):
            continue
        right = left + width
        containing = -1
        overlaps = False
        left_inside = False
        for segment_idx in by_row.get(row, []):
            seg_left = float(maps.segment_x0_site[segment_idx])
            seg_right = float(maps.segment_x0_site[segment_idx] + maps.segment_capacity_sites[segment_idx])
            if left >= seg_left - 1e-9 and right <= seg_right + 1e-9:
                containing = segment_idx
                break
            if left < seg_right - 1e-9 and right > seg_left + 1e-9:
                overlaps = True
            if left >= seg_left - 1e-9 and left < seg_right - 1e-9:
                left_inside = True
        if containing >= 0:
            cell_to_segment[cell_idx] = containing
            used[containing] += width
            in_candidates[cell_idx] = (cell_idx, containing) in membership
            reason[cell_idx] = "ok" if in_candidates[cell_idx] else "not_in_candidate_graph"
        elif left_inside:
            reason[cell_idx] = "crosses_bin_boundary"
        elif overlaps:
            reason[cell_idx] = "partial_segment_overlap"
        else:
            reason[cell_idx] = "outside_modeled_segments"

    overflow = np.maximum(used - maps.segment_capacity_sites, 0)
    return SegmentScore(cell_to_segment, reason, used, overflow, in_candidates)


def score_displacement(maps: DPLMaps, placement: PlacementArrays, manifest: dict[str, Any]) -> DisplacementScore:
    site_width = float(manifest["site_width_dbu"])
    row_height = float(manifest["row_height_dbu"])
    dbu_per_micron = float(manifest["dbu_per_micron"])

    assigned = (placement.cell_row >= 0) & np.isfinite(placement.cell_left_site)
    dx = np.full(len(maps.cell_names), np.nan, dtype=float)
    dy = np.full(len(maps.cell_names), np.nan, dtype=float)
    dx[assigned] = np.abs(placement.cell_left_site[assigned] - maps.cell_x_site[assigned])
    dy[assigned] = np.abs(placement.cell_row[assigned].astype(float) - maps.cell_y_row[assigned])
    disp = (dx * site_width + dy * row_height) / dbu_per_micron

    max_disp = manifest.get("max_displacement", {})
    max_x = float(max_disp.get("x_sites", np.inf))
    max_y = float(max_disp.get("y_rows", np.inf))
    exceeds = assigned & ((dx > max_x + 1e-9) | (dy > max_y + 1e-9))
    return DisplacementScore(dx, dy, disp, exceeds)


def summarize_scored_placement(
    name: str,
    maps: DPLMaps,
    placement: PlacementArrays,
    manifest: dict[str, Any],
    top_n: int,
) -> dict[str, Any]:
    segment_score = score_segments(maps, placement)
    disp_score = score_displacement(maps, placement, manifest)
    placed = (placement.cell_row >= 0) & np.isfinite(placement.cell_left_site)
    segment_assigned = segment_score.cell_to_segment >= 0
    reason_counts = {
        str(reason): int(count)
        for reason, count in zip(*np.unique(segment_score.reason.astype(str), return_counts=True), strict=True)
    }

    miss_indices = np.nonzero(placed & ~segment_assigned)[0][:top_n]
    candidate_miss = np.nonzero(segment_assigned & ~segment_score.in_candidate_graph)[0][:top_n]

    return {
        "name": name,
        "counts": {
            "cells": int(len(maps.cell_names)),
            "placed_cells": int(np.count_nonzero(placed)),
            "segment_assigned_cells": int(np.count_nonzero(segment_assigned)),
            "cells_not_contained_by_single_segment": int(np.count_nonzero(placed & ~segment_assigned)),
            "cells_not_in_candidate_graph": int(np.count_nonzero(segment_assigned & ~segment_score.in_candidate_graph)),
            "overflow_segments": int(np.count_nonzero(segment_score.segment_overflow_sites)),
            "max_segment_overflow_sites": int(np.max(segment_score.segment_overflow_sites))
            if len(segment_score.segment_overflow_sites)
            else 0,
            "cells_exceeding_max_displacement": int(np.count_nonzero(disp_score.exceeds_max_displacement)),
        },
        "segment_reason_counts": reason_counts,
        "displacement": {
            "total_microns": finite_stats(disp_score.displacement_microns)["total"],
            "mean_microns": finite_stats(disp_score.displacement_microns)["mean"],
            "max_microns": finite_stats(disp_score.displacement_microns)["max"],
            "total_site_rows": finite_stats(disp_score.dx_sites + disp_score.dy_rows)["total"],
            "mean_site_rows": finite_stats(disp_score.dx_sites + disp_score.dy_rows)["mean"],
            "max_site_rows": finite_stats(disp_score.dx_sites + disp_score.dy_rows)["max"],
        },
        "samples": {
            "top_displacement_cells": top_cells(maps, disp_score.displacement_microns, placement, top_n),
            "segment_miss_cells": [
                {
                    "cell": str(maps.cell_names[idx]),
                    "reason": str(segment_score.reason[idx]),
                    "left_site": float(placement.envelope_left_site[idx]),
                    "right_site": float(placement.envelope_left_site[idx] + maps.cell_effective_width_sites[idx]),
                    "row": int(placement.cell_row[idx]),
                    "effective_width_sites": int(maps.cell_effective_width_sites[idx]),
                }
                for idx in miss_indices
            ],
            "candidate_miss_cells": [
                {
                    "cell": str(maps.cell_names[idx]),
                    "segment": int(segment_score.cell_to_segment[idx]),
                    "left_site": float(placement.envelope_left_site[idx]),
                    "row": int(placement.cell_row[idx]),
                }
                for idx in candidate_miss
            ],
        },
        "_arrays": {
            "segment_score": segment_score,
            "disp_score": disp_score,
        },
    }


def strip_internal_arrays(summary: dict[str, Any]) -> dict[str, Any]:
    clean = dict(summary)
    clean.pop("_arrays", None)
    return clean


def load_lp_placement_npz(path: Path) -> PlacementArrays:
    with np.load(path, allow_pickle=False) as data:
        schema = str(data["schema"])
        if schema != DPL_MEASURE_SCHEMA:
            raise ValueError(f"Unsupported placement schema {schema!r}")
        return PlacementArrays(
            source=str(path.resolve()),
            cell_left_site=np.asarray(data["cell_left_site"], dtype=float),
            envelope_left_site=np.asarray(data["envelope_left_site"], dtype=float),
            cell_row=np.asarray(data["cell_row"], dtype=np.int64),
        )


def row_index_by_y(block: Any, row_height: int) -> dict[int, int]:
    row_ys = set()
    for row in block.getRows():
        bbox = row.getBBox()
        if int(bbox.yMax() - bbox.yMin()) == row_height:
            row_ys.add(int(bbox.yMin()))
    return {y: idx for idx, y in enumerate(sorted(row_ys))}


def read_odb_placement_arrays(block: Any, maps: DPLMaps, manifest: dict[str, Any], source: str) -> PlacementArrays:
    core = manifest["core"]
    site_width = float(manifest["site_width_dbu"])
    row_height = int(manifest["row_height_dbu"])
    pad_left = int(manifest["padding"]["left_sites"])
    row_by_y = row_index_by_y(block, row_height)
    inst_by_name = {str(inst.getName()): inst for inst in block.getInsts()}

    cell_left = np.full(len(maps.cell_names), np.nan, dtype=float)
    envelope_left = np.full(len(maps.cell_names), np.nan, dtype=float)
    cell_row = np.full(len(maps.cell_names), -1, dtype=np.int64)
    for cell_idx, name in enumerate(maps.cell_names):
        inst = inst_by_name.get(str(name))
        if inst is None or not inst.isPlaced():
            continue
        loc = inst.getLocation()
        x_site = (int(loc[0]) - int(core["x0"])) / site_width
        row = row_by_y.get(int(loc[1]), -1)
        cell_left[cell_idx] = x_site
        envelope_left[cell_idx] = x_site - pad_left
        cell_row[cell_idx] = row
    return PlacementArrays(source, cell_left, envelope_left, cell_row)


def load_or_run_stock_placement(args: argparse.Namespace, maps: DPLMaps, manifest: dict[str, Any]) -> tuple[PlacementArrays, dict[str, Any]]:
    import openroad

    tech = openroad.Tech()
    design = openroad.Design(tech)
    source_info: dict[str, Any]
    if args.run_stock_dpl_from:
        design.readDb(str(args.run_stock_dpl_from.resolve()))
        pad = manifest["padding"]
        design.evalTclString(
            f"set_placement_padding -global -left {int(pad['left_sites'])} -right {int(pad['right_sites'])}"
        )
        command = "detailed_placement"
        if args.stock_dpl_args:
            command += " " + args.stock_dpl_args
        design.evalTclString(command)
        source_info = {
            "mode": "run_stock_detailed_placement",
            "odb": str(args.run_stock_dpl_from.resolve()),
            "command": command,
        }
    else:
        design.readDb(str(args.odb.resolve()))
        source_info = {
            "mode": "read_odb",
            "odb": str(args.odb.resolve()),
        }

    block = design.getBlock()
    if block is None:
        raise RuntimeError("No block found after reading ODB")
    placement = read_odb_placement_arrays(block, maps, manifest, source_info["mode"])
    return placement, source_info


def compare_placements(
    maps: DPLMaps,
    reference: PlacementArrays,
    reference_summary: dict[str, Any],
    candidate: PlacementArrays,
    candidate_summary: dict[str, Any],
    top_n: int,
) -> dict[str, Any]:
    ref_disp = reference_summary["_arrays"]["disp_score"].displacement_microns
    cand_disp = candidate_summary["_arrays"]["disp_score"].displacement_microns
    finite = np.isfinite(ref_disp) & np.isfinite(cand_disp)
    delta = np.full(len(maps.cell_names), np.nan, dtype=float)
    delta[finite] = cand_disp[finite] - ref_disp[finite]
    delta_stats = finite_stats(delta)
    return {
        "candidate_minus_reference_displacement_microns": {
            "total": delta_stats["total"],
            "mean": delta_stats["mean"],
            "max": delta_stats["max"],
        },
        "candidate_total_ratio": (
            candidate_summary["displacement"]["total_microns"] / reference_summary["displacement"]["total_microns"]
            if reference_summary["displacement"]["total_microns"]
            else None
        ),
        "cells_candidate_worse": int(np.count_nonzero(delta[finite] > 1e-9)),
        "cells_candidate_better": int(np.count_nonzero(delta[finite] < -1e-9)),
        "top_candidate_worse_cells": top_cells(maps, delta, candidate, top_n, positive_only=True),
        "top_candidate_displacement_cells": candidate_summary["samples"]["top_displacement_cells"],
        "top_reference_displacement_cells": reference_summary["samples"]["top_displacement_cells"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze stock OpenDP vs M1 DPL LP placements without DB writes.")
    parser.add_argument("--maps", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--odb", type=Path, help="Existing placed ODB to score")
    source.add_argument("--run-stock-dpl-from", type=Path, help="Pre-DPL ODB; run detailed_placement in memory before scoring")
    parser.add_argument("--stock-dpl-args", default="", help="Extra Tcl args for detailed_placement when using --run-stock-dpl-from")
    parser.add_argument("--lp-placements", type=Path, help="Rounded LP placement .npz from measure_dpl.py")
    parser.add_argument("--heuristic-log", type=Path, help="Stock OpenDP log for displacement comparison")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--top-n", type=int, default=20)
    args = parser.parse_args(argv)

    if args.top_n < 0:
        parser.error("--top-n must be >= 0")
    if args.stock_dpl_args:
        shlex.split(args.stock_dpl_args)

    start = time.perf_counter()
    maps = load_maps(args.maps)
    manifest = load_manifest(args.manifest)
    stock_placement, source_info = load_or_run_stock_placement(args, maps, manifest)
    stock_summary = summarize_scored_placement("stock", maps, stock_placement, manifest, args.top_n)

    payload: dict[str, Any] = {
        "schema": DPL_ANALYSIS_SCHEMA,
        "maps": str(args.maps.resolve()),
        "manifest": str(args.manifest.resolve()),
        "source": source_info,
        "stock": strip_internal_arrays(stock_summary),
        "elapsed_seconds": time.perf_counter() - start,
        "git": openroad_shas(),
    }
    if args.heuristic_log:
        payload["heuristic_log"] = parse_opendp_log(args.heuristic_log)
        log_total = payload["heuristic_log"].get("total_displacement_microns")
        if log_total is not None:
            payload["stock"]["comparison_to_log"] = {
                "total_displacement_delta_microns": stock_summary["displacement"]["total_microns"] - log_total,
                "total_displacement_ratio": stock_summary["displacement"]["total_microns"] / log_total
                if log_total
                else None,
            }

    if args.lp_placements:
        lp_placement = load_lp_placement_npz(args.lp_placements)
        lp_summary = summarize_scored_placement("lp", maps, lp_placement, manifest, args.top_n)
        payload["lp"] = strip_internal_arrays(lp_summary)
        payload["comparison"] = compare_placements(
            maps,
            stock_placement,
            stock_summary,
            lp_placement,
            lp_summary,
            args.top_n,
        )

    write_json(args.out, payload)
    print(
        json.dumps(
            {
                "out": str(args.out),
                "stock_total_microns": payload["stock"]["displacement"]["total_microns"],
                "stock_segment_misses": payload["stock"]["counts"]["cells_not_contained_by_single_segment"],
                "lp_total_microns": payload.get("lp", {}).get("displacement", {}).get("total_microns"),
                "lp_segment_misses": payload.get("lp", {}).get("counts", {}).get("cells_not_contained_by_single_segment"),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
