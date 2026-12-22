from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np
import torch


REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "submission", REPO / "track_b", REPO / "track_c"):
    raw = str(path)
    if raw not in sys.path:
        sys.path.insert(0, raw)

from track_b.runtime_public_portfolio_adapter import (  # noqa: E402
    RuntimePublicPortfolioAdapter,
    _debug_live_score,
    _float_env,
    _flag_env,
    _log_row,
)
from track_c.llm_assisted_placer import (  # noqa: E402
    _apply_orientation_sidecar_to_plc,
    _clamp_to_canvas,
    _find_evaluator_plc,
    _score_exact_or_inf,
)
from submission import engine  # noqa: E402


def _tensor_stats(values: torch.Tensor) -> dict[str, float]:
    if values.numel() == 0:
        return {"min": 0.0, "p10": 0.0, "mean": 0.0}
    flat = values.detach().cpu().to(torch.float32).flatten()
    return {
        "min": float(flat.min().item()),
        "p10": float(torch.quantile(flat, 0.10).item()) if flat.numel() > 1 else float(flat[0].item()),
        "mean": float(flat.mean().item()),
    }


def _hard_macro_view(placement: torch.Tensor, benchmark: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the placement/sizes slice that ORFS writes to macros.tcl.

    The Tier-2 ORFS bridge enumerates ``benchmark.hard_macro_indices`` and uses
    the corresponding leading rows from the placement tensor.  Designs such as
    mempool_tile also carry hundreds of proxy soft-cluster rows; including those
    in the downstream prior makes the geometry signal largely unrelated to the
    actual routed macro placement.
    """

    prepared = placement.detach().cpu().to(torch.float32)
    sizes = benchmark.macro_sizes.detach().cpu().to(torch.float32)
    hard_indices = list(getattr(benchmark, "hard_macro_indices", []) or [])
    hard_count = len(hard_indices) if hard_indices else prepared.shape[0]
    hard_count = max(1, min(hard_count, prepared.shape[0], sizes.shape[0]))
    return prepared[:hard_count], sizes[:hard_count]


def _parse_area_box(raw: str) -> tuple[float, float, float, float] | None:
    text = str(raw or "").strip()
    if not text:
        return None
    parts = text.replace(",", " ").split()
    if len(parts) != 4:
        return None
    try:
        lx, ly, ux, uy = (float(part) for part in parts)
    except ValueError:
        return None
    if ux <= lx or uy <= ly:
        return None
    return lx, ly, ux, uy


def _orfs_core_geometry(benchmark: Any, width: float, height: float) -> tuple[float, float, torch.Tensor]:
    area_override = (
        _parse_area_box(os.environ.get("PPA_AWARE_ORFS_CORE_AREA_UM", ""))
        or _parse_area_box(os.environ.get("ORFS_CORE_AREA_OVERRIDE", ""))
    )
    if area_override is not None:
        core_lx, core_ly, core_ux, core_uy = area_override
        core_width = core_ux - core_lx
        core_height = core_uy - core_ly
        offset = torch.tensor(
            [(core_width - width) * 0.5, (core_height - height) * 0.5],
            dtype=torch.float32,
        )
        return core_width, core_height, offset

    env_width = os.environ.get("PPA_AWARE_ORFS_CORE_WIDTH_UM", "").strip()
    env_height = os.environ.get("PPA_AWARE_ORFS_CORE_HEIGHT_UM", "").strip()
    if env_width and env_height:
        core_width = max(float(env_width), width)
        core_height = max(float(env_height), height)
    else:
        name = str(getattr(benchmark, "name", "") or "")
        if name in {"ariane133", "ariane136"}:
            core_width, core_height = 2052.0, 2100.0
        elif name == "mempool_tile":
            core_width, core_height = 1979.9, 1980.1
        elif name == "nvdla":
            core_width, core_height = 3179.9, 3180.1
        else:
            core_width, core_height = width, height
    offset = torch.tensor(
        [(core_width - width) * 0.5, (core_height - height) * 0.5],
        dtype=torch.float32,
    )
    return core_width, core_height, offset


def _simulate_orfs_gap_push(
    pos: torch.Tensor,
    wh: torch.Tensor,
    width: float,
    height: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    zero_stats = {
        "orfs_gap_moved_fraction": 0.0,
        "orfs_gap_mean_push_norm": 0.0,
        "orfs_gap_max_push_norm": 0.0,
        "orfs_gap_violation_fraction": 0.0,
    }
    if pos.shape[0] <= 1:
        return pos.detach().cpu().to(torch.float32) - wh.detach().cpu().to(torch.float32) * 0.5, zero_stats

    min_gap = _float_env("PPA_AWARE_ORFS_MIN_GAP_UM", 12.0)
    margin = _float_env("PPA_AWARE_ORFS_CORE_MARGIN_UM", 2.0)
    iterations = max(1, int(os.environ.get("PPA_AWARE_ORFS_GAP_ITERS", "50")))
    norm = max(min(width, height), 1.0)

    # Work in lower-left coordinates to mirror generate_macro_placement_tcl.py.
    lower = pos - wh * 0.5
    items: list[list[float]] = [
        [
            float(lower[i, 0].item()),
            float(lower[i, 1].item()),
            float(wh[i, 0].item()),
            float(wh[i, 1].item()),
        ]
        for i in range(pos.shape[0])
    ]
    before = [(item[0], item[1]) for item in items]
    pair_count = pos.shape[0] * (pos.shape[0] - 1) / 2.0
    initial_violations = 0
    for i in range(len(items)):
        xi, yi, wi, hi = items[i]
        for j in range(i + 1, len(items)):
            xj, yj, wj, hj = items[j]
            ox = min(xi + wi, xj + wj) - max(xi, xj)
            oy = min(yi + hi, yj + hj) - max(yi, yj)
            if ox > -min_gap and oy > -min_gap and (ox > 0 or oy > 0):
                initial_violations += 1

    for _ in range(iterations):
        moved = 0
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                xi, yi, wi, hi = items[i]
                xj, yj, wj, hj = items[j]
                ox = min(xi + wi, xj + wj) - max(xi, xj)
                oy = min(yi + hi, yj + hj) - max(yi, yj)
                if ox > -min_gap and oy > -min_gap and (ox > 0 or oy > 0):
                    cxi, cyi = xi + wi * 0.5, yi + hi * 0.5
                    cxj, cyj = xj + wj * 0.5, yj + hj * 0.5
                    dx, dy = cxi - cxj, cyi - cyj
                    if abs(dx) >= abs(dy):
                        need = (wi + wj) * 0.5 + min_gap
                        if abs(dx) < need:
                            shift = (need - abs(dx)) * 0.5 + 0.1
                            sign = 1.0 if dx >= 0 else -1.0
                            xi += sign * shift
                            xj -= sign * shift
                            moved += 1
                    else:
                        need = (hi + hj) * 0.5 + min_gap
                        if abs(dy) < need:
                            shift = (need - abs(dy)) * 0.5 + 0.1
                            sign = 1.0 if dy >= 0 else -1.0
                            yi += sign * shift
                            yj -= sign * shift
                            moved += 1
                    xi = max(margin, min(xi, width - wi - margin))
                    yi = max(margin, min(yi, height - hi - margin))
                    xj = max(margin, min(xj, width - wj - margin))
                    yj = max(margin, min(yj, height - hj - margin))
                    items[i][0], items[i][1] = xi, yi
                    items[j][0], items[j][1] = xj, yj
        if moved == 0:
            break

    pushes = [math.hypot(item[0] - bx, item[1] - by) for item, (bx, by) in zip(items, before)]
    moved_pushes = [push for push in pushes if push > 1e-6]
    after_lower = torch.tensor([[item[0], item[1]] for item in items], dtype=torch.float32)
    return after_lower, {
        "orfs_gap_moved_fraction": len(moved_pushes) / max(len(pushes), 1),
        "orfs_gap_mean_push_norm": (sum(pushes) / max(len(pushes), 1)) / norm,
        "orfs_gap_max_push_norm": (max(pushes) if pushes else 0.0) / norm,
        "orfs_gap_violation_fraction": initial_violations / max(pair_count, 1.0),
    }


def _local_edge_cluster_stats(
    coord: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    axis_span: float,
) -> dict[str, float]:
    band = max(1.0e-6, _float_env("PPA_AWARE_PDN_LOCAL_EDGE_BAND_UM", _float_env("PPA_AWARE_ORFS_MIN_GAP_UM", 12.0)))
    join_gap = max(0.0, _float_env("PPA_AWARE_PDN_LOCAL_JOIN_GAP_UM", 64.0))
    target = max(1.0, _float_env("PPA_AWARE_PDN_LOCAL_EDGE_TARGET", 3.0))
    count = int(coord.numel())
    if count <= 1:
        return {
            "score": 0.0,
            "max_count": 0.0,
            "span_norm": 0.0,
            "coverage_norm": 0.0,
            "stripe_count": 0.0,
        }

    rows = sorted(
        (
            float(coord[i].item()),
            float(lo[i].item()),
            float(hi[i].item()),
        )
        for i in range(count)
    )
    best_score = 0.0
    best_count = 0
    best_span = 0.0
    best_coverage = 0.0
    best_stripe_count = 0
    stripe_pitch = max(0.0, _float_env("PPA_AWARE_PDN_STRIPE_PITCH_UM", 0.0))
    stripe_offset = _float_env("PPA_AWARE_PDN_STRIPE_OFFSET_UM", 0.0)
    stripe_target = max(0.0, _float_env("PPA_AWARE_PDN_STRIPE_TARGET", 2.0))
    stripe_weight = max(0.0, _float_env("PPA_AWARE_PDN_STRIPE_COUNT_WEIGHT", 0.0))
    left = 0
    for right in range(count):
        while rows[right][0] - rows[left][0] > band:
            left += 1
        intervals = sorted((rows[i][1], rows[i][2]) for i in range(left, right + 1))
        clusters: list[list[float]] = []
        for start, stop in intervals:
            if not clusters or start > clusters[-1][1] + join_gap:
                clusters.append([start, stop, 1.0, max(0.0, stop - start)])
            else:
                clusters[-1][1] = max(clusters[-1][1], stop)
                clusters[-1][2] += 1.0
                clusters[-1][3] += max(0.0, stop - start)
        for start, stop, cluster_count, coverage in clusters:
            span = max(0.0, stop - start)
            if span <= 0.0:
                continue
            coverage_ratio = min(1.0, coverage / span)
            excess = max(0.0, (cluster_count - target) / target)
            stripe_count = 0
            if stripe_pitch > 0.0:
                first = math.ceil((start - stripe_offset) / stripe_pitch)
                last = math.floor((stop - stripe_offset) / stripe_pitch)
                stripe_count = max(0, last - first + 1)
            stripe_factor = 1.0 + stripe_weight * max(0.0, stripe_count - stripe_target)
            score = excess * (span / max(axis_span, 1.0)) * coverage_ratio
            score *= stripe_factor
            if score > best_score:
                best_score = score
                best_count = int(cluster_count)
                best_span = span
                best_coverage = coverage
                best_stripe_count = stripe_count

    return {
        "score": best_score,
        "max_count": float(best_count),
        "span_norm": best_span / max(axis_span, 1.0),
        "coverage_norm": best_coverage / max(axis_span, 1.0),
        "stripe_count": float(best_stripe_count),
    }


def _merge_intervals(intervals: list[tuple[float, float]], join_gap: float) -> list[tuple[float, float, float, int]]:
    if not intervals:
        return []
    merged: list[list[float]] = []
    for start, stop in sorted(intervals):
        if stop <= start:
            continue
        if not merged or start > merged[-1][1] + join_gap:
            merged.append([start, stop, stop - start, 1.0])
        else:
            merged[-1][1] = max(merged[-1][1], stop)
            merged[-1][2] += stop - start
            merged[-1][3] += 1.0
    return [(item[0], item[1], item[2], int(item[3])) for item in merged]


def _stripe_count(start: float, stop: float) -> int:
    stripe_pitch = max(0.0, _float_env("PPA_AWARE_PDN_STRIPE_PITCH_UM", 0.0))
    if stripe_pitch <= 0.0 or stop <= start:
        return 0
    stripe_offset = _float_env("PPA_AWARE_PDN_STRIPE_OFFSET_UM", 0.0)
    first = math.ceil((start - stripe_offset) / stripe_pitch)
    last = math.floor((stop - stripe_offset) / stripe_pitch)
    return max(0, last - first + 1)


def _geometry_stripe_count(start: float, stop: float) -> int:
    pitch = max(0.0, _float_env("PPA_AWARE_PDN_GEOMETRY_STRIPE_PITCH_UM", 56.0))
    if pitch <= 0.0 or stop <= start:
        return 0
    offset = _float_env("PPA_AWARE_PDN_GEOMETRY_STRIPE_OFFSET_UM", 0.0)
    first = math.ceil((start - offset) / pitch)
    last = math.floor((stop - offset) / pitch)
    return max(0, last - first + 1)


def _deadband_axis_stats(
    lower_edge: torch.Tensor,
    upper_edge: torch.Tensor,
    lower_lo: torch.Tensor,
    lower_hi: torch.Tensor,
    upper_lo: torch.Tensor,
    upper_hi: torch.Tensor,
    axis_span: float,
    *,
    gap_min: float = 3.0,
    gap_max: float = 10.0,
    min_overlap: float = 8.0,
    join_gap: float = 80.0,
) -> dict[str, float]:
    intervals: list[tuple[float, float]] = []
    for i in range(int(lower_edge.numel())):
        low = float(lower_edge[i].item())
        lo_i = float(lower_lo[i].item())
        hi_i = float(lower_hi[i].item())
        for j in range(int(upper_edge.numel())):
            gap = float(upper_edge[j].item()) - low
            if gap < gap_min or gap > gap_max:
                continue
            start = max(lo_i, float(upper_lo[j].item()))
            stop = min(hi_i, float(upper_hi[j].item()))
            if stop - start >= min_overlap:
                intervals.append((start, stop))

    best_score = 0.0
    best_span = 0.0
    best_pairs = 0
    best_stripes = 0
    stripe_target = max(0.0, _float_env("PPA_AWARE_PDN_GEOMETRY_STRIPE_TARGET", 2.0))
    stripe_weight = max(0.0, _float_env("PPA_AWARE_PDN_GEOMETRY_STRIPE_COUNT_WEIGHT", 0.20))
    for start, stop, _coverage, pair_count in _merge_intervals(intervals, join_gap):
        span = max(0.0, stop - start)
        if span <= 0.0:
            continue
        stripes = _geometry_stripe_count(start, stop)
        stripe_factor = 1.0 + stripe_weight * max(0.0, float(stripes) - stripe_target)
        pair_factor = max(1.0, float(pair_count) / 2.0)
        score = (span / max(axis_span, 1.0)) * pair_factor * stripe_factor
        if score > best_score:
            best_score = score
            best_span = span
            best_pairs = pair_count
            best_stripes = stripes

    return {
        "score": best_score,
        "span_norm": best_span / max(axis_span, 1.0),
        "pair_count": float(best_pairs),
        "stripe_count": float(best_stripes),
    }


def _deadband_channel_stats(lx: torch.Tensor, ux: torch.Tensor, ly: torch.Tensor, uy: torch.Tensor, width: float, height: float) -> dict[str, float]:
    gap_min = _float_env("PPA_AWARE_PDN_DEADBAND_GAP_MIN_UM", 3.0)
    gap_max = max(gap_min, _float_env("PPA_AWARE_PDN_DEADBAND_GAP_MAX_UM", 10.0))
    min_overlap = max(0.0, _float_env("PPA_AWARE_PDN_DEADBAND_MIN_OVERLAP_UM", 8.0))
    join_gap = max(0.0, _float_env("PPA_AWARE_PDN_DEADBAND_JOIN_GAP_UM", 80.0))
    h = _deadband_axis_stats(
        uy.detach().cpu().to(torch.float32),
        ly.detach().cpu().to(torch.float32),
        lx.detach().cpu().to(torch.float32),
        ux.detach().cpu().to(torch.float32),
        lx.detach().cpu().to(torch.float32),
        ux.detach().cpu().to(torch.float32),
        width,
        gap_min=gap_min,
        gap_max=gap_max,
        min_overlap=min_overlap,
        join_gap=join_gap,
    )
    v = _deadband_axis_stats(
        ux.detach().cpu().to(torch.float32),
        lx.detach().cpu().to(torch.float32),
        ly.detach().cpu().to(torch.float32),
        uy.detach().cpu().to(torch.float32),
        ly.detach().cpu().to(torch.float32),
        uy.detach().cpu().to(torch.float32),
        height,
        gap_min=gap_min,
        gap_max=gap_max,
        min_overlap=min_overlap,
        join_gap=join_gap,
    )
    return {
        "pdn_deadband_h_channel_score": h["score"],
        "pdn_deadband_h_channel_span_norm": h["span_norm"],
        "pdn_deadband_h_channel_pair_count": h["pair_count"],
        "pdn_deadband_h_channel_stripe_count": h["stripe_count"],
        "pdn_deadband_v_channel_score": v["score"],
        "pdn_deadband_v_channel_span_norm": v["span_norm"],
        "pdn_deadband_v_channel_pair_count": v["pair_count"],
        "pdn_deadband_v_channel_stripe_count": v["stripe_count"],
    }


def _opposing_edge_channel_axis_stats(
    lower_edge: torch.Tensor,
    upper_edge: torch.Tensor,
    lower_lo: torch.Tensor,
    lower_hi: torch.Tensor,
    upper_lo: torch.Tensor,
    upper_hi: torch.Tensor,
    axis_span: float,
) -> dict[str, float]:
    """Detect long narrow channels bounded by opposing macro edges."""

    gap_min = max(0.0, _float_env("PPA_AWARE_PDN_CHANNEL_GAP_MIN_UM", 8.0))
    gap_max = max(gap_min, _float_env("PPA_AWARE_PDN_CHANNEL_GAP_MAX_UM", 24.0))
    min_overlap = max(0.0, _float_env("PPA_AWARE_PDN_CHANNEL_MIN_OVERLAP_UM", 8.0))
    join_gap = max(0.0, _float_env("PPA_AWARE_PDN_CHANNEL_JOIN_GAP_UM", 80.0))
    target_pairs = max(1.0, _float_env("PPA_AWARE_PDN_CHANNEL_PAIR_TARGET", 2.0))
    stripe_target = max(0.0, _float_env("PPA_AWARE_PDN_STRIPE_TARGET", 2.0))
    stripe_weight = max(0.0, _float_env("PPA_AWARE_PDN_STRIPE_COUNT_WEIGHT", 0.0))
    if lower_edge.numel() == 0 or upper_edge.numel() == 0:
        return {
            "score": 0.0,
            "span_norm": 0.0,
            "coverage_norm": 0.0,
            "pair_count": 0.0,
            "stripe_count": 0.0,
        }

    intervals: list[tuple[float, float]] = []
    for i in range(int(lower_edge.numel())):
        low_y = float(lower_edge[i].item())
        lo_i = float(lower_lo[i].item())
        hi_i = float(lower_hi[i].item())
        for j in range(int(upper_edge.numel())):
            gap = float(upper_edge[j].item()) - low_y
            if gap < gap_min or gap > gap_max:
                continue
            start = max(lo_i, float(upper_lo[j].item()))
            stop = min(hi_i, float(upper_hi[j].item()))
            if stop - start >= min_overlap:
                intervals.append((start, stop))

    best_score = 0.0
    best_span = 0.0
    best_coverage = 0.0
    best_pairs = 0
    best_stripes = 0
    for start, stop, coverage, pair_count in _merge_intervals(intervals, join_gap):
        span = max(0.0, stop - start)
        if span <= 0.0:
            continue
        coverage_ratio = min(1.0, coverage / span)
        pair_factor = max(0.0, (float(pair_count) - target_pairs + 1.0) / target_pairs)
        stripes = _stripe_count(start, stop)
        stripe_factor = 1.0 + stripe_weight * max(0.0, stripes - stripe_target)
        score = (span / max(axis_span, 1.0)) * coverage_ratio * pair_factor * stripe_factor
        if score > best_score:
            best_score = score
            best_span = span
            best_coverage = coverage
            best_pairs = pair_count
            best_stripes = stripes

    return {
        "score": best_score,
        "span_norm": best_span / max(axis_span, 1.0),
        "coverage_norm": best_coverage / max(axis_span, 1.0),
        "pair_count": float(best_pairs),
        "stripe_count": float(best_stripes),
    }


def _opposing_edge_channel_stats(lx: torch.Tensor, ux: torch.Tensor, ly: torch.Tensor, uy: torch.Tensor, width: float, height: float) -> dict[str, float]:
    h_channel = _opposing_edge_channel_axis_stats(
        uy.detach().cpu().to(torch.float32),
        ly.detach().cpu().to(torch.float32),
        lx.detach().cpu().to(torch.float32),
        ux.detach().cpu().to(torch.float32),
        lx.detach().cpu().to(torch.float32),
        ux.detach().cpu().to(torch.float32),
        width,
    )
    v_channel = _opposing_edge_channel_axis_stats(
        ux.detach().cpu().to(torch.float32),
        lx.detach().cpu().to(torch.float32),
        ly.detach().cpu().to(torch.float32),
        uy.detach().cpu().to(torch.float32),
        ly.detach().cpu().to(torch.float32),
        uy.detach().cpu().to(torch.float32),
        height,
    )
    return {
        "pdn_opposing_h_channel_score": h_channel["score"],
        "pdn_opposing_h_channel_span_norm": h_channel["span_norm"],
        "pdn_opposing_h_channel_coverage_norm": h_channel["coverage_norm"],
        "pdn_opposing_h_channel_pair_count": h_channel["pair_count"],
        "pdn_opposing_h_channel_stripe_count": h_channel["stripe_count"],
        "pdn_opposing_v_channel_score": v_channel["score"],
        "pdn_opposing_v_channel_span_norm": v_channel["span_norm"],
        "pdn_opposing_v_channel_coverage_norm": v_channel["coverage_norm"],
        "pdn_opposing_v_channel_pair_count": v_channel["pair_count"],
        "pdn_opposing_v_channel_stripe_count": v_channel["stripe_count"],
    }


def _post_push_channel_stats(after_lower: torch.Tensor, wh: torch.Tensor, width: float, height: float) -> dict[str, float]:
    min_gap = max(1.0e-6, _float_env("PPA_AWARE_ORFS_MIN_GAP_UM", 12.0))
    norm = max(min(width, height), 1.0)
    hard_count = int(after_lower.shape[0])
    if hard_count <= 1:
        return {
            "orfs_gap_residual_pair_fraction": 0.0,
            "orfs_gap_max_shortfall_gap_frac": 0.0,
            "orfs_gap_mean_shortfall_gap_frac": 0.0,
            "orfs_gap_worst_sliver_score": 0.0,
            "pdn_local_h_edge_cluster_score": 0.0,
            "pdn_local_h_edge_cluster_count": 0.0,
            "pdn_local_h_edge_cluster_span_norm": 0.0,
            "pdn_local_h_edge_stripe_count": 0.0,
            "pdn_local_v_edge_cluster_score": 0.0,
            "pdn_local_v_edge_cluster_count": 0.0,
            "pdn_local_v_edge_cluster_span_norm": 0.0,
            "pdn_local_v_edge_stripe_count": 0.0,
            "pdn_opposing_h_channel_score": 0.0,
            "pdn_opposing_h_channel_span_norm": 0.0,
            "pdn_opposing_h_channel_coverage_norm": 0.0,
            "pdn_opposing_h_channel_pair_count": 0.0,
            "pdn_opposing_h_channel_stripe_count": 0.0,
            "pdn_opposing_v_channel_score": 0.0,
            "pdn_opposing_v_channel_span_norm": 0.0,
            "pdn_opposing_v_channel_coverage_norm": 0.0,
            "pdn_opposing_v_channel_pair_count": 0.0,
            "pdn_opposing_v_channel_stripe_count": 0.0,
            "pdn_deadband_h_channel_score": 0.0,
            "pdn_deadband_h_channel_span_norm": 0.0,
            "pdn_deadband_h_channel_pair_count": 0.0,
            "pdn_deadband_h_channel_stripe_count": 0.0,
            "pdn_deadband_v_channel_score": 0.0,
            "pdn_deadband_v_channel_span_norm": 0.0,
            "pdn_deadband_v_channel_pair_count": 0.0,
            "pdn_deadband_v_channel_stripe_count": 0.0,
        }

    lx = after_lower[:, 0]
    ly = after_lower[:, 1]
    ux = lx + wh[:, 0]
    uy = ly + wh[:, 1]

    shortfalls: list[float] = []
    worst_sliver_score = 0.0
    for i in range(hard_count):
        for j in range(i + 1, hard_count):
            x_overlap = min(float(ux[i].item()), float(ux[j].item())) - max(float(lx[i].item()), float(lx[j].item()))
            y_overlap = min(float(uy[i].item()), float(uy[j].item())) - max(float(ly[i].item()), float(ly[j].item()))
            x_gap = max(float(lx[i].item()), float(lx[j].item())) - min(float(ux[i].item()), float(ux[j].item()))
            y_gap = max(float(ly[i].item()), float(ly[j].item())) - min(float(uy[i].item()), float(uy[j].item()))
            if x_overlap > 0.0 and y_gap < min_gap:
                shortfall = min_gap - y_gap
                shortfalls.append(shortfall)
                worst_sliver_score = max(worst_sliver_score, (shortfall / min_gap) * (x_overlap / norm))
            if y_overlap > 0.0 and x_gap < min_gap:
                shortfall = min_gap - x_gap
                shortfalls.append(shortfall)
                worst_sliver_score = max(worst_sliver_score, (shortfall / min_gap) * (y_overlap / norm))

    pair_count = hard_count * (hard_count - 1) / 2.0
    h_cluster = _local_edge_cluster_stats(
        torch.cat((ly, uy)).detach().cpu().to(torch.float32),
        torch.cat((lx, lx)).detach().cpu().to(torch.float32),
        torch.cat((ux, ux)).detach().cpu().to(torch.float32),
        width,
    )
    v_cluster = _local_edge_cluster_stats(
        torch.cat((lx, ux)).detach().cpu().to(torch.float32),
        torch.cat((ly, ly)).detach().cpu().to(torch.float32),
        torch.cat((uy, uy)).detach().cpu().to(torch.float32),
        height,
    )
    stats = {
        "orfs_gap_residual_pair_fraction": len(shortfalls) / max(pair_count, 1.0),
        "orfs_gap_max_shortfall_gap_frac": (max(shortfalls) / min_gap) if shortfalls else 0.0,
        "orfs_gap_mean_shortfall_gap_frac": (sum(shortfalls) / len(shortfalls) / min_gap) if shortfalls else 0.0,
        "orfs_gap_worst_sliver_score": worst_sliver_score,
        "pdn_local_h_edge_cluster_score": h_cluster["score"],
        "pdn_local_h_edge_cluster_count": h_cluster["max_count"],
        "pdn_local_h_edge_cluster_span_norm": h_cluster["span_norm"],
        "pdn_local_h_edge_stripe_count": h_cluster["stripe_count"],
        "pdn_local_v_edge_cluster_score": v_cluster["score"],
        "pdn_local_v_edge_cluster_count": v_cluster["max_count"],
        "pdn_local_v_edge_cluster_span_norm": v_cluster["span_norm"],
        "pdn_local_v_edge_stripe_count": v_cluster["stripe_count"],
    }
    stats.update(_opposing_edge_channel_stats(lx, ux, ly, uy, width, height))
    stats.update(_deadband_channel_stats(lx, ux, ly, uy, width, height))
    return stats


def _spacing_push_stats(pos: torch.Tensor, wh: torch.Tensor, width: float, height: float) -> dict[str, float]:
    after_lower, push_stats = _simulate_orfs_gap_push(pos, wh, width, height)
    channel_stats = _post_push_channel_stats(after_lower, wh.detach().cpu().to(torch.float32), width, height)
    return {**push_stats, **channel_stats}


def _edge_alignment_stats(lx: torch.Tensor, ux: torch.Tensor, ly: torch.Tensor, uy: torch.Tensor, width: float, height: float) -> dict[str, float]:
    min_dim = max(min(width, height), 1.0)
    band = max(1.0e-6, _float_env("PPA_AWARE_PDN_EDGE_BAND_NORM", 0.015) * min_dim)
    hard_count = int(ly.numel())
    if hard_count <= 1:
        return {
            "pdn_edge_align_max_count": 0.0,
            "pdn_edge_align_fraction": 0.0,
            "pdn_edge_align_span_norm": 0.0,
            "pdn_edge_align_excess": 0.0,
        }

    edge_y = torch.cat((ly, uy)).detach().cpu().to(torch.float32)
    edge_lx = torch.cat((lx, lx)).detach().cpu().to(torch.float32)
    edge_ux = torch.cat((ux, ux)).detach().cpu().to(torch.float32)
    order = torch.argsort(edge_y)
    edge_y = edge_y[order]
    edge_lx = edge_lx[order]
    edge_ux = edge_ux[order]

    best_count = 0
    best_span = 0.0
    left = 0
    for right in range(edge_y.numel()):
        while float((edge_y[right] - edge_y[left]).item()) > band:
            left += 1
        count = right - left + 1
        if count >= best_count:
            span = float((edge_ux[left : right + 1].max() - edge_lx[left : right + 1].min()).item())
            if count > best_count or span > best_span:
                best_count = count
                best_span = span

    target = max(1.0, _float_env("PPA_AWARE_PDN_EDGE_ALIGN_TARGET", 3.0))
    excess = max(0.0, (best_count - target) / target)
    return {
        "pdn_edge_align_max_count": float(best_count),
        "pdn_edge_align_fraction": best_count / max(hard_count, 1),
        "pdn_edge_align_span_norm": best_span / max(width, 1.0),
        "pdn_edge_align_excess": excess,
    }


def _placement_features(placement: torch.Tensor, benchmark: Any) -> dict[str, float]:
    pos, wh = _hard_macro_view(placement, benchmark)
    width = max(float(getattr(benchmark, "canvas_width", 1.0)), 1.0)
    height = max(float(getattr(benchmark, "canvas_height", 1.0)), 1.0)
    core_width, core_height, core_offset = _orfs_core_geometry(benchmark, width, height)
    pos = pos + core_offset
    diag = math.hypot(core_width, core_height)
    canvas_area = core_width * core_height
    macro_area = torch.clamp(wh[:, 0], min=0.0) * torch.clamp(wh[:, 1], min=0.0)
    total_macro_area = float(macro_area.sum().item())

    lx = pos[:, 0] - wh[:, 0] * 0.5
    ly = pos[:, 1] - wh[:, 1] * 0.5
    ux = pos[:, 0] + wh[:, 0] * 0.5
    uy = pos[:, 1] + wh[:, 1] * 0.5
    bbox_w = max(float((ux.max() - lx.min()).item()), 1.0)
    bbox_h = max(float((uy.max() - ly.min()).item()), 1.0)
    bbox_area = max(bbox_w * bbox_h, 1.0)
    bbox_area_ratio = bbox_area / canvas_area
    bbox_macro_density = total_macro_area / bbox_area
    canvas_macro_density = total_macro_area / canvas_area

    center = torch.tensor([core_width * 0.5, core_height * 0.5], dtype=torch.float32)
    if total_macro_area > 0:
        weighted_center = (pos * macro_area[:, None]).sum(dim=0) / macro_area.sum()
    else:
        weighted_center = pos.mean(dim=0)
    center_offset = float(torch.linalg.vector_norm(weighted_center - center).item()) / max(diag, 1.0)

    edge_distance = torch.minimum(
        torch.minimum(lx, torch.tensor(core_width, dtype=torch.float32) - ux),
        torch.minimum(ly, torch.tensor(core_height, dtype=torch.float32) - uy),
    )
    edge_stats = _tensor_stats(edge_distance / max(min(core_width, core_height), 1.0))
    edge_near_threshold = 0.035
    edge_near_fraction = float(
        (edge_distance / max(min(core_width, core_height), 1.0) < edge_near_threshold).float().mean().item()
    )

    channel_min_norm = 0.0
    channel_p10_norm = 0.0
    if pos.shape[0] > 1:
        x = pos[:, 0]
        y = pos[:, 1]
        half_w = wh[:, 0] * 0.5
        half_h = wh[:, 1] * 0.5
        dx_gap = torch.abs(x[:, None] - x[None, :]) - (half_w[:, None] + half_w[None, :])
        dy_gap = torch.abs(y[:, None] - y[None, :]) - (half_h[:, None] + half_h[None, :])
        rect_clearance = torch.maximum(dx_gap, dy_gap)
        rect_clearance.fill_diagonal_(float("inf"))
        finite = rect_clearance[torch.isfinite(rect_clearance)]
        if finite.numel():
            gap_stats = _tensor_stats(finite / max(min(core_width, core_height), 1.0))
            channel_min_norm = gap_stats["min"]
            channel_p10_norm = gap_stats["p10"]

    spread_x = float(torch.std(pos[:, 0]).item()) / core_width if pos.shape[0] > 1 else 0.0
    spread_y = float(torch.std(pos[:, 1]).item()) / core_height if pos.shape[0] > 1 else 0.0

    features = {
        "bbox_area_ratio": bbox_area_ratio,
        "bbox_macro_density": bbox_macro_density,
        "canvas_macro_density": canvas_macro_density,
        "center_offset_norm": center_offset,
        "edge_min_norm": edge_stats["min"],
        "edge_p10_norm": edge_stats["p10"],
        "edge_near_fraction": edge_near_fraction,
        "channel_min_norm": channel_min_norm,
        "channel_p10_norm": channel_p10_norm,
        "spread_x_norm": spread_x,
        "spread_y_norm": spread_y,
        "hard_macro_count": float(pos.shape[0]),
        "all_macro_count": float(placement.shape[0]),
    }
    features.update(_spacing_push_stats(pos, wh, core_width, core_height))
    features.update(_edge_alignment_stats(lx, ux, ly, uy, core_width, core_height))
    return features


def _feature_penalty(features: dict[str, float]) -> float:
    target_bbox_density = _float_env("PPA_AWARE_TARGET_BBOX_DENSITY", 0.32)
    target_channel = _float_env("PPA_AWARE_TARGET_CHANNEL_NORM", 0.006)
    max_bbox_ratio = _float_env("PPA_AWARE_MAX_BBOX_AREA_RATIO", 0.92)
    min_bbox_ratio = _float_env("PPA_AWARE_MIN_BBOX_AREA_RATIO", 0.18)

    density_penalty = max(0.0, features["bbox_macro_density"] - target_bbox_density)
    tight_channel_penalty = max(0.0, target_channel - features["channel_p10_norm"])
    edge_penalty = max(0.0, -features["edge_min_norm"]) + features["edge_near_fraction"]
    spread_penalty = max(0.0, features["bbox_area_ratio"] - max_bbox_ratio)
    compact_penalty = max(0.0, min_bbox_ratio - features["bbox_area_ratio"])
    gap_push_penalty = (
        _float_env("PPA_AWARE_GAP_MEAN_PUSH_WEIGHT", 0.35) * features["orfs_gap_mean_push_norm"]
        + _float_env("PPA_AWARE_GAP_MAX_PUSH_WEIGHT", 0.15) * features["orfs_gap_max_push_norm"]
        + _float_env("PPA_AWARE_GAP_VIOLATION_WEIGHT", 0.10) * features["orfs_gap_violation_fraction"]
        + _float_env("PPA_AWARE_GAP_RESIDUAL_PAIR_WEIGHT", 0.0) * features["orfs_gap_residual_pair_fraction"]
        + _float_env("PPA_AWARE_GAP_MAX_SHORTFALL_WEIGHT", 0.0) * features["orfs_gap_max_shortfall_gap_frac"]
        + _float_env("PPA_AWARE_GAP_MEAN_SHORTFALL_WEIGHT", 0.0) * features["orfs_gap_mean_shortfall_gap_frac"]
        + _float_env("PPA_AWARE_GAP_SLIVER_WEIGHT", 0.0) * features["orfs_gap_worst_sliver_score"]
    )

    return (
        _float_env("PPA_AWARE_DENSITY_WEIGHT", 0.055) * density_penalty
        + _float_env("PPA_AWARE_CHANNEL_WEIGHT", 0.080) * tight_channel_penalty
        + _float_env("PPA_AWARE_EDGE_WEIGHT", 0.030) * edge_penalty
        + _float_env("PPA_AWARE_CENTER_WEIGHT", 0.025) * features["center_offset_norm"]
        + _float_env("PPA_AWARE_SPREAD_WEIGHT", 0.035) * (spread_penalty + compact_penalty)
        + _float_env("PPA_AWARE_PDN_EDGE_ALIGN_WEIGHT", 0.0) * features["pdn_edge_align_excess"]
        + _float_env("PPA_AWARE_PDN_LOCAL_HEDGE_WEIGHT", 0.0) * features["pdn_local_h_edge_cluster_score"]
        + _float_env("PPA_AWARE_PDN_LOCAL_VEDGE_WEIGHT", 0.0) * features["pdn_local_v_edge_cluster_score"]
        + _float_env("PPA_AWARE_PDN_OPPOSING_HCHANNEL_WEIGHT", 0.0) * features["pdn_opposing_h_channel_score"]
        + _float_env("PPA_AWARE_PDN_OPPOSING_VCHANNEL_WEIGHT", 0.0) * features["pdn_opposing_v_channel_score"]
        + gap_push_penalty
    )


def _pdn_geometry_rule_reject(features: dict[str, float]) -> bool:
    if not _flag_env("PPA_AWARE_PDN_GEOMETRY_RULE", "0"):
        return False
    min_hard = _float_env("PPA_AWARE_PDN_GEOMETRY_RULE_MIN_HARD_MACROS", 64.0)
    if float(features.get("hard_macro_count", 0.0)) < min_hard:
        return False
    deadband_limit = _float_env("PPA_AWARE_PDN_RULE_DEADBAND_H_PAIR_MAX", 1.0)
    opposing_limit = _float_env("PPA_AWARE_PDN_RULE_OPPOSING_H_PAIR_MAX", 74.0)
    deadband_pairs = float(features.get("pdn_deadband_h_channel_pair_count", 0.0))
    opposing_pairs = float(features.get("pdn_opposing_h_channel_pair_count", 0.0))
    return deadband_pairs > deadband_limit or opposing_pairs > opposing_limit


def _pdn_geometry_rule_penalty(features: dict[str, float]) -> float:
    if not _pdn_geometry_rule_reject(features):
        return 0.0
    return _float_env("PPA_AWARE_PDN_GEOMETRY_REJECT_PENALTY", 10.0)


def _repair_hard_macro_legality(placement: torch.Tensor, benchmark: Any) -> tuple[torch.Tensor, bool]:
    hard_n = int(getattr(benchmark, "num_hard_macros", 0))
    if hard_n <= 1:
        return _clamp_to_canvas(placement, benchmark), False

    pos = placement.detach().cpu().numpy().astype(np.float64, copy=True)
    sizes = benchmark.macro_sizes.detach().cpu().numpy().astype(np.float64)
    fixed = benchmark.macro_fixed.detach().cpu().numpy().astype(bool)
    original = benchmark.macro_positions.detach().cpu().numpy().astype(np.float64)
    width = float(getattr(benchmark, "canvas_width", 1.0))
    height = float(getattr(benchmark, "canvas_height", 1.0))

    half = sizes * 0.5
    movable = ~fixed
    pos[movable, 0] = np.clip(pos[movable, 0], half[movable, 0] + engine.GAP, width - half[movable, 0] - engine.GAP)
    pos[movable, 1] = np.clip(pos[movable, 1], half[movable, 1] + engine.GAP, height - half[movable, 1] - engine.GAP)
    pos[fixed] = original[fixed]

    hard_pos = pos[:hard_n]
    hard_sizes = sizes[:hard_n]
    hard_fixed = fixed[:hard_n]
    if not engine._has_hard_overlaps(hard_pos, hard_sizes, gap=0.0, use_float32=True):
        return torch.tensor(pos, dtype=placement.dtype), False

    area = hard_sizes[:, 0] * hard_sizes[:, 1]
    threshold = engine.LARGE_MACRO_AREA_FRAC * width * height
    large_mask = (~hard_fixed) & (area > threshold)
    pos[:hard_n] = engine._legalize_large_then_small(
        hard_pos,
        hard_sizes,
        hard_fixed,
        large_mask,
        width,
        height,
        gap=engine.GAP,
    )
    pos[fixed] = original[fixed]
    repaired = torch.tensor(pos, dtype=placement.dtype)
    return _clamp_to_canvas(repaired, benchmark), True


_NO_ROTATE_ORIENTS = ("N", "FN", "S", "FS")
_HFLIP_ORIENT = {"N": "FN", "FN": "N", "FS": "S", "S": "FS"}
_VFLIP_ORIENT = {"N": "FS", "FS": "N", "FN": "S", "S": "FN"}


def _safe_label(raw: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("_") or "candidate"


def _parse_csv_tokens(raw: str) -> list[str]:
    return [item.strip() for item in str(raw or "").split(",") if item.strip()]


def _parse_float_csv(raw: str, default: str) -> list[float]:
    values: list[float] = []
    for item in _parse_csv_tokens(raw or default):
        try:
            values.append(float(item))
        except ValueError:
            continue
    if values:
        return values
    return [float(item) for item in _parse_csv_tokens(default)]


def _legalize_hard_macro_gap(
    placement: torch.Tensor,
    benchmark: Any,
    *,
    gap_um: float,
    order_policy: str,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Generate a runtime hard-macro gap variant with the generic legalizer.

    This mirrors the probe script's operator, but runs inside the coherent
    runtime candidate set.  It is controlled by environment knobs, never by a
    benchmark-name branch.
    """

    hard_n = int(getattr(benchmark, "num_hard_macros", 0))
    if hard_n <= 1:
        return _clamp_to_canvas(placement, benchmark), {
            "gap_legalize_gap_um": float(gap_um),
            "gap_legalize_moved_hard_count": 0.0,
            "gap_legalize_mean_hard_delta_um": 0.0,
            "gap_legalize_max_hard_delta_um": 0.0,
            "gap_legalize_hard_overlap_gap0": 0.0,
            "gap_legalize_hard_overlap_gap": 0.0,
        }

    pos = placement.detach().cpu().numpy().astype(np.float64, copy=True)
    original_pos = placement.detach().cpu().numpy().astype(np.float64, copy=False)
    sizes = benchmark.macro_sizes.detach().cpu().numpy().astype(np.float64)
    fixed = benchmark.macro_fixed.detach().cpu().numpy().astype(bool)
    original = benchmark.macro_positions.detach().cpu().numpy().astype(np.float64)
    width = float(getattr(benchmark, "canvas_width", 1.0))
    height = float(getattr(benchmark, "canvas_height", 1.0))

    half = sizes * 0.5
    movable = ~fixed
    margin = max(float(gap_um), 1.0e-6)
    pos[movable, 0] = np.clip(pos[movable, 0], half[movable, 0] + margin, width - half[movable, 0] - margin)
    pos[movable, 1] = np.clip(pos[movable, 1], half[movable, 1] + margin, height - half[movable, 1] - margin)
    pos[fixed] = original[fixed]

    hard_pos = pos[:hard_n].copy()
    hard_sizes = sizes[:hard_n]
    hard_fixed = fixed[:hard_n]
    area = hard_sizes[:, 0] * hard_sizes[:, 1]
    threshold = engine.LARGE_MACRO_AREA_FRAC * width * height
    large_mask = (~hard_fixed) & (area > threshold)
    previous_policy = os.environ.get("HIER_LEGALIZE_ORDER_POLICY")
    try:
        os.environ["HIER_LEGALIZE_ORDER_POLICY"] = str(order_policy)
        pos[:hard_n] = engine._legalize_large_then_small(
            hard_pos,
            hard_sizes,
            hard_fixed,
            large_mask,
            width,
            height,
            gap=float(gap_um),
        )
    finally:
        if previous_policy is None:
            os.environ.pop("HIER_LEGALIZE_ORDER_POLICY", None)
        else:
            os.environ["HIER_LEGALIZE_ORDER_POLICY"] = previous_policy
    pos[fixed] = original[fixed]

    deltas = np.linalg.norm(pos[:hard_n] - original_pos[:hard_n], axis=1)
    moved = deltas > 1.0e-6
    stats = {
        "gap_legalize_gap_um": float(gap_um),
        "gap_legalize_moved_hard_count": float(np.count_nonzero(moved)),
        "gap_legalize_mean_hard_delta_um": float(np.mean(deltas[:hard_n])) if hard_n else 0.0,
        "gap_legalize_max_hard_delta_um": float(np.max(deltas[:hard_n])) if hard_n else 0.0,
        "gap_legalize_hard_overlap_gap0": float(engine._has_hard_overlaps(pos[:hard_n], hard_sizes, gap=0.0, use_float32=True)),
        "gap_legalize_hard_overlap_gap": float(engine._has_hard_overlaps(pos[:hard_n], hard_sizes, gap=float(gap_um), use_float32=True)),
    }
    return torch.tensor(pos, dtype=placement.dtype), stats


def _transform_offsets(offsets: torch.Tensor, orient: str) -> torch.Tensor:
    x = offsets[:, 0]
    y = offsets[:, 1]
    if orient == "N":
        return torch.stack((x, y), dim=1)
    if orient == "FN":
        return torch.stack((-x, y), dim=1)
    if orient == "S":
        return torch.stack((-x, -y), dim=1)
    if orient == "FS":
        return torch.stack((x, -y), dim=1)
    return offsets


def _orientation_list_from_sidecar(path: str, benchmark: Any) -> list[str]:
    hard_indices = [int(idx) for idx in list(getattr(benchmark, "hard_macro_indices", []) or [])]
    hard_count = int(getattr(benchmark, "num_hard_macros", len(hard_indices)))
    hard_indices = hard_indices[:hard_count]
    orientations = ["N"] * len(hard_indices)
    if not path:
        return orientations
    sidecar = Path(path)
    if not sidecar.exists():
        return orientations
    try:
        payload = torch.load(sidecar, map_location="cpu", weights_only=True)
    except Exception:
        return orientations
    mapping: dict[int, str] = {}
    if isinstance(payload, dict) and "plc_indices" in payload and "orientations" in payload:
        mapping = {int(idx): str(orient) for idx, orient in zip(payload["plc_indices"], payload["orientations"])}
    elif isinstance(payload, dict) and "macro_orientations" in payload:
        macro_orientations = dict(payload["macro_orientations"])
        for row_i, name in enumerate(list(getattr(benchmark, "macro_names", []))[: len(hard_indices)]):
            raw = macro_orientations.get(str(name))
            if raw is not None:
                orientations[row_i] = str(raw)
        return orientations
    for row_i, plc_idx in enumerate(hard_indices):
        orientations[row_i] = mapping.get(plc_idx, "N")
    return orientations


def _write_orientation_sidecar(
    benchmark: Any,
    orientations: list[str],
    out_dir: Path,
    label: str,
    source: dict[str, Any],
) -> Path:
    hard_indices = [int(idx) for idx in list(getattr(benchmark, "hard_macro_indices", []) or [])]
    hard_count = min(len(hard_indices), len(orientations), int(getattr(benchmark, "num_hard_macros", len(hard_indices))))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{_safe_label(label)}.pt"
    torch.save(
        {
            **source,
            "plc_indices": hard_indices[:hard_count],
            "orientations": [str(orient) for orient in orientations[:hard_count]],
        },
        path,
    )
    return path


def _flip_orientations(orientations: list[str], mapping: dict[str, str]) -> list[str]:
    return [mapping.get(str(orient), str(orient)) for orient in orientations]


def _orientation_vertical_fraction(orientations: list[str]) -> float:
    if not orientations:
        return 0.0
    vertical = sum(1 for orient in orientations if str(orient) in {"S", "FS"})
    return vertical / max(len(orientations), 1)


def _endpoint_position(
    owner: int,
    pin: int,
    placement: torch.Tensor,
    benchmark: Any,
    orientations: list[str],
) -> torch.Tensor:
    owner = int(owner)
    pin = int(pin)
    if owner < int(getattr(benchmark, "num_hard_macros", 0)):
        offsets = getattr(benchmark, "macro_pin_offsets", [])
        if owner < len(offsets) and offsets[owner].numel() and pin < offsets[owner].shape[0]:
            orient = orientations[owner] if owner < len(orientations) else "N"
            offset = _transform_offsets(offsets[owner][pin : pin + 1].detach().cpu().to(torch.float32), orient)[0]
            return placement[owner] + offset
        return placement[owner]
    if owner < int(getattr(benchmark, "num_macros", placement.shape[0])):
        return placement[owner]
    port_positions = getattr(benchmark, "port_positions", torch.zeros((0, 2)))
    port_i = owner - int(getattr(benchmark, "num_macros", placement.shape[0]))
    if 0 <= port_i < int(port_positions.shape[0]):
        return port_positions[port_i].detach().cpu().to(torch.float32)
    return placement.new_zeros((2,))


def _pin_target_orientations(
    placement: torch.Tensor,
    benchmark: Any,
    allowed: tuple[str, ...],
) -> list[str]:
    hard_count = int(getattr(benchmark, "num_hard_macros", 0))
    placement = placement.detach().cpu().to(torch.float32)
    base = ["N"] * hard_count
    result: list[str] = []
    net_pin_nodes = list(getattr(benchmark, "net_pin_nodes", []) or [])

    macro_refs: list[list[tuple[torch.Tensor, int, int]]] = [[] for _ in range(hard_count)]
    for nodes in net_pin_nodes:
        if not hasattr(nodes, "numel") or nodes.numel() == 0 or nodes.shape[0] < 2:
            continue
        for endpoint_i, (owner, pin) in enumerate(nodes.detach().cpu().tolist()):
            owner_i = int(owner)
            if 0 <= owner_i < hard_count:
                macro_refs[owner_i].append((nodes.detach().cpu(), endpoint_i, int(pin)))

    for macro_i in range(hard_count):
        best_score = math.inf
        best_orient = "N"
        for orient in allowed:
            score = 0.0
            for nodes, endpoint_i, _pin in macro_refs[macro_i]:
                points: list[torch.Tensor] = []
                for owner, pin in nodes.tolist():
                    owner_i = int(owner)
                    pin_i = int(pin)
                    if owner_i == macro_i:
                        offsets = getattr(benchmark, "macro_pin_offsets", [])
                        if macro_i < len(offsets) and pin_i < offsets[macro_i].shape[0]:
                            offset = _transform_offsets(
                                offsets[macro_i][pin_i : pin_i + 1].detach().cpu().to(torch.float32),
                                orient,
                            )[0]
                            points.append(placement[macro_i] + offset)
                        else:
                            points.append(placement[macro_i])
                    else:
                        points.append(_endpoint_position(owner_i, pin_i, placement, benchmark, base))
                if len(points) < 2:
                    continue
                stacked = torch.stack(points, dim=0)
                target = (stacked.sum(dim=0) - stacked[endpoint_i]) / max(stacked.shape[0] - 1, 1)
                score += float(torch.abs(stacked[endpoint_i] - target).sum().item())
            if score < best_score:
                best_score = score
                best_orient = orient
        result.append(best_orient)
    return result


class DownstreamAwarePortfolioAdapter(RuntimePublicPortfolioAdapter):
    """Track-B-derived method that selects candidates with a downstream PPA prior.

    The candidate generator is still the fixed from-scratch Track B portfolio.
    The difference is selection: instead of blindly taking the minimum proxy
    candidate, this reranks candidates within a configurable proxy relaxation
    band using geometry/routability priors intended to reduce PDN, routing, and
    timing-repair risk before spending full ORFS runtime.
    """

    def _orientation_variant_dir(self, benchmark: Any) -> Path:
        raw_dir = os.environ.get("PPA_AWARE_ORIENTATION_DIR", "").strip()
        if raw_dir:
            return Path(raw_dir) / str(getattr(benchmark, "name", "unknown"))
        run_dir = os.environ.get("TRACK_C_RUN_DIR", "").strip()
        if run_dir:
            return Path(run_dir) / "ppa_aware_orientation_sidecars" / str(getattr(benchmark, "name", "unknown"))
        return REPO / "output/downstream_aware_orientation_sidecars" / str(getattr(benchmark, "name", "unknown"))

    def _repair_invalid_candidates(self, benchmark: Any, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not _flag_env("PPA_AWARE_REPAIR_INVALID_CANDIDATES", "1"):
            return rows

        repaired_rows = list(rows)
        for row in rows:
            if row.get("placement") is None or math.isfinite(float(row.get("exact_proxy", math.inf))):
                continue
            repaired, changed = _repair_hard_macro_legality(row["placement"], benchmark)
            if not changed:
                continue
            orientation_path = str(row.get("orientation_path") or "")
            exact_proxy, note = _score_exact_or_inf(repaired, benchmark, Path(orientation_path) if orientation_path else None)
            variant = dict(row)
            variant.update(
                {
                    "placement": repaired,
                    "label": f"{row.get('label', 'candidate')}_legal_repair",
                    "exact_proxy": exact_proxy,
                    "note": f"{row.get('note', '')}; legal_repair; {note}",
                    "clamp_strategy": f"{row.get('clamp_strategy', '')}+legal_repair",
                    "repair_parent_exact_proxy": row.get("exact_proxy", math.inf),
                    "repair_changed": True,
                }
            )
            repaired_rows.append(variant)
            _log_row(
                str(getattr(benchmark, "name", "unknown")),
                {
                    "event": "downstream_aware_candidate_repair",
                    "benchmark": str(getattr(benchmark, "name", "unknown")),
                    "label": variant["label"],
                    "parent_label": row.get("label", ""),
                    "parent_exact_proxy": row.get("exact_proxy", math.inf),
                    "exact_proxy": exact_proxy,
                    "note": note,
                },
            )
        return repaired_rows

    def _augment_gap_legalized_variants(self, benchmark: Any, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not _flag_env("PPA_AWARE_GAP_LEGALIZE_SEARCH", "0"):
            return rows

        benchmark_name = str(getattr(benchmark, "name", "unknown"))
        hard_count = int(getattr(benchmark, "num_hard_macros", 0))
        min_hard = max(0, int(os.environ.get("PPA_AWARE_GAP_LEGALIZE_MIN_HARD_MACROS", "64")))
        if hard_count < min_hard:
            _log_row(
                benchmark_name,
                {
                    "event": "downstream_aware_gap_legalize_skip",
                    "benchmark": benchmark_name,
                    "reason": "hard_macro_count_below_min",
                    "hard_macro_count": hard_count,
                    "gap_legalize_min_hard_macros": min_hard,
                },
            )
            return rows

        finite_rows = [
            row
            for row in rows
            if row.get("placement") is not None and math.isfinite(float(row.get("exact_proxy", math.inf)))
        ]
        if not finite_rows:
            return rows
        finite_rows.sort(key=lambda row: float(row["exact_proxy"]))

        top_k = max(1, int(os.environ.get("PPA_AWARE_GAP_LEGALIZE_TOP_K", "1")))
        max_variants = max(1, int(os.environ.get("PPA_AWARE_GAP_LEGALIZE_MAX_VARIANTS", "8")))
        gaps = _parse_float_csv(os.environ.get("PPA_AWARE_GAP_LEGALIZE_GAPS_UM", ""), "8,10,12,16")
        policies = _parse_csv_tokens(
            os.environ.get("PPA_AWARE_GAP_LEGALIZE_POLICIES", "center_desc,area_desc")
        )
        if not policies:
            policies = ["center_desc", "area_desc"]

        augmented = list(rows)
        emitted = 0
        seen: set[tuple[str, float, str]] = set()
        for parent_rank, row in enumerate(finite_rows[:top_k], start=1):
            placement = row["placement"].detach().cpu().to(torch.float32)
            orientation_path_raw = str(row.get("orientation_path") or "")
            orientation_path = Path(orientation_path_raw) if orientation_path_raw else None
            for gap_um in gaps:
                for policy in policies:
                    key = (str(row.get("label", "")), round(float(gap_um), 6), str(policy))
                    if key in seen:
                        continue
                    seen.add(key)
                    label = f"{row.get('label', 'candidate')}_gap{float(gap_um):.3f}_{_safe_label(policy)}"
                    started = time.time()
                    try:
                        legalized, gap_stats = _legalize_hard_macro_gap(
                            placement,
                            benchmark,
                            gap_um=float(gap_um),
                            order_policy=str(policy),
                        )
                        legalized = _clamp_to_canvas(legalized, benchmark)
                        exact_proxy, note = _score_exact_or_inf(legalized, benchmark, orientation_path)
                        variant = dict(row)
                        variant.update(
                            {
                                "placement": legalized,
                                "label": label,
                                "exact_proxy": exact_proxy,
                                "note": f"{row.get('note', '')}; gap_legalize={float(gap_um):g},{policy}; {note}",
                                "clamp_strategy": f"{row.get('clamp_strategy', '')}+gap_{float(gap_um):g}_{policy}",
                                "gap_legalize_parent_label": str(row.get("label") or ""),
                                "gap_legalize_parent_rank": parent_rank,
                                "gap_legalize_parent_exact_proxy": float(row.get("exact_proxy", math.inf)),
                                "gap_legalize_order_policy": str(policy),
                                "gap_legalize_proxy_delta": (
                                    float(exact_proxy) - float(row.get("exact_proxy", math.inf))
                                    if math.isfinite(float(exact_proxy))
                                    else math.inf
                                ),
                                "gap_legalize_runtime_s": time.time() - started,
                                **gap_stats,
                            }
                        )
                    except Exception as exc:
                        variant = dict(row)
                        variant.update(
                            {
                                "label": label,
                                "exact_proxy": math.inf,
                                "note": f"{row.get('note', '')}; gap_legalize_error={type(exc).__name__}: {exc}",
                                "clamp_strategy": f"{row.get('clamp_strategy', '')}+gap_legalize_error",
                                "gap_legalize_parent_label": str(row.get("label") or ""),
                                "gap_legalize_parent_rank": parent_rank,
                                "gap_legalize_parent_exact_proxy": float(row.get("exact_proxy", math.inf)),
                                "gap_legalize_gap_um": float(gap_um),
                                "gap_legalize_order_policy": str(policy),
                                "gap_legalize_error": f"{type(exc).__name__}: {exc}",
                                "gap_legalize_runtime_s": time.time() - started,
                            }
                        )
                    augmented.append(variant)
                    _log_row(
                        benchmark_name,
                        {
                            "event": "downstream_aware_gap_legalize_variant",
                            "benchmark": benchmark_name,
                            "label": label,
                            "parent_label": row.get("label", ""),
                            "parent_rank": parent_rank,
                            "parent_exact_proxy": row.get("exact_proxy", math.inf),
                            "exact_proxy": variant.get("exact_proxy", math.inf),
                            "gap_legalize_proxy_delta": variant.get("gap_legalize_proxy_delta", math.inf),
                            "gap_legalize_gap_um": variant.get("gap_legalize_gap_um", float(gap_um)),
                            "gap_legalize_order_policy": str(policy),
                            "gap_legalize_moved_hard_count": variant.get("gap_legalize_moved_hard_count", ""),
                            "gap_legalize_mean_hard_delta_um": variant.get("gap_legalize_mean_hard_delta_um", ""),
                            "gap_legalize_max_hard_delta_um": variant.get("gap_legalize_max_hard_delta_um", ""),
                            "gap_legalize_hard_overlap_gap0": variant.get("gap_legalize_hard_overlap_gap0", ""),
                            "gap_legalize_hard_overlap_gap": variant.get("gap_legalize_hard_overlap_gap", ""),
                            "gap_legalize_runtime_s": variant.get("gap_legalize_runtime_s", ""),
                            "note": variant.get("note", ""),
                        },
                    )
                    emitted += 1
                    if emitted >= max_variants:
                        return augmented
        return augmented

    def _augment_orientation_variants(self, benchmark: Any, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not _flag_env("PPA_AWARE_ORIENTATION_SEARCH", "0"):
            return rows
        benchmark_name = str(getattr(benchmark, "name", "unknown"))
        blocklist = {
            item.strip()
            for item in os.environ.get("PPA_AWARE_ORIENTATION_BLOCKLIST", "").split(",")
            if item.strip()
        }
        if benchmark_name in blocklist:
            _log_row(
                benchmark_name,
                {
                    "event": "downstream_aware_orientation_skip",
                    "benchmark": benchmark_name,
                    "reason": "orientation_blocklisted",
                    "orientation_blocklist": ",".join(sorted(blocklist)),
                },
            )
            return rows
        hard_count = int(getattr(benchmark, "num_hard_macros", 0))
        min_hard = max(0, int(os.environ.get("PPA_AWARE_ORIENTATION_MIN_HARD_MACROS", "32")))
        if hard_count < min_hard:
            _log_row(
                benchmark_name,
                {
                    "event": "downstream_aware_orientation_skip",
                    "benchmark": benchmark_name,
                    "reason": "hard_macro_count_below_min",
                    "hard_macro_count": hard_count,
                    "orientation_min_hard_macros": min_hard,
                },
            )
            return rows
        finite_rows = [
            row
            for row in rows
            if row.get("placement") is not None and math.isfinite(float(row.get("exact_proxy", math.inf)))
        ]
        if not finite_rows:
            return rows
        finite_rows.sort(key=lambda row: float(row["exact_proxy"]))
        top_k = max(1, int(os.environ.get("PPA_AWARE_ORIENTATION_TOP_K", "1")))
        max_variants = max(1, int(os.environ.get("PPA_AWARE_ORIENTATION_MAX_VARIANTS_PER_ROW", "4")))
        out_dir = self._orientation_variant_dir(benchmark)
        augmented = list(rows)

        for row in finite_rows[:top_k]:
            placement = row["placement"].detach().cpu().to(torch.float32)
            base_path = str(row.get("orientation_path") or "")
            base_orientations = _orientation_list_from_sidecar(base_path, benchmark)
            raw_variants: list[tuple[str, list[str]]] = [
                ("pin_nf", _pin_target_orientations(placement, benchmark, ("N", "FN"))),
                ("pin_nfsf", _pin_target_orientations(placement, benchmark, _NO_ROTATE_ORIENTS)),
            ]
            if _flag_env("PPA_AWARE_ORIENTATION_GLOBAL_FLIPS", "1"):
                raw_variants.extend(
                    [
                        ("hflip", _flip_orientations(base_orientations, _HFLIP_ORIENT)),
                        ("vflip", _flip_orientations(base_orientations, _VFLIP_ORIENT)),
                        (
                            "hvflip",
                            _flip_orientations(_flip_orientations(base_orientations, _HFLIP_ORIENT), _VFLIP_ORIENT),
                        ),
                    ]
                )

            seen = {tuple(base_orientations)}
            kept = 0
            for variant_name, orientations in raw_variants:
                key = tuple(orientations)
                if key in seen:
                    continue
                seen.add(key)
                changed_count = sum(
                    1 for base, variant_orient in zip(base_orientations, orientations) if base != variant_orient
                )
                changed_fraction = changed_count / max(len(base_orientations), 1)
                label = f"{row.get('label', 'candidate')}_orient_{variant_name}"
                sidecar = _write_orientation_sidecar(
                    benchmark,
                    orientations,
                    out_dir,
                    _safe_label(label),
                    {
                        "source": "ppa_aware_orientation_search",
                        "variant": variant_name,
                        "parent_label": str(row.get("label") or ""),
                        "parent_orientation_path": base_path,
                    },
                )
                exact_proxy, note = _score_exact_or_inf(placement, benchmark, sidecar)
                variant = dict(row)
                variant.update(
                    {
                        "label": label,
                        "exact_proxy": exact_proxy,
                        "note": f"{row.get('note', '')}; orientation_variant={variant_name}; {note}",
                        "orientation_path": str(sidecar),
                        "clamp_strategy": f"{row.get('clamp_strategy', '')}+orient_{variant_name}",
                        "orientation_variant": variant_name,
                        "orientation_parent_label": str(row.get("label") or ""),
                        "orientation_parent_exact_proxy": float(row.get("exact_proxy", math.inf)),
                        "orientation_proxy_delta": (
                            float(exact_proxy) - float(row.get("exact_proxy", math.inf))
                            if math.isfinite(float(exact_proxy))
                            else math.inf
                        ),
                        "orientation_changed_count": changed_count,
                        "orientation_changed_fraction": changed_fraction,
                        "orientation_vertical_flip_fraction": _orientation_vertical_fraction(orientations),
                    }
                )
                augmented.append(variant)
                _log_row(
                    str(getattr(benchmark, "name", "unknown")),
                    {
                        "event": "downstream_aware_orientation_variant",
                        "benchmark": str(getattr(benchmark, "name", "unknown")),
                        "label": label,
                        "variant": variant_name,
                        "parent_label": row.get("label", ""),
                        "parent_exact_proxy": row.get("exact_proxy", math.inf),
                        "exact_proxy": exact_proxy,
                        "orientation_proxy_delta": variant.get("orientation_proxy_delta", math.inf),
                        "orientation_changed_count": changed_count,
                        "orientation_changed_fraction": changed_fraction,
                        "orientation_vertical_flip_fraction": variant.get("orientation_vertical_flip_fraction", 0.0),
                        "orientation_path": str(sidecar),
                        "note": note,
                    },
                )
                kept += 1
                if kept >= max_variants:
                    break
        return augmented

    def _score_candidates(self, benchmark: Any, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        finite_rows = [
            row
            for row in rows
            if row.get("placement") is not None and math.isfinite(float(row.get("exact_proxy", math.inf)))
        ]
        if not finite_rows:
            return []

        finite_rows.sort(key=lambda row: float(row["exact_proxy"]))
        best_proxy = float(finite_rows[0]["exact_proxy"])
        relax_abs = _float_env("PPA_AWARE_PROXY_RELAX_ABS", 0.012)
        relax_rel = _float_env("PPA_AWARE_PROXY_RELAX_REL", 0.020)
        max_proxy = min(best_proxy + relax_abs, best_proxy * (1.0 + relax_rel))
        top_k = max(1, int(os.environ.get("PPA_AWARE_ALWAYS_INCLUDE_TOP_K", "2")))

        scored: list[dict[str, Any]] = []
        for proxy_rank, row in enumerate(finite_rows):
            features = _placement_features(row["placement"], benchmark)
            pdn_geometry_reject = _pdn_geometry_rule_reject(features)
            pdn_geometry_rule_penalty = _pdn_geometry_rule_penalty(features)
            feature_penalty = _feature_penalty(features) + pdn_geometry_rule_penalty
            orientation_risk_penalty = (
                _float_env("PPA_AWARE_ORIENTATION_CHANGE_WEIGHT", 0.0)
                * max(0.0, float(row.get("orientation_changed_fraction") or 0.0))
                + _float_env("PPA_AWARE_ORIENTATION_VERTICAL_WEIGHT", 0.0)
                * max(0.0, float(row.get("orientation_vertical_flip_fraction") or 0.0))
            )
            proxy = float(row["exact_proxy"])
            proxy_excess = max(0.0, proxy - best_proxy)
            downstream_prior = (
                proxy
                + _float_env("PPA_AWARE_PROXY_EXCESS_WEIGHT", 1.50) * proxy_excess
                + feature_penalty
                + orientation_risk_penalty
            )
            proxy_eligible = proxy <= max_proxy or proxy_rank < top_k
            geometry_eligible = not (
                pdn_geometry_reject
                and _flag_env("PPA_AWARE_PDN_GEOMETRY_REJECT_INELIGIBLE", "1")
            )
            eligible = proxy_eligible and geometry_eligible
            enriched = dict(row)
            enriched.update(features)
            enriched.update(
                {
                    "proxy_rank": proxy_rank + 1,
                    "proxy_best": best_proxy,
                    "proxy_relax_max": max_proxy,
                    "ppa_feature_penalty": feature_penalty,
                    "ppa_orientation_risk_penalty": orientation_risk_penalty,
                    "ppa_pdn_geometry_reject": pdn_geometry_reject,
                    "ppa_pdn_geometry_rule_penalty": pdn_geometry_rule_penalty,
                    "ppa_downstream_prior": downstream_prior,
                    "ppa_eligible": eligible,
                }
            )
            scored.append(enriched)
        scored.sort(
            key=lambda row: (
                0 if bool(row.get("ppa_eligible")) else 1,
                float(row.get("ppa_downstream_prior", math.inf)),
                float(row.get("exact_proxy", math.inf)),
            )
        )
        for row in scored:
            payload: dict[str, Any] = {
                "event": "downstream_aware_candidate_score",
                "benchmark": str(getattr(benchmark, "name", "unknown")),
                "label": row.get("label", ""),
                "orientation_variant": row.get("orientation_variant", ""),
                "orientation_parent_label": row.get("orientation_parent_label", ""),
                "orientation_changed_count": row.get("orientation_changed_count", ""),
                "orientation_changed_fraction": row.get("orientation_changed_fraction", ""),
                "orientation_vertical_flip_fraction": row.get("orientation_vertical_flip_fraction", ""),
                "exact_proxy": row.get("exact_proxy", math.inf),
                "proxy_rank": row.get("proxy_rank", ""),
                "ppa_eligible": bool(row.get("ppa_eligible")),
                "ppa_downstream_prior": row.get("ppa_downstream_prior", math.inf),
                "ppa_feature_penalty": row.get("ppa_feature_penalty", math.inf),
                "ppa_orientation_risk_penalty": row.get("ppa_orientation_risk_penalty", 0.0),
                "ppa_pdn_geometry_reject": row.get("ppa_pdn_geometry_reject", False),
                "ppa_pdn_geometry_rule_penalty": row.get("ppa_pdn_geometry_rule_penalty", 0.0),
            }
            for key in (
                "gap_legalize_parent_label",
                "gap_legalize_parent_rank",
                "gap_legalize_parent_exact_proxy",
                "gap_legalize_proxy_delta",
                "gap_legalize_gap_um",
                "gap_legalize_order_policy",
                "gap_legalize_moved_hard_count",
                "gap_legalize_mean_hard_delta_um",
                "gap_legalize_max_hard_delta_um",
                "gap_legalize_hard_overlap_gap0",
                "gap_legalize_hard_overlap_gap",
                "gap_legalize_runtime_s",
            ):
                if key in row:
                    payload[key] = row.get(key, "")
            for key in (
                "hard_macro_count",
                "all_macro_count",
                "bbox_area_ratio",
                "bbox_macro_density",
                "center_offset_norm",
                "edge_min_norm",
                "edge_near_fraction",
                "channel_min_norm",
                "channel_p10_norm",
                "orfs_gap_moved_fraction",
                "orfs_gap_mean_push_norm",
                "orfs_gap_max_push_norm",
                "orfs_gap_violation_fraction",
                "orfs_gap_residual_pair_fraction",
                "orfs_gap_max_shortfall_gap_frac",
                "orfs_gap_mean_shortfall_gap_frac",
                "orfs_gap_worst_sliver_score",
                "pdn_edge_align_max_count",
                "pdn_edge_align_fraction",
                "pdn_edge_align_span_norm",
                "pdn_edge_align_excess",
                "pdn_local_h_edge_cluster_score",
                "pdn_local_h_edge_cluster_count",
                "pdn_local_h_edge_cluster_span_norm",
                "pdn_local_h_edge_stripe_count",
                "pdn_local_v_edge_cluster_score",
                "pdn_local_v_edge_cluster_count",
                "pdn_local_v_edge_cluster_span_norm",
                "pdn_local_v_edge_stripe_count",
                "pdn_opposing_h_channel_score",
                "pdn_opposing_h_channel_span_norm",
                "pdn_opposing_h_channel_coverage_norm",
                "pdn_opposing_h_channel_pair_count",
                "pdn_opposing_h_channel_stripe_count",
                "pdn_opposing_v_channel_score",
                "pdn_opposing_v_channel_span_norm",
                "pdn_opposing_v_channel_coverage_norm",
                "pdn_opposing_v_channel_pair_count",
                "pdn_opposing_v_channel_stripe_count",
                "pdn_deadband_h_channel_score",
                "pdn_deadband_h_channel_span_norm",
                "pdn_deadband_h_channel_pair_count",
                "pdn_deadband_h_channel_stripe_count",
                "pdn_deadband_v_channel_score",
                "pdn_deadband_v_channel_span_norm",
                "pdn_deadband_v_channel_pair_count",
                "pdn_deadband_v_channel_stripe_count",
            ):
                payload[key] = row.get(key, "")
            _log_row(str(getattr(benchmark, "name", "unknown")), payload)
        return scored

    def _save_candidate_manifest(self, benchmark: Any, scored_rows: list[dict[str, Any]]) -> None:
        if not _flag_env("PPA_AWARE_SAVE_CANDIDATES", "1"):
            return
        raw_dir = os.environ.get("PPA_AWARE_CANDIDATE_DIR", "").strip()
        if raw_dir:
            out_dir = Path(raw_dir) / str(getattr(benchmark, "name", "unknown"))
        else:
            out_dir = REPO / "output/downstream_aware_candidates" / str(getattr(benchmark, "name", "unknown"))
        out_dir.mkdir(parents=True, exist_ok=True)
        max_save = max(1, int(os.environ.get("PPA_AWARE_SAVE_TOP_K", "4")))
        manifest: list[dict[str, Any]] = []
        for row in scored_rows[:max_save]:
            label = str(row.get("label", "candidate")).replace("/", "_")
            placement_path = out_dir / f"{label}.pt"
            torch.save(row["placement"].detach().cpu().to(torch.float32), placement_path)
            item: dict[str, Any] = {}
            for key, value in row.items():
                if key == "placement":
                    continue
                if isinstance(value, (str, int, float, bool)) or value is None:
                    item[key] = value
                elif key == "orientation_path":
                    item[key] = str(value)
            item["placement_path"] = str(placement_path)
            manifest.append(item)
        (out_dir / "candidate_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    def place(self, benchmark: Any) -> torch.Tensor:
        rows = self._candidate_rows(benchmark)
        rows = self._repair_invalid_candidates(benchmark, rows)
        rows = self._augment_gap_legalized_variants(benchmark, rows)
        rows = self._augment_orientation_variants(benchmark, rows)
        scored_rows = self._score_candidates(benchmark, rows)
        if scored_rows:
            best = scored_rows[0]
        else:
            best = next(row for row in rows if row.get("placement") is not None)
            scored_rows = [best]

        self._save_candidate_manifest(benchmark, scored_rows)
        evaluator_plc = _find_evaluator_plc()
        best_orientation = str(best.get("orientation_path") or "")
        _apply_orientation_sidecar_to_plc(evaluator_plc, Path(best_orientation) if best_orientation else None)
        placement = _clamp_to_canvas(best["placement"], benchmark)

        log_payload = {
            "event": "downstream_aware_portfolio_select",
            "benchmark": str(getattr(benchmark, "name", "unknown")),
            "label": best.get("label", ""),
            "exact_proxy": best.get("exact_proxy", math.inf),
            "orientation_path": best_orientation,
            "clamp_strategy": best.get("clamp_strategy", ""),
            "candidate_count": len(rows),
            "ppa_scored_count": len(scored_rows),
            "ppa_eligible_count": sum(1 for row in scored_rows if bool(row.get("ppa_eligible"))),
            "ppa_downstream_prior": best.get("ppa_downstream_prior", math.inf),
            "ppa_feature_penalty": best.get("ppa_feature_penalty", math.inf),
            "ppa_orientation_risk_penalty": best.get("ppa_orientation_risk_penalty", 0.0),
            "ppa_pdn_geometry_reject": best.get("ppa_pdn_geometry_reject", False),
            "ppa_pdn_geometry_rule_penalty": best.get("ppa_pdn_geometry_rule_penalty", 0.0),
            "proxy_rank": best.get("proxy_rank", ""),
            "proxy_best": best.get("proxy_best", ""),
            "proxy_relax_max": best.get("proxy_relax_max", ""),
        }
        for key in (
            "bbox_area_ratio",
            "bbox_macro_density",
            "center_offset_norm",
            "edge_min_norm",
            "edge_near_fraction",
            "channel_p10_norm",
            "hard_macro_count",
            "all_macro_count",
            "orfs_gap_moved_fraction",
            "orfs_gap_mean_push_norm",
            "orfs_gap_max_push_norm",
            "orfs_gap_violation_fraction",
            "orfs_gap_residual_pair_fraction",
            "orfs_gap_max_shortfall_gap_frac",
            "orfs_gap_mean_shortfall_gap_frac",
            "orfs_gap_worst_sliver_score",
            "pdn_edge_align_max_count",
            "pdn_edge_align_fraction",
            "pdn_edge_align_span_norm",
            "pdn_edge_align_excess",
            "pdn_local_h_edge_cluster_score",
            "pdn_local_h_edge_cluster_count",
            "pdn_local_h_edge_cluster_span_norm",
            "pdn_local_h_edge_stripe_count",
            "pdn_local_v_edge_cluster_score",
            "pdn_local_v_edge_cluster_count",
            "pdn_local_v_edge_cluster_span_norm",
            "pdn_local_v_edge_stripe_count",
            "pdn_opposing_h_channel_score",
            "pdn_opposing_h_channel_span_norm",
            "pdn_opposing_h_channel_coverage_norm",
            "pdn_opposing_h_channel_pair_count",
            "pdn_opposing_h_channel_stripe_count",
            "pdn_opposing_v_channel_score",
            "pdn_opposing_v_channel_span_norm",
            "pdn_opposing_v_channel_coverage_norm",
            "pdn_opposing_v_channel_pair_count",
            "pdn_opposing_v_channel_stripe_count",
            "pdn_deadband_h_channel_score",
            "pdn_deadband_h_channel_span_norm",
            "pdn_deadband_h_channel_pair_count",
            "pdn_deadband_h_channel_stripe_count",
            "pdn_deadband_v_channel_score",
            "pdn_deadband_v_channel_span_norm",
            "pdn_deadband_v_channel_pair_count",
            "pdn_deadband_v_channel_stripe_count",
            "spread_x_norm",
            "spread_y_norm",
        ):
            if key in best:
                log_payload[key] = best[key]
        for key in (
            "gap_legalize_parent_label",
            "gap_legalize_parent_rank",
            "gap_legalize_parent_exact_proxy",
            "gap_legalize_proxy_delta",
            "gap_legalize_gap_um",
            "gap_legalize_order_policy",
            "gap_legalize_moved_hard_count",
            "gap_legalize_mean_hard_delta_um",
            "gap_legalize_max_hard_delta_um",
            "gap_legalize_hard_overlap_gap0",
            "gap_legalize_hard_overlap_gap",
            "gap_legalize_runtime_s",
        ):
            if key in best:
                log_payload[key] = best[key]
        if _flag_env("TRACK_B_PORTFOLIO_DEBUG_LIVE_SCORE", "0"):
            log_payload.update(_debug_live_score(placement, benchmark, evaluator_plc))
        _log_row(str(getattr(benchmark, "name", "unknown")), log_payload)

        self.last_decision = {
            "selected_label": str(best.get("label") or ""),
            "selected_orientation_path": best_orientation,
            "selected_clamp_strategy": str(best.get("clamp_strategy") or ""),
            "selected_exact_proxy": float(best.get("exact_proxy", math.inf)),
            "selected_ppa_prior": float(best.get("ppa_downstream_prior", math.inf)),
            "selected_ppa_feature_penalty": float(best.get("ppa_feature_penalty", math.inf)),
            "selected_ppa_orientation_risk_penalty": float(best.get("ppa_orientation_risk_penalty", 0.0)),
            "selected_pdn_geometry_reject": bool(best.get("ppa_pdn_geometry_reject", False)),
            "selected_pdn_geometry_rule_penalty": float(best.get("ppa_pdn_geometry_rule_penalty", 0.0)),
            "selected_pdn_deadband_h_channel_pair_count": float(best.get("pdn_deadband_h_channel_pair_count", 0.0)),
            "selected_pdn_opposing_h_channel_pair_count": float(best.get("pdn_opposing_h_channel_pair_count", 0.0)),
            "selected_proxy_rank": best.get("proxy_rank", ""),
            "candidate_count": len(rows),
            "ppa_scored_count": len(scored_rows),
            "ppa_eligible_count": sum(1 for row in scored_rows if bool(row.get("ppa_eligible"))),
        }
        for key in (
            "gap_legalize_parent_label",
            "gap_legalize_parent_rank",
            "gap_legalize_parent_exact_proxy",
            "gap_legalize_proxy_delta",
            "gap_legalize_gap_um",
            "gap_legalize_order_policy",
            "gap_legalize_moved_hard_count",
            "gap_legalize_mean_hard_delta_um",
            "gap_legalize_max_hard_delta_um",
            "gap_legalize_hard_overlap_gap0",
            "gap_legalize_hard_overlap_gap",
            "gap_legalize_runtime_s",
        ):
            if key in best:
                self.last_decision[f"selected_{key}"] = best.get(key)
        return placement.detach().cpu().to(torch.float32)
