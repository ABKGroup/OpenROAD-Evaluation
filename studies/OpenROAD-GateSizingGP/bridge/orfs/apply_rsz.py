#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import tempfile
from typing import Any, Iterable

import numpy as np

BRIDGE_DIR = Path(__file__).resolve().parents[1]
if str(BRIDGE_DIR) not in sys.path:
    sys.path.insert(0, str(BRIDGE_DIR))

from orfs.common import openroad_shas, write_json
from orfs.extract_rsz import load_report_checks, summarize_checks


APPLY_SCHEMA = "gpu-boyd.rsz.apply.v0"
LP_SOLUTION_SCHEMA = "gpu-boyd.lp.solution.v1"
CONIC_SOLUTION_SCHEMA = "gpu-boyd.conic.solution.v1"
CONIC_SNAP_SUMMARY_SCHEMA_PREFIX = "gpu-boyd.rsz.conic-snap-summary."

CONTEXT_BUDGET_CONTEXT_KEYS = {
    "output_net_sinks_sum": "output_net_sink_count_max",
    "output_net_bterms_sum": "output_net_bterm_count_max",
    "output_net_hpwl_dbu_sum": "output_net_hpwl_dbu_max",
    "output_net_span_x_dbu_sum": "output_net_span_x_dbu_max",
    "output_net_span_y_dbu_sum": "output_net_span_y_dbu_max",
    "signal_net_sinks_sum": "signal_net_sink_count_max",
    "signal_net_bterms_sum": "signal_net_bterm_count_max",
    "signal_net_hpwl_dbu_sum": "signal_net_hpwl_dbu_max",
    "signal_net_span_x_dbu_sum": "signal_net_span_x_dbu_max",
    "signal_net_span_y_dbu_sum": "signal_net_span_y_dbu_max",
}


@dataclass(frozen=True)
class RecoverCandidate:
    index: int
    instance: str
    current_cell: str
    candidate_cell: str
    leakage_saving: float
    max_delta_ps: float
    current_area: float | None = None
    candidate_area: float | None = None
    timing_price_debt_leakage_units: float | None = None

    @property
    def area_delta_abs(self) -> float:
        if self.current_area is None or self.candidate_area is None:
            return 0.0
        return abs(self.candidate_area - self.current_area)

    @property
    def candidate_area_ratio(self) -> float | None:
        if self.current_area is None or self.candidate_area is None or self.current_area <= 0.0:
            return None
        return self.candidate_area / self.current_area


@dataclass(frozen=True)
class SelectedCandidate:
    candidate: RecoverCandidate
    fraction: float

    @property
    def weighted_leakage_saving(self) -> float:
        return self.candidate.leakage_saving * self.fraction

    @property
    def weighted_timing_price_debt(self) -> float | None:
        if self.candidate.timing_price_debt_leakage_units is None:
            return None
        return self.candidate.timing_price_debt_leakage_units * self.fraction


@dataclass(frozen=True)
class TimingGate:
    setup_wns_min_delta_ps: float
    setup_tns_min_delta_ps: float
    hold_wns_min_delta_ps: float
    hold_tns_min_delta_ps: float
    post_setup_wns_min_ps: float | None = None
    post_setup_tns_min_ps: float | None = None
    post_hold_wns_min_ps: float | None = None
    post_hold_tns_min_ps: float | None = None


def load_candidates(path: Path) -> tuple[dict[str, Any], list[RecoverCandidate]]:
    payload = json.loads(path.read_text())
    candidates = [
        RecoverCandidate(
            index=int(item["index"]),
            instance=str(item["instance"]),
            current_cell=str(item["current_cell"]),
            candidate_cell=str(item["candidate_cell"]),
            leakage_saving=_candidate_leakage_saving(item),
            max_delta_ps=float(item["max_delta_ps"]),
            current_area=_optional_float(item.get("current_area")),
            candidate_area=_optional_float(item.get("candidate_area")),
        )
        for item in payload.get("candidates", [])
    ]
    return payload, candidates


def load_timing_price_debts(path: Path) -> dict[int, dict[str, Any]]:
    payload = json.loads(path.read_text())
    certificate = payload.get("certificate", payload)
    rows = certificate.get("candidate_timing_price_debts")
    if rows is None:
        rows = certificate.get("top_candidate_timing_price_debts", [])
    debts: dict[int, dict[str, Any]] = {}
    for row in rows:
        index = int(row["index"])
        debts[index] = {
            "index": index,
            "instance": str(row.get("instance", "")),
            "current_cell": str(row.get("current_cell", "")),
            "candidate_cell": str(row.get("candidate_cell", "")),
            "timing_price_debt_leakage_units": float(row["timing_price_debt_leakage_units"]),
        }
    return debts


def attach_timing_price_debts(
    candidates: list[RecoverCandidate],
    debts_by_index: dict[int, dict[str, Any]],
) -> list[RecoverCandidate]:
    annotated: list[RecoverCandidate] = []
    for candidate in candidates:
        row = debts_by_index.get(candidate.index)
        if row is None:
            annotated.append(candidate)
            continue
        if row.get("instance") and row["instance"] != candidate.instance:
            raise ValueError(f"Dual certificate instance mismatch for candidate {candidate.index}")
        if row.get("candidate_cell") and row["candidate_cell"] != candidate.candidate_cell:
            raise ValueError(f"Dual certificate candidate-cell mismatch for candidate {candidate.index}")
        annotated.append(
            replace(
                candidate,
                timing_price_debt_leakage_units=float(row["timing_price_debt_leakage_units"]),
            )
        )
    return annotated


def _candidate_leakage_saving(item: dict[str, Any]) -> float:
    if item.get("leakage_saving") is not None:
        return float(item["leakage_saving"])
    current = _optional_float(item.get("current_leakage"))
    candidate = _optional_float(item.get("candidate_leakage"))
    if current is None or candidate is None:
        raise KeyError("leakage_saving")
    return current - candidate


def load_solution_x(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as data:
        schema = str(data["schema"])
        if schema not in {LP_SOLUTION_SCHEMA, CONIC_SOLUTION_SCHEMA}:
            raise ValueError(f"Unsupported solution schema {schema!r}")
        success = bool(np.asarray(data["success"]).item())
        if not success:
            raise ValueError(f"Solution {path} is not successful")
        x = np.asarray(data["x"], dtype=float)
        if schema == CONIC_SOLUTION_SCHEMA:
            metadata = json.loads(str(data["metadata_json"]))
            variable_order = metadata.get("problem", {}).get("metadata", {}).get("variable_order", {})
            start = int(variable_order.get("candidate_fraction_start", 0))
            count = variable_order.get("candidate_fraction_count")
            if count is not None:
                count = int(count)
                return x[start : start + count]
        return x


def _snap_threshold_row(row: dict[str, Any], min_fraction: float) -> dict[str, Any] | None:
    for threshold_row in row.get("thresholds", []):
        if not isinstance(threshold_row, dict):
            continue
        threshold = _optional_float(threshold_row.get("threshold"))
        if threshold is not None and abs(threshold - min_fraction) <= max(1.0, abs(min_fraction)) * 1.0e-12:
            return threshold_row
    return None


def evaluate_snap_frontier_gate(
    summary_path: Path,
    *,
    label: str | None = None,
    platform: str | None = None,
    design: str | None = None,
    min_fraction: float = 0.999,
    min_candidates: int = 1,
) -> dict[str, Any]:
    if min_fraction < 0.0:
        raise ValueError("min_fraction must be nonnegative")
    if min_candidates < 0:
        raise ValueError("min_candidates must be nonnegative")

    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    schema = str(payload.get("schema", ""))
    if not schema.startswith(CONIC_SNAP_SUMMARY_SCHEMA_PREFIX):
        raise ValueError(f"Unsupported conic snap summary schema {schema!r}")

    rows = [row for row in payload.get("rows", []) if isinstance(row, dict)]
    if label:
        matches = [row for row in rows if row.get("label") == label]
        matching_mode = "label"
    else:
        matches = [
            row
            for row in rows
            if (platform is None or row.get("platform") == platform)
            and (design is None or row.get("design") == design)
        ]
        matching_mode = "platform_design"

    base = {
        "enabled": True,
        "summary_path": str(summary_path.resolve()),
        "requested_label": label,
        "requested_platform": platform,
        "requested_design": design,
        "matching_mode": matching_mode,
        "matched_row_count": len(matches),
        "min_fraction": min_fraction,
        "min_candidates": min_candidates,
    }
    if not matches:
        return {**base, "ok": False, "reason": "no_matching_row"}
    if len(matches) > 1:
        return {
            **base,
            "ok": False,
            "reason": "ambiguous_matching_rows",
            "matched_labels": [str(row.get("label")) for row in matches],
        }

    row = matches[0]
    threshold_row = _snap_threshold_row(row, min_fraction)
    max_fraction = _optional_float(row.get("max_fraction"))
    threshold_candidate_count = (
        int(threshold_row.get("candidate_count"))
        if threshold_row is not None and threshold_row.get("candidate_count") is not None
        else None
    )
    max_fraction_ok = max_fraction is not None and max_fraction >= min_fraction
    threshold_count_ok = threshold_candidate_count is not None and threshold_candidate_count >= min_candidates
    if threshold_row is None:
        reason = "threshold_missing"
    elif not max_fraction_ok:
        reason = "max_fraction_below_min"
    elif not threshold_count_ok:
        reason = "snap_count_below_min"
    else:
        reason = "ok"
    return {
        **base,
        "ok": reason == "ok",
        "reason": reason,
        "row_label": row.get("label"),
        "row_platform": row.get("platform"),
        "row_design": row.get("design"),
        "row_max_fraction": max_fraction,
        "threshold": None if threshold_row is None else threshold_row.get("threshold"),
        "threshold_candidate_count": threshold_candidate_count,
        "threshold_predicted_full_snap_leakage_saved": (
            None if threshold_row is None else threshold_row.get("predicted_full_snap_leakage_saved")
        ),
        "threshold_count_ok": threshold_count_ok,
        "max_fraction_ok": max_fraction_ok,
    }


def select_candidates(
    candidates: list[RecoverCandidate],
    x: np.ndarray,
    *,
    min_fraction: float,
    max_swaps: int | None,
    min_candidate_area_ratio: float = 0.0,
    max_candidate_delay_delta_ps: float | None = None,
    max_timing_price_debt: float | None = None,
    selection_order: str = "weighted_leakage",
    selection_mode: str = "threshold",
    include_instance_regex: re.Pattern[str] | None = None,
    exclude_instance_regex: re.Pattern[str] | None = None,
    include_current_cell_regex: re.Pattern[str] | None = None,
    exclude_current_cell_regex: re.Pattern[str] | None = None,
    include_candidate_cell_regex: re.Pattern[str] | None = None,
    exclude_candidate_cell_regex: re.Pattern[str] | None = None,
) -> list[SelectedCandidate]:
    if x.shape[0] != len(candidates):
        raise ValueError(f"Solution length {x.shape[0]} does not match candidate count {len(candidates)}")
    if selection_mode not in {"threshold", "ranked_frontier"}:
        raise ValueError(f"Unsupported selection mode {selection_mode!r}")

    by_instance: dict[str, SelectedCandidate] = {}
    for candidate, value in zip(candidates, x, strict=True):
        fraction = float(value)
        if not math.isfinite(fraction):
            continue
        if selection_mode == "threshold":
            if fraction < min_fraction:
                continue
        elif selection_mode == "ranked_frontier":
            if fraction <= 0.0:
                continue
        if include_instance_regex is not None and include_instance_regex.search(candidate.instance) is None:
            continue
        if exclude_instance_regex is not None and exclude_instance_regex.search(candidate.instance) is not None:
            continue
        if include_current_cell_regex is not None and include_current_cell_regex.search(candidate.current_cell) is None:
            continue
        if exclude_current_cell_regex is not None and exclude_current_cell_regex.search(candidate.current_cell) is not None:
            continue
        if (
            include_candidate_cell_regex is not None
            and include_candidate_cell_regex.search(candidate.candidate_cell) is None
        ):
            continue
        if (
            exclude_candidate_cell_regex is not None
            and exclude_candidate_cell_regex.search(candidate.candidate_cell) is not None
        ):
            continue
        area_ratio = candidate.candidate_area_ratio
        if min_candidate_area_ratio > 0.0 and (area_ratio is None or area_ratio < min_candidate_area_ratio):
            continue
        if max_candidate_delay_delta_ps is not None and candidate.max_delta_ps > max_candidate_delay_delta_ps:
            continue
        if max_timing_price_debt is not None:
            if candidate.timing_price_debt_leakage_units is None:
                continue
            if candidate.timing_price_debt_leakage_units > max_timing_price_debt:
                continue
        selected = SelectedCandidate(candidate=candidate, fraction=fraction)
        prev = by_instance.get(candidate.instance)
        if prev is None or _selected_sort_key(selected, selection_order) < _selected_sort_key(prev, selection_order):
            by_instance[candidate.instance] = selected

    selected = sorted(by_instance.values(), key=lambda item: _selected_sort_key(item, selection_order))
    if max_swaps is not None:
        selected = selected[:max(0, max_swaps)]
    return selected


def selected_payload(
    selected: Iterable[SelectedCandidate],
    context_by_index: dict[int, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = []
    for item in selected:
        row = {
            "index": item.candidate.index,
            "instance": item.candidate.instance,
            "current_cell": item.candidate.current_cell,
            "candidate_cell": item.candidate.candidate_cell,
            "fraction": item.fraction,
            "weighted_leakage_saving": item.weighted_leakage_saving,
            "leakage_saving": item.candidate.leakage_saving,
            "max_delta_ps": item.candidate.max_delta_ps,
            "current_area": item.candidate.current_area,
            "candidate_area": item.candidate.candidate_area,
            "candidate_area_ratio": item.candidate.candidate_area_ratio,
            "timing_price_debt_leakage_units": item.candidate.timing_price_debt_leakage_units,
            "weighted_timing_price_debt_leakage_units": item.weighted_timing_price_debt,
        }
        if context_by_index is not None:
            row["source_context"] = context_by_index.get(item.candidate.index)
        payload.append(row)
    return payload


def filter_selected_by_context(
    selected: Iterable[SelectedCandidate],
    context_by_index: dict[int, dict[str, Any]],
    *,
    max_output_net_sinks: int | None = None,
    max_output_net_bterms: int | None = None,
    max_output_net_hpwl_dbu: int | None = None,
    max_output_net_span_x_dbu: int | None = None,
    max_output_net_span_y_dbu: int | None = None,
    max_signal_net_sinks: int | None = None,
    max_signal_net_bterms: int | None = None,
    max_signal_net_hpwl_dbu: int | None = None,
    max_signal_net_span_x_dbu: int | None = None,
    max_signal_net_span_y_dbu: int | None = None,
) -> list[SelectedCandidate]:
    filtered: list[SelectedCandidate] = []
    for item in selected:
        context = context_by_index.get(item.candidate.index, {})
        if not context_passes_filters(
            context,
            max_output_net_sinks=max_output_net_sinks,
            max_output_net_bterms=max_output_net_bterms,
            max_output_net_hpwl_dbu=max_output_net_hpwl_dbu,
            max_output_net_span_x_dbu=max_output_net_span_x_dbu,
            max_output_net_span_y_dbu=max_output_net_span_y_dbu,
            max_signal_net_sinks=max_signal_net_sinks,
            max_signal_net_bterms=max_signal_net_bterms,
            max_signal_net_hpwl_dbu=max_signal_net_hpwl_dbu,
            max_signal_net_span_x_dbu=max_signal_net_span_x_dbu,
            max_signal_net_span_y_dbu=max_signal_net_span_y_dbu,
        ):
            continue
        filtered.append(item)
    return filtered


def context_passes_filters(
    context: dict[str, Any],
    *,
    max_output_net_sinks: int | None = None,
    max_output_net_bterms: int | None = None,
    max_output_net_hpwl_dbu: int | None = None,
    max_output_net_span_x_dbu: int | None = None,
    max_output_net_span_y_dbu: int | None = None,
    max_signal_net_sinks: int | None = None,
    max_signal_net_bterms: int | None = None,
    max_signal_net_hpwl_dbu: int | None = None,
    max_signal_net_span_x_dbu: int | None = None,
    max_signal_net_span_y_dbu: int | None = None,
) -> bool:
    if max_output_net_sinks is not None:
        value = context.get("output_net_sink_count_max")
        if value is None or int(value) > max_output_net_sinks:
            return False
    if max_output_net_bterms is not None:
        value = context.get("output_net_bterm_count_max")
        if value is None or int(value) > max_output_net_bterms:
            return False
    if max_output_net_hpwl_dbu is not None:
        value = context.get("output_net_hpwl_dbu_max")
        if value is None or int(value) > max_output_net_hpwl_dbu:
            return False
    if max_output_net_span_x_dbu is not None:
        value = context.get("output_net_span_x_dbu_max")
        if value is None or int(value) > max_output_net_span_x_dbu:
            return False
    if max_output_net_span_y_dbu is not None:
        value = context.get("output_net_span_y_dbu_max")
        if value is None or int(value) > max_output_net_span_y_dbu:
            return False
    if max_signal_net_sinks is not None:
        value = context.get("signal_net_sink_count_max")
        if value is None or int(value) > max_signal_net_sinks:
            return False
    if max_signal_net_bterms is not None:
        value = context.get("signal_net_bterm_count_max")
        if value is None or int(value) > max_signal_net_bterms:
            return False
    if max_signal_net_hpwl_dbu is not None:
        value = context.get("signal_net_hpwl_dbu_max")
        if value is None or int(value) > max_signal_net_hpwl_dbu:
            return False
    if max_signal_net_span_x_dbu is not None:
        value = context.get("signal_net_span_x_dbu_max")
        if value is None or int(value) > max_signal_net_span_x_dbu:
            return False
    if max_signal_net_span_y_dbu is not None:
        value = context.get("signal_net_span_y_dbu_max")
        if value is None or int(value) > max_signal_net_span_y_dbu:
            return False
    return True


def sort_selected_by_context(
    selected: Iterable[SelectedCandidate],
    context_by_index: dict[int, dict[str, Any]],
    *,
    context_selection_order: str = "none",
) -> list[SelectedCandidate]:
    selected_list = list(selected)
    if context_selection_order == "none":
        return selected_list
    return sorted(
        selected_list,
        key=lambda item: _context_sort_key(item, context_by_index.get(item.candidate.index, {}), context_selection_order),
    )


def limit_selected_by_context_budgets(
    selected: Iterable[SelectedCandidate],
    context_by_index: dict[int, dict[str, Any]],
    *,
    max_output_net_sinks_sum: int | None = None,
    max_output_net_bterms_sum: int | None = None,
    max_output_net_hpwl_sum_dbu: int | None = None,
    max_output_net_span_x_sum_dbu: int | None = None,
    max_output_net_span_y_sum_dbu: int | None = None,
    max_signal_net_sinks_sum: int | None = None,
    max_signal_net_bterms_sum: int | None = None,
    max_signal_net_hpwl_sum_dbu: int | None = None,
    max_signal_net_span_x_sum_dbu: int | None = None,
    max_signal_net_span_y_sum_dbu: int | None = None,
    budget_mode: str = "prefix",
) -> tuple[list[SelectedCandidate], dict[str, Any]]:
    caps = {
        "output_net_sinks_sum": max_output_net_sinks_sum,
        "output_net_bterms_sum": max_output_net_bterms_sum,
        "output_net_hpwl_dbu_sum": max_output_net_hpwl_sum_dbu,
        "output_net_span_x_dbu_sum": max_output_net_span_x_sum_dbu,
        "output_net_span_y_dbu_sum": max_output_net_span_y_sum_dbu,
        "signal_net_sinks_sum": max_signal_net_sinks_sum,
        "signal_net_bterms_sum": max_signal_net_bterms_sum,
        "signal_net_hpwl_dbu_sum": max_signal_net_hpwl_sum_dbu,
        "signal_net_span_x_dbu_sum": max_signal_net_span_x_sum_dbu,
        "signal_net_span_y_dbu_sum": max_signal_net_span_y_sum_dbu,
    }
    enabled = any(value is not None for value in caps.values())
    totals = {key: 0 for key in CONTEXT_BUDGET_CONTEXT_KEYS}
    summary: dict[str, Any] = {
        "enabled": enabled,
        "mode": budget_mode,
        "caps": caps,
        "input_count": 0,
        "kept_count": 0,
        "rejected_count": 0,
        "rejected_reason_counts": {},
        "totals": dict(totals),
        "rejected": [],
    }
    if not enabled:
        kept = list(selected)
        summary["input_count"] = len(kept)
        summary["kept_count"] = len(kept)
        return kept, summary

    if budget_mode == "leakage_optimal":
        return _limit_selected_by_context_budgets_leakage_optimal(
            selected,
            context_by_index,
            caps=caps,
            summary=summary,
        )
    if budget_mode != "prefix":
        raise ValueError(f"Unsupported context budget mode {budget_mode!r}")

    kept: list[SelectedCandidate] = []
    for item in selected:
        summary["input_count"] += 1
        context = context_by_index.get(item.candidate.index, {})
        values = {
            key: _context_optional_int(context, context_key)
            for key, context_key in CONTEXT_BUDGET_CONTEXT_KEYS.items()
        }
        rejected_reasons: list[str] = []
        projected_totals = dict(totals)
        for key, value in values.items():
            if value is not None:
                projected_totals[key] = totals[key] + value
        for key, cap in caps.items():
            if cap is None:
                continue
            value = values[key]
            if value is None:
                rejected_reasons.append(f"missing_{key}")
                continue
            if projected_totals[key] > cap:
                rejected_reasons.append(f"{key}_budget")
        if rejected_reasons:
            summary["rejected_count"] += 1
            for reason in rejected_reasons:
                summary["rejected_reason_counts"][reason] = int(summary["rejected_reason_counts"].get(reason, 0)) + 1
            summary["rejected"].append(
                {
                    "index": item.candidate.index,
                    "instance": item.candidate.instance,
                    "candidate_cell": item.candidate.candidate_cell,
                    "reasons": rejected_reasons,
                    "values": values,
                    "totals_if_kept": projected_totals,
                    "source_context": context,
                }
            )
            continue
        kept.append(item)
        totals = projected_totals

    summary["kept_count"] = len(kept)
    summary["totals"] = dict(totals)
    return kept, summary


def _limit_selected_by_context_budgets_leakage_optimal(
    selected: Iterable[SelectedCandidate],
    context_by_index: dict[int, dict[str, Any]],
    *,
    caps: dict[str, int | None],
    summary: dict[str, Any],
) -> tuple[list[SelectedCandidate], dict[str, Any]]:
    selected_list = list(selected)
    enabled_keys = tuple(key for key, cap in caps.items() if cap is not None)
    zero_totals = tuple(0 for _ in enabled_keys)
    totals = {key: 0 for key in CONTEXT_BUDGET_CONTEXT_KEYS}
    summary["input_count"] = len(selected_list)

    eligible: list[tuple[int, SelectedCandidate, tuple[int, ...]]] = []
    rejected_by_index: dict[int, list[str]] = {}
    for index, item in enumerate(selected_list):
        context = context_by_index.get(item.candidate.index, {})
        values = {
            key: _context_optional_int(context, context_key)
            for key, context_key in CONTEXT_BUDGET_CONTEXT_KEYS.items()
        }
        reasons: list[str] = []
        vector: list[int] = []
        for key in enabled_keys:
            value = values[key]
            cap = caps[key]
            if value is None:
                reasons.append(f"missing_{key}")
                vector.append(0)
            elif cap is not None and value > cap:
                reasons.append(f"{key}_budget")
                vector.append(value)
            else:
                vector.append(value)
        if reasons:
            rejected_by_index[index] = reasons
            continue
        eligible.append((index, item, tuple(vector)))

    # Dynamic programming over the enabled integer route-risk caps. This is exact for the
    # selected snapped frontier, deterministic, and small for the HPWL/sink budgets used here.
    states: dict[tuple[int, ...], tuple[tuple[float, float], tuple[int, ...]]] = {
        zero_totals: ((0.0, 0.0), tuple())
    }
    for index, item, vector in eligible:
        candidate_score = (float(item.candidate.leakage_saving), float(item.weighted_leakage_saving))
        additions: dict[tuple[int, ...], tuple[tuple[float, float], tuple[int, ...]]] = {}
        for state_totals, (score, indices) in states.items():
            next_totals = tuple(state_totals[pos] + vector[pos] for pos in range(len(enabled_keys)))
            if any(
                next_totals[pos] > int(caps[enabled_keys[pos]])  # type: ignore[arg-type]
                for pos in range(len(enabled_keys))
            ):
                continue
            next_score = (score[0] + candidate_score[0], score[1] + candidate_score[1])
            next_indices = indices + (index,)
            previous = states.get(next_totals) or additions.get(next_totals)
            if previous is None or _budget_state_better(next_score, next_indices, previous[0], previous[1]):
                additions[next_totals] = (next_score, next_indices)
        for key, value in additions.items():
            previous = states.get(key)
            if previous is None or _budget_state_better(value[0], value[1], previous[0], previous[1]):
                states[key] = value

    best_totals, (best_score, best_indices) = max(
        states.items(),
        key=lambda item: (
            item[1][0][0],
            item[1][0][1],
            -sum(item[0]),
            -len(item[1][1]),
            tuple(-idx for idx in item[1][1]),
        ),
    )
    kept_indices = set(best_indices)
    kept = [item for index, item in enumerate(selected_list) if index in kept_indices]
    for pos, key in enumerate(enabled_keys):
        totals[key] = int(best_totals[pos])
    for index, item in enumerate(selected_list):
        if index in kept_indices:
            continue
        reasons = rejected_by_index.get(index, ["not_in_leakage_optimal_subset"])
        summary["rejected"].append(
            {
                "index": item.candidate.index,
                "instance": item.candidate.instance,
                "candidate_cell": item.candidate.candidate_cell,
                "reasons": reasons,
                "source_context": context_by_index.get(item.candidate.index, {}),
            }
        )
        for reason in reasons:
            summary["rejected_reason_counts"][reason] = int(summary["rejected_reason_counts"].get(reason, 0)) + 1

    summary["kept_count"] = len(kept)
    summary["rejected_count"] = len(selected_list) - len(kept)
    summary["totals"] = totals
    summary["optimal_score"] = {
        "leakage_saved": best_score[0],
        "weighted_leakage_saved": best_score[1],
    }
    return kept, summary


def _budget_state_better(
    score: tuple[float, float],
    indices: tuple[int, ...],
    previous_score: tuple[float, float],
    previous_indices: tuple[int, ...],
) -> bool:
    return (
        score[0],
        score[1],
        -len(indices),
        tuple(-idx for idx in indices),
    ) > (
        previous_score[0],
        previous_score[1],
        -len(previous_indices),
        tuple(-idx for idx in previous_indices),
    )


def collect_candidate_contexts(block: Any, selected: Iterable[SelectedCandidate]) -> dict[int, dict[str, Any]]:
    return {
        item.candidate.index: candidate_source_context(block, item.candidate)
        for item in selected
    }


def candidate_source_context(block: Any, candidate: RecoverCandidate) -> dict[str, Any]:
    context: dict[str, Any] = {
        "instance": candidate.instance,
        "found": False,
        "output_nets": [],
        "output_net_count": 0,
        "output_net_sink_count_max": None,
        "output_net_bterm_count_max": None,
        "output_net_driver_count_max": None,
        "output_net_hpwl_dbu_max": None,
        "output_net_span_x_dbu_max": None,
        "output_net_span_y_dbu_max": None,
        "signal_nets": [],
        "signal_net_count": 0,
        "signal_net_sink_count_max": None,
        "signal_net_bterm_count_max": None,
        "signal_net_driver_count_max": None,
        "signal_net_hpwl_dbu_max": None,
        "signal_net_span_x_dbu_max": None,
        "signal_net_span_y_dbu_max": None,
    }
    inst = block.findInst(candidate.instance)
    if inst is None:
        return context
    context["found"] = True
    master = _safe_call(inst, "getMaster")
    if master is not None:
        context["master"] = _safe_name(master)
        context["master_width_dbu"] = _safe_int(_safe_call(master, "getWidth"))
        context["master_height_dbu"] = _safe_int(_safe_call(master, "getHeight"))
    loc = _inst_location(inst)
    if loc is not None:
        context["location_dbu"] = {"x": loc[0], "y": loc[1]}

    output_nets: list[dict[str, Any]] = []
    signal_nets: list[dict[str, Any]] = []
    output_seen: set[str] = set()
    signal_seen: set[str] = set()
    for iterm in _safe_iter(_safe_call(inst, "getITerms")):
        mterm = _safe_call(iterm, "getMTerm")
        io_type = _mterm_io_type(mterm)
        net = _safe_call(iterm, "getNet")
        if net is None:
            continue
        if _net_signal_type(net) in {"POWER", "GROUND"}:
            continue
        net_key = _net_identity(net)
        if net_key not in signal_seen:
            signal_seen.add(net_key)
            signal_nets.append(_net_context(net))
        if not _is_output_io(io_type):
            continue
        if net_key not in output_seen:
            output_seen.add(net_key)
            output_nets.append(_net_context(net))

    context["output_nets"] = output_nets
    context["signal_nets"] = signal_nets
    _summarize_net_contexts(context, "output_net", output_nets)
    _summarize_net_contexts(context, "signal_net", signal_nets)
    return context


def _summarize_net_contexts(context: dict[str, Any], prefix: str, nets: list[dict[str, Any]]) -> None:
    context[f"{prefix}_count"] = len(nets)
    if not nets:
        return
    context[f"{prefix}_sink_count_max"] = max(int(net.get("sink_count", 0)) for net in nets)
    context[f"{prefix}_bterm_count_max"] = max(int(net.get("bterm_count", 0)) for net in nets)
    context[f"{prefix}_driver_count_max"] = max(int(net.get("driver_count", 0)) for net in nets)
    hpwls = [net.get("hpwl_dbu") for net in nets if net.get("hpwl_dbu") is not None]
    span_xs = [net.get("span_x_dbu") for net in nets if net.get("span_x_dbu") is not None]
    span_ys = [net.get("span_y_dbu") for net in nets if net.get("span_y_dbu") is not None]
    if hpwls:
        context[f"{prefix}_hpwl_dbu_max"] = max(int(value) for value in hpwls)
    if span_xs:
        context[f"{prefix}_span_x_dbu_max"] = max(int(value) for value in span_xs)
    if span_ys:
        context[f"{prefix}_span_y_dbu_max"] = max(int(value) for value in span_ys)


def _net_identity(net: Any) -> str:
    name = _safe_name(net)
    return name if name is not None else f"id:{id(net)}"


def _net_context(net: Any) -> dict[str, Any]:
    iterms = list(_safe_iter(_safe_call(net, "getITerms")))
    bterms = list(_safe_iter(_safe_call(net, "getBTerms")))
    sink_count = 0
    driver_count = 0
    for iterm in iterms:
        mterm = _safe_call(iterm, "getMTerm")
        io_type = _mterm_io_type(mterm)
        if _is_input_io(io_type):
            sink_count += 1
        if _is_output_io(io_type):
            driver_count += 1
    context: dict[str, Any] = {
        "name": _safe_name(net),
        "signal_type": _net_signal_type(net),
        "iterm_count": len(iterms),
        "bterm_count": len(bterms),
        "sink_count": sink_count,
        "driver_count": driver_count,
    }
    geometry = _net_endpoint_geometry(iterms, bterms)
    context.update(geometry)
    return context


def _net_endpoint_geometry(iterms: Iterable[Any], bterms: Iterable[Any]) -> dict[str, Any]:
    points: list[tuple[int, int]] = []
    for iterm in iterms:
        inst = _safe_call(iterm, "getInst")
        loc = _inst_location(inst) if inst is not None else None
        if loc is not None:
            points.append(loc)
    for bterm in bterms:
        points.extend(_bterm_locations(bterm))
    if not points:
        return {
            "pin_location_count": 0,
            "bbox_dbu": None,
            "span_x_dbu": None,
            "span_y_dbu": None,
            "hpwl_dbu": None,
        }
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    lx = min(xs)
    ly = min(ys)
    ux = max(xs)
    uy = max(ys)
    span_x = ux - lx
    span_y = uy - ly
    return {
        "pin_location_count": len(points),
        "bbox_dbu": {"lx": lx, "ly": ly, "ux": ux, "uy": uy},
        "span_x_dbu": span_x,
        "span_y_dbu": span_y,
        "hpwl_dbu": span_x + span_y,
    }


def _bterm_locations(bterm: Any) -> list[tuple[int, int]]:
    locations: list[tuple[int, int]] = []
    for box in _bterm_boxes(bterm):
        coords = _box_coords(box)
        if coords is None:
            continue
        lx, ly, ux, uy = coords
        locations.append(((lx + ux) // 2, (ly + uy) // 2))
    return locations


def _bterm_boxes(bterm: Any) -> list[Any]:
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


def _box_coords(box: Any) -> tuple[int, int, int, int] | None:
    if isinstance(box, (tuple, list)) and len(box) >= 4:
        return int(box[0]), int(box[1]), int(box[2]), int(box[3])
    coord_method_sets = [
        ("xMin", "yMin", "xMax", "yMax"),
        ("getXMin", "getYMin", "getXMax", "getYMax"),
        ("getMinX", "getMinY", "getMaxX", "getMaxY"),
    ]
    for names in coord_method_sets:
        values = [_safe_call(box, name) for name in names]
        if all(value is not None for value in values):
            return tuple(int(value) for value in values)  # type: ignore[return-value]
    return None


def _mterm_io_type(mterm: Any) -> str:
    if mterm is None:
        return ""
    return (_safe_str(_safe_call(mterm, "getIoType")) or "").upper()


def _net_signal_type(net: Any) -> str | None:
    value = _safe_str(_safe_call(net, "getSigType"))
    return None if value is None else value.upper()


def _is_output_io(io_type: str) -> bool:
    return "OUTPUT" in io_type or "INOUT" in io_type


def _is_input_io(io_type: str) -> bool:
    return "INPUT" in io_type or "INOUT" in io_type


def _inst_location(inst: Any) -> tuple[int, int] | None:
    loc = _safe_call(inst, "getLocation")
    if isinstance(loc, (tuple, list)) and len(loc) >= 2:
        return int(loc[0]), int(loc[1])
    x = _safe_call(inst, "getOriginX")
    y = _safe_call(inst, "getOriginY")
    if x is not None and y is not None:
        return int(x), int(y)
    return None


def _safe_call(obj: Any, name: str) -> Any:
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


def _safe_name(obj: Any) -> str | None:
    return _safe_str(_safe_call(obj, "getName"))


def _safe_str(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def _safe_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def timing_deltas_ps(pre_timing: dict[str, Any], post_timing: dict[str, Any]) -> dict[str, float]:
    return {
        "setup_wns": (float(post_timing["setup_wns"]) - float(pre_timing["setup_wns"])) * 1.0e12,
        "setup_tns": (float(post_timing["setup_tns"]) - float(pre_timing["setup_tns"])) * 1.0e12,
        "hold_wns": (float(post_timing["hold_wns"]) - float(pre_timing["hold_wns"])) * 1.0e12,
        "hold_tns": (float(post_timing["hold_tns"]) - float(pre_timing["hold_tns"])) * 1.0e12,
    }


def timing_values_ps(timing: dict[str, Any]) -> dict[str, float]:
    return {
        "setup_wns": float(timing["setup_wns"]) * 1.0e12,
        "setup_tns": float(timing["setup_tns"]) * 1.0e12,
        "hold_wns": float(timing["hold_wns"]) * 1.0e12,
        "hold_tns": float(timing["hold_tns"]) * 1.0e12,
    }


def _min_limit_passes(value: float, limit: float | None) -> bool:
    return True if limit is None else value >= limit


def timing_gate_result(pre_timing: dict[str, Any], post_timing: dict[str, Any], gate: TimingGate) -> dict[str, Any]:
    deltas = timing_deltas_ps(pre_timing, post_timing)
    post_ps = timing_values_ps(post_timing)
    checks = {
        "setup_wns": deltas["setup_wns"] >= gate.setup_wns_min_delta_ps,
        "setup_tns": deltas["setup_tns"] >= gate.setup_tns_min_delta_ps,
        "hold_wns": deltas["hold_wns"] >= gate.hold_wns_min_delta_ps,
        "hold_tns": deltas["hold_tns"] >= gate.hold_tns_min_delta_ps,
        "post_setup_wns": _min_limit_passes(post_ps["setup_wns"], gate.post_setup_wns_min_ps),
        "post_setup_tns": _min_limit_passes(post_ps["setup_tns"], gate.post_setup_tns_min_ps),
        "post_hold_wns": _min_limit_passes(post_ps["hold_wns"], gate.post_hold_wns_min_ps),
        "post_hold_tns": _min_limit_passes(post_ps["hold_tns"], gate.post_hold_tns_min_ps),
    }
    return {
        "ok": all(checks.values()),
        "deltas_ps": deltas,
        "post_ps": post_ps,
        "checks": checks,
        "limits_ps": {
            "setup_wns_min_delta": gate.setup_wns_min_delta_ps,
            "setup_tns_min_delta": gate.setup_tns_min_delta_ps,
            "hold_wns_min_delta": gate.hold_wns_min_delta_ps,
            "hold_tns_min_delta": gate.hold_tns_min_delta_ps,
            "post_setup_wns_min": gate.post_setup_wns_min_ps,
            "post_setup_tns_min": gate.post_setup_tns_min_ps,
            "post_hold_wns_min": gate.post_hold_wns_min_ps,
            "post_hold_tns_min": gate.post_hold_tns_min_ps,
        },
    }


def sta_candidate_audit_row(
    selected_item: SelectedCandidate,
    evaluation: dict[str, Any],
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    candidate = selected_item.candidate
    timing_gate = evaluation.get("timing_gate") or {}
    deltas = dict(timing_gate.get("deltas_ps") or {})
    apply_summary = evaluation.get("apply") or {}
    check_placement = evaluation.get("check_placement")

    setup_wns_regression = _positive_regression_ps(deltas, "setup_wns")
    row: dict[str, Any] = {
        "index": candidate.index,
        "instance": candidate.instance,
        "current_cell": candidate.current_cell,
        "candidate_cell": candidate.candidate_cell,
        "fraction": selected_item.fraction,
        "leakage_saving": candidate.leakage_saving,
        "weighted_leakage_saving": selected_item.weighted_leakage_saving,
        "max_delta_ps": candidate.max_delta_ps,
        "predicted_max_delta_ps": candidate.max_delta_ps,
        "timing_price_debt_leakage_units": candidate.timing_price_debt_leakage_units,
        "weighted_timing_price_debt_leakage_units": selected_item.weighted_timing_price_debt,
        "actual_timing_deltas_ps": deltas,
        "actual_post_ps": dict(timing_gate.get("post_ps") or {}),
        "timing_gate_ok": bool(timing_gate.get("ok", False)),
        "ok": bool(evaluation.get("ok", False)),
        "reasons": list(evaluation.get("reasons") or []),
        "setup_wns_regression_ps": setup_wns_regression,
        "setup_tns_regression_ps": _positive_regression_ps(deltas, "setup_tns"),
        "hold_wns_regression_ps": _positive_regression_ps(deltas, "hold_wns"),
        "hold_tns_regression_ps": _positive_regression_ps(deltas, "hold_tns"),
        "setup_wns_regression_minus_predicted_max_delta_ps": setup_wns_regression - candidate.max_delta_ps,
        "apply": {
            "attempted_swaps": int(apply_summary.get("attempted_swaps", 0)),
            "applied_swaps": int(apply_summary.get("applied_swaps", 0)),
            "skipped_swaps": int(apply_summary.get("skipped_swaps", 0)),
            "predicted_leakage_saved": float(apply_summary.get("predicted_leakage_saved", 0.0)),
            "skipped": list(apply_summary.get("skipped") or []),
        },
        "check_placement_ok": None if check_placement is None else bool(check_placement.get("ok")),
        "elapsed_seconds": float(evaluation.get("elapsed_seconds", 0.0)),
    }
    if context is not None:
        row["source_context"] = context
    return row


def sta_candidate_prefix_audit_row(
    selected_prefix: list[SelectedCandidate],
    evaluation: dict[str, Any],
) -> dict[str, Any]:
    timing_gate = evaluation.get("timing_gate") or {}
    deltas = dict(timing_gate.get("deltas_ps") or {})
    apply_summary = evaluation.get("apply") or {}
    check_placement = evaluation.get("check_placement")
    predicted_max_delta_ps_sum = float(sum(item.candidate.max_delta_ps for item in selected_prefix))
    setup_wns_regression = _positive_regression_ps(deltas, "setup_wns")
    return {
        "count": len(selected_prefix),
        "indices": [item.candidate.index for item in selected_prefix],
        "instances": [item.candidate.instance for item in selected_prefix],
        "candidate_cells": [item.candidate.candidate_cell for item in selected_prefix],
        "predicted_max_delta_ps_sum": predicted_max_delta_ps_sum,
        "predicted_leakage_saving_sum": float(sum(item.candidate.leakage_saving for item in selected_prefix)),
        "weighted_leakage_saving_sum": float(sum(item.weighted_leakage_saving for item in selected_prefix)),
        "actual_timing_deltas_ps": deltas,
        "actual_post_ps": dict(timing_gate.get("post_ps") or {}),
        "timing_gate_ok": bool(timing_gate.get("ok", False)),
        "ok": bool(evaluation.get("ok", False)),
        "reasons": list(evaluation.get("reasons") or []),
        "setup_wns_regression_ps": setup_wns_regression,
        "setup_tns_regression_ps": _positive_regression_ps(deltas, "setup_tns"),
        "hold_wns_regression_ps": _positive_regression_ps(deltas, "hold_wns"),
        "hold_tns_regression_ps": _positive_regression_ps(deltas, "hold_tns"),
        "setup_wns_regression_minus_predicted_max_delta_ps_sum": (
            setup_wns_regression - predicted_max_delta_ps_sum
        ),
        "apply": {
            "attempted_swaps": int(apply_summary.get("attempted_swaps", 0)),
            "applied_swaps": int(apply_summary.get("applied_swaps", 0)),
            "skipped_swaps": int(apply_summary.get("skipped_swaps", 0)),
            "predicted_leakage_saved": float(apply_summary.get("predicted_leakage_saved", 0.0)),
            "skipped": list(apply_summary.get("skipped") or []),
        },
        "check_placement_ok": None if check_placement is None else bool(check_placement.get("ok")),
        "elapsed_seconds": float(evaluation.get("elapsed_seconds", 0.0)),
    }


def select_sta_candidate_audit_subjects(
    scope: str,
    *,
    pre_context_selected: list[SelectedCandidate],
    context_selected: list[SelectedCandidate],
    ordered_context_selected: list[SelectedCandidate],
    initial_selected: list[SelectedCandidate],
    final_selected: list[SelectedCandidate],
    max_count: int | None = None,
) -> tuple[list[SelectedCandidate], int]:
    pools = {
        "pre_context": pre_context_selected,
        "context": ordered_context_selected,
        "initial": initial_selected,
        "final": final_selected,
    }
    if scope not in pools:
        raise ValueError(f"Unsupported STA candidate audit scope {scope!r}")
    candidates = list(pools[scope])
    requested_count = len(candidates)
    if max_count is not None:
        candidates = candidates[: max(0, max_count)]
    return candidates, requested_count


def filter_selected_by_sta_candidate_audit(
    selected: Iterable[SelectedCandidate],
    audit_rows: Iterable[dict[str, Any]],
) -> tuple[list[SelectedCandidate], dict[str, Any]]:
    selected_list = list(selected)
    rows_by_index = {
        int(row["index"]): row
        for row in audit_rows
        if isinstance(row, dict) and row.get("index") is not None
    }
    kept: list[SelectedCandidate] = []
    rejected: list[dict[str, Any]] = []
    rejected_reason_counts: dict[str, int] = {}

    for item in selected_list:
        row = rows_by_index.get(item.candidate.index)
        if row is None:
            reasons = ["missing_candidate_sta_audit"]
        elif row.get("ok") is True:
            kept.append(item)
            continue
        else:
            reasons = [str(reason) for reason in row.get("reasons") or []]
            if not reasons:
                reasons = ["candidate_sta_audit_failed"]
        for reason in reasons:
            rejected_reason_counts[reason] = rejected_reason_counts.get(reason, 0) + 1
        rejected.append(
            {
                "index": item.candidate.index,
                "instance": item.candidate.instance,
                "current_cell": item.candidate.current_cell,
                "candidate_cell": item.candidate.candidate_cell,
                "fraction": item.fraction,
                "reasons": reasons,
                "audit_row": row,
            }
        )

    return kept, {
        "enabled": True,
        "input_count": len(selected_list),
        "kept_count": len(kept),
        "rejected_count": len(rejected),
        "rejected_reason_counts": rejected_reason_counts,
        "rejected": rejected,
    }


def _positive_regression_ps(deltas: dict[str, Any], key: str) -> float:
    try:
        delta = float(deltas.get(key, 0.0))
    except (TypeError, ValueError):
        delta = 0.0
    return max(0.0, -delta)


def find_largest_clean_prefix(max_count: int, mode: str, evaluate_count: Any) -> tuple[int, list[dict[str, Any]]]:
    if max_count <= 0:
        return 0, []
    evaluations: list[dict[str, Any]] = []

    if mode == "linear":
        best = 0
        for count in range(1, max_count + 1):
            result = evaluate_count(count)
            evaluations.append(result)
            if not result["ok"]:
                break
            best = count
        return best, evaluations

    if mode == "binary":
        lo = 0
        hi = max_count
        while lo < hi:
            mid = (lo + hi + 1) // 2
            result = evaluate_count(mid)
            evaluations.append(result)
            if result["ok"]:
                lo = mid
            else:
                hi = mid - 1
        return lo, evaluations

    raise ValueError(f"Unsupported prefix-search mode {mode!r}")


def _selected_sort_key(selected: SelectedCandidate, selection_order: str) -> tuple[Any, ...]:
    if selection_order == "weighted_leakage":
        return (
            -selected.weighted_leakage_saving,
            selected.candidate.max_delta_ps,
            selected.candidate.instance,
            selected.candidate.candidate_cell,
        )
    if selection_order == "min_delay":
        return (
            selected.candidate.max_delta_ps,
            -selected.weighted_leakage_saving,
            selected.candidate.instance,
            selected.candidate.candidate_cell,
        )
    if selection_order == "leakage_per_ps":
        denominator = max(selected.candidate.max_delta_ps, 1.0e-9)
        return (
            -(selected.weighted_leakage_saving / denominator),
            selected.candidate.max_delta_ps,
            selected.candidate.instance,
            selected.candidate.candidate_cell,
        )
    if selection_order == "area_stable_min_delay":
        return (
            selected.candidate.area_delta_abs,
            selected.candidate.max_delta_ps,
            -selected.weighted_leakage_saving,
            selected.candidate.instance,
            selected.candidate.candidate_cell,
        )
    if selection_order == "min_timing_price_debt":
        debt = selected.candidate.timing_price_debt_leakage_units
        return (
            float("inf") if debt is None else debt,
            selected.candidate.max_delta_ps,
            -selected.weighted_leakage_saving,
            selected.candidate.instance,
            selected.candidate.candidate_cell,
        )
    if selection_order == "dual_net_benefit":
        debt = selected.weighted_timing_price_debt
        net_benefit = selected.weighted_leakage_saving - (float("inf") if debt is None else debt)
        return (
            -net_benefit,
            float("inf") if debt is None else debt,
            selected.candidate.max_delta_ps,
            selected.candidate.instance,
            selected.candidate.candidate_cell,
        )
    if selection_order == "dual_benefit_ratio":
        debt = selected.weighted_timing_price_debt
        if debt is None:
            ratio = -float("inf")
        else:
            ratio = selected.weighted_leakage_saving / max(debt, 1.0e-9)
        return (
            -ratio,
            float("inf") if debt is None else debt,
            selected.candidate.max_delta_ps,
            selected.candidate.instance,
            selected.candidate.candidate_cell,
        )
    raise ValueError(f"Unsupported selection order {selection_order!r}")


def _context_sort_key(
    selected: SelectedCandidate,
    context: dict[str, Any],
    context_selection_order: str,
) -> tuple[Any, ...]:
    hpwl = _context_int(context, "output_net_hpwl_dbu_max")
    sinks = _context_int(context, "output_net_sink_count_max")
    bterms = _context_int(context, "output_net_bterm_count_max")
    signal_hpwl = _context_int(context, "signal_net_hpwl_dbu_max")
    signal_sinks = _context_int(context, "signal_net_sink_count_max")
    signal_bterms = _context_int(context, "signal_net_bterm_count_max")
    if context_selection_order == "min_output_net_hpwl":
        return (
            hpwl,
            bterms,
            sinks,
            selected.candidate.max_delta_ps,
            -selected.weighted_leakage_saving,
            selected.candidate.instance,
            selected.candidate.candidate_cell,
        )
    if context_selection_order == "route_stable_context":
        return (
            bterms,
            sinks,
            hpwl,
            selected.candidate.area_delta_abs,
            selected.candidate.max_delta_ps,
            -selected.weighted_leakage_saving,
            selected.candidate.instance,
            selected.candidate.candidate_cell,
        )
    if context_selection_order == "route_local_context":
        return (
            bterms,
            hpwl,
            sinks,
            selected.candidate.area_delta_abs,
            selected.candidate.max_delta_ps,
            -selected.weighted_leakage_saving,
            selected.candidate.instance,
            selected.candidate.candidate_cell,
        )
    if context_selection_order == "signal_route_stable_context":
        return (
            signal_bterms,
            signal_sinks,
            signal_hpwl,
            bterms,
            sinks,
            hpwl,
            selected.candidate.area_delta_abs,
            selected.candidate.max_delta_ps,
            -selected.weighted_leakage_saving,
            selected.candidate.instance,
            selected.candidate.candidate_cell,
        )
    raise ValueError(f"Unsupported context selection order {context_selection_order!r}")


def _context_int(context: dict[str, Any], key: str) -> int | float:
    value = context.get(key)
    if value is None:
        return float("inf")
    return int(value)


def _context_optional_int(context: dict[str, Any], key: str) -> int | None:
    value = context.get(key)
    if value is None:
        return None
    return int(value)


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _env_default(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def _env_path(name: str) -> Path | None:
    value = os.environ.get(name)
    return None if value in (None, "") else Path(value)


def _env_optional_float(name: str) -> float | None:
    value = os.environ.get(name)
    return None if value in (None, "") else float(value)


def _env_optional_int(name: str) -> int | None:
    value = os.environ.get(name)
    return None if value in (None, "") else int(value)


def _env_bool(name: str, default: str = "0") -> bool:
    return _env_default(name, default) not in {"0", "false", "False"}


def _default_output_path(filename: str) -> Path:
    reports_dir = os.environ.get("REPORTS_DIR")
    if reports_dir:
        return Path(reports_dir) / filename
    return Path(filename)


def _flow_path(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    results_dir = os.environ.get("RESULTS_DIR")
    if results_dir:
        return Path(results_dir) / candidate
    return candidate


def _tcl_word(value: str | Path) -> str:
    text = str(value)
    return "{" + text.replace("\\", "\\\\").replace("}", "\\}") + "}"


def _run_tcl(design: Any, command: str) -> dict[str, Any]:
    start = time.perf_counter()
    try:
        result = design.evalTclString(command)
        return {"command": command, "ok": True, "result": "" if result is None else str(result), "elapsed_seconds": time.perf_counter() - start}
    except Exception as exc:
        return {"command": command, "ok": False, "error": str(exc), "elapsed_seconds": time.perf_counter() - start}


def _run_tcl_required(design: Any, command: str) -> str:
    result = design.evalTclString(command)
    return "" if result is None else str(result)


def _load_design(openroad: Any, *, odb: Path, sdc: Path, parasitics: str, propagated_clocks: bool) -> Any:
    tech = openroad.Tech()
    design = openroad.Design(tech)
    design._gpu_boyd_tech = tech
    scripts_dir = Path(os.environ["SCRIPTS_DIR"])
    platform_dir = Path(os.environ["PLATFORM_DIR"])

    _run_tcl_required(design, f"source {_tcl_word(scripts_dir / 'util.tcl')}")
    _run_tcl_required(design, f"source {_tcl_word(scripts_dir / 'report_metrics.tcl')}")
    _run_tcl_required(design, "source_env_var_if_exists PLATFORM_TCL")
    _run_tcl_required(design, f"source {_tcl_word(scripts_dir / 'read_liberty.tcl')}")
    _run_tcl_required(design, f"read_db {_tcl_word(odb.resolve())}")
    _run_tcl_required(design, f"read_sdc {_tcl_word(sdc.resolve())}")

    derate = platform_dir / "derate.tcl"
    if derate.exists():
        _run_tcl_required(design, f"source {_tcl_word(derate)}")
    layer_parasitics = os.environ.get("LAYER_PARASITICS_FILE")
    if layer_parasitics:
        _run_tcl_required(design, f"source {_tcl_word(layer_parasitics)}")
    else:
        _run_tcl_required(design, f"source {_tcl_word(platform_dir / 'setRC.tcl')}")
    if os.environ.get("LIB_MODEL") == "CCS":
        _run_tcl_required(design, "set_delay_calculator prima")

    if propagated_clocks:
        _run_tcl_required(design, "set_propagated_clock [all_clocks]")
    if parasitics != "none":
        _run_tcl_required(design, f"estimate_parasitics -{parasitics}")
    return design


def timing_summary(openroad: Any, design: Any) -> dict[str, Any]:
    timing = openroad.Timing(design)
    return {
        "setup_wns": float(timing.getWorstSlack(openroad.Timing.Max)),
        "setup_tns": float(timing.getTotalNegativeSlack(openroad.Timing.Max)),
        "hold_wns": float(timing.getWorstSlack(openroad.Timing.Min)),
        "hold_tns": float(timing.getTotalNegativeSlack(openroad.Timing.Min)),
        "endpoint_count": int(timing.getEndpointCount()),
    }


def report_checks_command(
    path: Path,
    *,
    endpoint_count: int,
    fields: str,
    path_delay: str = "max",
    group_path_count: int | None = None,
    sort_by_slack: bool = False,
) -> str:
    command = (
        "report_checks"
        f" -path_delay {path_delay}"
        " -format json"
        f" -fields {_tcl_word(fields)}"
        f" -endpoint_path_count {int(endpoint_count)}"
    )
    if group_path_count is not None:
        command += f" -group_path_count {int(group_path_count)}"
    if sort_by_slack:
        command += " -sort_by_slack"
    command += " -unique_paths_to_endpoint" f" > {_tcl_word(path.resolve())}"
    return command


def report_checks_json(
    design: Any,
    path: Path,
    *,
    endpoint_count: int,
    fields: str,
    path_delay: str = "max",
    group_path_count: int | None = None,
    sort_by_slack: bool = False,
) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    command = report_checks_command(
        path,
        endpoint_count=endpoint_count,
        fields=fields,
        path_delay=path_delay,
        group_path_count=group_path_count,
        sort_by_slack=sort_by_slack,
    )
    _run_tcl_required(design, command)
    report = load_report_checks(path)
    return {"path": str(path.resolve()), "command": command, "summary": summarize_checks(report)}


def master_site_name(master: Any) -> str | None:
    try:
        site = master.getSite()
    except Exception:
        return None
    if site is None:
        return None
    try:
        return str(site.getName())
    except Exception:
        return None


def apply_swaps(
    block: Any,
    selected: Iterable[SelectedCandidate],
    *,
    require_same_site: bool,
    require_no_wider: bool,
    context_by_index: dict[int, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    db = block.getDataBase()
    selected_items = list(selected)
    applied: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for selected_item in selected_items:
        candidate = selected_item.candidate
        inst = block.findInst(candidate.instance)
        if inst is None:
            skipped.append(_skip(candidate, "missing_instance"))
            continue
        current_master = inst.getMaster()
        if current_master is None:
            skipped.append(_skip(candidate, "missing_current_master"))
            continue
        current_name = str(current_master.getName())
        if current_name != candidate.current_cell:
            skipped.append(_skip(candidate, f"current_cell_mismatch:{current_name}"))
            continue
        next_master = db.findMaster(candidate.candidate_cell)
        if next_master is None:
            skipped.append(_skip(candidate, "missing_candidate_master"))
            continue
        if require_same_site and master_site_name(current_master) != master_site_name(next_master):
            skipped.append(_skip(candidate, "site_mismatch"))
            continue
        current_height = int(current_master.getHeight())
        next_height = int(next_master.getHeight())
        current_width = int(current_master.getWidth())
        next_width = int(next_master.getWidth())
        if next_height != current_height:
            skipped.append(_skip(candidate, "height_mismatch"))
            continue
        if require_no_wider and next_width > current_width:
            skipped.append(_skip(candidate, "wider_candidate"))
            continue
        ok = bool(inst.swapMaster(next_master))
        if not ok:
            skipped.append(_skip(candidate, "swapMaster_failed"))
            continue
        row = {
            "index": candidate.index,
            "instance": candidate.instance,
            "current_cell": candidate.current_cell,
            "candidate_cell": candidate.candidate_cell,
            "fraction": selected_item.fraction,
            "leakage_saving": candidate.leakage_saving,
            "max_delta_ps": candidate.max_delta_ps,
            "current_width_dbu": current_width,
            "candidate_width_dbu": next_width,
        }
        if context_by_index is not None:
            row["source_context"] = context_by_index.get(candidate.index)
        applied.append(row)
    return {
        "attempted_swaps": len(selected_items),
        "applied_swaps": len(applied),
        "skipped_swaps": len(skipped),
        "predicted_leakage_saved": float(sum(item["leakage_saving"] for item in applied)),
        "applied": applied,
        "skipped": skipped[:100],
    }


def evaluate_reload_prefix(
    openroad: Any,
    *,
    source_odb: Path,
    source_sdc: Path,
    tmp_odb: Path,
    selected: list[SelectedCandidate],
    pre_timing: dict[str, Any],
    gate: TimingGate,
    parasitics: str,
    propagated_clocks: bool,
    require_same_site: bool,
    require_no_wider: bool,
    require_check_placement: bool,
    require_all_swaps_applied: bool,
) -> dict[str, Any]:
    start = time.perf_counter()
    design = _load_design(
        openroad,
        odb=source_odb,
        sdc=source_sdc,
        parasitics=parasitics,
        propagated_clocks=propagated_clocks,
    )
    block = design.getBlock()
    if block is None:
        raise RuntimeError("No block found after reading source ODB")
    apply_summary = apply_swaps(
        block,
        selected,
        require_same_site=require_same_site,
        require_no_wider=require_no_wider,
    )
    tmp_odb.parent.mkdir(parents=True, exist_ok=True)
    design.writeDb(str(tmp_odb.resolve()))

    post_design = _load_design(
        openroad,
        odb=tmp_odb,
        sdc=source_sdc,
        parasitics=parasitics,
        propagated_clocks=propagated_clocks,
    )
    post_timing = timing_summary(openroad, post_design)
    gate_result = timing_gate_result(pre_timing, post_timing, gate)
    check_placement = _run_tcl(post_design, "check_placement -verbose") if require_check_placement else None

    reasons: list[str] = []
    if not gate_result["ok"]:
        reasons.append("timing_gate_failed")
    if require_check_placement and not (check_placement and check_placement["ok"]):
        reasons.append("check_placement_failed")
    if require_all_swaps_applied and apply_summary["applied_swaps"] != len(selected):
        reasons.append("not_all_swaps_applied")

    return {
        "count": len(selected),
        "ok": not reasons,
        "reasons": reasons,
        "apply": {
            "attempted_swaps": apply_summary["attempted_swaps"],
            "applied_swaps": apply_summary["applied_swaps"],
            "skipped_swaps": apply_summary["skipped_swaps"],
            "predicted_leakage_saved": apply_summary["predicted_leakage_saved"],
            "skipped": apply_summary["skipped"],
        },
        "post_timing": post_timing,
        "timing_gate": gate_result,
        "check_placement": check_placement,
        "elapsed_seconds": time.perf_counter() - start,
    }


def _skip(candidate: RecoverCandidate, reason: str) -> dict[str, Any]:
    return {
        "index": candidate.index,
        "instance": candidate.instance,
        "current_cell": candidate.current_cell,
        "candidate_cell": candidate.candidate_cell,
        "reason": reason,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Apply and reload-validate M3 RSZ recover-power candidate swaps.")
    parser.add_argument("--odb", default=_env_default("GPU_BOYD_RSZ_ODB", "4_cts.odb"))
    parser.add_argument("--sdc", default=_env_default("GPU_BOYD_RSZ_SDC", "4_cts.sdc"))
    parser.add_argument("--candidates", type=Path, default=_env_path("GPU_BOYD_RSZ_CANDIDATES"))
    parser.add_argument("--solution", type=Path, default=_env_path("GPU_BOYD_RSZ_SOLUTION"))
    parser.add_argument("--dual-certificate", type=Path, default=_env_path("GPU_BOYD_RSZ_DUAL_CERTIFICATE"))
    parser.add_argument(
        "--snap-gate-summary",
        type=Path,
        default=_env_path("GPU_BOYD_RSZ_SNAP_GATE_SUMMARY"),
        help=(
            "Opt-in conic snap-frontier summary gate. When set, apply refuses to mutate the ODB "
            "unless the matching summary row has at least --snap-gate-min-candidates at "
            "--snap-gate-min-fraction."
        ),
    )
    parser.add_argument(
        "--snap-gate-label",
        default=_env_default("GPU_BOYD_RSZ_SNAP_GATE_LABEL", ""),
        help="Label to select from --snap-gate-summary; required when platform/design rows are ambiguous.",
    )
    parser.add_argument(
        "--snap-gate-min-fraction",
        type=float,
        default=float(_env_default("GPU_BOYD_RSZ_SNAP_GATE_MIN_FRACTION", "0.999")),
    )
    parser.add_argument(
        "--snap-gate-min-candidates",
        type=int,
        default=int(_env_default("GPU_BOYD_RSZ_SNAP_GATE_MIN_CANDIDATES", "1")),
    )
    parser.add_argument("--out-odb", type=Path, default=_env_path("GPU_BOYD_RSZ_OUT_ODB"))
    parser.add_argument(
        "--report",
        type=Path,
        default=Path(_env_default("GPU_BOYD_RSZ_APPLY_REPORT", str(_default_output_path("gpu_boyd_rsz_apply.json")))),
    )
    parser.add_argument(
        "--pre-report-checks-out",
        type=Path,
        default=Path(_env_default("GPU_BOYD_RSZ_PRE_REPORT_CHECKS_OUT", str(_default_output_path("gpu_boyd_rsz_apply_pre_checks.json")))),
    )
    parser.add_argument(
        "--post-report-checks-out",
        type=Path,
        default=Path(_env_default("GPU_BOYD_RSZ_POST_REPORT_CHECKS_OUT", str(_default_output_path("gpu_boyd_rsz_apply_post_checks.json")))),
    )
    parser.add_argument("--min-fraction", type=float, default=float(_env_default("GPU_BOYD_RSZ_MIN_FRACTION", "0.999")))
    parser.add_argument("--max-swaps", type=int, default=int(_env_default("GPU_BOYD_RSZ_MAX_SWAPS", "1")))
    parser.add_argument(
        "--selection-mode",
        choices=["threshold", "ranked_frontier"],
        default=_env_default("GPU_BOYD_RSZ_SELECTION_MODE", "threshold"),
        help=(
            "Candidate fraction policy. threshold keeps candidates with fraction >= --min-fraction; "
            "ranked_frontier keeps positive finite fractions and uses the selection/context/STA filters to snap them."
        ),
    )
    parser.add_argument(
        "--min-candidate-area-ratio",
        type=float,
        default=float(_env_default("GPU_BOYD_RSZ_MIN_CANDIDATE_AREA_RATIO", "0.0")),
        help="Opt-in route-stability filter. Values near 1.0 keep only area/width-stable swaps.",
    )
    parser.add_argument(
        "--selection-order",
        choices=[
            "weighted_leakage",
            "min_delay",
            "leakage_per_ps",
            "area_stable_min_delay",
            "min_timing_price_debt",
            "dual_net_benefit",
            "dual_benefit_ratio",
        ],
        default=_env_default("GPU_BOYD_RSZ_SELECTION_ORDER", "weighted_leakage"),
    )
    max_candidate_delay_delta_default = _env_default("GPU_BOYD_RSZ_MAX_CANDIDATE_DELAY_DELTA_PS", "")
    parser.add_argument(
        "--max-candidate-delay-delta-ps",
        type=float,
        default=None if max_candidate_delay_delta_default == "" else float(max_candidate_delay_delta_default),
        help="Opt-in setup-risk filter: drop candidates whose modeled worst arc delay delta exceeds this ps threshold.",
    )
    max_timing_price_debt_default = _env_default("GPU_BOYD_RSZ_MAX_TIMING_PRICE_DEBT", "")
    parser.add_argument(
        "--max-timing-price-debt",
        type=float,
        default=None if max_timing_price_debt_default == "" else float(max_timing_price_debt_default),
        help="Opt-in GP-dual filter: drop candidates whose timing-price debt exceeds this leakage-unit threshold.",
    )
    parser.add_argument(
        "--include-instance-regex",
        default=_env_default("GPU_BOYD_RSZ_INCLUDE_INSTANCE_REGEX", ""),
        help="Opt-in diagnostic filter: keep only candidate instances whose names match this Python regex.",
    )
    parser.add_argument(
        "--exclude-instance-regex",
        default=_env_default("GPU_BOYD_RSZ_EXCLUDE_INSTANCE_REGEX", ""),
        help="Opt-in diagnostic filter: drop candidate instances whose names match this Python regex.",
    )
    parser.add_argument(
        "--include-current-cell-regex",
        default=_env_default("GPU_BOYD_RSZ_INCLUDE_CURRENT_CELL_REGEX", ""),
        help="Opt-in diagnostic filter: keep only candidates whose current cell names match this Python regex.",
    )
    parser.add_argument(
        "--exclude-current-cell-regex",
        default=_env_default("GPU_BOYD_RSZ_EXCLUDE_CURRENT_CELL_REGEX", ""),
        help="Opt-in diagnostic filter: drop candidates whose current cell names match this Python regex.",
    )
    parser.add_argument(
        "--include-candidate-cell-regex",
        default=_env_default("GPU_BOYD_RSZ_INCLUDE_CANDIDATE_CELL_REGEX", ""),
        help="Opt-in diagnostic filter: keep only candidates whose replacement cell names match this Python regex.",
    )
    parser.add_argument(
        "--exclude-candidate-cell-regex",
        default=_env_default("GPU_BOYD_RSZ_EXCLUDE_CANDIDATE_CELL_REGEX", ""),
        help="Opt-in diagnostic filter: drop candidates whose replacement cell names match this Python regex.",
    )
    max_output_net_sinks_default = _env_default("GPU_BOYD_RSZ_MAX_OUTPUT_NET_SINKS", "")
    parser.add_argument(
        "--max-output-net-sinks",
        type=int,
        default=None if max_output_net_sinks_default == "" else int(max_output_net_sinks_default),
        help="Opt-in route-risk filter: drop candidates whose driven output net has more input sinks than this.",
    )
    max_output_net_bterms_default = _env_default("GPU_BOYD_RSZ_MAX_OUTPUT_NET_BTERMS", "")
    parser.add_argument(
        "--max-output-net-bterms",
        type=int,
        default=None if max_output_net_bterms_default == "" else int(max_output_net_bterms_default),
        help="Opt-in boundary-net filter: drop candidates whose driven output net has more block terminals than this.",
    )
    max_output_net_hpwl_default = _env_default("GPU_BOYD_RSZ_MAX_OUTPUT_NET_HPWL_DBU", "")
    parser.add_argument(
        "--max-output-net-hpwl-dbu",
        type=int,
        default=None if max_output_net_hpwl_default == "" else int(max_output_net_hpwl_default),
        help="Opt-in route-risk filter: drop candidates whose driven output-net HPWL proxy exceeds this DBU threshold.",
    )
    max_output_net_span_x_default = _env_default("GPU_BOYD_RSZ_MAX_OUTPUT_NET_SPAN_X_DBU", "")
    parser.add_argument(
        "--max-output-net-span-x-dbu",
        type=int,
        default=None if max_output_net_span_x_default == "" else int(max_output_net_span_x_default),
        help="Opt-in route-risk filter: drop candidates whose driven output-net X-span proxy exceeds this DBU threshold.",
    )
    max_output_net_span_y_default = _env_default("GPU_BOYD_RSZ_MAX_OUTPUT_NET_SPAN_Y_DBU", "")
    parser.add_argument(
        "--max-output-net-span-y-dbu",
        type=int,
        default=None if max_output_net_span_y_default == "" else int(max_output_net_span_y_default),
        help="Opt-in route-risk filter: drop candidates whose driven output-net Y-span proxy exceeds this DBU threshold.",
    )
    max_signal_net_sinks_default = _env_default("GPU_BOYD_RSZ_MAX_SIGNAL_NET_SINKS", "")
    parser.add_argument(
        "--max-signal-net-sinks",
        type=int,
        default=None if max_signal_net_sinks_default == "" else int(max_signal_net_sinks_default),
        help="Opt-in route-risk filter: drop candidates whose connected signal-net sink proxy exceeds this.",
    )
    max_signal_net_bterms_default = _env_default("GPU_BOYD_RSZ_MAX_SIGNAL_NET_BTERMS", "")
    parser.add_argument(
        "--max-signal-net-bterms",
        type=int,
        default=None if max_signal_net_bterms_default == "" else int(max_signal_net_bterms_default),
        help="Opt-in boundary-net filter: drop candidates whose connected signal-net block-terminal proxy exceeds this.",
    )
    max_signal_net_hpwl_default = _env_default("GPU_BOYD_RSZ_MAX_SIGNAL_NET_HPWL_DBU", "")
    parser.add_argument(
        "--max-signal-net-hpwl-dbu",
        type=int,
        default=None if max_signal_net_hpwl_default == "" else int(max_signal_net_hpwl_default),
        help="Opt-in route-risk filter: drop candidates whose connected signal-net HPWL proxy exceeds this DBU threshold.",
    )
    max_signal_net_span_x_default = _env_default("GPU_BOYD_RSZ_MAX_SIGNAL_NET_SPAN_X_DBU", "")
    parser.add_argument(
        "--max-signal-net-span-x-dbu",
        type=int,
        default=None if max_signal_net_span_x_default == "" else int(max_signal_net_span_x_default),
        help="Opt-in route-risk filter: drop candidates whose connected signal-net X-span proxy exceeds this DBU threshold.",
    )
    max_signal_net_span_y_default = _env_default("GPU_BOYD_RSZ_MAX_SIGNAL_NET_SPAN_Y_DBU", "")
    parser.add_argument(
        "--max-signal-net-span-y-dbu",
        type=int,
        default=None if max_signal_net_span_y_default == "" else int(max_signal_net_span_y_default),
        help="Opt-in route-risk filter: drop candidates whose connected signal-net Y-span proxy exceeds this DBU threshold.",
    )
    max_output_net_sinks_sum_default = _env_default("GPU_BOYD_RSZ_MAX_OUTPUT_NET_SINKS_SUM", "")
    parser.add_argument(
        "--max-output-net-sinks-sum",
        type=int,
        default=None if max_output_net_sinks_sum_default == "" else int(max_output_net_sinks_sum_default),
        help="Opt-in cumulative route-risk budget: keep ordered candidates while the sum of driven output-net sink-count proxies stays under this cap.",
    )
    max_output_net_bterms_sum_default = _env_default("GPU_BOYD_RSZ_MAX_OUTPUT_NET_BTERMS_SUM", "")
    parser.add_argument(
        "--max-output-net-bterms-sum",
        type=int,
        default=None if max_output_net_bterms_sum_default == "" else int(max_output_net_bterms_sum_default),
        help="Opt-in cumulative route-risk budget: keep ordered candidates while the sum of driven output-net block-terminal proxies stays under this cap.",
    )
    max_output_net_hpwl_sum_default = _env_default("GPU_BOYD_RSZ_MAX_OUTPUT_NET_HPWL_SUM_DBU", "")
    parser.add_argument(
        "--max-output-net-hpwl-sum-dbu",
        type=int,
        default=None if max_output_net_hpwl_sum_default == "" else int(max_output_net_hpwl_sum_default),
        help="Opt-in cumulative route-risk budget: keep ordered candidates while the sum of driven output-net HPWL proxies stays under this DBU cap.",
    )
    max_output_net_span_x_sum_default = _env_default("GPU_BOYD_RSZ_MAX_OUTPUT_NET_SPAN_X_SUM_DBU", "")
    parser.add_argument(
        "--max-output-net-span-x-sum-dbu",
        type=int,
        default=None if max_output_net_span_x_sum_default == "" else int(max_output_net_span_x_sum_default),
        help="Opt-in cumulative route-risk budget: keep candidates while the sum of driven output-net X-span proxies stays under this DBU cap.",
    )
    max_output_net_span_y_sum_default = _env_default("GPU_BOYD_RSZ_MAX_OUTPUT_NET_SPAN_Y_SUM_DBU", "")
    parser.add_argument(
        "--max-output-net-span-y-sum-dbu",
        type=int,
        default=None if max_output_net_span_y_sum_default == "" else int(max_output_net_span_y_sum_default),
        help="Opt-in cumulative route-risk budget: keep candidates while the sum of driven output-net Y-span proxies stays under this DBU cap.",
    )
    max_signal_net_sinks_sum_default = _env_default("GPU_BOYD_RSZ_MAX_SIGNAL_NET_SINKS_SUM", "")
    parser.add_argument(
        "--max-signal-net-sinks-sum",
        type=int,
        default=None if max_signal_net_sinks_sum_default == "" else int(max_signal_net_sinks_sum_default),
        help="Opt-in cumulative route-risk budget: keep candidates while the sum of connected signal-net sink proxies stays under this cap.",
    )
    max_signal_net_bterms_sum_default = _env_default("GPU_BOYD_RSZ_MAX_SIGNAL_NET_BTERMS_SUM", "")
    parser.add_argument(
        "--max-signal-net-bterms-sum",
        type=int,
        default=None if max_signal_net_bterms_sum_default == "" else int(max_signal_net_bterms_sum_default),
        help="Opt-in cumulative route-risk budget: keep candidates while the sum of connected signal-net block-terminal proxies stays under this cap.",
    )
    max_signal_net_hpwl_sum_default = _env_default("GPU_BOYD_RSZ_MAX_SIGNAL_NET_HPWL_SUM_DBU", "")
    parser.add_argument(
        "--max-signal-net-hpwl-sum-dbu",
        type=int,
        default=None if max_signal_net_hpwl_sum_default == "" else int(max_signal_net_hpwl_sum_default),
        help="Opt-in cumulative route-risk budget: keep candidates while the sum of connected signal-net HPWL proxies stays under this DBU cap.",
    )
    max_signal_net_span_x_sum_default = _env_default("GPU_BOYD_RSZ_MAX_SIGNAL_NET_SPAN_X_SUM_DBU", "")
    parser.add_argument(
        "--max-signal-net-span-x-sum-dbu",
        type=int,
        default=None if max_signal_net_span_x_sum_default == "" else int(max_signal_net_span_x_sum_default),
        help="Opt-in cumulative route-risk budget: keep candidates while the sum of connected signal-net X-span proxies stays under this DBU cap.",
    )
    max_signal_net_span_y_sum_default = _env_default("GPU_BOYD_RSZ_MAX_SIGNAL_NET_SPAN_Y_SUM_DBU", "")
    parser.add_argument(
        "--max-signal-net-span-y-sum-dbu",
        type=int,
        default=None if max_signal_net_span_y_sum_default == "" else int(max_signal_net_span_y_sum_default),
        help="Opt-in cumulative route-risk budget: keep candidates while the sum of connected signal-net Y-span proxies stays under this DBU cap.",
    )
    parser.add_argument(
        "--context-selection-order",
        choices=[
            "none",
            "min_output_net_hpwl",
            "route_stable_context",
            "route_local_context",
            "signal_route_stable_context",
        ],
        default=_env_default("GPU_BOYD_RSZ_CONTEXT_SELECTION_ORDER", "none"),
        help="Opt-in source-ODB context ordering applied after context filters and before max-swaps.",
    )
    parser.add_argument(
        "--context-budget-mode",
        choices=["prefix", "leakage_optimal"],
        default=_env_default("GPU_BOYD_RSZ_CONTEXT_BUDGET_MODE", "prefix"),
        help=(
            "Opt-in route-budget selection mode. prefix preserves the ordered greedy prefix; "
            "leakage_optimal chooses the leakage-best snapped subset under the enabled context budgets."
        ),
    )
    parser.add_argument("--endpoint-count", type=int, default=int(_env_default("GPU_BOYD_RSZ_ENDPOINT_COUNT", "50")))
    parser.add_argument(
        "--report-check-group-path-count",
        type=int,
        default=_env_optional_int("GPU_BOYD_RSZ_REPORT_CHECK_GROUP_PATH_COUNT"),
        help="Opt-in report_checks breadth control; unset preserves OpenSTA's default group path count.",
    )
    parser.add_argument(
        "--report-check-sort-by-slack",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("GPU_BOYD_RSZ_REPORT_CHECK_SORT_BY_SLACK", "0"),
        help="Opt-in report_checks -sort_by_slack for broad diagnostic path dumps.",
    )
    parser.add_argument("--fields", default=_env_default("GPU_BOYD_RSZ_FIELDS", "slew cap input_pins net fanout"))
    parser.add_argument(
        "--parasitics",
        choices=["none", "placement", "global_routing"],
        default=_env_default("GPU_BOYD_RSZ_PARASITICS", "placement"),
    )
    parser.add_argument(
        "--propagated-clocks",
        action=argparse.BooleanOptionalAction,
        default=_env_default("GPU_BOYD_RSZ_PROPAGATED_CLOCKS", "1") not in {"0", "false", "False"},
    )
    parser.add_argument("--allow-wider", action="store_true")
    parser.add_argument("--allow-site-mismatch", action="store_true")
    parser.add_argument(
        "--allow-no-swaps",
        action="store_true",
        default=_env_bool("GPU_BOYD_RSZ_ALLOW_NO_SWAPS", "0"),
        help="Allow a validation report to be emitted when filtering leaves zero final swaps.",
    )
    parser.add_argument(
        "--sta-prefix-search",
        choices=["none", "linear", "binary"],
        default=_env_default("GPU_BOYD_RSZ_STA_PREFIX_SEARCH", "none"),
        help="Opt-in full-reload STA gate for finding the largest safe prefix of the selected swap order.",
    )
    parser.add_argument(
        "--setup-wns-min-delta-ps",
        type=float,
        default=float(_env_default("GPU_BOYD_RSZ_SETUP_WNS_MIN_DELTA_PS", "-0.001")),
    )
    parser.add_argument(
        "--setup-tns-min-delta-ps",
        type=float,
        default=float(_env_default("GPU_BOYD_RSZ_SETUP_TNS_MIN_DELTA_PS", "-0.001")),
    )
    parser.add_argument(
        "--hold-wns-min-delta-ps",
        type=float,
        default=float(_env_default("GPU_BOYD_RSZ_HOLD_WNS_MIN_DELTA_PS", "-5.0")),
    )
    parser.add_argument(
        "--hold-tns-min-delta-ps",
        type=float,
        default=float(_env_default("GPU_BOYD_RSZ_HOLD_TNS_MIN_DELTA_PS", "-0.001")),
    )
    parser.add_argument(
        "--post-setup-wns-min-ps",
        type=float,
        default=_env_optional_float("GPU_BOYD_RSZ_POST_SETUP_WNS_MIN_PS"),
        help="Opt-in absolute post-reload setup WNS gate in ps, applied during prefix search.",
    )
    parser.add_argument(
        "--post-setup-tns-min-ps",
        type=float,
        default=_env_optional_float("GPU_BOYD_RSZ_POST_SETUP_TNS_MIN_PS"),
        help="Opt-in absolute post-reload setup TNS gate in ps, applied during prefix search.",
    )
    parser.add_argument(
        "--post-hold-wns-min-ps",
        type=float,
        default=_env_optional_float("GPU_BOYD_RSZ_POST_HOLD_WNS_MIN_PS"),
        help="Opt-in absolute post-reload hold WNS gate in ps, applied during prefix search.",
    )
    parser.add_argument(
        "--post-hold-tns-min-ps",
        type=float,
        default=_env_optional_float("GPU_BOYD_RSZ_POST_HOLD_TNS_MIN_PS"),
        help="Opt-in absolute post-reload hold TNS gate in ps, applied during prefix search.",
    )
    parser.add_argument(
        "--no-prefix-check-placement",
        action="store_true",
        help="Skip check_placement during STA prefix-search evaluations.",
    )
    parser.add_argument(
        "--allow-prefix-skips",
        action="store_true",
        help="Allow a prefix-search evaluation to pass even if some selected swaps were skipped.",
    )
    parser.add_argument(
        "--sta-candidate-audit",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("GPU_BOYD_RSZ_STA_CANDIDATE_AUDIT", "0"),
        help="Opt-in full-reload single-swap STA audit for the selected candidate-audit scope.",
    )
    parser.add_argument(
        "--sta-candidate-audit-scope",
        choices=["final", "initial", "context", "pre_context"],
        default=_env_default("GPU_BOYD_RSZ_STA_CANDIDATE_AUDIT_SCOPE", "final"),
        help=(
            "Candidate set audited when --sta-candidate-audit is enabled: final is after prefix search, "
            "initial is before prefix search, context is after context filters/order before max-swaps, "
            "and pre_context is before context filters."
        ),
    )
    parser.add_argument(
        "--sta-candidate-audit-max-count",
        type=int,
        default=_env_optional_int("GPU_BOYD_RSZ_STA_CANDIDATE_AUDIT_MAX_COUNT"),
        help="Optional cap for broad STA candidate audits; unset audits the whole selected scope.",
    )
    parser.add_argument(
        "--sta-candidate-audit-prefixes",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("GPU_BOYD_RSZ_STA_CANDIDATE_AUDIT_PREFIXES", "0"),
        help="Also run cumulative prefix reload-STA audits over the selected candidate-audit scope.",
    )
    parser.add_argument(
        "--sta-candidate-filter",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("GPU_BOYD_RSZ_STA_CANDIDATE_FILTER", "0"),
        help=(
            "Opt-in safety gate: run single-swap reload-STA checks over the initially selected "
            "candidates and keep only swaps whose individual timing/check_placement evaluation passes."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.candidates is None:
        raise SystemExit("--candidates or GPU_BOYD_RSZ_CANDIDATES is required")
    if args.solution is None:
        raise SystemExit("--solution or GPU_BOYD_RSZ_SOLUTION is required")
    if args.out_odb is None:
        raise SystemExit("--out-odb or GPU_BOYD_RSZ_OUT_ODB is required")

    start = time.perf_counter()
    source_odb = _flow_path(args.odb)
    source_sdc = _flow_path(args.sdc)

    candidate_payload, candidates = load_candidates(args.candidates)
    dual_certificate_summary: dict[str, Any] | None = None
    if args.dual_certificate is not None:
        debts_by_index = load_timing_price_debts(args.dual_certificate)
        candidates = attach_timing_price_debts(candidates, debts_by_index)
        dual_certificate_summary = {
            "path": str(args.dual_certificate.resolve()),
            "candidate_debt_count": len(debts_by_index),
            "attached_candidate_count": sum(
                1 for candidate in candidates if candidate.timing_price_debt_leakage_units is not None
            ),
        }
    x = load_solution_x(args.solution)
    source_design = candidate_payload.get("source_operating_points") or candidate_payload.get("source_design") or {}
    snap_frontier_gate: dict[str, Any] = {"enabled": False}
    if args.snap_gate_summary is not None:
        snap_frontier_gate = evaluate_snap_frontier_gate(
            args.snap_gate_summary,
            label=args.snap_gate_label or None,
            platform=source_design.get("platform"),
            design=source_design.get("design_nickname") or source_design.get("design_name"),
            min_fraction=args.snap_gate_min_fraction,
            min_candidates=args.snap_gate_min_candidates,
        )
        if not snap_frontier_gate["ok"]:
            raise RuntimeError(
                "RSZ conic snap-frontier gate failed: "
                f"{snap_frontier_gate['reason']} "
                f"(summary={snap_frontier_gate['summary_path']}, "
                f"label={snap_frontier_gate.get('requested_label') or snap_frontier_gate.get('row_label')}, "
                f"min_fraction={snap_frontier_gate['min_fraction']}, "
                f"min_candidates={snap_frontier_gate['min_candidates']})"
            )
    include_instance_regex = re.compile(args.include_instance_regex) if args.include_instance_regex else None
    exclude_instance_regex = re.compile(args.exclude_instance_regex) if args.exclude_instance_regex else None
    include_current_cell_regex = (
        re.compile(args.include_current_cell_regex) if args.include_current_cell_regex else None
    )
    exclude_current_cell_regex = (
        re.compile(args.exclude_current_cell_regex) if args.exclude_current_cell_regex else None
    )
    include_candidate_cell_regex = (
        re.compile(args.include_candidate_cell_regex) if args.include_candidate_cell_regex else None
    )
    exclude_candidate_cell_regex = (
        re.compile(args.exclude_candidate_cell_regex) if args.exclude_candidate_cell_regex else None
    )

    import openroad

    pre_context_selected = select_candidates(
        candidates,
        x,
        min_fraction=args.min_fraction,
        max_swaps=None,
        min_candidate_area_ratio=args.min_candidate_area_ratio,
        max_candidate_delay_delta_ps=args.max_candidate_delay_delta_ps,
        max_timing_price_debt=args.max_timing_price_debt,
        selection_order=args.selection_order,
        selection_mode=args.selection_mode,
        include_instance_regex=include_instance_regex,
        exclude_instance_regex=exclude_instance_regex,
        include_current_cell_regex=include_current_cell_regex,
        exclude_current_cell_regex=exclude_current_cell_regex,
        include_candidate_cell_regex=include_candidate_cell_regex,
        exclude_candidate_cell_regex=exclude_candidate_cell_regex,
    )

    pre_design = _load_design(
        openroad,
        odb=source_odb,
        sdc=source_sdc,
        parasitics=args.parasitics,
        propagated_clocks=args.propagated_clocks,
    )
    block = pre_design.getBlock()
    if block is None:
        raise RuntimeError("No block found after reading source ODB")
    context_by_index = collect_candidate_contexts(block, pre_context_selected)
    context_selected = filter_selected_by_context(
        pre_context_selected,
        context_by_index,
        max_output_net_sinks=args.max_output_net_sinks,
        max_output_net_bterms=args.max_output_net_bterms,
        max_output_net_hpwl_dbu=args.max_output_net_hpwl_dbu,
        max_output_net_span_x_dbu=args.max_output_net_span_x_dbu,
        max_output_net_span_y_dbu=args.max_output_net_span_y_dbu,
        max_signal_net_sinks=args.max_signal_net_sinks,
        max_signal_net_bterms=args.max_signal_net_bterms,
        max_signal_net_hpwl_dbu=args.max_signal_net_hpwl_dbu,
        max_signal_net_span_x_dbu=args.max_signal_net_span_x_dbu,
        max_signal_net_span_y_dbu=args.max_signal_net_span_y_dbu,
    )
    ordered_context_selected = sort_selected_by_context(
        context_selected,
        context_by_index,
        context_selection_order=args.context_selection_order,
    )
    budgeted_context_selected, context_budget = limit_selected_by_context_budgets(
        ordered_context_selected,
        context_by_index,
        max_output_net_sinks_sum=args.max_output_net_sinks_sum,
        max_output_net_bterms_sum=args.max_output_net_bterms_sum,
        max_output_net_hpwl_sum_dbu=args.max_output_net_hpwl_sum_dbu,
        max_output_net_span_x_sum_dbu=args.max_output_net_span_x_sum_dbu,
        max_output_net_span_y_sum_dbu=args.max_output_net_span_y_sum_dbu,
        max_signal_net_sinks_sum=args.max_signal_net_sinks_sum,
        max_signal_net_bterms_sum=args.max_signal_net_bterms_sum,
        max_signal_net_hpwl_sum_dbu=args.max_signal_net_hpwl_sum_dbu,
        max_signal_net_span_x_sum_dbu=args.max_signal_net_span_x_sum_dbu,
        max_signal_net_span_y_sum_dbu=args.max_signal_net_span_y_sum_dbu,
        budget_mode=args.context_budget_mode,
    )
    initial_selected = (
        budgeted_context_selected[: max(0, args.max_swaps)]
        if args.max_swaps is not None
        else budgeted_context_selected
    )
    selected = list(initial_selected)
    initial_selected_payload = selected_payload(initial_selected, context_by_index)
    pre_timing = timing_summary(openroad, pre_design)
    pre_checks = report_checks_json(
        pre_design,
        args.pre_report_checks_out,
        endpoint_count=args.endpoint_count,
        fields=args.fields,
        path_delay="max",
        group_path_count=args.report_check_group_path_count,
        sort_by_slack=args.report_check_sort_by_slack,
    )
    gate = TimingGate(
        setup_wns_min_delta_ps=args.setup_wns_min_delta_ps,
        setup_tns_min_delta_ps=args.setup_tns_min_delta_ps,
        hold_wns_min_delta_ps=args.hold_wns_min_delta_ps,
        hold_tns_min_delta_ps=args.hold_tns_min_delta_ps,
        post_setup_wns_min_ps=args.post_setup_wns_min_ps,
        post_setup_tns_min_ps=args.post_setup_tns_min_ps,
        post_hold_wns_min_ps=args.post_hold_wns_min_ps,
        post_hold_tns_min_ps=args.post_hold_tns_min_ps,
    )
    candidate_sta_filter: dict[str, Any] = {
        "enabled": bool(args.sta_candidate_filter),
        "mode": "single_swap_reload_filter",
        "input_count": 0,
        "kept_count": 0,
        "rejected_count": 0,
        "rejected_reason_counts": {},
        "rows": [],
        "rejected": [],
    }
    if args.sta_candidate_filter and selected:
        args.out_odb.parent.mkdir(parents=True, exist_ok=True)
        filter_rows: list[dict[str, Any]] = []
        with tempfile.TemporaryDirectory(prefix="rsz_candidate_filter_", dir=str(args.out_odb.parent)) as tmp_dir:
            tmp_dir_path = Path(tmp_dir)
            for ordinal, selected_item in enumerate(selected, start=1):
                safe_instance = re.sub(r"[^A-Za-z0-9_.-]+", "_", selected_item.candidate.instance)
                evaluation = evaluate_reload_prefix(
                    openroad,
                    source_odb=source_odb,
                    source_sdc=source_sdc,
                    tmp_odb=tmp_dir_path / f"candidate_filter_{ordinal}_{safe_instance}.odb",
                    selected=[selected_item],
                    pre_timing=pre_timing,
                    gate=gate,
                    parasitics=args.parasitics,
                    propagated_clocks=args.propagated_clocks,
                    require_same_site=not args.allow_site_mismatch,
                    require_no_wider=not args.allow_wider,
                    require_check_placement=not args.no_prefix_check_placement,
                    require_all_swaps_applied=not args.allow_prefix_skips,
                )
                filter_rows.append(
                    sta_candidate_audit_row(
                        selected_item,
                        evaluation,
                        context_by_index.get(selected_item.candidate.index),
                    )
                )
        selected, filter_summary = filter_selected_by_sta_candidate_audit(selected, filter_rows)
        candidate_sta_filter.update(filter_summary)
        candidate_sta_filter["rows"] = filter_rows
    elif args.sta_candidate_filter:
        candidate_sta_filter.update(
            {
                "input_count": 0,
                "kept_count": 0,
                "rejected_count": 0,
            }
        )
    prefix_search: dict[str, Any] = {
        "mode": args.sta_prefix_search,
        "requested_count": len(selected),
        "accepted_prefix_count": len(selected),
        "evaluations": [],
        "gate": {
            "setup_wns_min_delta_ps": gate.setup_wns_min_delta_ps,
            "setup_tns_min_delta_ps": gate.setup_tns_min_delta_ps,
            "hold_wns_min_delta_ps": gate.hold_wns_min_delta_ps,
            "hold_tns_min_delta_ps": gate.hold_tns_min_delta_ps,
            "post_setup_wns_min_ps": gate.post_setup_wns_min_ps,
            "post_setup_tns_min_ps": gate.post_setup_tns_min_ps,
            "post_hold_wns_min_ps": gate.post_hold_wns_min_ps,
            "post_hold_tns_min_ps": gate.post_hold_tns_min_ps,
            "require_check_placement": not args.no_prefix_check_placement,
            "require_all_swaps_applied": not args.allow_prefix_skips,
        },
    }
    if args.sta_prefix_search != "none" and selected:
        args.out_odb.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="rsz_prefix_", dir=str(args.out_odb.parent)) as tmp_dir:
            tmp_dir_path = Path(tmp_dir)

            def evaluate_count(count: int) -> dict[str, Any]:
                return evaluate_reload_prefix(
                    openroad,
                    source_odb=source_odb,
                    source_sdc=source_sdc,
                    tmp_odb=tmp_dir_path / f"prefix_{count}.odb",
                    selected=selected[:count],
                    pre_timing=pre_timing,
                    gate=gate,
                    parasitics=args.parasitics,
                    propagated_clocks=args.propagated_clocks,
                    require_same_site=not args.allow_site_mismatch,
                    require_no_wider=not args.allow_wider,
                    require_check_placement=not args.no_prefix_check_placement,
                    require_all_swaps_applied=not args.allow_prefix_skips,
                )

            accepted_prefix_count, evaluations = find_largest_clean_prefix(
                len(selected),
                args.sta_prefix_search,
                evaluate_count,
            )
        prefix_search["accepted_prefix_count"] = accepted_prefix_count
        prefix_search["evaluations"] = evaluations
        selected = selected[:accepted_prefix_count]
    final_selected_payload = selected_payload(selected, context_by_index)

    candidate_sta_audit: dict[str, Any] = {
        "enabled": bool(args.sta_candidate_audit),
        "mode": "single_swap_reload",
        "scope": args.sta_candidate_audit_scope,
        "max_count": args.sta_candidate_audit_max_count,
        "prefixes_enabled": bool(args.sta_candidate_audit_prefixes),
        "requested_count": 0,
        "count": 0,
        "rows": [],
        "prefix_count": 0,
        "prefix_rows": [],
    }
    audit_subjects: list[SelectedCandidate] = []
    if args.sta_candidate_audit:
        audit_subjects, audit_requested_count = select_sta_candidate_audit_subjects(
            args.sta_candidate_audit_scope,
            pre_context_selected=pre_context_selected,
            context_selected=context_selected,
            ordered_context_selected=budgeted_context_selected,
            initial_selected=initial_selected,
            final_selected=selected,
            max_count=args.sta_candidate_audit_max_count,
        )
        candidate_sta_audit["requested_count"] = audit_requested_count
    if args.sta_candidate_audit and audit_subjects:
        args.out_odb.parent.mkdir(parents=True, exist_ok=True)
        audit_rows: list[dict[str, Any]] = []
        prefix_rows: list[dict[str, Any]] = []
        with tempfile.TemporaryDirectory(prefix="rsz_candidate_audit_", dir=str(args.out_odb.parent)) as tmp_dir:
            tmp_dir_path = Path(tmp_dir)
            for ordinal, selected_item in enumerate(audit_subjects, start=1):
                safe_instance = re.sub(r"[^A-Za-z0-9_.-]+", "_", selected_item.candidate.instance)
                evaluation = evaluate_reload_prefix(
                    openroad,
                    source_odb=source_odb,
                    source_sdc=source_sdc,
                    tmp_odb=tmp_dir_path / f"candidate_{ordinal}_{safe_instance}.odb",
                    selected=[selected_item],
                    pre_timing=pre_timing,
                    gate=gate,
                    parasitics=args.parasitics,
                    propagated_clocks=args.propagated_clocks,
                    require_same_site=not args.allow_site_mismatch,
                    require_no_wider=not args.allow_wider,
                    require_check_placement=not args.no_prefix_check_placement,
                    require_all_swaps_applied=not args.allow_prefix_skips,
                )
                audit_rows.append(
                    sta_candidate_audit_row(
                        selected_item,
                        evaluation,
                        context_by_index.get(selected_item.candidate.index),
                    )
                )
            if args.sta_candidate_audit_prefixes:
                for count in range(1, len(audit_subjects) + 1):
                    evaluation = evaluate_reload_prefix(
                        openroad,
                        source_odb=source_odb,
                        source_sdc=source_sdc,
                        tmp_odb=tmp_dir_path / f"candidate_prefix_{count}.odb",
                        selected=audit_subjects[:count],
                        pre_timing=pre_timing,
                        gate=gate,
                        parasitics=args.parasitics,
                        propagated_clocks=args.propagated_clocks,
                        require_same_site=not args.allow_site_mismatch,
                        require_no_wider=not args.allow_wider,
                        require_check_placement=not args.no_prefix_check_placement,
                        require_all_swaps_applied=not args.allow_prefix_skips,
                    )
                    prefix_rows.append(sta_candidate_prefix_audit_row(audit_subjects[:count], evaluation))
        candidate_sta_audit["count"] = len(audit_rows)
        candidate_sta_audit["rows"] = audit_rows
        candidate_sta_audit["prefix_count"] = len(prefix_rows)
        candidate_sta_audit["prefix_rows"] = prefix_rows

    apply_summary = apply_swaps(
        block,
        selected,
        require_same_site=not args.allow_site_mismatch,
        require_no_wider=not args.allow_wider,
        context_by_index=context_by_index,
    )
    if apply_summary["applied_swaps"] == 0 and not args.allow_no_swaps:
        raise RuntimeError("No RSZ swaps were applied")

    args.out_odb.parent.mkdir(parents=True, exist_ok=True)
    pre_design.writeDb(str(args.out_odb.resolve()))

    post_design = _load_design(
        openroad,
        odb=args.out_odb,
        sdc=source_sdc,
        parasitics=args.parasitics,
        propagated_clocks=args.propagated_clocks,
    )
    post_timing = timing_summary(openroad, post_design)
    final_timing_gate = timing_gate_result(pre_timing, post_timing, gate)
    post_checks = report_checks_json(
        post_design,
        args.post_report_checks_out,
        endpoint_count=args.endpoint_count,
        fields=args.fields,
        path_delay="max",
        group_path_count=args.report_check_group_path_count,
        sort_by_slack=args.report_check_sort_by_slack,
    )
    check_placement = _run_tcl(post_design, "check_placement -verbose")

    report = {
        "schema": APPLY_SCHEMA,
        "source_odb": str(source_odb.resolve()),
        "source_sdc": str(source_sdc.resolve()),
        "out_odb": str(args.out_odb.resolve()),
        "candidates": str(args.candidates.resolve()),
        "solution": str(args.solution.resolve()),
        "candidate_source": source_design,
        "parameters": {
            "min_fraction": args.min_fraction,
            "max_swaps": args.max_swaps,
            "selection_mode": args.selection_mode,
            "snap_gate_summary": None if args.snap_gate_summary is None else str(args.snap_gate_summary.resolve()),
            "snap_gate_label": args.snap_gate_label,
            "snap_gate_min_fraction": args.snap_gate_min_fraction,
            "snap_gate_min_candidates": args.snap_gate_min_candidates,
            "min_candidate_area_ratio": args.min_candidate_area_ratio,
            "max_candidate_delay_delta_ps": args.max_candidate_delay_delta_ps,
            "max_timing_price_debt": args.max_timing_price_debt,
            "dual_certificate": None if args.dual_certificate is None else str(args.dual_certificate.resolve()),
            "max_output_net_sinks": args.max_output_net_sinks,
            "max_output_net_bterms": args.max_output_net_bterms,
            "max_output_net_hpwl_dbu": args.max_output_net_hpwl_dbu,
            "max_output_net_span_x_dbu": args.max_output_net_span_x_dbu,
            "max_output_net_span_y_dbu": args.max_output_net_span_y_dbu,
            "max_signal_net_sinks": args.max_signal_net_sinks,
            "max_signal_net_bterms": args.max_signal_net_bterms,
            "max_signal_net_hpwl_dbu": args.max_signal_net_hpwl_dbu,
            "max_signal_net_span_x_dbu": args.max_signal_net_span_x_dbu,
            "max_signal_net_span_y_dbu": args.max_signal_net_span_y_dbu,
            "max_output_net_sinks_sum": args.max_output_net_sinks_sum,
            "max_output_net_bterms_sum": args.max_output_net_bterms_sum,
            "max_output_net_hpwl_sum_dbu": args.max_output_net_hpwl_sum_dbu,
            "max_output_net_span_x_sum_dbu": args.max_output_net_span_x_sum_dbu,
            "max_output_net_span_y_sum_dbu": args.max_output_net_span_y_sum_dbu,
            "max_signal_net_sinks_sum": args.max_signal_net_sinks_sum,
            "max_signal_net_bterms_sum": args.max_signal_net_bterms_sum,
            "max_signal_net_hpwl_sum_dbu": args.max_signal_net_hpwl_sum_dbu,
            "max_signal_net_span_x_sum_dbu": args.max_signal_net_span_x_sum_dbu,
            "max_signal_net_span_y_sum_dbu": args.max_signal_net_span_y_sum_dbu,
            "context_selection_order": args.context_selection_order,
            "context_budget_mode": args.context_budget_mode,
            "selection_order": args.selection_order,
            "include_instance_regex": args.include_instance_regex,
            "exclude_instance_regex": args.exclude_instance_regex,
            "include_current_cell_regex": args.include_current_cell_regex,
            "exclude_current_cell_regex": args.exclude_current_cell_regex,
            "include_candidate_cell_regex": args.include_candidate_cell_regex,
            "exclude_candidate_cell_regex": args.exclude_candidate_cell_regex,
            "sta_prefix_search": args.sta_prefix_search,
            "sta_candidate_audit": args.sta_candidate_audit,
            "sta_candidate_audit_scope": args.sta_candidate_audit_scope,
            "sta_candidate_audit_max_count": args.sta_candidate_audit_max_count,
            "sta_candidate_audit_prefixes": args.sta_candidate_audit_prefixes,
            "sta_candidate_filter": args.sta_candidate_filter,
            "allow_no_swaps": args.allow_no_swaps,
            "require_same_site": not args.allow_site_mismatch,
            "require_no_wider": not args.allow_wider,
            "parasitics": args.parasitics,
            "propagated_clocks": args.propagated_clocks,
            "endpoint_count": args.endpoint_count,
            "report_check_group_path_count": args.report_check_group_path_count,
            "report_check_sort_by_slack": args.report_check_sort_by_slack,
            "fields": args.fields.split(),
            "setup_wns_min_delta_ps": args.setup_wns_min_delta_ps,
            "setup_tns_min_delta_ps": args.setup_tns_min_delta_ps,
            "hold_wns_min_delta_ps": args.hold_wns_min_delta_ps,
            "hold_tns_min_delta_ps": args.hold_tns_min_delta_ps,
            "post_setup_wns_min_ps": args.post_setup_wns_min_ps,
            "post_setup_tns_min_ps": args.post_setup_tns_min_ps,
            "post_hold_wns_min_ps": args.post_hold_wns_min_ps,
            "post_hold_tns_min_ps": args.post_hold_tns_min_ps,
        },
        "dual_certificate": dual_certificate_summary,
        "snap_frontier_gate": snap_frontier_gate,
        "selection_counts": {
            "candidate_count": len(candidates),
            "pre_context_selected_count": len(pre_context_selected),
            "context_selected_count": len(context_selected),
            "context_ordered_count": len(ordered_context_selected),
            "context_budgeted_count": len(budgeted_context_selected),
            "initial_selected_count": len(initial_selected_payload),
            "sta_candidate_filter_kept_count": candidate_sta_filter["kept_count"] if args.sta_candidate_filter else None,
            "sta_candidate_filter_rejected_count": candidate_sta_filter["rejected_count"] if args.sta_candidate_filter else None,
            "final_selected_count": len(final_selected_payload),
        },
        "context_budget": context_budget,
        "initial_selected": initial_selected_payload,
        "selected": final_selected_payload,
        "prefix_search": prefix_search,
        "candidate_sta_filter": candidate_sta_filter,
        "candidate_sta_audit": candidate_sta_audit,
        "apply": apply_summary,
        "pre": {"timing": pre_timing, "report_checks": pre_checks},
        "post_reload": {
            "timing": post_timing,
            "timing_gate": final_timing_gate,
            "report_checks": post_checks,
            "check_placement": check_placement,
        },
        "deltas": {
            "setup_wns": post_timing["setup_wns"] - pre_timing["setup_wns"],
            "setup_tns": post_timing["setup_tns"] - pre_timing["setup_tns"],
            "hold_wns": post_timing["hold_wns"] - pre_timing["hold_wns"],
            "hold_tns": post_timing["hold_tns"] - pre_timing["hold_tns"],
        },
        "elapsed_seconds": time.perf_counter() - start,
        "git": openroad_shas(),
    }
    write_json(args.report, report)
    print(
        json.dumps(
            {
                "report": str(args.report),
                "out_odb": str(args.out_odb),
                "applied_swaps": apply_summary["applied_swaps"],
                "initial_selected_swaps": len(initial_selected_payload),
                "accepted_prefix_swaps": len(final_selected_payload),
                "setup_wns_delta": report["deltas"]["setup_wns"],
                "check_placement_ok": check_placement["ok"],
            },
            sort_keys=True,
        )
    )
    return 0 if check_placement["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
