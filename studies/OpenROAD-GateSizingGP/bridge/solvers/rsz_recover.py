from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
from pathlib import Path
import shlex
import re
from typing import Any, Iterable

import numpy as np
from scipy import sparse

from solvers.canon import LPProblem, save_lp
from solvers.liberty import (
    CellSummary,
    LibraryUnits,
    NldmTable,
    extract_cell_summaries,
    extract_library_units,
    extract_nldm_tables,
    interpolate_table,
    parse_liberty_file,
)
from solvers.lp import solve_lp, write_solution_npz


SCHEMA = "gpu-boyd.rsz.recover-candidates.v1"
DELAY_KIND_BY_TRANSITION = {"rise": "cell_rise", "fall": "cell_fall"}
SLEW_KIND_BY_TRANSITION = {"rise": "rise_transition", "fall": "fall_transition"}
LP_TIME_UNIT_SECONDS = 1.0e-12
SETUP_SLACK_MARGIN_POLICIES = {
    "m3-conditioned-nonjpeg-25ps": 25.0e-12,
}
SUCCESSOR_NET_DELAY_RATIO_CAP_POLICIES = {
    "m3-medium-large-clarabel-clean": 0.1,
}


def resolve_min_setup_slack_margin(
    explicit_margin_seconds: float | None = None,
    policy: str | None = None,
) -> tuple[float | None, str | None]:
    if policy and explicit_margin_seconds is not None:
        if policy not in SETUP_SLACK_MARGIN_POLICIES:
            raise ValueError(f"unknown setup-slack margin policy: {policy}")
        policy_margin = SETUP_SLACK_MARGIN_POLICIES[policy]
        if abs(float(explicit_margin_seconds) - policy_margin) <= 1.0e-18:
            return policy_margin, policy
        raise ValueError("min setup-slack margin policy cannot be combined with an explicit margin")
    if policy:
        if policy not in SETUP_SLACK_MARGIN_POLICIES:
            raise ValueError(f"unknown setup-slack margin policy: {policy}")
        return SETUP_SLACK_MARGIN_POLICIES[policy], policy
    if explicit_margin_seconds is None:
        return None, None
    return float(explicit_margin_seconds), None


def resolve_successor_net_delay_ratio_cap(
    explicit_cap: float | None = None,
    policy: str | None = None,
) -> tuple[float, str | None]:
    if policy:
        if policy not in SUCCESSOR_NET_DELAY_RATIO_CAP_POLICIES:
            raise ValueError(f"unknown successor net-delay ratio-cap policy: {policy}")
        return SUCCESSOR_NET_DELAY_RATIO_CAP_POLICIES[policy], policy
    cap = 1.0 if explicit_cap is None else float(explicit_cap)
    return cap, None


@dataclass(frozen=True)
class TableWithUnits:
    table: NldmTable
    units: LibraryUnits


@dataclass(frozen=True)
class CandidateVar:
    index: int
    instance: str
    current_cell: str
    candidate_cell: str
    current_area: float
    candidate_area: float
    current_leakage: float
    candidate_leakage: float
    leakage_saving: float
    current_vt_class: str | None
    candidate_vt_class: str | None
    occurrence_count: int
    path_deltas_seconds: dict[int, float]
    self_path_deltas_seconds: dict[int, float] | None = None
    input_cap_load_deltas_seconds: dict[int, float] | None = None
    input_slew_load_deltas_seconds: dict[int, float] | None = None
    output_slew_load_deltas_seconds: dict[int, float] | None = None
    successor_net_delay_deltas_seconds: dict[int, float] | None = None
    point_deltas_seconds: dict[str, float] | None = None
    point_output_slew_deltas_seconds: dict[str, float] | None = None
    point_max_transition_margin_deltas_seconds: dict[str, float] | None = None
    point_max_capacitance_margin_deltas_farads: dict[str, float] | None = None

    @property
    def max_delta_seconds(self) -> float:
        if not self.path_deltas_seconds:
            return 0.0
        return max(self.path_deltas_seconds.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "instance": self.instance,
            "current_cell": self.current_cell,
            "candidate_cell": self.candidate_cell,
            "current_area": self.current_area,
            "candidate_area": self.candidate_area,
            "current_leakage": self.current_leakage,
            "candidate_leakage": self.candidate_leakage,
            "leakage_saving": self.leakage_saving,
            "current_vt_class": self.current_vt_class,
            "candidate_vt_class": self.candidate_vt_class,
            "occurrence_count": self.occurrence_count,
            "max_delta_seconds": self.max_delta_seconds,
            "max_delta_ps": self.max_delta_seconds * 1.0e12,
            "path_deltas_seconds": {str(key): value for key, value in sorted(self.path_deltas_seconds.items())},
            "self_path_deltas_seconds": {
                str(key): value for key, value in sorted((self.self_path_deltas_seconds or {}).items())
            },
            "input_cap_load_deltas_seconds": {
                str(key): value for key, value in sorted((self.input_cap_load_deltas_seconds or {}).items())
            },
            "input_slew_load_deltas_seconds": {
                str(key): value for key, value in sorted((self.input_slew_load_deltas_seconds or {}).items())
            },
            "output_slew_load_deltas_seconds": {
                str(key): value for key, value in sorted((self.output_slew_load_deltas_seconds or {}).items())
            },
            "successor_net_delay_deltas_seconds": {
                str(key): value for key, value in sorted((self.successor_net_delay_deltas_seconds or {}).items())
            },
            "point_deltas_seconds": {
                str(key): value for key, value in sorted((self.point_deltas_seconds or {}).items())
            },
            "point_output_slew_deltas_seconds": {
                str(key): value for key, value in sorted((self.point_output_slew_deltas_seconds or {}).items())
            },
            "point_max_transition_margin_deltas_seconds": {
                str(key): value
                for key, value in sorted((self.point_max_transition_margin_deltas_seconds or {}).items())
            },
            "point_max_capacitance_margin_deltas_farads": {
                str(key): value
                for key, value in sorted((self.point_max_capacitance_margin_deltas_farads or {}).items())
            },
        }


@dataclass(frozen=True)
class CandidateFilterOptions:
    respect_dont_use: bool = False
    require_same_footprint: bool = False
    max_input_cap_ratio: float | None = None
    min_setup_slack_margin_seconds: float | None = None
    min_setup_slack_margin_policy: str | None = None
    require_same_vt_class: bool = False
    require_known_vt_class: bool = False
    require_openroad_master_compatibility: bool = False
    require_same_site: bool = True
    require_same_height: bool = True
    require_no_wider: bool = True
    require_core_master: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "respect_dont_use": self.respect_dont_use,
            "require_same_footprint": self.require_same_footprint,
            "max_input_cap_ratio": self.max_input_cap_ratio,
            "min_setup_slack_margin_seconds": self.min_setup_slack_margin_seconds,
            "min_setup_slack_margin_ps": (
                None
                if self.min_setup_slack_margin_seconds is None
                else self.min_setup_slack_margin_seconds * 1.0e12
            ),
            "min_setup_slack_margin_policy": self.min_setup_slack_margin_policy,
            "require_same_vt_class": self.require_same_vt_class,
            "require_known_vt_class": self.require_known_vt_class,
            "require_openroad_master_compatibility": self.require_openroad_master_compatibility,
            "require_same_site": self.require_same_site,
            "require_same_height": self.require_same_height,
            "require_no_wider": self.require_no_wider,
            "require_core_master": self.require_core_master,
        }


def resolve_candidate_filter_options(
    filter_options: CandidateFilterOptions | None = None,
) -> CandidateFilterOptions:
    options = filter_options or CandidateFilterOptions()
    margin_seconds, margin_policy = resolve_min_setup_slack_margin(
        options.min_setup_slack_margin_seconds,
        options.min_setup_slack_margin_policy,
    )
    return replace(
        options,
        min_setup_slack_margin_seconds=margin_seconds,
        min_setup_slack_margin_policy=margin_policy,
    )


def build_recover_problem(
    operating_points_payload: dict[str, Any],
    liberty_paths: Iterable[str | Path] | None = None,
    slack_guard_seconds: float = 5.0e-12,
    delay_margin_factor: float = 1.25,
    max_area_ratio: float = 1.0,
    filter_options: CandidateFilterOptions | None = None,
    include_input_cap_load_deltas: bool = False,
    include_input_slew_load_deltas: bool = False,
    input_slew_propagation_depth: int = 1,
    include_output_slew_load_deltas: bool = False,
    output_slew_propagation_depth: int = 1,
    include_successor_net_delay_deltas: bool = False,
    successor_net_delay_propagation_depth: int = 1,
    successor_net_delay_ratio_cap: float | None = None,
    successor_net_delay_ratio_cap_policy: str | None = None,
    calibrate_candidate_delay_with_observed_arc_delay: bool = False,
    observed_delay_ratio_cap: float = 2.0,
    calibrate_candidate_slew_with_observed_output_slew: bool = False,
    observed_slew_ratio_cap: float = 2.0,
) -> tuple[LPProblem, dict[str, Any]]:
    if input_slew_propagation_depth < 1:
        raise ValueError("input_slew_propagation_depth must be at least 1")
    if output_slew_propagation_depth < 1:
        raise ValueError("output_slew_propagation_depth must be at least 1")
    if successor_net_delay_propagation_depth < 1:
        raise ValueError("successor_net_delay_propagation_depth must be at least 1")
    successor_net_delay_ratio_cap, resolved_successor_net_delay_ratio_cap_policy = (
        resolve_successor_net_delay_ratio_cap(
            successor_net_delay_ratio_cap,
            successor_net_delay_ratio_cap_policy,
        )
    )
    if successor_net_delay_ratio_cap < 0.0:
        raise ValueError("successor_net_delay_ratio_cap must be >= 0.0")
    if observed_delay_ratio_cap < 1.0:
        raise ValueError("observed_delay_ratio_cap must be >= 1.0")
    if observed_slew_ratio_cap < 1.0:
        raise ValueError("observed_slew_ratio_cap must be >= 1.0")
    filter_options = resolve_candidate_filter_options(filter_options)
    if (
        filter_options.min_setup_slack_margin_seconds is not None
        and (
            filter_options.min_setup_slack_margin_seconds < 0.0
            or not np.isfinite(filter_options.min_setup_slack_margin_seconds)
        )
    ):
        raise ValueError("min_setup_slack_margin_seconds must be finite and non-negative when provided")
    points = list(operating_points_payload.get("operating_points", {}).get("points", []))
    if liberty_paths is None:
        liberty_paths = _payload_liberty_files(operating_points_payload)
    liberty_list = [Path(path) for path in liberty_paths]
    liberty = _load_liberty(liberty_list)
    openroad_masters = _payload_openroad_cell_masters(operating_points_payload)
    predecessor_points = _predecessor_points_by_id(points)
    successor_points = _successor_points_by_id(points)
    input_cap_propagation = _new_input_cap_propagation_stats(include_input_cap_load_deltas)
    input_slew_propagation = _new_input_slew_propagation_stats(
        include_input_slew_load_deltas,
        input_slew_propagation_depth,
    )
    output_slew_propagation = _new_output_slew_propagation_stats(
        include_output_slew_load_deltas,
        output_slew_propagation_depth,
    )
    successor_net_delay_propagation = _new_successor_net_delay_propagation_stats(
        include_successor_net_delay_deltas,
        successor_net_delay_propagation_depth,
        successor_net_delay_ratio_cap,
    )
    observed_delay_calibration = _new_observed_delay_calibration_stats(
        calibrate_candidate_delay_with_observed_arc_delay,
        observed_delay_ratio_cap,
    )
    observed_slew_calibration = _new_observed_slew_calibration_stats(
        calibrate_candidate_slew_with_observed_output_slew,
        observed_slew_ratio_cap,
    )
    max_transition_limits = _new_max_transition_limit_stats()
    max_capacitance_limits = _new_max_capacitance_limit_stats()
    point_max_transition_budgets: dict[str, float] = {}
    point_max_capacitance_budgets: dict[str, float] = {}

    instance_points: dict[str, list[dict[str, Any]]] = {}
    path_slacks: dict[int, float] = {}
    skipped_points = {"missing_instance": 0, "missing_transition": 0, "missing_table": 0, "missing_slack": 0}
    for point in points:
        instance = point.get("instance")
        transition = _normalize_transition(point.get("transition"))
        if not instance:
            skipped_points["missing_instance"] += 1
            continue
        if transition is None:
            skipped_points["missing_transition"] += 1
            continue
        check_index = _optional_int(point.get("check_index"))
        slack = _optional_float(point.get("slack"))
        if check_index is None or slack is None:
            skipped_points["missing_slack"] += 1
            continue
        path_slacks[check_index] = min(slack, path_slacks.get(check_index, slack))
        instance_points.setdefault(str(instance), []).append(point)

    candidates: list[CandidateVar] = []
    instance_cells: dict[str, str] = {}
    skipped_instances: dict[str, int] = {
        "missing_cell_summary": 0,
        "missing_signature": 0,
        "no_lower_leakage_candidate": 0,
        "no_legal_candidate_after_filters": 0,
        "missing_delay_table": 0,
    }
    skipped_candidates: dict[str, int] = {
        "candidate_dont_use": 0,
        "missing_cell_footprint": 0,
        "footprint_mismatch": 0,
        "missing_pin_capacitance": 0,
        "input_cap_increase": 0,
        "missing_openroad_master": 0,
        "candidate_not_core": 0,
        "missing_site": 0,
        "site_mismatch": 0,
        "missing_height": 0,
        "height_mismatch": 0,
        "missing_width": 0,
        "wider_candidate": 0,
        "missing_setup_slack": 0,
        "setup_slack_margin": 0,
        "missing_vt_class": 0,
        "vt_class_mismatch": 0,
    }

    for instance, inst_points in sorted(instance_points.items()):
        current_cell = str(inst_points[0].get("cell"))
        instance_cells[instance] = current_cell
        current_summary = liberty.cell_summaries.get(current_cell)
        if current_summary is None or current_summary.area is None or current_summary.leakage_power is None:
            skipped_instances["missing_cell_summary"] += 1
            continue
        signature = liberty.cell_signatures.get(current_cell)
        if not signature:
            skipped_instances["missing_signature"] += 1
            continue
        raw_candidates = [
            cell
            for cell in liberty.cells_by_signature.get(signature, [])
            if _is_lower_leakage_area_candidate(
                current_summary,
                liberty.cell_summaries[cell],
                max_area_ratio=max_area_ratio,
            )
        ]
        if not raw_candidates:
            skipped_instances["no_lower_leakage_candidate"] += 1
            continue
        instance_candidate_added = False
        instance_filter_rejections = 0
        for candidate_cell in raw_candidates:
            candidate_summary = liberty.cell_summaries[candidate_cell]
            filter_reason = _candidate_filter_reason(
                current_cell,
                candidate_cell,
                current_summary,
                candidate_summary,
                openroad_masters,
                filter_options,
            )
            if filter_reason is not None:
                skipped_candidates[filter_reason] = skipped_candidates.get(filter_reason, 0) + 1
                instance_filter_rejections += 1
                continue
            path_deltas: dict[int, float] = {}
            self_path_deltas: dict[int, float] = {}
            input_cap_load_deltas: dict[int, float] = {}
            input_slew_load_deltas: dict[int, float] = {}
            output_slew_load_deltas: dict[int, float] = {}
            successor_net_delay_deltas: dict[int, float] = {}
            point_deltas: dict[str, float] = {}
            point_output_slew_deltas: dict[str, float] = {}
            point_max_transition_margin_deltas: dict[str, float] = {}
            point_max_capacitance_margin_deltas: dict[str, float] = {}
            missing_table = False
            for point in inst_points:
                transition = _normalize_transition(point.get("transition"))
                assert transition is not None
                delay_kind = DELAY_KIND_BY_TRANSITION[transition]
                check_index = int(point["check_index"])
                point_key = _point_key(point)
                current_delay = _interpolate_delay_seconds(liberty, current_cell, point, delay_kind)
                candidate_delay = _interpolate_delay_seconds(liberty, candidate_cell, point, delay_kind)
                if current_delay is None or candidate_delay is None:
                    missing_table = True
                    break
                delay_scale = _observed_delay_calibration_scale(
                    point,
                    current_delay,
                    observed_delay_calibration,
                )
                delta = max(0.0, candidate_delay - current_delay) * delay_margin_factor * delay_scale
                if delta > 0.0:
                    self_path_deltas[check_index] = self_path_deltas.get(check_index, 0.0) + delta
                    path_deltas[check_index] = path_deltas.get(check_index, 0.0) + delta
                    _add_point_delta(point_deltas, point_key, delta)
                slew_delta = _positive_output_slew_delta_seconds(
                    liberty,
                    current_cell,
                    candidate_cell,
                    point,
                    SLEW_KIND_BY_TRANSITION[transition],
                    observed_slew_calibration,
                )
                if slew_delta > 0.0:
                    _add_point_delta(point_output_slew_deltas, point_key, slew_delta)
                transition_limit = _max_transition_margin_delta_seconds(
                    liberty,
                    current_cell,
                    candidate_cell,
                    point,
                    SLEW_KIND_BY_TRANSITION[transition],
                    current_summary,
                    candidate_summary,
                    max_transition_limits,
                    observed_slew_calibration,
                )
                if transition_limit is not None:
                    margin_delta, budget = transition_limit
                    existing_budget = point_max_transition_budgets.get(point_key)
                    point_max_transition_budgets[point_key] = (
                        budget if existing_budget is None else min(existing_budget, budget)
                    )
                    if margin_delta > 0.0:
                        _add_point_delta(point_max_transition_margin_deltas, point_key, margin_delta)
                capacitance_limit = _max_capacitance_margin_delta_farads(
                    liberty,
                    current_cell,
                    candidate_cell,
                    point,
                    delay_kind,
                    current_summary,
                    candidate_summary,
                    max_capacitance_limits,
                )
                if capacitance_limit is not None:
                    margin_delta, budget = capacitance_limit
                    existing_budget = point_max_capacitance_budgets.get(point_key)
                    point_max_capacitance_budgets[point_key] = (
                        budget if existing_budget is None else min(existing_budget, budget)
                    )
                    if margin_delta > 0.0:
                        _add_point_delta(point_max_capacitance_margin_deltas, point_key, margin_delta)
                if include_input_cap_load_deltas:
                    predecessor = predecessor_points.get(id(point))
                    propagated_delta = _positive_predecessor_load_delta_seconds(
                        liberty,
                        point,
                        predecessor,
                        current_summary,
                        candidate_summary,
                        input_cap_propagation,
                        delay_margin_factor=delay_margin_factor,
                    )
                    if propagated_delta > 0.0:
                        input_cap_load_deltas[check_index] = (
                            input_cap_load_deltas.get(check_index, 0.0) + propagated_delta
                        )
                        path_deltas[check_index] = path_deltas.get(check_index, 0.0) + propagated_delta
                        _add_point_delta(point_deltas, _point_key(predecessor) if predecessor else point_key, propagated_delta)
                if include_input_slew_load_deltas:
                    propagated_point_deltas = _positive_input_slew_load_delta_seconds(
                        liberty,
                        point,
                        predecessor_points.get(id(point)),
                        successor_points.get(id(point)),
                        successor_points,
                        current_summary,
                        candidate_summary,
                        candidate_cell,
                        input_slew_propagation,
                        observed_slew_calibration,
                        delay_margin_factor=delay_margin_factor,
                        max_depth=input_slew_propagation_depth,
                    )
                    propagated_delta = sum(propagated_point_deltas.values())
                    if propagated_delta > 0.0:
                        input_slew_load_deltas[check_index] = (
                            input_slew_load_deltas.get(check_index, 0.0) + propagated_delta
                        )
                        path_deltas[check_index] = path_deltas.get(check_index, 0.0) + propagated_delta
                        for propagated_point_key, point_delta in propagated_point_deltas.items():
                            _add_point_delta(point_deltas, propagated_point_key, point_delta)
                if include_output_slew_load_deltas:
                    successor = successor_points.get(id(point))
                    propagated_point_deltas = _positive_successor_slew_delta_seconds(
                        liberty,
                        point,
                        successor,
                        successor_points,
                        current_cell,
                        candidate_cell,
                        output_slew_propagation,
                        observed_slew_calibration,
                        delay_margin_factor=delay_margin_factor,
                        max_depth=output_slew_propagation_depth,
                    )
                    propagated_delta = sum(propagated_point_deltas.values())
                    if propagated_delta > 0.0:
                        output_slew_load_deltas[check_index] = (
                            output_slew_load_deltas.get(check_index, 0.0) + propagated_delta
                        )
                        path_deltas[check_index] = path_deltas.get(check_index, 0.0) + propagated_delta
                        for propagated_point_key, point_delta in propagated_point_deltas.items():
                            _add_point_delta(point_deltas, propagated_point_key, point_delta)
                if include_successor_net_delay_deltas:
                    successor = successor_points.get(id(point))
                    net_point_deltas = _positive_successor_net_delay_delta_seconds(
                        liberty,
                        point,
                        successor,
                        successor_points,
                        current_cell,
                        candidate_cell,
                        successor_net_delay_propagation,
                        observed_slew_calibration,
                        delay_margin_factor=delay_margin_factor,
                    )
                    net_delta = sum(net_point_deltas.values())
                    if net_delta > 0.0:
                        successor_net_delay_deltas[check_index] = (
                            successor_net_delay_deltas.get(check_index, 0.0) + net_delta
                        )
                        path_deltas[check_index] = path_deltas.get(check_index, 0.0) + net_delta
                        for net_point_key, point_delta in net_point_deltas.items():
                            _add_point_delta(point_deltas, net_point_key, point_delta)
            if missing_table:
                continue
            setup_filter_reason = _setup_slack_filter_reason(
                path_deltas,
                path_slacks,
                filter_options.min_setup_slack_margin_seconds,
            )
            if setup_filter_reason is not None:
                skipped_candidates[setup_filter_reason] = (
                    skipped_candidates.get(setup_filter_reason, 0) + 1
                )
                instance_filter_rejections += 1
                continue
            leakage_saving = float(current_summary.leakage_power - candidate_summary.leakage_power)
            if leakage_saving <= 0.0:
                continue
            candidates.append(
                CandidateVar(
                    index=len(candidates),
                    instance=instance,
                    current_cell=current_cell,
                    candidate_cell=candidate_cell,
                    current_area=float(current_summary.area),
                    candidate_area=float(candidate_summary.area),
                    current_leakage=float(current_summary.leakage_power),
                    candidate_leakage=float(candidate_summary.leakage_power),
                    leakage_saving=leakage_saving,
                    current_vt_class=infer_cell_vt_class(current_cell),
                    candidate_vt_class=infer_cell_vt_class(candidate_cell),
                    occurrence_count=len(inst_points),
                    path_deltas_seconds=path_deltas,
                    self_path_deltas_seconds=self_path_deltas,
                    input_cap_load_deltas_seconds=input_cap_load_deltas,
                    input_slew_load_deltas_seconds=input_slew_load_deltas,
                    output_slew_load_deltas_seconds=output_slew_load_deltas,
                    successor_net_delay_deltas_seconds=successor_net_delay_deltas,
                    point_deltas_seconds=point_deltas,
                    point_output_slew_deltas_seconds=point_output_slew_deltas,
                    point_max_transition_margin_deltas_seconds=point_max_transition_margin_deltas,
                    point_max_capacitance_margin_deltas_farads=point_max_capacitance_margin_deltas,
                )
            )
            instance_candidate_added = True
        if not instance_candidate_added:
            if instance_filter_rejections:
                skipped_instances["no_legal_candidate_after_filters"] += 1
            else:
                skipped_instances["missing_delay_table"] += 1

    lp = _build_lp(
        candidates,
        path_slacks=path_slacks,
        slack_guard_seconds=slack_guard_seconds,
        metadata={
            "type": "rsz_recover_power_candidate_lp",
            "schema": SCHEMA,
            "source_design": operating_points_payload.get("design", {}),
            "slack_guard_seconds": slack_guard_seconds,
            "delay_margin_factor": delay_margin_factor,
            "max_area_ratio": max_area_ratio,
            "candidate_filter_options": filter_options.to_dict(),
            "include_input_cap_load_deltas": include_input_cap_load_deltas,
            "include_input_slew_load_deltas": include_input_slew_load_deltas,
            "input_slew_propagation_depth": input_slew_propagation_depth,
            "include_output_slew_load_deltas": include_output_slew_load_deltas,
            "output_slew_propagation_depth": output_slew_propagation_depth,
            "include_successor_net_delay_deltas": include_successor_net_delay_deltas,
            "successor_net_delay_propagation_depth": successor_net_delay_propagation_depth,
            "successor_net_delay_ratio_cap": successor_net_delay_ratio_cap,
            "successor_net_delay_ratio_cap_policy": resolved_successor_net_delay_ratio_cap_policy,
            "calibrate_candidate_delay_with_observed_arc_delay": calibrate_candidate_delay_with_observed_arc_delay,
            "observed_delay_ratio_cap": observed_delay_ratio_cap,
            "calibrate_candidate_slew_with_observed_output_slew": calibrate_candidate_slew_with_observed_output_slew,
            "observed_slew_ratio_cap": observed_slew_ratio_cap,
            "liberty_files": [str(path) for path in liberty_list],
            "constraint_time_unit_seconds": LP_TIME_UNIT_SECONDS,
            "constraint_time_unit": "ps",
        },
    )
    summary = _build_summary(
        operating_points_payload,
        liberty_paths=liberty_list,
        liberty=liberty,
        points=points,
        instance_points=instance_points,
        path_slacks=path_slacks,
        slack_guard_seconds=slack_guard_seconds,
        delay_margin_factor=delay_margin_factor,
        max_area_ratio=max_area_ratio,
        filter_options=filter_options,
        include_input_cap_load_deltas=include_input_cap_load_deltas,
        input_cap_propagation=input_cap_propagation,
        include_input_slew_load_deltas=include_input_slew_load_deltas,
        input_slew_propagation_depth=input_slew_propagation_depth,
        input_slew_propagation=input_slew_propagation,
        include_output_slew_load_deltas=include_output_slew_load_deltas,
        output_slew_propagation_depth=output_slew_propagation_depth,
        output_slew_propagation=output_slew_propagation,
        include_successor_net_delay_deltas=include_successor_net_delay_deltas,
        successor_net_delay_propagation_depth=successor_net_delay_propagation_depth,
        successor_net_delay_ratio_cap=successor_net_delay_ratio_cap,
        successor_net_delay_ratio_cap_policy=resolved_successor_net_delay_ratio_cap_policy,
        successor_net_delay_propagation=successor_net_delay_propagation,
        observed_delay_calibration=observed_delay_calibration,
        observed_slew_calibration=observed_slew_calibration,
        max_transition_limits=max_transition_limits,
        point_max_transition_budgets=point_max_transition_budgets,
        max_capacitance_limits=max_capacitance_limits,
        point_max_capacitance_budgets=point_max_capacitance_budgets,
        skipped_points=skipped_points,
        skipped_instances=skipped_instances,
        skipped_candidates=skipped_candidates,
        candidates=candidates,
        lp=lp,
    )
    return lp, summary


@dataclass(frozen=True)
class LibertyModel:
    cell_summaries: dict[str, CellSummary]
    tables_by_key: dict[tuple[str, str, str, str], TableWithUnits]
    cell_signatures: dict[str, frozenset[tuple[str, str, str, str | None, str | None]]]
    cells_by_signature: dict[frozenset[tuple[str, str, str, str | None, str | None]], list[str]]


def _load_liberty(paths: Iterable[Path]) -> LibertyModel:
    cell_summaries: dict[str, CellSummary] = {}
    tables_by_key: dict[tuple[str, str, str, str], TableWithUnits] = {}
    signature_parts: dict[str, set[tuple[str, str, str, str | None, str | None]]] = {}
    for path in paths:
        root = parse_liberty_file(path)
        units_by_library = extract_library_units(root)
        for cell in extract_cell_summaries(root):
            cell_summaries.setdefault(cell.name, cell)
        for library in root.child_groups("library"):
            for cell in library.child_groups("cell"):
                for pin in cell.child_groups("pin"):
                    function = pin.attrs.get("function")
                    if function is None:
                        continue
                    direction = str(pin.attrs.get("direction") or "")
                    signature_parts.setdefault(cell.name, set()).add(
                        ("function", pin.name, str(function), direction, None)
                    )
        for table in extract_nldm_tables(root):
            if not _is_slew_cap_table(table):
                continue
            units = units_by_library.get(table.library)
            if units is None or units.time_unit_seconds is None or units.capacitance_unit_farads is None:
                continue
            related = table.related_pin or ""
            key = (table.cell, related, table.pin, table.table_kind)
            tables_by_key.setdefault(key, TableWithUnits(table=table, units=units))
            signature_parts.setdefault(table.cell, set()).add(
                (related, table.pin, table.table_kind, table.timing_sense, table.timing_type)
            )
    cell_signatures = {cell: frozenset(parts) for cell, parts in signature_parts.items()}
    cells_by_signature: dict[frozenset[tuple[str, str, str, str | None, str | None]], list[str]] = {}
    for cell, signature in cell_signatures.items():
        if cell not in cell_summaries:
            continue
        summary = cell_summaries[cell]
        if summary.area is None or summary.leakage_power is None:
            continue
        cells_by_signature.setdefault(signature, []).append(cell)
    for cells in cells_by_signature.values():
        cells.sort(key=lambda name: (float(cell_summaries[name].area or 0.0), float(cell_summaries[name].leakage_power or 0.0), name))
    return LibertyModel(
        cell_summaries=cell_summaries,
        tables_by_key=tables_by_key,
        cell_signatures=cell_signatures,
        cells_by_signature=cells_by_signature,
    )


def _is_slew_cap_table(table: NldmTable) -> bool:
    return table.axis_1_variable == "input_net_transition" and table.axis_2_variable in {
        "total_output_net_capacitance",
        "related_out_total_output_net_capacitance",
    }


def _predecessor_points_by_id(points: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    by_path: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for point in points:
        check_index = _optional_int(point.get("check_index"))
        if check_index is None:
            continue
        path_key = str(point.get("path_key") or "")
        by_path.setdefault((check_index, path_key), []).append(point)

    predecessors: dict[int, dict[str, Any]] = {}
    for path_points in by_path.values():
        path_points.sort(key=lambda point: (_optional_int(point.get("entry_index")) or 0))
        for prev, point in zip(path_points, path_points[1:], strict=False):
            predecessors[id(point)] = prev
    return predecessors


def _successor_points_by_id(points: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    by_path: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for point in points:
        check_index = _optional_int(point.get("check_index"))
        if check_index is None:
            continue
        path_key = str(point.get("path_key") or "")
        by_path.setdefault((check_index, path_key), []).append(point)

    successors: dict[int, dict[str, Any]] = {}
    for path_points in by_path.values():
        path_points.sort(key=lambda point: (_optional_int(point.get("entry_index")) or 0))
        for point, next_point in zip(path_points, path_points[1:], strict=False):
            successors[id(point)] = next_point
    return successors


def _point_key(point: dict[str, Any]) -> str:
    check_index = _optional_int(point.get("check_index"))
    entry_index = _optional_int(point.get("entry_index"))
    path_key = str(point.get("path_key") or "")
    instance = str(point.get("instance") or "")
    from_pin = str(point.get("from_pin") or "")
    to_pin = str(point.get("to_pin") or "")
    return f"{check_index}:{path_key}:{entry_index}:{instance}:{from_pin}:{to_pin}"


def _add_point_delta(point_deltas: dict[str, float], point_key: str, delta_seconds: float) -> None:
    point_deltas[point_key] = point_deltas.get(point_key, 0.0) + delta_seconds


def _positive_output_slew_delta_seconds(
    liberty: LibertyModel,
    current_cell: str,
    candidate_cell: str,
    point: dict[str, Any],
    slew_kind: str,
    observed_slew_calibration: dict[str, Any],
) -> float:
    current_slew = _interpolate_slew_seconds(liberty, current_cell, point, slew_kind)
    candidate_slew = _interpolate_slew_seconds(liberty, candidate_cell, point, slew_kind)
    if current_slew is None or candidate_slew is None:
        return 0.0
    delta = max(0.0, candidate_slew - current_slew)
    if delta <= 0.0:
        return 0.0
    scale = _observed_slew_calibration_scale(point, current_slew, observed_slew_calibration)
    return delta * scale


def _new_max_transition_limit_stats() -> dict[str, Any]:
    return {
        "considered_point_count": 0,
        "missing_output_slew_count": 0,
        "missing_current_slew_table_count": 0,
        "missing_candidate_slew_table_count": 0,
        "missing_current_limit_count": 0,
        "missing_candidate_limit_count": 0,
        "baseline_violation_count": 0,
        "positive_margin_delta_count": 0,
        "negative_margin_delta_count": 0,
        "zero_margin_delta_count": 0,
        "_baseline_margin_seconds": [],
        "_positive_margin_delta_seconds": [],
    }


def _max_transition_margin_delta_seconds(
    liberty: LibertyModel,
    current_cell: str,
    candidate_cell: str,
    point: dict[str, Any],
    slew_kind: str,
    current_summary: CellSummary,
    candidate_summary: CellSummary,
    stats: dict[str, Any],
    observed_slew_calibration: dict[str, Any],
) -> tuple[float, float] | None:
    stats["considered_point_count"] += 1
    output_slew = _optional_float(point.get("output_slew"))
    if output_slew is None:
        stats["missing_output_slew_count"] += 1
        return None
    from_pin = str(point.get("from_pin"))
    to_pin = str(point.get("to_pin"))
    current_limit = _pin_max_transition_seconds(liberty, current_cell, from_pin, to_pin, slew_kind, current_summary)
    candidate_limit = _pin_max_transition_seconds(
        liberty,
        candidate_cell,
        from_pin,
        to_pin,
        slew_kind,
        candidate_summary,
    )
    if current_limit is None:
        stats["missing_current_limit_count"] += 1
        return None
    if candidate_limit is None:
        stats["missing_candidate_limit_count"] += 1
        return None
    current_slew = _interpolate_slew_seconds(liberty, current_cell, point, slew_kind)
    candidate_slew = _interpolate_slew_seconds(liberty, candidate_cell, point, slew_kind)
    if current_slew is None:
        stats["missing_current_slew_table_count"] += 1
        return None
    if candidate_slew is None:
        stats["missing_candidate_slew_table_count"] += 1
        return None

    baseline_margin = current_limit - output_slew
    stats["_baseline_margin_seconds"].append(baseline_margin)
    if baseline_margin < -1.0e-18:
        stats["baseline_violation_count"] += 1
    slew_delta = candidate_slew - current_slew
    if slew_delta > 1.0e-18:
        slew_delta *= _observed_slew_calibration_scale(point, current_slew, observed_slew_calibration)
    modeled_margin_delta = current_limit - candidate_limit + slew_delta
    if modeled_margin_delta > 1.0e-18:
        stats["positive_margin_delta_count"] += 1
        stats["_positive_margin_delta_seconds"].append(modeled_margin_delta)
    elif modeled_margin_delta < -1.0e-18:
        stats["negative_margin_delta_count"] += 1
    else:
        stats["zero_margin_delta_count"] += 1
    return modeled_margin_delta, max(0.0, baseline_margin)


def _pin_max_transition_seconds(
    liberty: LibertyModel,
    cell: str,
    from_pin: str,
    to_pin: str,
    slew_kind: str,
    summary: CellSummary,
) -> float | None:
    limit = summary.pin_max_transition.get(to_pin)
    if limit is None:
        return None
    table_with_units = liberty.tables_by_key.get((cell, from_pin, to_pin, slew_kind))
    if table_with_units is None or table_with_units.units.time_unit_seconds is None:
        return None
    return float(limit) * table_with_units.units.time_unit_seconds


def _new_max_capacitance_limit_stats() -> dict[str, Any]:
    return {
        "considered_point_count": 0,
        "missing_load_capacitance_count": 0,
        "missing_current_limit_count": 0,
        "missing_candidate_limit_count": 0,
        "baseline_violation_count": 0,
        "positive_margin_delta_count": 0,
        "negative_margin_delta_count": 0,
        "zero_margin_delta_count": 0,
        "_baseline_margin_farads": [],
        "_positive_margin_delta_farads": [],
    }


def _max_capacitance_margin_delta_farads(
    liberty: LibertyModel,
    current_cell: str,
    candidate_cell: str,
    point: dict[str, Any],
    table_kind: str,
    current_summary: CellSummary,
    candidate_summary: CellSummary,
    stats: dict[str, Any],
) -> tuple[float, float] | None:
    stats["considered_point_count"] += 1
    load_capacitance = _optional_float(point.get("load_capacitance"))
    if load_capacitance is None:
        stats["missing_load_capacitance_count"] += 1
        return None
    from_pin = str(point.get("from_pin"))
    to_pin = str(point.get("to_pin"))
    current_limit = _pin_max_capacitance_farads(liberty, current_cell, from_pin, to_pin, table_kind, current_summary)
    candidate_limit = _pin_max_capacitance_farads(
        liberty,
        candidate_cell,
        from_pin,
        to_pin,
        table_kind,
        candidate_summary,
    )
    if current_limit is None:
        stats["missing_current_limit_count"] += 1
        return None
    if candidate_limit is None:
        stats["missing_candidate_limit_count"] += 1
        return None

    baseline_margin = current_limit - load_capacitance
    stats["_baseline_margin_farads"].append(baseline_margin)
    if baseline_margin < -1.0e-21:
        stats["baseline_violation_count"] += 1
    modeled_margin_delta = current_limit - candidate_limit
    if modeled_margin_delta > 1.0e-21:
        stats["positive_margin_delta_count"] += 1
        stats["_positive_margin_delta_farads"].append(modeled_margin_delta)
    elif modeled_margin_delta < -1.0e-21:
        stats["negative_margin_delta_count"] += 1
    else:
        stats["zero_margin_delta_count"] += 1
    return modeled_margin_delta, max(0.0, baseline_margin)


def _pin_max_capacitance_farads(
    liberty: LibertyModel,
    cell: str,
    from_pin: str,
    to_pin: str,
    table_kind: str,
    summary: CellSummary,
) -> float | None:
    limit = summary.pin_max_capacitance.get(to_pin)
    if limit is None:
        return None
    table_with_units = liberty.tables_by_key.get((cell, from_pin, to_pin, table_kind))
    if table_with_units is None or table_with_units.units.capacitance_unit_farads is None:
        return None
    return float(limit) * table_with_units.units.capacitance_unit_farads


def _new_input_cap_propagation_stats(enabled: bool) -> dict[str, Any]:
    return {
        "enabled": enabled,
        "considered_point_count": 0,
        "missing_predecessor_point_count": 0,
        "missing_input_pin_capacitance_count": 0,
        "missing_predecessor_transition_count": 0,
        "missing_predecessor_table_count": 0,
        "invalid_adjusted_load_count": 0,
        "positive_delta_count": 0,
        "negative_delta_count": 0,
        "zero_delta_count": 0,
        "_signed_delta_seconds": [],
        "_applied_positive_delta_seconds": [],
    }


def _new_input_slew_propagation_stats(enabled: bool, max_depth: int) -> dict[str, Any]:
    return {
        "enabled": enabled,
        "max_depth": max_depth,
        "considered_point_count": 0,
        "missing_predecessor_point_count": 0,
        "missing_input_pin_capacitance_count": 0,
        "missing_predecessor_transition_count": 0,
        "missing_predecessor_slew_table_count": 0,
        "invalid_adjusted_load_count": 0,
        "positive_predecessor_slew_delta_count": 0,
        "negative_predecessor_slew_delta_count": 0,
        "zero_predecessor_slew_delta_count": 0,
        "missing_candidate_transition_count": 0,
        "missing_candidate_delay_table_count": 0,
        "missing_candidate_slew_table_count": 0,
        "invalid_adjusted_slew_count": 0,
        "positive_own_delay_delta_count": 0,
        "negative_own_delay_delta_count": 0,
        "zero_own_delay_delta_count": 0,
        "positive_candidate_output_slew_delta_count": 0,
        "negative_candidate_output_slew_delta_count": 0,
        "zero_candidate_output_slew_delta_count": 0,
        "missing_successor_point_count": 0,
        "missing_successor_transition_count": 0,
        "missing_successor_delay_table_count": 0,
        "missing_successor_slew_table_count": 0,
        "positive_successor_delta_count": 0,
        "negative_successor_delta_count": 0,
        "zero_successor_delta_count": 0,
        "positive_propagated_slew_delta_count": 0,
        "negative_propagated_slew_delta_count": 0,
        "zero_propagated_slew_delta_count": 0,
        "_predecessor_slew_delta_seconds": [],
        "_own_delay_delta_seconds": [],
        "_candidate_output_slew_delta_seconds": [],
        "_successor_signed_delta_seconds": [],
        "_propagated_slew_delta_seconds": [],
        "_applied_positive_delta_seconds": [],
        "_applied_depths": [],
    }


def _new_output_slew_propagation_stats(enabled: bool, max_depth: int) -> dict[str, Any]:
    return {
        "enabled": enabled,
        "max_depth": max_depth,
        "considered_point_count": 0,
        "missing_successor_point_count": 0,
        "missing_source_transition_count": 0,
        "missing_source_slew_table_count": 0,
        "missing_successor_transition_count": 0,
        "missing_successor_delay_table_count": 0,
        "missing_successor_slew_table_count": 0,
        "invalid_adjusted_slew_count": 0,
        "positive_slew_delta_count": 0,
        "negative_slew_delta_count": 0,
        "zero_slew_delta_count": 0,
        "positive_propagated_slew_delta_count": 0,
        "negative_propagated_slew_delta_count": 0,
        "zero_propagated_slew_delta_count": 0,
        "positive_delta_count": 0,
        "negative_delta_count": 0,
        "zero_delta_count": 0,
        "_source_slew_delta_seconds": [],
        "_propagated_slew_delta_seconds": [],
        "_signed_delta_seconds": [],
        "_applied_positive_delta_seconds": [],
        "_applied_depths": [],
    }


def _new_successor_net_delay_propagation_stats(enabled: bool, max_depth: int, ratio_cap: float) -> dict[str, Any]:
    return {
        "enabled": enabled,
        "max_depth": max_depth,
        "ratio_cap": ratio_cap,
        "considered_point_count": 0,
        "missing_successor_point_count": 0,
        "missing_successor_net_delay_count": 0,
        "missing_output_slew_count": 0,
        "invalid_successor_net_delay_count": 0,
        "invalid_output_slew_count": 0,
        "missing_source_transition_count": 0,
        "missing_source_slew_table_count": 0,
        "missing_successor_transition_count": 0,
        "missing_successor_delay_table_count": 0,
        "missing_successor_slew_table_count": 0,
        "invalid_adjusted_slew_count": 0,
        "positive_slew_delta_count": 0,
        "negative_slew_delta_count": 0,
        "zero_slew_delta_count": 0,
        "positive_propagated_slew_delta_count": 0,
        "negative_propagated_slew_delta_count": 0,
        "zero_propagated_slew_delta_count": 0,
        "positive_delta_count": 0,
        "zero_delta_count": 0,
        "capped_ratio_count": 0,
        "_source_slew_delta_seconds": [],
        "_propagated_slew_delta_seconds": [],
        "_net_delay_ratio": [],
        "_applied_positive_delta_seconds": [],
        "_applied_depths": [],
    }


def _new_observed_delay_calibration_stats(enabled: bool, ratio_cap: float) -> dict[str, Any]:
    return {
        "enabled": enabled,
        "ratio_cap": ratio_cap,
        "candidate_point_count": 0,
        "missing_observed_arc_delay_count": 0,
        "invalid_observed_arc_delay_count": 0,
        "invalid_current_model_delay_count": 0,
        "invalid_raw_ratio_count": 0,
        "raw_ratio_above_unity_count": 0,
        "raw_ratio_below_unity_count": 0,
        "raw_ratio_unity_count": 0,
        "capped_scale_count": 0,
        "applied_scale_above_unity_count": 0,
        "applied_scale_unity_count": 0,
        "_observed_arc_delay_seconds": [],
        "_current_model_delay_seconds": [],
        "_raw_delay_ratio": [],
        "_applied_delay_scale": [],
    }


def _new_observed_slew_calibration_stats(enabled: bool, ratio_cap: float) -> dict[str, Any]:
    return {
        "enabled": enabled,
        "ratio_cap": ratio_cap,
        "candidate_point_count": 0,
        "missing_observed_output_slew_count": 0,
        "invalid_observed_output_slew_count": 0,
        "invalid_current_model_slew_count": 0,
        "invalid_raw_ratio_count": 0,
        "raw_ratio_above_unity_count": 0,
        "raw_ratio_below_unity_count": 0,
        "raw_ratio_unity_count": 0,
        "capped_scale_count": 0,
        "applied_scale_above_unity_count": 0,
        "applied_scale_unity_count": 0,
        "_observed_output_slew_seconds": [],
        "_current_model_slew_seconds": [],
        "_raw_slew_ratio": [],
        "_applied_slew_scale": [],
    }


def _observed_delay_calibration_scale(
    point: dict[str, Any],
    current_model_delay_seconds: float,
    stats: dict[str, Any],
) -> float:
    if not stats.get("enabled"):
        return 1.0
    stats["candidate_point_count"] += 1
    observed_delay = _optional_float(point.get("arc_delay"))
    if observed_delay is None:
        stats["missing_observed_arc_delay_count"] += 1
        return 1.0
    if observed_delay <= 0.0 or not np.isfinite(observed_delay):
        stats["invalid_observed_arc_delay_count"] += 1
        return 1.0
    if current_model_delay_seconds <= 0.0 or not np.isfinite(current_model_delay_seconds):
        stats["invalid_current_model_delay_count"] += 1
        return 1.0

    raw_ratio = observed_delay / current_model_delay_seconds
    if raw_ratio <= 0.0 or not np.isfinite(raw_ratio):
        stats["invalid_raw_ratio_count"] += 1
        return 1.0

    ratio_cap = float(stats.get("ratio_cap", 1.0))
    scale = max(1.0, min(raw_ratio, ratio_cap))
    if raw_ratio > ratio_cap:
        stats["capped_scale_count"] += 1
    if raw_ratio > 1.0:
        stats["raw_ratio_above_unity_count"] += 1
    elif raw_ratio < 1.0:
        stats["raw_ratio_below_unity_count"] += 1
    else:
        stats["raw_ratio_unity_count"] += 1
    if scale > 1.0:
        stats["applied_scale_above_unity_count"] += 1
    else:
        stats["applied_scale_unity_count"] += 1

    stats["_observed_arc_delay_seconds"].append(observed_delay)
    stats["_current_model_delay_seconds"].append(current_model_delay_seconds)
    stats["_raw_delay_ratio"].append(raw_ratio)
    stats["_applied_delay_scale"].append(scale)
    return scale


def _observed_slew_calibration_scale(
    point: dict[str, Any],
    current_model_slew_seconds: float,
    stats: dict[str, Any],
) -> float:
    if not stats.get("enabled"):
        return 1.0
    stats["candidate_point_count"] += 1
    observed_slew = _optional_float(point.get("output_slew"))
    if observed_slew is None:
        stats["missing_observed_output_slew_count"] += 1
        return 1.0
    if observed_slew <= 0.0 or not np.isfinite(observed_slew):
        stats["invalid_observed_output_slew_count"] += 1
        return 1.0
    if current_model_slew_seconds <= 0.0 or not np.isfinite(current_model_slew_seconds):
        stats["invalid_current_model_slew_count"] += 1
        return 1.0

    raw_ratio = observed_slew / current_model_slew_seconds
    if raw_ratio <= 0.0 or not np.isfinite(raw_ratio):
        stats["invalid_raw_ratio_count"] += 1
        return 1.0

    ratio_cap = float(stats.get("ratio_cap", 1.0))
    scale = max(1.0, min(raw_ratio, ratio_cap))
    if raw_ratio > ratio_cap:
        stats["capped_scale_count"] += 1
    if raw_ratio > 1.0:
        stats["raw_ratio_above_unity_count"] += 1
    elif raw_ratio < 1.0:
        stats["raw_ratio_below_unity_count"] += 1
    else:
        stats["raw_ratio_unity_count"] += 1
    if scale > 1.0:
        stats["applied_scale_above_unity_count"] += 1
    else:
        stats["applied_scale_unity_count"] += 1

    stats["_observed_output_slew_seconds"].append(observed_slew)
    stats["_current_model_slew_seconds"].append(current_model_slew_seconds)
    stats["_raw_slew_ratio"].append(raw_ratio)
    stats["_applied_slew_scale"].append(scale)
    return scale


def _positive_predecessor_load_delta_seconds(
    liberty: LibertyModel,
    point: dict[str, Any],
    predecessor: dict[str, Any] | None,
    current_summary: CellSummary,
    candidate_summary: CellSummary,
    stats: dict[str, Any],
    *,
    delay_margin_factor: float,
) -> float:
    stats["considered_point_count"] += 1
    if predecessor is None:
        stats["missing_predecessor_point_count"] += 1
        return 0.0
    input_pin = str(point.get("from_pin"))
    current_cap = current_summary.pin_capacitance.get(input_pin)
    candidate_cap = candidate_summary.pin_capacitance.get(input_pin)
    if current_cap is None or candidate_cap is None:
        stats["missing_input_pin_capacitance_count"] += 1
        return 0.0
    cap_delta_library_units = float(candidate_cap - current_cap)
    if abs(cap_delta_library_units) <= 1.0e-15:
        stats["zero_delta_count"] += 1
        return 0.0

    delta = _predecessor_load_delta_seconds(liberty, predecessor, cap_delta_library_units, stats)
    if delta is None:
        return 0.0
    stats["_signed_delta_seconds"].append(delta)
    if delta > 1.0e-18:
        applied = delta * delay_margin_factor
        stats["positive_delta_count"] += 1
        stats["_applied_positive_delta_seconds"].append(applied)
        return applied
    if delta < -1.0e-18:
        stats["negative_delta_count"] += 1
    else:
        stats["zero_delta_count"] += 1
    return 0.0


def _predecessor_load_delta_seconds(
    liberty: LibertyModel,
    predecessor: dict[str, Any],
    cap_delta_library_units: float,
    stats: dict[str, Any],
) -> float | None:
    transition = _normalize_transition(predecessor.get("transition"))
    if transition is None:
        stats["missing_predecessor_transition_count"] += 1
        return None
    delay_kind = DELAY_KIND_BY_TRANSITION[transition]
    cell = str(predecessor.get("cell"))
    from_pin = str(predecessor.get("from_pin"))
    to_pin = str(predecessor.get("to_pin"))
    table_with_units = liberty.tables_by_key.get((cell, from_pin, to_pin, delay_kind))
    if table_with_units is None:
        stats["missing_predecessor_table_count"] += 1
        return None
    units = table_with_units.units
    if units.capacitance_unit_farads is None:
        stats["missing_predecessor_table_count"] += 1
        return None
    load_cap = _optional_float(predecessor.get("load_capacitance"))
    if load_cap is None:
        stats["missing_predecessor_table_count"] += 1
        return None
    adjusted_load = load_cap + cap_delta_library_units * units.capacitance_unit_farads
    if adjusted_load <= 0.0:
        stats["invalid_adjusted_load_count"] += 1
        return None
    current_delay = _interpolate_delay_seconds(liberty, cell, predecessor, delay_kind)
    if current_delay is None:
        stats["missing_predecessor_table_count"] += 1
        return None
    adjusted_point = dict(predecessor)
    adjusted_point["load_capacitance"] = adjusted_load
    adjusted_delay = _interpolate_delay_seconds(liberty, cell, adjusted_point, delay_kind)
    if adjusted_delay is None:
        stats["missing_predecessor_table_count"] += 1
        return None
    return adjusted_delay - current_delay


def _positive_input_slew_load_delta_seconds(
    liberty: LibertyModel,
    point: dict[str, Any],
    predecessor: dict[str, Any] | None,
    successor: dict[str, Any] | None,
    successor_by_id: dict[int, dict[str, Any]],
    current_summary: CellSummary,
    candidate_summary: CellSummary,
    candidate_cell: str,
    stats: dict[str, Any],
    observed_slew_calibration: dict[str, Any],
    *,
    delay_margin_factor: float,
    max_depth: int,
) -> dict[str, float]:
    stats["considered_point_count"] += 1
    if predecessor is None:
        stats["missing_predecessor_point_count"] += 1
        return {}
    input_pin = str(point.get("from_pin"))
    current_cap = current_summary.pin_capacitance.get(input_pin)
    candidate_cap = candidate_summary.pin_capacitance.get(input_pin)
    if current_cap is None or candidate_cap is None:
        stats["missing_input_pin_capacitance_count"] += 1
        return {}
    cap_delta_library_units = float(candidate_cap - current_cap)
    if abs(cap_delta_library_units) <= 1.0e-15:
        stats["zero_predecessor_slew_delta_count"] += 1
        return {}

    input_slew_delta = _predecessor_load_slew_delta_seconds(
        liberty,
        predecessor,
        cap_delta_library_units,
        stats,
    )
    if input_slew_delta is None:
        return {}
    stats["_predecessor_slew_delta_seconds"].append(input_slew_delta)
    if input_slew_delta <= 1.0e-18:
        if input_slew_delta < -1.0e-18:
            stats["negative_predecessor_slew_delta_count"] += 1
        else:
            stats["zero_predecessor_slew_delta_count"] += 1
        return {}
    stats["positive_predecessor_slew_delta_count"] += 1

    own_delay_delta = _candidate_input_slew_delay_delta_seconds(
        liberty,
        point,
        candidate_cell,
        input_slew_delta,
        stats,
    )
    if own_delay_delta is None:
        return {}
    point_deltas: dict[str, float] = {}
    stats["_own_delay_delta_seconds"].append(own_delay_delta)
    if own_delay_delta > 1.0e-18:
        applied = own_delay_delta * delay_margin_factor
        stats["positive_own_delay_delta_count"] += 1
        stats["_applied_positive_delta_seconds"].append(applied)
        stats["_applied_depths"].append(1)
        _add_point_delta(point_deltas, _point_key(point), applied)
    elif own_delay_delta < -1.0e-18:
        stats["negative_own_delay_delta_count"] += 1
    else:
        stats["zero_own_delay_delta_count"] += 1

    if max_depth <= 1:
        return point_deltas

    output_slew_delta = _candidate_input_slew_output_slew_delta_seconds(
        liberty,
        point,
        candidate_cell,
        input_slew_delta,
        stats,
    )
    if output_slew_delta is None:
        return point_deltas
    stats["_candidate_output_slew_delta_seconds"].append(output_slew_delta)
    if output_slew_delta <= 1.0e-18:
        if output_slew_delta < -1.0e-18:
            stats["negative_candidate_output_slew_delta_count"] += 1
        else:
            stats["zero_candidate_output_slew_delta_count"] += 1
        return point_deltas
    stats["positive_candidate_output_slew_delta_count"] += 1
    successor_point_deltas = _propagate_input_slew_successor_delta_seconds(
        liberty,
        successor,
        successor_by_id,
        output_slew_delta,
        stats,
        observed_slew_calibration,
        delay_margin_factor=delay_margin_factor,
        max_successor_depth=max_depth - 1,
    )
    for successor_point_key, delta in successor_point_deltas.items():
        _add_point_delta(point_deltas, successor_point_key, delta)
    return point_deltas


def _predecessor_load_slew_delta_seconds(
    liberty: LibertyModel,
    predecessor: dict[str, Any],
    cap_delta_library_units: float,
    stats: dict[str, Any],
) -> float | None:
    transition = _normalize_transition(predecessor.get("transition"))
    if transition is None:
        stats["missing_predecessor_transition_count"] += 1
        return None
    slew_kind = SLEW_KIND_BY_TRANSITION[transition]
    cell = str(predecessor.get("cell"))
    from_pin = str(predecessor.get("from_pin"))
    to_pin = str(predecessor.get("to_pin"))
    table_with_units = liberty.tables_by_key.get((cell, from_pin, to_pin, slew_kind))
    if table_with_units is None:
        stats["missing_predecessor_slew_table_count"] += 1
        return None
    units = table_with_units.units
    if units.capacitance_unit_farads is None:
        stats["missing_predecessor_slew_table_count"] += 1
        return None
    load_cap = _optional_float(predecessor.get("load_capacitance"))
    if load_cap is None:
        stats["missing_predecessor_slew_table_count"] += 1
        return None
    adjusted_load = load_cap + cap_delta_library_units * units.capacitance_unit_farads
    if adjusted_load <= 0.0:
        stats["invalid_adjusted_load_count"] += 1
        return None
    current_slew = _interpolate_slew_seconds(liberty, cell, predecessor, slew_kind)
    if current_slew is None:
        stats["missing_predecessor_slew_table_count"] += 1
        return None
    adjusted_point = dict(predecessor)
    adjusted_point["load_capacitance"] = adjusted_load
    adjusted_slew = _interpolate_slew_seconds(liberty, cell, adjusted_point, slew_kind)
    if adjusted_slew is None:
        stats["missing_predecessor_slew_table_count"] += 1
        return None
    return adjusted_slew - current_slew


def _candidate_input_slew_delay_delta_seconds(
    liberty: LibertyModel,
    point: dict[str, Any],
    candidate_cell: str,
    input_slew_delta_seconds: float,
    stats: dict[str, Any],
) -> float | None:
    transition = _normalize_transition(point.get("transition"))
    if transition is None:
        stats["missing_candidate_transition_count"] += 1
        return None
    input_slew = _optional_float(point.get("input_slew"))
    if input_slew is None:
        stats["missing_candidate_delay_table_count"] += 1
        return None
    adjusted_slew = input_slew + input_slew_delta_seconds
    if adjusted_slew <= 0.0:
        stats["invalid_adjusted_slew_count"] += 1
        return None
    delay_kind = DELAY_KIND_BY_TRANSITION[transition]
    current_delay = _interpolate_delay_seconds(liberty, candidate_cell, point, delay_kind)
    if current_delay is None:
        stats["missing_candidate_delay_table_count"] += 1
        return None
    adjusted_point = dict(point)
    adjusted_point["input_slew"] = adjusted_slew
    adjusted_delay = _interpolate_delay_seconds(liberty, candidate_cell, adjusted_point, delay_kind)
    if adjusted_delay is None:
        stats["missing_candidate_delay_table_count"] += 1
        return None
    return adjusted_delay - current_delay


def _candidate_input_slew_output_slew_delta_seconds(
    liberty: LibertyModel,
    point: dict[str, Any],
    candidate_cell: str,
    input_slew_delta_seconds: float,
    stats: dict[str, Any],
) -> float | None:
    transition = _normalize_transition(point.get("transition"))
    if transition is None:
        stats["missing_candidate_transition_count"] += 1
        return None
    input_slew = _optional_float(point.get("input_slew"))
    if input_slew is None:
        stats["missing_candidate_slew_table_count"] += 1
        return None
    adjusted_slew = input_slew + input_slew_delta_seconds
    if adjusted_slew <= 0.0:
        stats["invalid_adjusted_slew_count"] += 1
        return None
    slew_kind = SLEW_KIND_BY_TRANSITION[transition]
    current_slew = _interpolate_slew_seconds(liberty, candidate_cell, point, slew_kind)
    if current_slew is None:
        stats["missing_candidate_slew_table_count"] += 1
        return None
    adjusted_point = dict(point)
    adjusted_point["input_slew"] = adjusted_slew
    adjusted_output_slew = _interpolate_slew_seconds(liberty, candidate_cell, adjusted_point, slew_kind)
    if adjusted_output_slew is None:
        stats["missing_candidate_slew_table_count"] += 1
        return None
    return adjusted_output_slew - current_slew


def _propagate_input_slew_successor_delta_seconds(
    liberty: LibertyModel,
    successor: dict[str, Any] | None,
    successor_by_id: dict[int, dict[str, Any]],
    output_slew_delta_seconds: float,
    stats: dict[str, Any],
    observed_slew_calibration: dict[str, Any],
    *,
    delay_margin_factor: float,
    max_successor_depth: int,
) -> dict[str, float]:
    point_deltas: dict[str, float] = {}
    current_successor = successor
    current_slew_delta = output_slew_delta_seconds
    for depth in range(1, max_successor_depth + 1):
        if current_successor is None:
            stats["missing_successor_point_count"] += 1
            break
        delta = _successor_input_slew_delta_seconds(liberty, current_successor, current_slew_delta, stats)
        if delta is None:
            break
        stats["_successor_signed_delta_seconds"].append(delta)
        if delta > 1.0e-18:
            applied = delta * delay_margin_factor
            stats["positive_successor_delta_count"] += 1
            stats["_applied_positive_delta_seconds"].append(applied)
            stats["_applied_depths"].append(depth + 1)
            _add_point_delta(point_deltas, _point_key(current_successor), applied)
        elif delta < -1.0e-18:
            stats["negative_successor_delta_count"] += 1
        else:
            stats["zero_successor_delta_count"] += 1

        if depth >= max_successor_depth:
            break
        propagated_slew_delta = _successor_output_slew_delta_seconds(
            liberty,
            current_successor,
            current_slew_delta,
            stats,
            observed_slew_calibration,
        )
        if propagated_slew_delta is None:
            break
        stats["_propagated_slew_delta_seconds"].append(propagated_slew_delta)
        if propagated_slew_delta > 1.0e-18:
            stats["positive_propagated_slew_delta_count"] += 1
            current_slew_delta = propagated_slew_delta
            current_successor = successor_by_id.get(id(current_successor))
        elif propagated_slew_delta < -1.0e-18:
            stats["negative_propagated_slew_delta_count"] += 1
            break
        else:
            stats["zero_propagated_slew_delta_count"] += 1
            break
    return point_deltas


def _positive_successor_slew_delta_seconds(
    liberty: LibertyModel,
    point: dict[str, Any],
    successor: dict[str, Any] | None,
    successor_by_id: dict[int, dict[str, Any]],
    current_cell: str,
    candidate_cell: str,
    stats: dict[str, Any],
    observed_slew_calibration: dict[str, Any],
    *,
    delay_margin_factor: float,
    max_depth: int,
) -> dict[str, float]:
    stats["considered_point_count"] += 1
    if successor is None:
        stats["missing_successor_point_count"] += 1
        return {}
    transition = _normalize_transition(point.get("transition"))
    if transition is None:
        stats["missing_source_transition_count"] += 1
        return {}
    slew_kind = SLEW_KIND_BY_TRANSITION[transition]
    current_slew = _interpolate_slew_seconds(liberty, current_cell, point, slew_kind)
    candidate_slew = _interpolate_slew_seconds(liberty, candidate_cell, point, slew_kind)
    if current_slew is None or candidate_slew is None:
        stats["missing_source_slew_table_count"] += 1
        return {}
    slew_delta = candidate_slew - current_slew
    if slew_delta > 1.0e-18:
        slew_delta *= _observed_slew_calibration_scale(point, current_slew, observed_slew_calibration)
    stats["_source_slew_delta_seconds"].append(slew_delta)
    if slew_delta > 1.0e-18:
        stats["positive_slew_delta_count"] += 1
    elif slew_delta < -1.0e-18:
        stats["negative_slew_delta_count"] += 1
        return {}
    else:
        stats["zero_slew_delta_count"] += 1
        return {}

    point_deltas: dict[str, float] = {}
    current_successor: dict[str, Any] | None = successor
    current_slew_delta = slew_delta
    for depth in range(1, max_depth + 1):
        if current_successor is None:
            stats["missing_successor_point_count"] += 1
            break
        delta = _successor_input_slew_delta_seconds(liberty, current_successor, current_slew_delta, stats)
        if delta is None:
            break
        stats["_signed_delta_seconds"].append(delta)
        if delta > 1.0e-18:
            applied = delta * delay_margin_factor
            stats["positive_delta_count"] += 1
            stats["_applied_positive_delta_seconds"].append(applied)
            stats["_applied_depths"].append(depth)
            _add_point_delta(point_deltas, _point_key(current_successor), applied)
        elif delta < -1.0e-18:
            stats["negative_delta_count"] += 1
        else:
            stats["zero_delta_count"] += 1

        if depth >= max_depth:
            break
        propagated_slew_delta = _successor_output_slew_delta_seconds(
            liberty,
            current_successor,
            current_slew_delta,
            stats,
            observed_slew_calibration,
        )
        if propagated_slew_delta is None:
            break
        stats["_propagated_slew_delta_seconds"].append(propagated_slew_delta)
        if propagated_slew_delta > 1.0e-18:
            stats["positive_propagated_slew_delta_count"] += 1
            current_slew_delta = propagated_slew_delta
            current_successor = successor_by_id.get(id(current_successor))
        elif propagated_slew_delta < -1.0e-18:
            stats["negative_propagated_slew_delta_count"] += 1
            break
        else:
            stats["zero_propagated_slew_delta_count"] += 1
            break
    return point_deltas


def _positive_successor_net_delay_delta_seconds(
    liberty: LibertyModel,
    point: dict[str, Any],
    successor: dict[str, Any] | None,
    successor_by_id: dict[int, dict[str, Any]],
    current_cell: str,
    candidate_cell: str,
    stats: dict[str, Any],
    observed_slew_calibration: dict[str, Any],
    *,
    delay_margin_factor: float,
) -> dict[str, float]:
    stats["considered_point_count"] += 1
    transition = _normalize_transition(point.get("transition"))
    if transition is None:
        stats["missing_source_transition_count"] += 1
        return {}
    slew_kind = SLEW_KIND_BY_TRANSITION[transition]
    current_slew = _interpolate_slew_seconds(liberty, current_cell, point, slew_kind)
    candidate_slew = _interpolate_slew_seconds(liberty, candidate_cell, point, slew_kind)
    if current_slew is None or candidate_slew is None:
        stats["missing_source_slew_table_count"] += 1
        return {}
    slew_delta = candidate_slew - current_slew
    if slew_delta > 1.0e-18:
        slew_delta *= _observed_slew_calibration_scale(point, current_slew, observed_slew_calibration)
    stats["_source_slew_delta_seconds"].append(slew_delta)
    if slew_delta <= 1.0e-18:
        if slew_delta < -1.0e-18:
            stats["negative_slew_delta_count"] += 1
        else:
            stats["zero_slew_delta_count"] += 1
        return {}
    stats["positive_slew_delta_count"] += 1

    point_deltas: dict[str, float] = {}
    current_point: dict[str, Any] | None = point
    current_successor: dict[str, Any] | None = successor
    current_slew_delta = slew_delta
    max_depth = int(stats.get("max_depth", 1))
    for depth in range(1, max_depth + 1):
        if current_point is None:
            break
        if current_successor is None:
            stats["missing_successor_point_count"] += 1
        net_delta = _successor_net_delay_delta_from_slew(
            current_point,
            current_slew_delta,
            stats,
            delay_margin_factor=delay_margin_factor,
        )
        if net_delta > 0.0:
            stats["positive_delta_count"] += 1
            stats["_applied_positive_delta_seconds"].append(net_delta)
            stats["_applied_depths"].append(depth)
            _add_point_delta(
                point_deltas,
                _point_key(current_successor) if current_successor is not None else _point_key(current_point),
                net_delta,
            )
        else:
            stats["zero_delta_count"] += 1

        if depth >= max_depth or current_successor is None:
            break
        propagated_slew_delta = _successor_output_slew_delta_seconds(
            liberty,
            current_successor,
            current_slew_delta,
            stats,
            observed_slew_calibration,
        )
        if propagated_slew_delta is None:
            break
        stats["_propagated_slew_delta_seconds"].append(propagated_slew_delta)
        if propagated_slew_delta > 1.0e-18:
            stats["positive_propagated_slew_delta_count"] += 1
            current_slew_delta = propagated_slew_delta
            current_point = current_successor
            current_successor = successor_by_id.get(id(current_successor))
        elif propagated_slew_delta < -1.0e-18:
            stats["negative_propagated_slew_delta_count"] += 1
            break
        else:
            stats["zero_propagated_slew_delta_count"] += 1
            break
    return point_deltas


def _successor_net_delay_delta_from_slew(
    point: dict[str, Any],
    slew_delta_seconds: float,
    stats: dict[str, Any],
    *,
    delay_margin_factor: float,
) -> float:
    successor_net_delay = _optional_float(point.get("successor_net_delay"))
    if successor_net_delay is None:
        stats["missing_successor_net_delay_count"] += 1
        return 0.0
    if successor_net_delay < 0.0 or not np.isfinite(successor_net_delay):
        stats["invalid_successor_net_delay_count"] += 1
        return 0.0
    output_slew = _optional_float(point.get("output_slew"))
    if output_slew is None:
        stats["missing_output_slew_count"] += 1
        return 0.0
    if output_slew <= 0.0 or not np.isfinite(output_slew):
        stats["invalid_output_slew_count"] += 1
        return 0.0
    raw_ratio = successor_net_delay / output_slew
    if raw_ratio <= 0.0 or not np.isfinite(raw_ratio):
        return 0.0
    ratio_cap = float(stats.get("ratio_cap", 0.0))
    applied_ratio = min(raw_ratio, ratio_cap) if ratio_cap > 0.0 else 0.0
    if raw_ratio > applied_ratio:
        stats["capped_ratio_count"] += 1
    stats["_net_delay_ratio"].append(raw_ratio)
    return slew_delta_seconds * applied_ratio * delay_margin_factor


def _successor_input_slew_delta_seconds(
    liberty: LibertyModel,
    successor: dict[str, Any],
    slew_delta_seconds: float,
    stats: dict[str, Any],
) -> float | None:
    transition = _normalize_transition(successor.get("transition"))
    if transition is None:
        stats["missing_successor_transition_count"] += 1
        return None
    delay_kind = DELAY_KIND_BY_TRANSITION[transition]
    input_slew = _optional_float(successor.get("input_slew"))
    if input_slew is None:
        stats["missing_successor_delay_table_count"] += 1
        return None
    adjusted_slew = input_slew + slew_delta_seconds
    if adjusted_slew <= 0.0:
        stats["invalid_adjusted_slew_count"] += 1
        return None
    cell = str(successor.get("cell"))
    current_delay = _interpolate_delay_seconds(liberty, cell, successor, delay_kind)
    if current_delay is None:
        stats["missing_successor_delay_table_count"] += 1
        return None
    adjusted_point = dict(successor)
    adjusted_point["input_slew"] = adjusted_slew
    adjusted_delay = _interpolate_delay_seconds(liberty, cell, adjusted_point, delay_kind)
    if adjusted_delay is None:
        stats["missing_successor_delay_table_count"] += 1
        return None
    return adjusted_delay - current_delay


def _successor_output_slew_delta_seconds(
    liberty: LibertyModel,
    successor: dict[str, Any],
    input_slew_delta_seconds: float,
    stats: dict[str, Any],
    observed_slew_calibration: dict[str, Any],
) -> float | None:
    transition = _normalize_transition(successor.get("transition"))
    if transition is None:
        stats["missing_successor_transition_count"] += 1
        return None
    slew_kind = SLEW_KIND_BY_TRANSITION[transition]
    input_slew = _optional_float(successor.get("input_slew"))
    if input_slew is None:
        stats["missing_successor_slew_table_count"] += 1
        return None
    adjusted_slew = input_slew + input_slew_delta_seconds
    if adjusted_slew <= 0.0:
        stats["invalid_adjusted_slew_count"] += 1
        return None
    cell = str(successor.get("cell"))
    current_slew = _interpolate_slew_seconds(liberty, cell, successor, slew_kind)
    if current_slew is None:
        stats["missing_successor_slew_table_count"] += 1
        return None
    adjusted_point = dict(successor)
    adjusted_point["input_slew"] = adjusted_slew
    adjusted_slew_value = _interpolate_slew_seconds(liberty, cell, adjusted_point, slew_kind)
    if adjusted_slew_value is None:
        stats["missing_successor_slew_table_count"] += 1
        return None
    output_slew_delta = adjusted_slew_value - current_slew
    if output_slew_delta > 1.0e-18:
        output_slew_delta *= _observed_slew_calibration_scale(
            successor,
            current_slew,
            observed_slew_calibration,
        )
    return output_slew_delta


def _is_lower_leakage_area_candidate(current: CellSummary, candidate: CellSummary, max_area_ratio: float) -> bool:
    if candidate.name == current.name:
        return False
    if current.area is None or current.leakage_power is None or candidate.area is None or candidate.leakage_power is None:
        return False
    if candidate.area > current.area * max_area_ratio + 1.0e-12:
        return False
    return candidate.leakage_power < current.leakage_power


def _candidate_filter_reason(
    current_cell: str,
    candidate_cell: str,
    current: CellSummary,
    candidate: CellSummary,
    openroad_masters: dict[str, dict[str, Any]],
    options: CandidateFilterOptions,
) -> str | None:
    if options.respect_dont_use and candidate.dont_use:
        return "candidate_dont_use"
    if options.require_same_footprint:
        if not current.cell_footprint or not candidate.cell_footprint:
            return "missing_cell_footprint"
        if current.cell_footprint != candidate.cell_footprint:
            return "footprint_mismatch"
    if options.max_input_cap_ratio is not None:
        reason = _input_cap_filter_reason(current, candidate, options.max_input_cap_ratio)
        if reason is not None:
            return reason
    if options.require_known_vt_class or options.require_same_vt_class:
        reason = _vt_class_filter_reason(
            current_cell,
            candidate_cell,
            require_same_vt_class=options.require_same_vt_class,
            require_known_vt_class=options.require_known_vt_class,
        )
        if reason is not None:
            return reason
    if options.require_openroad_master_compatibility:
        return _openroad_master_filter_reason(
            current_cell,
            candidate_cell,
            openroad_masters,
            require_same_site=options.require_same_site,
            require_same_height=options.require_same_height,
            require_no_wider=options.require_no_wider,
            require_core_master=options.require_core_master,
        )
    return None


def infer_cell_vt_class(cell_name: str | None) -> str | None:
    if not cell_name:
        return None
    upper = str(cell_name).upper()
    asap7 = re.search(r"_ASAP7_[^_]+_(SL|L|R)$", upper)
    if asap7:
        return {"SL": "SLVT", "L": "LVT", "R": "RVT"}[asap7.group(1)]
    tokens = [token for token in re.split(r"[^A-Z0-9]+", upper) if token]
    for token in tokens:
        if token in {"ULVT", "SLVT", "LVT", "RVT", "SVT", "HVT"}:
            return token
    return None


def _vt_class_filter_reason(
    current_cell: str,
    candidate_cell: str,
    *,
    require_same_vt_class: bool,
    require_known_vt_class: bool,
) -> str | None:
    current_vt = infer_cell_vt_class(current_cell)
    candidate_vt = infer_cell_vt_class(candidate_cell)
    if current_vt is None or candidate_vt is None:
        return "missing_vt_class" if require_known_vt_class else None
    if require_same_vt_class and current_vt != candidate_vt:
        return "vt_class_mismatch"
    return None


def _setup_slack_filter_reason(
    path_deltas_seconds: dict[int, float],
    path_slacks: dict[int, float],
    min_setup_slack_margin_seconds: float | None,
) -> str | None:
    if min_setup_slack_margin_seconds is None:
        return None
    if min_setup_slack_margin_seconds < 0.0 or not np.isfinite(min_setup_slack_margin_seconds):
        raise ValueError(
            "min_setup_slack_margin_seconds must be finite and non-negative when provided"
        )
    for check_index, delta_seconds in path_deltas_seconds.items():
        slack_seconds = path_slacks.get(check_index)
        if slack_seconds is None:
            return "missing_setup_slack"
        if slack_seconds - delta_seconds < min_setup_slack_margin_seconds:
            return "setup_slack_margin"
    return None


def _input_cap_filter_reason(current: CellSummary, candidate: CellSummary, max_input_cap_ratio: float) -> str | None:
    if max_input_cap_ratio <= 0.0:
        raise ValueError("max_input_cap_ratio must be positive when provided")
    for pin, current_cap in current.pin_capacitance.items():
        candidate_cap = candidate.pin_capacitance.get(pin)
        if candidate_cap is None:
            return "missing_pin_capacitance"
        if candidate_cap > current_cap * max_input_cap_ratio + 1.0e-15:
            return "input_cap_increase"
    return None


def _openroad_master_filter_reason(
    current_cell: str,
    candidate_cell: str,
    openroad_masters: dict[str, dict[str, Any]],
    *,
    require_same_site: bool,
    require_same_height: bool,
    require_no_wider: bool,
    require_core_master: bool,
) -> str | None:
    current = openroad_masters.get(current_cell)
    candidate = openroad_masters.get(candidate_cell)
    if current is None or candidate is None:
        return "missing_openroad_master"
    if require_core_master and candidate.get("is_core") is not True:
        return "candidate_not_core"
    if require_same_site:
        current_site = current.get("site_name")
        candidate_site = candidate.get("site_name")
        if not current_site or not candidate_site:
            return "missing_site"
        if current_site != candidate_site:
            return "site_mismatch"
    if require_same_height:
        current_height = _optional_float(current.get("height_dbu"))
        candidate_height = _optional_float(candidate.get("height_dbu"))
        if current_height is None or candidate_height is None:
            return "missing_height"
        if int(current_height) != int(candidate_height):
            return "height_mismatch"
    if require_no_wider:
        current_width = _optional_float(current.get("width_dbu"))
        candidate_width = _optional_float(candidate.get("width_dbu"))
        if current_width is None or candidate_width is None:
            return "missing_width"
        if candidate_width > current_width:
            return "wider_candidate"
    return None


def _interpolate_delay_seconds(
    liberty: LibertyModel,
    cell: str,
    point: dict[str, Any],
    table_kind: str,
) -> float | None:
    from_pin = str(point.get("from_pin"))
    to_pin = str(point.get("to_pin"))
    input_slew = _optional_float(point.get("input_slew"))
    load_cap = _optional_float(point.get("load_capacitance"))
    if input_slew is None or load_cap is None:
        return None
    table_with_units = liberty.tables_by_key.get((cell, from_pin, to_pin, table_kind))
    if table_with_units is None:
        return None
    units = table_with_units.units
    if units.time_unit_seconds is None or units.capacitance_unit_farads is None:
        return None
    x1 = input_slew / units.time_unit_seconds
    x2 = load_cap / units.capacitance_unit_farads
    value = interpolate_table(table_with_units.table, x1, x2, clamp=True)
    return value * units.time_unit_seconds


def _interpolate_slew_seconds(
    liberty: LibertyModel,
    cell: str,
    point: dict[str, Any],
    table_kind: str,
) -> float | None:
    from_pin = str(point.get("from_pin"))
    to_pin = str(point.get("to_pin"))
    input_slew = _optional_float(point.get("input_slew"))
    load_cap = _optional_float(point.get("load_capacitance"))
    if input_slew is None or load_cap is None:
        return None
    table_with_units = liberty.tables_by_key.get((cell, from_pin, to_pin, table_kind))
    if table_with_units is None:
        return None
    units = table_with_units.units
    if units.time_unit_seconds is None or units.capacitance_unit_farads is None:
        return None
    x1 = input_slew / units.time_unit_seconds
    x2 = load_cap / units.capacitance_unit_farads
    value = interpolate_table(table_with_units.table, x1, x2, clamp=True)
    return value * units.time_unit_seconds


def _build_lp(
    candidates: list[CandidateVar],
    path_slacks: dict[int, float],
    slack_guard_seconds: float,
    metadata: dict[str, Any],
) -> LPProblem:
    n_vars = len(candidates)
    c = -np.asarray([candidate.leakage_saving for candidate in candidates], dtype=float)
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    rhs: list[float] = []
    row = 0
    for check_index in sorted(path_slacks):
        budget = max(0.0, path_slacks[check_index] - slack_guard_seconds) / LP_TIME_UNIT_SECONDS
        row_has_coeff = False
        for candidate in candidates:
            coeff = candidate.path_deltas_seconds.get(check_index, 0.0) / LP_TIME_UNIT_SECONDS
            if coeff <= 0.0:
                continue
            rows.append(row)
            cols.append(candidate.index)
            data.append(coeff)
            row_has_coeff = True
        if row_has_coeff:
            rhs.append(budget)
            row += 1
    by_instance: dict[str, list[int]] = {}
    for candidate in candidates:
        by_instance.setdefault(candidate.instance, []).append(candidate.index)
    for indices in by_instance.values():
        for index in indices:
            rows.append(row)
            cols.append(index)
            data.append(1.0)
        rhs.append(1.0)
        row += 1
    a_ub = sparse.csr_matrix((data, (rows, cols)), shape=(row, n_vars)) if row else None
    return LPProblem(
        name=str(metadata.get("source_design", {}).get("design_nickname") or metadata.get("source_design", {}).get("design_name") or "rsz_recover"),
        c=c,
        a_ub=a_ub,
        b_ub=np.asarray(rhs, dtype=float) if row else None,
        lb=np.zeros(n_vars, dtype=float),
        ub=np.ones(n_vars, dtype=float),
        metadata=metadata,
    )


def _build_summary(
    operating_points_payload: dict[str, Any],
    liberty_paths: list[Path],
    liberty: LibertyModel,
    points: list[dict[str, Any]],
    instance_points: dict[str, list[dict[str, Any]]],
    path_slacks: dict[int, float],
    slack_guard_seconds: float,
    delay_margin_factor: float,
    max_area_ratio: float,
    filter_options: CandidateFilterOptions,
    include_input_cap_load_deltas: bool,
    input_cap_propagation: dict[str, Any],
    include_input_slew_load_deltas: bool,
    input_slew_propagation_depth: int,
    input_slew_propagation: dict[str, Any],
    include_output_slew_load_deltas: bool,
    output_slew_propagation_depth: int,
    output_slew_propagation: dict[str, Any],
    include_successor_net_delay_deltas: bool,
    successor_net_delay_propagation_depth: int,
    successor_net_delay_ratio_cap: float,
    successor_net_delay_ratio_cap_policy: str | None,
    successor_net_delay_propagation: dict[str, Any],
    observed_delay_calibration: dict[str, Any],
    observed_slew_calibration: dict[str, Any],
    max_transition_limits: dict[str, Any],
    point_max_transition_budgets: dict[str, float],
    max_capacitance_limits: dict[str, Any],
    point_max_capacitance_budgets: dict[str, float],
    skipped_points: dict[str, int],
    skipped_instances: dict[str, int],
    skipped_candidates: dict[str, int],
    candidates: list[CandidateVar],
    lp: LPProblem,
) -> dict[str, Any]:
    candidate_instances = {candidate.instance for candidate in candidates}
    current_leakage_by_instance = {
        instance: liberty.cell_summaries[cell].leakage_power
        for instance, cell in _instance_cells(instance_points).items()
        if cell in liberty.cell_summaries and liberty.cell_summaries[cell].leakage_power is not None
    }
    return {
        "schema": SCHEMA,
        "source_operating_points": operating_points_payload.get("design", {}),
        "liberty_files": [str(path) for path in liberty_paths],
        "parameters": {
            "slack_guard_seconds": slack_guard_seconds,
            "slack_guard_ps": slack_guard_seconds * 1.0e12,
            "delay_margin_factor": delay_margin_factor,
            "max_area_ratio": max_area_ratio,
            "include_input_cap_load_deltas": include_input_cap_load_deltas,
            "include_input_slew_load_deltas": include_input_slew_load_deltas,
            "input_slew_propagation_depth": input_slew_propagation_depth,
            "include_output_slew_load_deltas": include_output_slew_load_deltas,
            "output_slew_propagation_depth": output_slew_propagation_depth,
            "include_successor_net_delay_deltas": include_successor_net_delay_deltas,
            "successor_net_delay_propagation_depth": successor_net_delay_propagation_depth,
            "successor_net_delay_ratio_cap": successor_net_delay_ratio_cap,
            "successor_net_delay_ratio_cap_policy": successor_net_delay_ratio_cap_policy,
            "calibrate_candidate_delay_with_observed_arc_delay": bool(
                observed_delay_calibration.get("enabled", False)
            ),
            "observed_delay_ratio_cap": float(observed_delay_calibration.get("ratio_cap", 1.0)),
            "calibrate_candidate_slew_with_observed_output_slew": bool(
                observed_slew_calibration.get("enabled", False)
            ),
            "observed_slew_ratio_cap": float(observed_slew_calibration.get("ratio_cap", 1.0)),
            "candidate_filter_options": filter_options.to_dict(),
            "candidate_model": (
                "Same Liberty timing signature, lower leakage, no larger area; own-cell delay "
                "deltas use transition-selected bilinear NLDM interpolation at current "
                "slew/load. When enabled, observed-arc-delay calibration conservatively "
                "scales positive own-cell candidate deltas by a bounded OpenSTA-observed "
                "arc-delay/current-model ratio. When enabled, observed-output-slew calibration "
                "conservatively scales positive candidate output-slew deltas by a bounded "
                "OpenSTA-observed output-slew/current-model ratio before sampled slew-limit, "
                "max-transition, and output-slew propagation rows consume them. When enabled, "
                "input-cap, input-slew, and output-slew propagation conservatively add positive "
                "propagated delay deltas. The optional successor-net-delay guard charges a sampled "
                "wire-delay term proportional to positive output-slew increase. Negative deltas are "
                "recorded but not credited."
            ),
            "caveats": [
                "This is a measure-only LP relaxation for conservative candidate selection, not the final GP.",
                _candidate_filter_caveat(filter_options),
                _propagation_caveat(
                    include_input_cap_load_deltas,
                    include_input_slew_load_deltas,
                    input_slew_propagation_depth,
                    include_output_slew_load_deltas,
                    output_slew_propagation_depth,
                    include_successor_net_delay_deltas,
                    successor_net_delay_propagation_depth,
                    successor_net_delay_ratio_cap,
                ),
                _observed_delay_calibration_caveat(observed_delay_calibration),
                _observed_slew_calibration_caveat(observed_slew_calibration),
                "OpenSTA validation and snapping are required before any apply path.",
            ],
        },
        "counts": {
            "operating_point_count": len(points),
            "usable_point_instance_count": len(instance_points),
            "path_count": len(path_slacks),
            "liberty_cell_count": len(liberty.cell_summaries),
            "equivalence_signature_count": len(liberty.cells_by_signature),
            "candidate_variable_count": len(candidates),
            "candidate_instance_count": len(candidate_instances),
            "current_instance_leakage_count": len(current_leakage_by_instance),
            "lp_rows": lp.n_rows,
            "lp_nnz": lp.nnz,
            "skipped_points": skipped_points,
            "skipped_instances": skipped_instances,
            "skipped_candidates": {key: value for key, value in sorted(skipped_candidates.items()) if value},
        },
        "path_slack": _numeric_summary(path_slacks.values()),
        "path_slack_ps": _numeric_summary(value * 1.0e12 for value in path_slacks.values()),
        "path_budget_ps": _numeric_summary(max(0.0, value - slack_guard_seconds) * 1.0e12 for value in path_slacks.values()),
        "current_sampled_instance_leakage": {
            "total": float(sum(current_leakage_by_instance.values())),
            "summary": _numeric_summary(current_leakage_by_instance.values()),
        },
        "candidate_leakage_saving": _numeric_summary(candidate.leakage_saving for candidate in candidates),
        "candidate_max_delay_delta_ps": _numeric_summary(candidate.max_delta_seconds * 1.0e12 for candidate in candidates),
        "candidate_self_delay_delta_ps": _numeric_summary(
            sum((candidate.self_path_deltas_seconds or {}).values()) * 1.0e12 for candidate in candidates
        ),
        "candidate_input_cap_load_delta_ps": _numeric_summary(
            sum((candidate.input_cap_load_deltas_seconds or {}).values()) * 1.0e12 for candidate in candidates
        ),
        "candidate_input_slew_load_delta_ps": _numeric_summary(
            sum((candidate.input_slew_load_deltas_seconds or {}).values()) * 1.0e12 for candidate in candidates
        ),
        "candidate_output_slew_load_delta_ps": _numeric_summary(
            sum((candidate.output_slew_load_deltas_seconds or {}).values()) * 1.0e12 for candidate in candidates
        ),
        "candidate_successor_net_delay_delta_ps": _numeric_summary(
            sum((candidate.successor_net_delay_deltas_seconds or {}).values()) * 1.0e12
            for candidate in candidates
        ),
        "candidate_point_delta_ps": _numeric_summary(
            sum((candidate.point_deltas_seconds or {}).values()) * 1.0e12 for candidate in candidates
        ),
        "candidate_point_output_slew_delta_ps": _numeric_summary(
            sum((candidate.point_output_slew_deltas_seconds or {}).values()) * 1.0e12 for candidate in candidates
        ),
        "candidate_point_max_transition_margin_delta_ps": _numeric_summary(
            sum((candidate.point_max_transition_margin_deltas_seconds or {}).values()) * 1.0e12
            for candidate in candidates
        ),
        "candidate_point_max_capacitance_margin_delta_ff": _numeric_summary(
            sum((candidate.point_max_capacitance_margin_deltas_farads or {}).values()) * 1.0e15
            for candidate in candidates
        ),
        "point_max_transition_budgets_seconds": {
            key: value for key, value in sorted(point_max_transition_budgets.items())
        },
        "point_max_transition_budget_ps": {
            key: value * 1.0e12 for key, value in sorted(point_max_transition_budgets.items())
        },
        "point_max_capacitance_budgets_farads": {
            key: value for key, value in sorted(point_max_capacitance_budgets.items())
        },
        "point_max_capacitance_budget_ff": {
            key: value * 1.0e15 for key, value in sorted(point_max_capacitance_budgets.items())
        },
        "max_transition_limits": _finalize_max_transition_limit_stats(max_transition_limits),
        "max_capacitance_limits": _finalize_max_capacitance_limit_stats(max_capacitance_limits),
        "input_cap_propagation": _finalize_input_cap_propagation_stats(input_cap_propagation),
        "input_slew_propagation": _finalize_input_slew_propagation_stats(input_slew_propagation),
        "output_slew_propagation": _finalize_output_slew_propagation_stats(output_slew_propagation),
        "successor_net_delay_propagation": _finalize_successor_net_delay_propagation_stats(
            successor_net_delay_propagation
        ),
        "observed_delay_calibration": _finalize_observed_delay_calibration_stats(
            observed_delay_calibration
        ),
        "observed_slew_calibration": _finalize_observed_slew_calibration_stats(
            observed_slew_calibration
        ),
        "lp_summary": lp.summary(),
        "top_individual_candidates": [
            candidate.to_dict()
            for candidate in sorted(candidates, key=lambda candidate: (-candidate.leakage_saving, candidate.instance, candidate.candidate_cell))[:50]
        ],
        "candidates": [candidate.to_dict() for candidate in candidates],
    }


def solve_and_summarize(
    lp: LPProblem,
    candidates: list[CandidateVar],
    path_slacks: dict[int, float],
    slack_guard_seconds: float,
    backend: str,
    tol: float,
    solution_out: Path | None = None,
) -> dict[str, Any]:
    result = solve_lp(lp, backend, tol=tol)
    if solution_out is not None:
        write_solution_npz(solution_out, lp, result, tol)
    summary = {
        "result": result.to_jsonable(include_solution=False),
        "solution_artifact": None if solution_out is None else str(solution_out),
    }
    if result.x is not None and result.success:
        summary["selected"] = _summarize_solution(result.x, candidates, path_slacks, slack_guard_seconds)
    return summary


def _summarize_solution(
    x: np.ndarray,
    candidates: list[CandidateVar],
    path_slacks: dict[int, float],
    slack_guard_seconds: float,
) -> dict[str, Any]:
    leakage_saved = 0.0
    path_usage = {check_index: 0.0 for check_index in path_slacks}
    selected = []
    for value, candidate in zip(x, candidates, strict=True):
        if value <= 1.0e-7:
            continue
        frac = float(value)
        leakage_saved += candidate.leakage_saving * frac
        for check_index, delta in candidate.path_deltas_seconds.items():
            path_usage[check_index] = path_usage.get(check_index, 0.0) + delta * frac
        selected.append(
            {
                "fraction": frac,
                "instance": candidate.instance,
                "current_cell": candidate.current_cell,
                "candidate_cell": candidate.candidate_cell,
                "leakage_saving": candidate.leakage_saving,
                "weighted_leakage_saving": candidate.leakage_saving * frac,
                "max_delta_ps": candidate.max_delta_seconds * 1.0e12,
            }
        )
    budgets = {check_index: max(0.0, slack - slack_guard_seconds) for check_index, slack in path_slacks.items()}
    utilizations = []
    violations = []
    for check_index, usage in path_usage.items():
        budget = budgets.get(check_index, 0.0)
        if budget > 0.0:
            utilizations.append(usage / budget)
        elif usage > 1.0e-18:
            violations.append({"check_index": check_index, "usage_seconds": usage, "budget_seconds": budget})
    selected.sort(key=lambda item: -float(item["weighted_leakage_saving"]))
    return {
        "nonzero_variable_count": len(selected),
        "integral_variable_count": sum(1 for item in selected if float(item["fraction"]) >= 1.0 - 1.0e-6),
        "fractional_variable_count": sum(1 for item in selected if 1.0e-6 < float(item["fraction"]) < 1.0 - 1.0e-6),
        "leakage_saved": leakage_saved,
        "path_budget_utilization": _numeric_summary(utilizations),
        "path_usage_ps": _numeric_summary(value * 1.0e12 for value in path_usage.values()),
        "constraint_violation_count": len(violations),
        "constraint_violation_examples": violations[:20],
        "top_selected": selected[:100],
    }


def _instance_cells(instance_points: dict[str, list[dict[str, Any]]]) -> dict[str, str]:
    return {instance: str(points[0].get("cell")) for instance, points in instance_points.items() if points}


def _payload_liberty_files(payload: dict[str, Any]) -> list[str]:
    coverage = payload.get("liberty_coverage")
    if isinstance(coverage, dict) and isinstance(coverage.get("liberty_files"), list):
        return [str(path) for path in coverage["liberty_files"]]
    return []


def _payload_openroad_cell_masters(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    masters = payload.get("openroad_cell_masters")
    if isinstance(masters, dict) and isinstance(masters.get("cells"), dict):
        return {
            str(name): value
            for name, value in masters["cells"].items()
            if isinstance(value, dict)
        }
    return {}


def _candidate_filter_caveat(options: CandidateFilterOptions) -> str:
    enabled: list[str] = []
    if options.respect_dont_use:
        enabled.append("Liberty dont_use")
    if options.require_same_footprint:
        enabled.append("Liberty cell_footprint")
    if options.max_input_cap_ratio is not None:
        enabled.append(f"input-cap ratio <= {options.max_input_cap_ratio:g}")
    if options.min_setup_slack_margin_seconds is not None:
        enabled.append(
            f"per-candidate setup slack margin >= {options.min_setup_slack_margin_seconds * 1.0e12:g}ps"
        )
    if options.require_same_vt_class:
        enabled.append("same detected VT class")
    if options.require_known_vt_class:
        enabled.append("known VT class")
    if options.require_openroad_master_compatibility:
        checks = []
        if options.require_same_site:
            checks.append("same site")
        if options.require_same_height:
            checks.append("same height")
        if options.require_no_wider:
            checks.append("no wider")
        if options.require_core_master:
            checks.append("core master")
        enabled.append("OpenROAD master " + "/".join(checks))
    if not enabled:
        return "Legal placement, dont_use, site, footprint, input-capacitance, and VT filters are not applied here."
    return (
        "Applied candidate filters: "
        + ", ".join(enabled)
        + ". VT implant-class equivalence uses cell-name/library-family inference when enabled."
    )


def _propagation_caveat(
    include_input_cap_load_deltas: bool,
    include_input_slew_load_deltas: bool,
    input_slew_propagation_depth: int,
    include_output_slew_load_deltas: bool,
    output_slew_propagation_depth: int,
    include_successor_net_delay_deltas: bool,
    successor_net_delay_propagation_depth: int,
    successor_net_delay_ratio_cap: float,
) -> str:
    enabled = []
    if include_input_cap_load_deltas:
        enabled.append("input-capacitance predecessor load")
    if include_input_slew_load_deltas:
        enabled.append(f"input-slew load recurrence to depth {input_slew_propagation_depth}")
    if include_output_slew_load_deltas:
        enabled.append(f"output-slew successor delay to depth {output_slew_propagation_depth}")
    if include_successor_net_delay_deltas:
        enabled.append(
            "sampled successor-net delay "
            f"to depth {successor_net_delay_propagation_depth} with ratio cap {successor_net_delay_ratio_cap:g}"
        )
    if not enabled:
        return "Input-capacitance, input-slew, output-slew, and successor-net-delay propagation are disabled; candidate timing deltas are local to the swapped cell."
    return (
        "Propagation is bounded and conservative for "
        + " and ".join(enabled)
        + ": positive neighbor delay deltas are charged, while negative deltas are recorded but not credited."
    )


def _observed_delay_calibration_caveat(stats: dict[str, Any]) -> str:
    if not stats.get("enabled"):
        return "Observed OpenSTA arc-delay calibration is disabled; own-cell candidate deltas use only Liberty NLDM interpolation."
    return (
        "Observed OpenSTA arc-delay calibration is enabled: positive own-cell candidate delay "
        f"deltas are multiplied by max(1, min(observed_arc_delay/current_model_delay, {float(stats.get('ratio_cap', 1.0)):g})). "
        "This is a conservative sampled-point guard, not a full replacement for OpenSTA Ceff/wire-delay modeling."
    )


def _observed_slew_calibration_caveat(stats: dict[str, Any]) -> str:
    if not stats.get("enabled"):
        return "Observed OpenSTA output-slew calibration is disabled; candidate output-slew deltas use only Liberty NLDM interpolation."
    return (
        "Observed OpenSTA output-slew calibration is enabled: positive candidate output-slew "
        f"deltas are multiplied by max(1, min(observed_output_slew/current_model_slew, {float(stats.get('ratio_cap', 1.0)):g})). "
        "This is a conservative sampled-point guard for slew-limit, max-transition, and successor-propagation rows."
    )


def _finalize_max_transition_limit_stats(stats: dict[str, Any]) -> dict[str, Any]:
    baseline_margins = list(stats.get("_baseline_margin_seconds", []))
    positive_deltas = list(stats.get("_positive_margin_delta_seconds", []))
    public = {
        key: value
        for key, value in stats.items()
        if key not in {"_baseline_margin_seconds", "_positive_margin_delta_seconds"}
    }
    public["baseline_margin_ps"] = _numeric_summary(value * 1.0e12 for value in baseline_margins)
    public["positive_margin_delta_ps"] = _numeric_summary(value * 1.0e12 for value in positive_deltas)
    return public


def _finalize_max_capacitance_limit_stats(stats: dict[str, Any]) -> dict[str, Any]:
    baseline_margins = list(stats.get("_baseline_margin_farads", []))
    positive_deltas = list(stats.get("_positive_margin_delta_farads", []))
    public = {
        key: value
        for key, value in stats.items()
        if key not in {"_baseline_margin_farads", "_positive_margin_delta_farads"}
    }
    public["baseline_margin_ff"] = _numeric_summary(value * 1.0e15 for value in baseline_margins)
    public["positive_margin_delta_ff"] = _numeric_summary(value * 1.0e15 for value in positive_deltas)
    return public


def _finalize_input_cap_propagation_stats(stats: dict[str, Any]) -> dict[str, Any]:
    signed = list(stats.get("_signed_delta_seconds", []))
    applied = list(stats.get("_applied_positive_delta_seconds", []))
    public = {
        key: value
        for key, value in stats.items()
        if key not in {"_signed_delta_seconds", "_applied_positive_delta_seconds"}
    }
    public["signed_delta_ps"] = _numeric_summary(value * 1.0e12 for value in signed)
    public["applied_positive_delta_ps"] = _numeric_summary(value * 1.0e12 for value in applied)
    return public


def _finalize_input_slew_propagation_stats(stats: dict[str, Any]) -> dict[str, Any]:
    predecessor_slew = list(stats.get("_predecessor_slew_delta_seconds", []))
    own_delay = list(stats.get("_own_delay_delta_seconds", []))
    candidate_output_slew = list(stats.get("_candidate_output_slew_delta_seconds", []))
    successor_signed = list(stats.get("_successor_signed_delta_seconds", []))
    propagated_slew = list(stats.get("_propagated_slew_delta_seconds", []))
    applied = list(stats.get("_applied_positive_delta_seconds", []))
    applied_depths = list(stats.get("_applied_depths", []))
    public = {
        key: value
        for key, value in stats.items()
        if key
        not in {
            "_predecessor_slew_delta_seconds",
            "_own_delay_delta_seconds",
            "_candidate_output_slew_delta_seconds",
            "_successor_signed_delta_seconds",
            "_propagated_slew_delta_seconds",
            "_applied_positive_delta_seconds",
            "_applied_depths",
        }
    }
    public["predecessor_slew_delta_ps"] = _numeric_summary(value * 1.0e12 for value in predecessor_slew)
    public["own_delay_delta_ps"] = _numeric_summary(value * 1.0e12 for value in own_delay)
    public["candidate_output_slew_delta_ps"] = _numeric_summary(value * 1.0e12 for value in candidate_output_slew)
    public["successor_signed_delta_ps"] = _numeric_summary(value * 1.0e12 for value in successor_signed)
    public["propagated_slew_delta_ps"] = _numeric_summary(value * 1.0e12 for value in propagated_slew)
    public["applied_positive_delta_ps"] = _numeric_summary(value * 1.0e12 for value in applied)
    public["applied_depth"] = _numeric_summary(applied_depths)
    return public


def _finalize_output_slew_propagation_stats(stats: dict[str, Any]) -> dict[str, Any]:
    source_slew = list(stats.get("_source_slew_delta_seconds", []))
    propagated_slew = list(stats.get("_propagated_slew_delta_seconds", []))
    signed = list(stats.get("_signed_delta_seconds", []))
    applied = list(stats.get("_applied_positive_delta_seconds", []))
    applied_depths = list(stats.get("_applied_depths", []))
    public = {
        key: value
        for key, value in stats.items()
        if key
        not in {
            "_source_slew_delta_seconds",
            "_propagated_slew_delta_seconds",
            "_signed_delta_seconds",
            "_applied_positive_delta_seconds",
            "_applied_depths",
        }
    }
    public["source_slew_delta_ps"] = _numeric_summary(value * 1.0e12 for value in source_slew)
    public["propagated_slew_delta_ps"] = _numeric_summary(value * 1.0e12 for value in propagated_slew)
    public["signed_delta_ps"] = _numeric_summary(value * 1.0e12 for value in signed)
    public["applied_positive_delta_ps"] = _numeric_summary(value * 1.0e12 for value in applied)
    public["applied_depth"] = _numeric_summary(applied_depths)
    return public


def _finalize_successor_net_delay_propagation_stats(stats: dict[str, Any]) -> dict[str, Any]:
    source_slew = list(stats.get("_source_slew_delta_seconds", []))
    propagated_slew = list(stats.get("_propagated_slew_delta_seconds", []))
    ratios = list(stats.get("_net_delay_ratio", []))
    applied = list(stats.get("_applied_positive_delta_seconds", []))
    applied_depths = list(stats.get("_applied_depths", []))
    public = {
        key: value
        for key, value in stats.items()
        if key
        not in {
            "_source_slew_delta_seconds",
            "_propagated_slew_delta_seconds",
            "_net_delay_ratio",
            "_applied_positive_delta_seconds",
            "_applied_depths",
        }
    }
    public["source_slew_delta_ps"] = _numeric_summary(value * 1.0e12 for value in source_slew)
    public["propagated_slew_delta_ps"] = _numeric_summary(value * 1.0e12 for value in propagated_slew)
    public["net_delay_ratio"] = _numeric_summary(ratios)
    public["applied_positive_delta_ps"] = _numeric_summary(value * 1.0e12 for value in applied)
    public["applied_depth"] = _numeric_summary(applied_depths)
    return public


def _finalize_observed_delay_calibration_stats(stats: dict[str, Any]) -> dict[str, Any]:
    observed = list(stats.get("_observed_arc_delay_seconds", []))
    current = list(stats.get("_current_model_delay_seconds", []))
    raw_ratio = list(stats.get("_raw_delay_ratio", []))
    applied_scale = list(stats.get("_applied_delay_scale", []))
    public = {
        key: value
        for key, value in stats.items()
        if key
        not in {
            "_observed_arc_delay_seconds",
            "_current_model_delay_seconds",
            "_raw_delay_ratio",
            "_applied_delay_scale",
        }
    }
    public["observed_arc_delay_ps"] = _numeric_summary(value * 1.0e12 for value in observed)
    public["current_model_delay_ps"] = _numeric_summary(value * 1.0e12 for value in current)
    public["raw_delay_ratio"] = _numeric_summary(raw_ratio)
    public["applied_delay_scale"] = _numeric_summary(applied_scale)
    return public


def _finalize_observed_slew_calibration_stats(stats: dict[str, Any]) -> dict[str, Any]:
    observed = list(stats.get("_observed_output_slew_seconds", []))
    current = list(stats.get("_current_model_slew_seconds", []))
    raw_ratio = list(stats.get("_raw_slew_ratio", []))
    applied_scale = list(stats.get("_applied_slew_scale", []))
    public = {
        key: value
        for key, value in stats.items()
        if key
        not in {
            "_observed_output_slew_seconds",
            "_current_model_slew_seconds",
            "_raw_slew_ratio",
            "_applied_slew_scale",
        }
    }
    public["observed_output_slew_ps"] = _numeric_summary(value * 1.0e12 for value in observed)
    public["current_model_slew_ps"] = _numeric_summary(value * 1.0e12 for value in current)
    public["raw_slew_ratio"] = _numeric_summary(raw_ratio)
    public["applied_slew_scale"] = _numeric_summary(applied_scale)
    return public


def _normalize_transition(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"rise", "rising", "true", "1"}:
        return "rise"
    if text in {"fall", "falling", "false", "0"}:
        return "fall"
    return None


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _numeric_summary(values: Iterable[Any]) -> dict[str, Any]:
    nums = np.asarray([float(value) for value in values if value is not None], dtype=float)
    nums = nums[np.isfinite(nums)]
    if nums.size == 0:
        return {"count": 0}
    return {
        "count": int(nums.size),
        "min": float(np.min(nums)),
        "median": float(np.median(nums)),
        "p95": float(np.percentile(nums, 95)),
        "max": float(np.max(nums)),
    }


def load_operating_points(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a measure-only RSZ recover_power candidate LP from timing arcs.")
    parser.add_argument("--operating-points", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--lp-out", type=Path)
    parser.add_argument("--liberty-files", default="")
    parser.add_argument("--slack-guard-ps", type=float, default=5.0)
    parser.add_argument("--delay-margin-factor", type=float, default=1.25)
    parser.add_argument("--max-area-ratio", type=float, default=1.0)
    parser.add_argument("--respect-dont-use", action="store_true")
    parser.add_argument("--require-same-footprint", action="store_true")
    parser.add_argument(
        "--max-input-cap-ratio",
        type=float,
        help="If set, reject swaps whose matching input-pin capacitance exceeds current cap by this ratio.",
    )
    setup_slack_group = parser.add_mutually_exclusive_group()
    setup_slack_group.add_argument(
        "--min-setup-slack-margin-ps",
        type=float,
        help=(
            "If set, reject a candidate before LP construction when its aggregate modeled "
            "path delta would leave less than this setup slack margin on any touched path."
        ),
    )
    setup_slack_group.add_argument(
        "--min-setup-slack-margin-policy",
        choices=sorted(SETUP_SLACK_MARGIN_POLICIES),
        help=(
            "Use a named setup-slack margin policy. m3-conditioned-nonjpeg-25ps maps to "
            "the conditional 25ps sampled-margin policy from the generated M3 gate."
        ),
    )
    parser.add_argument(
        "--require-same-vt-class",
        action="store_true",
        help=(
            "Reject candidates whose detected VT class differs from the current cell. "
            "Cells without a detected VT class are allowed unless --require-known-vt-class is also set."
        ),
    )
    parser.add_argument(
        "--require-known-vt-class",
        action="store_true",
        help="Reject candidates when either current or candidate cell has no detected VT class.",
    )
    parser.add_argument(
        "--require-openroad-master-compatibility",
        action="store_true",
        help="Use operating-point OpenROAD master metadata to require core, same-site, same-height, no-wider candidates.",
    )
    parser.add_argument(
        "--include-input-cap-load-deltas",
        action="store_true",
        help=(
            "Conservatively add positive one-hop predecessor delay deltas caused by candidate "
            "input-capacitance increases; negative deltas are recorded but not credited."
        ),
    )
    parser.add_argument(
        "--include-input-slew-load-deltas",
        action="store_true",
        help=(
            "Conservatively add positive candidate-delay deltas caused by predecessor "
            "load-driven input-slew increases; negative deltas are recorded but not credited."
        ),
    )
    parser.add_argument(
        "--input-slew-propagation-depth",
        type=int,
        default=1,
        help=(
            "Bounded depth for --include-input-slew-load-deltas. Depth 1 charges the swapped "
            "cell; larger values propagate the induced output-slew increase to successors."
        ),
    )
    parser.add_argument(
        "--include-output-slew-load-deltas",
        action="store_true",
        help=(
            "Conservatively add positive successor delay deltas caused by candidate "
            "output-slew increases; negative deltas are recorded but not credited."
        ),
    )
    parser.add_argument(
        "--output-slew-propagation-depth",
        type=int,
        default=1,
        help="Bounded successor depth for --include-output-slew-load-deltas; default preserves one-hop behavior.",
    )
    parser.add_argument(
        "--include-successor-net-delay-deltas",
        action="store_true",
        help=(
            "Conservatively add sampled successor-net/wire delay deltas proportional to positive "
            "candidate output-slew increases when the operating-point artifact carries net delay."
        ),
    )
    parser.add_argument(
        "--successor-net-delay-propagation-depth",
        type=int,
        default=1,
        help=(
            "Bounded successor depth for --include-successor-net-delay-deltas; "
            "default preserves one-hop behavior."
        ),
    )
    successor_ratio_group = parser.add_mutually_exclusive_group()
    successor_ratio_group.add_argument(
        "--successor-net-delay-ratio-cap",
        type=float,
        default=None,
        help=(
            "Upper bound on successor_net_delay/output_slew used by "
            "--include-successor-net-delay-deltas."
        ),
    )
    successor_ratio_group.add_argument(
        "--successor-net-delay-ratio-cap-policy",
        choices=sorted(SUCCESSOR_NET_DELAY_RATIO_CAP_POLICIES),
        help=(
            "Use a named successor-net-delay ratio-cap policy. "
            "m3-medium-large-clarabel-clean maps to cap 0.1 from the generated M3 propagated-GP gate."
        ),
    )
    parser.add_argument(
        "--calibrate-candidate-delay-with-observed-arc-delay",
        action="store_true",
        help=(
            "Conservatively scale positive candidate own-cell delay deltas by the bounded ratio "
            "of captured OpenSTA arc_delay to current Liberty-model delay."
        ),
    )
    parser.add_argument(
        "--observed-delay-ratio-cap",
        type=float,
        default=2.0,
        help=(
            "Upper bound on observed_arc_delay/current_model_delay when "
            "--calibrate-candidate-delay-with-observed-arc-delay is enabled."
        ),
    )
    parser.add_argument(
        "--calibrate-candidate-slew-with-observed-output-slew",
        action="store_true",
        help=(
            "Conservatively scale positive candidate output-slew deltas by the bounded ratio "
            "of captured OpenSTA output_slew to current Liberty-model output slew."
        ),
    )
    parser.add_argument(
        "--observed-slew-ratio-cap",
        type=float,
        default=2.0,
        help=(
            "Upper bound on observed_output_slew/current_model_slew when "
            "--calibrate-candidate-slew-with-observed-output-slew is enabled."
        ),
    )
    parser.add_argument("--allow-openroad-site-mismatch", action="store_true")
    parser.add_argument("--allow-openroad-height-mismatch", action="store_true")
    parser.add_argument("--allow-wider-openroad-master", action="store_true")
    parser.add_argument("--allow-non-core-openroad-master", action="store_true")
    parser.add_argument("--solve-backends", default="")
    parser.add_argument("--tol", type=float, default=1.0e-6)
    parser.add_argument("--solution-dir", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    payload = load_operating_points(args.operating_points)
    liberty_paths = shlex.split(args.liberty_files) if args.liberty_files else None
    filter_options = CandidateFilterOptions(
        respect_dont_use=args.respect_dont_use,
        require_same_footprint=args.require_same_footprint,
        max_input_cap_ratio=args.max_input_cap_ratio,
        min_setup_slack_margin_seconds=(
            None
            if args.min_setup_slack_margin_ps is None
            else args.min_setup_slack_margin_ps * 1.0e-12
        ),
        min_setup_slack_margin_policy=args.min_setup_slack_margin_policy,
        require_same_vt_class=args.require_same_vt_class,
        require_known_vt_class=args.require_known_vt_class,
        require_openroad_master_compatibility=args.require_openroad_master_compatibility,
        require_same_site=not args.allow_openroad_site_mismatch,
        require_same_height=not args.allow_openroad_height_mismatch,
        require_no_wider=not args.allow_wider_openroad_master,
        require_core_master=not args.allow_non_core_openroad_master,
    )
    lp, summary = build_recover_problem(
        payload,
        liberty_paths=liberty_paths,
        slack_guard_seconds=args.slack_guard_ps * 1.0e-12,
        delay_margin_factor=args.delay_margin_factor,
        max_area_ratio=args.max_area_ratio,
        filter_options=filter_options,
        include_input_cap_load_deltas=args.include_input_cap_load_deltas,
        include_input_slew_load_deltas=args.include_input_slew_load_deltas,
        input_slew_propagation_depth=args.input_slew_propagation_depth,
        include_output_slew_load_deltas=args.include_output_slew_load_deltas,
        output_slew_propagation_depth=args.output_slew_propagation_depth,
        include_successor_net_delay_deltas=args.include_successor_net_delay_deltas,
        successor_net_delay_propagation_depth=args.successor_net_delay_propagation_depth,
        successor_net_delay_ratio_cap=args.successor_net_delay_ratio_cap,
        successor_net_delay_ratio_cap_policy=args.successor_net_delay_ratio_cap_policy,
        calibrate_candidate_delay_with_observed_arc_delay=(
            args.calibrate_candidate_delay_with_observed_arc_delay
        ),
        observed_delay_ratio_cap=args.observed_delay_ratio_cap,
        calibrate_candidate_slew_with_observed_output_slew=(
            args.calibrate_candidate_slew_with_observed_output_slew
        ),
        observed_slew_ratio_cap=args.observed_slew_ratio_cap,
    )
    if args.lp_out is not None:
        save_lp(lp, args.lp_out)
        summary["lp_artifact"] = str(args.lp_out)
    candidates = [
        CandidateVar(
            index=int(item["index"]),
            instance=str(item["instance"]),
            current_cell=str(item["current_cell"]),
            candidate_cell=str(item["candidate_cell"]),
            current_area=float(item["current_area"]),
            candidate_area=float(item["candidate_area"]),
            current_leakage=float(item["current_leakage"]),
            candidate_leakage=float(item["candidate_leakage"]),
            leakage_saving=float(item["leakage_saving"]),
            occurrence_count=int(item["occurrence_count"]),
            path_deltas_seconds={int(k): float(v) for k, v in item["path_deltas_seconds"].items()},
            self_path_deltas_seconds={
                int(k): float(v) for k, v in item.get("self_path_deltas_seconds", {}).items()
            },
            input_cap_load_deltas_seconds={
                int(k): float(v) for k, v in item.get("input_cap_load_deltas_seconds", {}).items()
            },
            input_slew_load_deltas_seconds={
                int(k): float(v) for k, v in item.get("input_slew_load_deltas_seconds", {}).items()
            },
            output_slew_load_deltas_seconds={
                int(k): float(v) for k, v in item.get("output_slew_load_deltas_seconds", {}).items()
            },
            successor_net_delay_deltas_seconds={
                int(k): float(v) for k, v in item.get("successor_net_delay_deltas_seconds", {}).items()
            },
            point_deltas_seconds={
                str(k): float(v) for k, v in item.get("point_deltas_seconds", {}).items()
            },
            point_output_slew_deltas_seconds={
                str(k): float(v) for k, v in item.get("point_output_slew_deltas_seconds", {}).items()
            },
            point_max_transition_margin_deltas_seconds={
                str(k): float(v) for k, v in item.get("point_max_transition_margin_deltas_seconds", {}).items()
            },
            point_max_capacitance_margin_deltas_farads={
                str(k): float(v) for k, v in item.get("point_max_capacitance_margin_deltas_farads", {}).items()
            },
        )
        for item in summary["candidates"]
    ]
    backends = [backend.strip() for backend in args.solve_backends.split(",") if backend.strip()]
    if backends:
        path_slacks: dict[int, float] = {}
        for point in payload.get("operating_points", {}).get("points", []):
            check_index = _optional_int(point.get("check_index"))
            slack = _optional_float(point.get("slack"))
            if check_index is None or slack is None:
                continue
            path_slacks[check_index] = min(slack, path_slacks.get(check_index, slack))
        solve_payload = {}
        for backend in backends:
            solution_out = None
            if args.solution_dir is not None:
                solution_out = args.solution_dir / f"{lp.name}-recover-{backend}.solution.npz"
            solve_payload[backend] = solve_and_summarize(
                lp,
                candidates,
                path_slacks=path_slacks,
                slack_guard_seconds=args.slack_guard_ps * 1.0e-12,
                backend=backend,
                tol=args.tol,
                solution_out=solution_out,
            )
        summary["solves"] = solve_payload
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "out": str(args.out),
                "candidate_variables": summary["counts"]["candidate_variable_count"],
                "candidate_instances": summary["counts"]["candidate_instance_count"],
                "lp_rows": summary["counts"]["lp_rows"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
