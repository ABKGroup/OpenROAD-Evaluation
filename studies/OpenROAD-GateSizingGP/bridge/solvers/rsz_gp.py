from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
from pathlib import Path
import shlex
from typing import Any, Iterable

import numpy as np
from scipy import sparse

from solvers.canon import ConicProblem, save_conic
from solvers.conic import solve_conic
from solvers.rsz_recover import (
    CandidateFilterOptions,
    SETUP_SLACK_MARGIN_POLICIES,
    SUCCESSOR_NET_DELAY_RATIO_CAP_POLICIES,
    build_recover_problem,
    load_operating_points,
    resolve_candidate_filter_options,
    resolve_successor_net_delay_ratio_cap,
)


SCHEMA = "gpu-boyd.rsz.local-gp.v1"
CONSTRAINT_TIME_UNIT_SECONDS = 1.0e-12
CONSTRAINT_CAP_UNIT_FARADS = 1.0e-15
GP_FORMULATION_POLICIES = {
    "m3-nonjpeg-combined-sampled-rules-depth2-cap0p10": {
        "use_sampled_arrival_recurrence": True,
        "include_sampled_output_slew_limit_rows": True,
        "sampled_output_slew_limit_factor": 1.1,
        "include_liberty_max_transition_rows": True,
        "include_liberty_max_capacitance_rows": True,
        "calibrate_candidate_delay_with_observed_arc_delay": True,
        "calibrate_candidate_slew_with_observed_output_slew": True,
        "include_successor_net_delay_deltas": True,
        "successor_net_delay_propagation_depth": 2,
        "successor_net_delay_ratio_cap_policy": "m3-medium-large-clarabel-clean",
        "min_setup_slack_margin_policy": "m3-conditioned-nonjpeg-25ps",
    },
}


def _policy_numeric_value(
    *,
    current: float,
    default: float,
    policy_value: float,
    option_name: str,
    policy_name: str,
) -> float:
    if abs(float(current) - float(default)) <= 1.0e-15:
        return float(policy_value)
    if abs(float(current) - float(policy_value)) <= 1.0e-15:
        return float(current)
    raise ValueError(f"{option_name} conflicts with formulation policy {policy_name}")


@dataclass(frozen=True)
class GpCandidate:
    index: int
    instance: str
    current_cell: str
    candidate_cell: str
    current_leakage: float
    candidate_leakage: float
    log_leakage_ratio: float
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
        return max(self.path_deltas_seconds.values(), default=0.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "instance": self.instance,
            "current_cell": self.current_cell,
            "candidate_cell": self.candidate_cell,
            "current_leakage": self.current_leakage,
            "candidate_leakage": self.candidate_leakage,
            "log_leakage_ratio": self.log_leakage_ratio,
            "max_delta_seconds": self.max_delta_seconds,
            "max_delta_ps": self.max_delta_seconds / CONSTRAINT_TIME_UNIT_SECONDS,
            "path_deltas_seconds": {str(k): v for k, v in sorted(self.path_deltas_seconds.items())},
            "self_path_deltas_seconds": {
                str(k): v for k, v in sorted((self.self_path_deltas_seconds or {}).items())
            },
            "input_cap_load_deltas_seconds": {
                str(k): v for k, v in sorted((self.input_cap_load_deltas_seconds or {}).items())
            },
            "input_slew_load_deltas_seconds": {
                str(k): v for k, v in sorted((self.input_slew_load_deltas_seconds or {}).items())
            },
            "output_slew_load_deltas_seconds": {
                str(k): v for k, v in sorted((self.output_slew_load_deltas_seconds or {}).items())
            },
            "successor_net_delay_deltas_seconds": {
                str(k): v for k, v in sorted((self.successor_net_delay_deltas_seconds or {}).items())
            },
            "point_deltas_seconds": {
                str(k): v for k, v in sorted((self.point_deltas_seconds or {}).items())
            },
            "point_output_slew_deltas_seconds": {
                str(k): v for k, v in sorted((self.point_output_slew_deltas_seconds or {}).items())
            },
            "point_max_transition_margin_deltas_seconds": {
                str(k): v
                for k, v in sorted((self.point_max_transition_margin_deltas_seconds or {}).items())
            },
            "point_max_capacitance_margin_deltas_farads": {
                str(k): v
                for k, v in sorted((self.point_max_capacitance_margin_deltas_farads or {}).items())
            },
        }


@dataclass(frozen=True)
class LocalGpArtifact:
    problem: ConicProblem
    summary: dict[str, Any]
    candidates: list[GpCandidate]
    path_slacks: dict[int, float]
    instance_order: list[str]


def build_local_gp_surrogate(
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
    use_sampled_arrival_recurrence: bool = False,
    include_sampled_output_slew_limit_rows: bool = False,
    sampled_output_slew_limit_factor: float = 1.0,
    sampled_output_slew_limit_guard_seconds: float = 0.0,
    include_liberty_max_transition_rows: bool = False,
    liberty_max_transition_guard_seconds: float = 0.0,
    include_liberty_max_capacitance_rows: bool = False,
    liberty_max_capacitance_guard_farads: float = 0.0,
    formulation_policy: str | None = None,
) -> LocalGpArtifact:
    """Build a local recover_power GP surrogate in exp-cone form.

    The formulation is a continuous relaxation over the same conservative cell-swap
    candidates used by the M3 LP checkpoint. For each candidate instance i it minimizes an
    epigraph z_i of a log-affine leakage interpolation:

      z_i >= exp(log(L_i,current) + sum_j log(L_j,candidate / L_i,current) x_j)

    with linear timing-budget rows from the existing transition-aware NLDM delta model and
    one convex-combination row per instance. This is an RSZ-specific exp-cone artifact, but it
    is still a local surrogate rather than the final full gate-sizing GP with propagated slew
    and load recurrences.
    """

    resolved_formulation_policy = formulation_policy
    if formulation_policy is not None:
        if formulation_policy not in GP_FORMULATION_POLICIES:
            raise ValueError(f"unknown RSZ GP formulation policy: {formulation_policy}")
        policy = GP_FORMULATION_POLICIES[formulation_policy]
        use_sampled_arrival_recurrence = bool(
            use_sampled_arrival_recurrence or policy["use_sampled_arrival_recurrence"]
        )
        include_sampled_output_slew_limit_rows = bool(
            include_sampled_output_slew_limit_rows
            or policy["include_sampled_output_slew_limit_rows"]
        )
        sampled_output_slew_limit_factor = _policy_numeric_value(
            current=sampled_output_slew_limit_factor,
            default=1.0,
            policy_value=float(policy["sampled_output_slew_limit_factor"]),
            option_name="sampled_output_slew_limit_factor",
            policy_name=formulation_policy,
        )
        include_liberty_max_transition_rows = bool(
            include_liberty_max_transition_rows or policy["include_liberty_max_transition_rows"]
        )
        include_liberty_max_capacitance_rows = bool(
            include_liberty_max_capacitance_rows
            or policy["include_liberty_max_capacitance_rows"]
        )
        calibrate_candidate_delay_with_observed_arc_delay = bool(
            calibrate_candidate_delay_with_observed_arc_delay
            or policy["calibrate_candidate_delay_with_observed_arc_delay"]
        )
        calibrate_candidate_slew_with_observed_output_slew = bool(
            calibrate_candidate_slew_with_observed_output_slew
            or policy["calibrate_candidate_slew_with_observed_output_slew"]
        )
        include_successor_net_delay_deltas = bool(
            include_successor_net_delay_deltas or policy["include_successor_net_delay_deltas"]
        )
        policy_successor_depth = int(policy["successor_net_delay_propagation_depth"])
        if successor_net_delay_propagation_depth == 1:
            successor_net_delay_propagation_depth = policy_successor_depth
        elif successor_net_delay_propagation_depth != policy_successor_depth:
            raise ValueError(
                "successor_net_delay_propagation_depth conflicts with formulation policy "
                f"{formulation_policy}"
            )
        policy_successor_cap_policy = str(policy["successor_net_delay_ratio_cap_policy"])
        if successor_net_delay_ratio_cap_policy is None and successor_net_delay_ratio_cap is None:
            successor_net_delay_ratio_cap_policy = policy_successor_cap_policy
        elif (
            successor_net_delay_ratio_cap_policy is not None
            and successor_net_delay_ratio_cap_policy != policy_successor_cap_policy
        ):
            raise ValueError(
                "successor_net_delay_ratio_cap_policy conflicts with formulation policy "
                f"{formulation_policy}"
            )
        filter_options = filter_options or CandidateFilterOptions()
        policy_margin_policy = str(policy["min_setup_slack_margin_policy"])
        if (
            filter_options.min_setup_slack_margin_policy is None
            and filter_options.min_setup_slack_margin_seconds is None
        ):
            filter_options = replace(
                filter_options,
                min_setup_slack_margin_policy=policy_margin_policy,
            )
        elif (
            filter_options.min_setup_slack_margin_policy is not None
            and filter_options.min_setup_slack_margin_policy != policy_margin_policy
        ):
            raise ValueError(
                "min_setup_slack_margin_policy conflicts with formulation policy "
                f"{formulation_policy}"
            )

    successor_net_delay_ratio_cap, resolved_successor_net_delay_ratio_cap_policy = (
        resolve_successor_net_delay_ratio_cap(
            successor_net_delay_ratio_cap,
            successor_net_delay_ratio_cap_policy,
        )
    )
    filter_options = resolve_candidate_filter_options(filter_options)
    if formulation_policy is not None:
        expected_successor_cap = SUCCESSOR_NET_DELAY_RATIO_CAP_POLICIES[
            str(GP_FORMULATION_POLICIES[formulation_policy]["successor_net_delay_ratio_cap_policy"])
        ]
        if abs(successor_net_delay_ratio_cap - expected_successor_cap) > 1.0e-15:
            raise ValueError(
                "successor_net_delay_ratio_cap conflicts with formulation policy "
                f"{formulation_policy}"
            )
        if resolved_successor_net_delay_ratio_cap_policy is None:
            resolved_successor_net_delay_ratio_cap_policy = str(
                GP_FORMULATION_POLICIES[formulation_policy][
                    "successor_net_delay_ratio_cap_policy"
                ]
            )
        expected_margin_policy = str(
            GP_FORMULATION_POLICIES[formulation_policy]["min_setup_slack_margin_policy"]
        )
        expected_margin_seconds = SETUP_SLACK_MARGIN_POLICIES[expected_margin_policy]
        if (
            filter_options.min_setup_slack_margin_seconds is None
            or abs(filter_options.min_setup_slack_margin_seconds - expected_margin_seconds)
            > 1.0e-18
        ):
            raise ValueError(
                "min_setup_slack_margin_seconds conflicts with formulation policy "
                f"{formulation_policy}"
            )
        if filter_options.min_setup_slack_margin_policy is None:
            filter_options = replace(
                filter_options,
                min_setup_slack_margin_policy=expected_margin_policy,
            )

    if sampled_output_slew_limit_factor < 1.0:
        raise ValueError("sampled_output_slew_limit_factor must be >= 1.0")
    if sampled_output_slew_limit_guard_seconds < 0.0:
        raise ValueError("sampled_output_slew_limit_guard_seconds must be >= 0.0")
    if liberty_max_transition_guard_seconds < 0.0:
        raise ValueError("liberty_max_transition_guard_seconds must be >= 0.0")
    if liberty_max_capacitance_guard_farads < 0.0:
        raise ValueError("liberty_max_capacitance_guard_farads must be >= 0.0")
    if observed_delay_ratio_cap < 1.0:
        raise ValueError("observed_delay_ratio_cap must be >= 1.0")
    if observed_slew_ratio_cap < 1.0:
        raise ValueError("observed_slew_ratio_cap must be >= 1.0")

    lp, recover_summary = build_recover_problem(
        operating_points_payload,
        liberty_paths=liberty_paths,
        slack_guard_seconds=slack_guard_seconds,
        delay_margin_factor=delay_margin_factor,
        max_area_ratio=max_area_ratio,
        filter_options=filter_options,
        include_input_cap_load_deltas=include_input_cap_load_deltas,
        include_input_slew_load_deltas=include_input_slew_load_deltas,
        input_slew_propagation_depth=input_slew_propagation_depth,
        include_output_slew_load_deltas=include_output_slew_load_deltas,
        output_slew_propagation_depth=output_slew_propagation_depth,
        include_successor_net_delay_deltas=include_successor_net_delay_deltas,
        successor_net_delay_propagation_depth=successor_net_delay_propagation_depth,
        successor_net_delay_ratio_cap=successor_net_delay_ratio_cap,
        successor_net_delay_ratio_cap_policy=resolved_successor_net_delay_ratio_cap_policy,
        calibrate_candidate_delay_with_observed_arc_delay=calibrate_candidate_delay_with_observed_arc_delay,
        observed_delay_ratio_cap=observed_delay_ratio_cap,
        calibrate_candidate_slew_with_observed_output_slew=(
            calibrate_candidate_slew_with_observed_output_slew
        ),
        observed_slew_ratio_cap=observed_slew_ratio_cap,
    )
    raw_candidates = list(recover_summary.get("candidates", []))
    candidates, skipped_candidates = _gp_candidates(raw_candidates)
    instance_order = sorted({candidate.instance for candidate in candidates})
    instance_to_cone = {instance: idx for idx, instance in enumerate(instance_order)}
    path_slacks = _path_slacks(operating_points_payload)

    n_x = len(candidates)
    n_z = len(instance_order)
    sampled_arrival_groups = _sampled_arrival_groups(operating_points_payload) if use_sampled_arrival_recurrence else []
    arrival_point_order = [
        point_key
        for group in sampled_arrival_groups
        for point_key in group["point_keys"]
    ]
    n_arrival = len(arrival_point_order)
    n_vars = n_x + n_z + n_arrival
    arrival_col_by_point = {
        point_key: n_x + n_z + offset
        for offset, point_key in enumerate(arrival_point_order)
    }

    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    b_values: list[float] = []
    nonnegative_rows = 0
    timing_row_count = 0
    arrival_recurrence_row_count = 0
    arrival_endpoint_row_count = 0
    arrival_nonnegative_bound_row_count = 0
    path_rows: dict[int, int] = {}
    arrival_recurrence_rows: dict[str, int] = {}
    arrival_endpoint_rows: dict[str, int] = {}
    arrival_endpoint_points: dict[str, str] = {}
    sampled_output_slew_limit_rows: dict[str, int] = {}
    sampled_output_slew_limit_budgets: dict[str, float] = {}
    sampled_output_slew_limit_row_count = 0
    liberty_max_transition_rows: dict[str, int] = {}
    liberty_max_transition_budgets: dict[str, float] = {}
    liberty_max_transition_row_count = 0
    liberty_max_capacitance_rows: dict[str, int] = {}
    liberty_max_capacitance_budgets: dict[str, float] = {}
    liberty_max_capacitance_row_count = 0

    if use_sampled_arrival_recurrence:
        deltas_by_point = _candidate_deltas_by_point(candidates)
        for group in sampled_arrival_groups:
            check_index = int(group["check_index"])
            path_key = str(group["path_key"])
            previous_point_key = None
            for point_key in group["point_keys"]:
                row = nonnegative_rows
                if previous_point_key is not None:
                    rows.append(row)
                    cols.append(arrival_col_by_point[previous_point_key])
                    data.append(1.0)
                for candidate_index, delta_seconds in deltas_by_point.get(point_key, []):
                    rows.append(row)
                    cols.append(candidate_index)
                    data.append(delta_seconds / CONSTRAINT_TIME_UNIT_SECONDS)
                rows.append(row)
                cols.append(arrival_col_by_point[point_key])
                data.append(-1.0)
                b_values.append(0.0)
                arrival_recurrence_rows[point_key] = row
                previous_point_key = point_key
                nonnegative_rows += 1
                arrival_recurrence_row_count += 1
            if previous_point_key is None:
                continue
            row = nonnegative_rows
            rows.append(row)
            cols.append(arrival_col_by_point[previous_point_key])
            data.append(1.0)
            b_values.append(max(0.0, path_slacks.get(check_index, 0.0) - slack_guard_seconds) / CONSTRAINT_TIME_UNIT_SECONDS)
            endpoint_key = f"{check_index}:{path_key}"
            arrival_endpoint_rows[endpoint_key] = row
            arrival_endpoint_points[endpoint_key] = previous_point_key
            path_rows[check_index] = row
            nonnegative_rows += 1
            timing_row_count += 1
            arrival_endpoint_row_count += 1
    else:
        for check_index in sorted(path_slacks):
            coeffs = [
                (candidate.index, candidate.path_deltas_seconds.get(check_index, 0.0) / CONSTRAINT_TIME_UNIT_SECONDS)
                for candidate in candidates
            ]
            coeffs = [(idx, coeff) for idx, coeff in coeffs if coeff > 0.0]
            if not coeffs:
                continue
            row = nonnegative_rows
            for idx, coeff in coeffs:
                rows.append(row)
                cols.append(idx)
                data.append(coeff)
            b_values.append(max(0.0, path_slacks[check_index] - slack_guard_seconds) / CONSTRAINT_TIME_UNIT_SECONDS)
            path_rows[check_index] = row
            nonnegative_rows += 1
            timing_row_count += 1

    if include_sampled_output_slew_limit_rows:
        output_slew_budgets = _sampled_output_slew_limit_budgets(
            operating_points_payload,
            limit_factor=sampled_output_slew_limit_factor,
            guard_seconds=sampled_output_slew_limit_guard_seconds,
        )
        output_slew_deltas_by_point = _candidate_output_slew_deltas_by_point(candidates)
        for point_key in sorted(output_slew_budgets):
            coeffs = output_slew_deltas_by_point.get(point_key, [])
            if not coeffs:
                continue
            row = nonnegative_rows
            for candidate_index, delta_seconds in coeffs:
                rows.append(row)
                cols.append(candidate_index)
                data.append(delta_seconds / CONSTRAINT_TIME_UNIT_SECONDS)
            budget = output_slew_budgets[point_key]
            b_values.append(budget / CONSTRAINT_TIME_UNIT_SECONDS)
            sampled_output_slew_limit_rows[point_key] = row
            sampled_output_slew_limit_budgets[point_key] = budget
            nonnegative_rows += 1
            sampled_output_slew_limit_row_count += 1

    if include_liberty_max_transition_rows:
        transition_budgets = _liberty_max_transition_budgets(
            recover_summary,
            guard_seconds=liberty_max_transition_guard_seconds,
        )
        transition_deltas_by_point = _candidate_max_transition_margin_deltas_by_point(candidates)
        for point_key in sorted(transition_budgets):
            coeffs = transition_deltas_by_point.get(point_key, [])
            if not coeffs:
                continue
            row = nonnegative_rows
            for candidate_index, delta_seconds in coeffs:
                rows.append(row)
                cols.append(candidate_index)
                data.append(delta_seconds / CONSTRAINT_TIME_UNIT_SECONDS)
            budget = transition_budgets[point_key]
            b_values.append(budget / CONSTRAINT_TIME_UNIT_SECONDS)
            liberty_max_transition_rows[point_key] = row
            liberty_max_transition_budgets[point_key] = budget
            nonnegative_rows += 1
            liberty_max_transition_row_count += 1

    if include_liberty_max_capacitance_rows:
        capacitance_budgets = _liberty_max_capacitance_budgets(
            recover_summary,
            guard_farads=liberty_max_capacitance_guard_farads,
        )
        capacitance_deltas_by_point = _candidate_max_capacitance_margin_deltas_by_point(candidates)
        for point_key in sorted(capacitance_budgets):
            coeffs = capacitance_deltas_by_point.get(point_key, [])
            if not coeffs:
                continue
            row = nonnegative_rows
            for candidate_index, delta_farads in coeffs:
                rows.append(row)
                cols.append(candidate_index)
                data.append(delta_farads / CONSTRAINT_CAP_UNIT_FARADS)
            budget = capacitance_budgets[point_key]
            b_values.append(budget / CONSTRAINT_CAP_UNIT_FARADS)
            liberty_max_capacitance_rows[point_key] = row
            liberty_max_capacitance_budgets[point_key] = budget
            nonnegative_rows += 1
            liberty_max_capacitance_row_count += 1

    by_instance: dict[str, list[int]] = {}
    for candidate in candidates:
        by_instance.setdefault(candidate.instance, []).append(candidate.index)

    instance_limit_row_count = 0
    for instance in instance_order:
        row = nonnegative_rows
        for idx in by_instance[instance]:
            rows.append(row)
            cols.append(idx)
            data.append(1.0)
        b_values.append(1.0)
        nonnegative_rows += 1
        instance_limit_row_count += 1

    nonnegative_bound_row_count = 0
    for candidate in candidates:
        row = nonnegative_rows
        rows.append(row)
        cols.append(candidate.index)
        data.append(-1.0)
        b_values.append(0.0)
        nonnegative_rows += 1
        nonnegative_bound_row_count += 1

    if use_sampled_arrival_recurrence:
        for point_key in arrival_point_order:
            row = nonnegative_rows
            rows.append(row)
            cols.append(arrival_col_by_point[point_key])
            data.append(-1.0)
            b_values.append(0.0)
            nonnegative_rows += 1
            arrival_nonnegative_bound_row_count += 1

    exp_base = nonnegative_rows
    exp_rows = 3 * n_z
    b = np.zeros(nonnegative_rows + exp_rows, dtype=float)
    if b_values:
        b[:nonnegative_rows] = np.asarray(b_values, dtype=float)

    current_leakage_by_instance = _current_leakage_by_instance(candidates)
    for instance in instance_order:
        cone_index = instance_to_cone[instance]
        row0 = exp_base + 3 * cone_index
        row1 = row0 + 1
        row2 = row0 + 2
        b[row0] = float(np.log(current_leakage_by_instance[instance]))
        b[row1] = 1.0
        z_col = n_x + cone_index
        rows.append(row2)
        cols.append(z_col)
        data.append(-1.0)
        for candidate in by_instance[instance]:
            alpha = candidates[candidate].log_leakage_ratio
            rows.append(row0)
            cols.append(candidate)
            data.append(-alpha)

    a = sparse.csc_matrix((data, (rows, cols)), shape=(nonnegative_rows + exp_rows, n_vars))
    q = np.zeros(n_vars, dtype=float)
    if n_z:
        q[n_x : n_x + n_z] = 1.0

    baseline_leakage = float(sum(current_leakage_by_instance.values()))
    compact_recover_summary = _compact_recover_summary(recover_summary)
    problem = ConicProblem(
        name=_problem_name(operating_points_payload),
        p=sparse.csc_matrix((n_vars, n_vars)),
        q=q,
        a=a,
        b=b,
        cone={"zero": 0, "nonnegative": nonnegative_rows, "soc": [], "exp": n_z},
        metadata={
            "type": "rsz_recover_power_local_gp_surrogate",
            "schema": SCHEMA,
            "source_design": operating_points_payload.get("design", {}),
            "recover_lp_summary": lp.summary(),
            "recover_candidate_summary": compact_recover_summary,
            "formulation_policy": resolved_formulation_policy,
            "slack_guard_seconds": slack_guard_seconds,
            "slack_guard_ps": slack_guard_seconds / CONSTRAINT_TIME_UNIT_SECONDS,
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
            "successor_net_delay_ratio_cap_policy": resolved_successor_net_delay_ratio_cap_policy,
            "calibrate_candidate_delay_with_observed_arc_delay": calibrate_candidate_delay_with_observed_arc_delay,
            "observed_delay_ratio_cap": observed_delay_ratio_cap,
            "calibrate_candidate_slew_with_observed_output_slew": (
                calibrate_candidate_slew_with_observed_output_slew
            ),
            "observed_slew_ratio_cap": observed_slew_ratio_cap,
            "use_sampled_arrival_recurrence": use_sampled_arrival_recurrence,
            "include_sampled_output_slew_limit_rows": include_sampled_output_slew_limit_rows,
            "sampled_output_slew_limit_factor": sampled_output_slew_limit_factor,
            "sampled_output_slew_limit_guard_seconds": sampled_output_slew_limit_guard_seconds,
            "sampled_output_slew_limit_guard_ps": (
                sampled_output_slew_limit_guard_seconds / CONSTRAINT_TIME_UNIT_SECONDS
            ),
            "include_liberty_max_transition_rows": include_liberty_max_transition_rows,
            "liberty_max_transition_guard_seconds": liberty_max_transition_guard_seconds,
            "liberty_max_transition_guard_ps": (
                liberty_max_transition_guard_seconds / CONSTRAINT_TIME_UNIT_SECONDS
            ),
            "include_liberty_max_capacitance_rows": include_liberty_max_capacitance_rows,
            "liberty_max_capacitance_guard_farads": liberty_max_capacitance_guard_farads,
            "liberty_max_capacitance_guard_ff": (
                liberty_max_capacitance_guard_farads / CONSTRAINT_CAP_UNIT_FARADS
            ),
            "constraint_time_unit_seconds": CONSTRAINT_TIME_UNIT_SECONDS,
            "constraint_time_unit": "ps",
            "constraint_cap_unit_farads": CONSTRAINT_CAP_UNIT_FARADS,
            "constraint_cap_unit": "ff",
            "baseline_candidate_instance_leakage": baseline_leakage,
            "variable_order": {
                "candidate_fraction_start": 0,
                "candidate_fraction_count": n_x,
                "instance_leakage_epigraph_start": n_x,
                "instance_leakage_epigraph_count": n_z,
                "arrival_delta_start": n_x + n_z,
                "arrival_delta_count": n_arrival,
            },
            "timing_model": {
                "mode": "sampled_arrival_recurrence" if use_sampled_arrival_recurrence else "path_budget_rows",
                "path_budget_rows": {str(k): v for k, v in sorted(path_rows.items())},
                "arrival_recurrence_rows": arrival_recurrence_rows,
                "arrival_endpoint_rows": arrival_endpoint_rows,
                "arrival_endpoint_points": arrival_endpoint_points,
                "arrival_point_order": arrival_point_order,
            },
            "slew_model": {
                "sampled_output_slew_limit_enabled": include_sampled_output_slew_limit_rows,
                "sampled_output_slew_limit_factor": sampled_output_slew_limit_factor,
                "sampled_output_slew_limit_guard_seconds": sampled_output_slew_limit_guard_seconds,
                "sampled_output_slew_limit_guard_ps": (
                    sampled_output_slew_limit_guard_seconds / CONSTRAINT_TIME_UNIT_SECONDS
                ),
                "sampled_output_slew_limit_rows": sampled_output_slew_limit_rows,
                "sampled_output_slew_limit_budget_ps": {
                    key: value / CONSTRAINT_TIME_UNIT_SECONDS
                    for key, value in sorted(sampled_output_slew_limit_budgets.items())
                },
                "liberty_max_transition_enabled": include_liberty_max_transition_rows,
                "liberty_max_transition_guard_seconds": liberty_max_transition_guard_seconds,
                "liberty_max_transition_guard_ps": (
                    liberty_max_transition_guard_seconds / CONSTRAINT_TIME_UNIT_SECONDS
                ),
                "liberty_max_transition_rows": liberty_max_transition_rows,
                "liberty_max_transition_budget_ps": {
                    key: value / CONSTRAINT_TIME_UNIT_SECONDS
                    for key, value in sorted(liberty_max_transition_budgets.items())
                },
            },
            "cap_model": {
                "liberty_max_capacitance_enabled": include_liberty_max_capacitance_rows,
                "liberty_max_capacitance_guard_farads": liberty_max_capacitance_guard_farads,
                "liberty_max_capacitance_guard_ff": (
                    liberty_max_capacitance_guard_farads / CONSTRAINT_CAP_UNIT_FARADS
                ),
                "liberty_max_capacitance_rows": liberty_max_capacitance_rows,
                "liberty_max_capacitance_budget_ff": {
                    key: value / CONSTRAINT_CAP_UNIT_FARADS
                    for key, value in sorted(liberty_max_capacitance_budgets.items())
                },
            },
            "instance_order": instance_order,
            "candidates": [candidate.to_dict() for candidate in candidates],
            "formulation": (
                "Minimize sum_i z_i subject to "
                + (
                    "sampled path-arrival recurrences and endpoint timing-budget rows, "
                    if use_sampled_arrival_recurrence
                    else "timing-budget rows, "
                )
                + "per-instance sum_j x_j <= 1, x_j >= 0, and "
                "(log(L_i0)+sum_j log(L_ij/L_i0)x_j, 1, z_i) in K_exp."
            ),
            "caveats": [
                "Local continuous GP-style relaxation over discrete recover_power candidates.",
                (
                    "The sampled-arrival mode expands each captured timing path into cumulative arrival-delta "
                    "recurrences, but delay coefficients still come from fixed operating-point NLDM deltas plus "
                    "any enabled bounded load/slew propagation audits."
                    if use_sampled_arrival_recurrence
                    else "Delay constraints reuse fixed operating-point NLDM deltas plus any enabled bounded load/slew propagation audits."
                ),
                (
                    "Sampled output-slew limit rows preserve the captured slew envelope only when explicitly enabled; "
                    "they are not a substitute for Liberty max_transition extraction."
                    if include_sampled_output_slew_limit_rows
                    else "No sampled output-slew limit rows are enabled by default."
                ),
                (
                    "Liberty max-transition rows use parsed pin/default max_transition limits at sampled output "
                    "points when explicitly enabled; they are direct sampled slew-rule rows, not full OpenSTA "
                    "slew-rule closure over every graph pin."
                    if include_liberty_max_transition_rows
                    else "No Liberty max-transition rows are enabled by default."
                ),
                (
                    "Liberty max-capacitance rows use parsed pin/default max_capacitance limits at sampled "
                    "output points when explicitly enabled; they preserve direct sampled load-cap margin only."
                    if include_liberty_max_capacitance_rows
                    else "No Liberty max-capacitance rows are enabled by default."
                ),
                (
                    "Observed OpenSTA arc-delay calibration is enabled for positive candidate own-cell "
                    f"delay deltas with ratio cap {observed_delay_ratio_cap:g}; this is a sampled-point "
                    "guard over the fixed-operating-point model, not full OpenSTA Ceff/wire-delay closure."
                    if calibrate_candidate_delay_with_observed_arc_delay
                    else "Observed OpenSTA arc-delay calibration is disabled by default."
                ),
                (
                    "Observed OpenSTA output-slew calibration is enabled for positive candidate output-slew "
                    f"deltas with ratio cap {observed_slew_ratio_cap:g}; this guards sampled slew-limit, "
                    "max-transition, and successor-propagation rows but is not full OpenSTA slew closure."
                    if calibrate_candidate_slew_with_observed_output_slew
                    else "Observed OpenSTA output-slew calibration is disabled by default."
                ),
                (
                    "Sampled successor-net-delay rows are enabled for positive candidate output-slew "
                    f"increases to depth {successor_net_delay_propagation_depth} with "
                    f"net-delay/output-slew ratio cap {successor_net_delay_ratio_cap:g}; "
                    "this is a sampled wire-delay guard, not full OpenSTA RC delay closure."
                    if include_successor_net_delay_deltas
                    else "Sampled successor-net-delay rows are disabled by default."
                ),
                "A snapped OpenSTA-validated apply path is still required before flow promotion.",
            ],
        },
    )

    summary = {
        "schema": SCHEMA,
        "source_operating_points": operating_points_payload.get("design", {}),
        "parameters": {
            "formulation_policy": resolved_formulation_policy,
            "slack_guard_seconds": slack_guard_seconds,
            "slack_guard_ps": slack_guard_seconds / CONSTRAINT_TIME_UNIT_SECONDS,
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
            "successor_net_delay_ratio_cap_policy": resolved_successor_net_delay_ratio_cap_policy,
            "calibrate_candidate_delay_with_observed_arc_delay": calibrate_candidate_delay_with_observed_arc_delay,
            "observed_delay_ratio_cap": observed_delay_ratio_cap,
            "calibrate_candidate_slew_with_observed_output_slew": (
                calibrate_candidate_slew_with_observed_output_slew
            ),
            "observed_slew_ratio_cap": observed_slew_ratio_cap,
            "use_sampled_arrival_recurrence": use_sampled_arrival_recurrence,
            "include_sampled_output_slew_limit_rows": include_sampled_output_slew_limit_rows,
            "sampled_output_slew_limit_factor": sampled_output_slew_limit_factor,
            "sampled_output_slew_limit_guard_seconds": sampled_output_slew_limit_guard_seconds,
            "sampled_output_slew_limit_guard_ps": (
                sampled_output_slew_limit_guard_seconds / CONSTRAINT_TIME_UNIT_SECONDS
            ),
            "include_liberty_max_transition_rows": include_liberty_max_transition_rows,
            "liberty_max_transition_guard_seconds": liberty_max_transition_guard_seconds,
            "liberty_max_transition_guard_ps": (
                liberty_max_transition_guard_seconds / CONSTRAINT_TIME_UNIT_SECONDS
            ),
            "include_liberty_max_capacitance_rows": include_liberty_max_capacitance_rows,
            "liberty_max_capacitance_guard_farads": liberty_max_capacitance_guard_farads,
            "liberty_max_capacitance_guard_ff": (
                liberty_max_capacitance_guard_farads / CONSTRAINT_CAP_UNIT_FARADS
            ),
            "candidate_filter_options": (filter_options or CandidateFilterOptions()).to_dict(),
        },
        "counts": {
            "recover_candidate_variable_count": len(raw_candidates),
            "gp_candidate_variable_count": n_x,
            "candidate_instance_count": n_z,
            "path_count": len(path_slacks),
            "timing_row_count": timing_row_count,
            "arrival_variable_count": n_arrival,
            "arrival_recurrence_row_count": arrival_recurrence_row_count,
            "arrival_endpoint_row_count": arrival_endpoint_row_count,
            "sampled_output_slew_limit_row_count": sampled_output_slew_limit_row_count,
            "liberty_max_transition_row_count": liberty_max_transition_row_count,
            "liberty_max_capacitance_row_count": liberty_max_capacitance_row_count,
            "instance_limit_row_count": instance_limit_row_count,
            "nonnegative_bound_row_count": nonnegative_bound_row_count,
            "arrival_nonnegative_bound_row_count": arrival_nonnegative_bound_row_count,
            "nonnegative_row_count": nonnegative_rows,
            "exp_cone_count": n_z,
            "conic_vars": problem.n_vars,
            "conic_rows": problem.n_rows,
            "conic_nnz": problem.nnz,
            "skipped_candidates": skipped_candidates,
        },
        "baseline_candidate_instance_leakage": baseline_leakage,
        "recover_candidate_summary": compact_recover_summary,
        "path_rows": {str(k): v for k, v in sorted(path_rows.items())},
        "sampled_output_slew_limit_rows": sampled_output_slew_limit_rows,
        "liberty_max_transition_rows": liberty_max_transition_rows,
        "liberty_max_capacitance_rows": liberty_max_capacitance_rows,
        "problem_summary": problem.summary(),
        "candidates": [candidate.to_dict() for candidate in candidates],
    }
    return LocalGpArtifact(
        problem=problem,
        summary=summary,
        candidates=candidates,
        path_slacks=path_slacks,
        instance_order=instance_order,
    )


def summarize_solution(
    x: np.ndarray,
    artifact: LocalGpArtifact,
) -> dict[str, Any]:
    solution = np.asarray(x, dtype=float).reshape(-1)
    n_candidates = len(artifact.candidates)
    fractions = solution[:n_candidates]
    z = solution[n_candidates : n_candidates + len(artifact.instance_order)]
    leakage_by_instance = {
        instance: float(value) for instance, value in zip(artifact.instance_order, z, strict=True)
    }
    baseline = float(artifact.summary["baseline_candidate_instance_leakage"])
    path_usage: dict[int, float] = {check_index: 0.0 for check_index in artifact.path_slacks}
    by_instance: dict[str, float] = {}
    selected = []
    for value, candidate in zip(fractions, artifact.candidates, strict=True):
        frac = float(value)
        by_instance[candidate.instance] = by_instance.get(candidate.instance, 0.0) + frac
        if frac <= 1.0e-7:
            continue
        for check_index, delta in candidate.path_deltas_seconds.items():
            path_usage[check_index] = path_usage.get(check_index, 0.0) + delta * frac
        selected.append(
            {
                "fraction": frac,
                "instance": candidate.instance,
                "current_cell": candidate.current_cell,
                "candidate_cell": candidate.candidate_cell,
                "candidate_leakage": candidate.candidate_leakage,
                "current_leakage": candidate.current_leakage,
                "max_delta_ps": candidate.max_delta_seconds / CONSTRAINT_TIME_UNIT_SECONDS,
            }
        )
    selected.sort(key=lambda item: -float(item["fraction"]))
    budgets = {
        check_index: max(0.0, slack - float(artifact.summary["parameters"]["slack_guard_seconds"]))
        for check_index, slack in artifact.path_slacks.items()
    }
    path_violations = [
        {
            "check_index": check_index,
            "usage_seconds": usage,
            "budget_seconds": budgets.get(check_index, 0.0),
        }
        for check_index, usage in path_usage.items()
        if usage > budgets.get(check_index, 0.0) + 1.0e-15
    ]
    linear_summary = _summarize_linear_constraint_violations(artifact.problem, solution, artifact)
    return {
        "objective_leakage": float(np.sum(z)),
        "baseline_candidate_instance_leakage": baseline,
        "surrogate_leakage_reduction": baseline - float(np.sum(z)),
        "surrogate_leakage_reduction_percent": 100.0 * (baseline - float(np.sum(z))) / baseline if baseline else 0.0,
        "nonzero_candidate_count": sum(1 for value in fractions if value > 1.0e-7),
        "near_integral_candidate_count": sum(1 for value in fractions if value >= 1.0 - 1.0e-6),
        "fractional_candidate_count": sum(1 for value in fractions if 1.0e-6 < value < 1.0 - 1.0e-6),
        "max_instance_fraction_sum": max(by_instance.values(), default=0.0),
        "constraint_violation_count": linear_summary["linear_constraint_violation_count"],
        "constraint_violation_examples": linear_summary["linear_constraint_violation_examples"],
        "linear_constraint_row_count": linear_summary["linear_constraint_row_count"],
        "linear_constraint_violation_count": linear_summary["linear_constraint_violation_count"],
        "linear_constraint_max_excess": linear_summary["linear_constraint_max_excess"],
        "linear_constraint_violation_examples": linear_summary["linear_constraint_violation_examples"],
        "path_budget_violation_count": len(path_violations),
        "path_budget_violation_examples": path_violations[:20],
        "path_usage_ps": _numeric_summary(value / CONSTRAINT_TIME_UNIT_SECONDS for value in path_usage.values()),
        "instance_leakage": leakage_by_instance,
        "top_selected": selected[:100],
    }


def _summarize_linear_constraint_violations(
    problem: ConicProblem,
    x: np.ndarray,
    artifact: LocalGpArtifact,
    *,
    tolerance: float = 1.0e-6,
    max_examples: int = 20,
) -> dict[str, Any]:
    nonnegative_rows = int(problem.cone.get("nonnegative", 0) or 0)
    if nonnegative_rows <= 0:
        return {
            "linear_constraint_row_count": 0,
            "linear_constraint_violation_count": 0,
            "linear_constraint_max_excess": 0.0,
            "linear_constraint_violation_examples": [],
        }
    if x.shape[0] < problem.n_vars:
        raise ValueError(f"solution length {x.shape[0]} is shorter than problem variable count {problem.n_vars}")

    lhs = np.asarray(problem.a[:nonnegative_rows, :].dot(x[: problem.n_vars]), dtype=float).reshape(-1)
    rhs = np.asarray(problem.b[:nonnegative_rows], dtype=float).reshape(-1)
    excess = lhs - rhs
    row_labels = _linear_constraint_row_labels(artifact)
    violation_rows = [int(row) for row in np.flatnonzero(excess > tolerance)]
    violation_rows.sort(key=lambda row: float(excess[row]), reverse=True)
    examples = []
    for row in violation_rows[:max_examples]:
        label = row_labels.get(row, {"category": "linear_constraint"})
        example: dict[str, Any] = {
            "row_index": row,
            "category": str(label.get("category", "linear_constraint")),
            "usage": float(lhs[row]),
            "budget": float(rhs[row]),
            "excess": float(excess[row]),
        }
        for key in ("name", "unit", "check_index", "candidate_index", "instance", "point_key"):
            if key in label:
                example[key] = label[key]
        examples.append(example)

    return {
        "linear_constraint_row_count": nonnegative_rows,
        "linear_constraint_violation_count": len(violation_rows),
        "linear_constraint_max_excess": float(max(0.0, np.max(excess))) if excess.size else 0.0,
        "linear_constraint_violation_examples": examples,
    }


def _linear_constraint_row_labels(artifact: LocalGpArtifact) -> dict[int, dict[str, Any]]:
    labels: dict[int, dict[str, Any]] = {}
    metadata = artifact.problem.metadata or {}
    timing_model = metadata.get("timing_model", {})
    slew_model = metadata.get("slew_model", {})
    cap_model = metadata.get("cap_model", {})

    def add_label(row: Any, category: str, name: str | None = None, **extra: Any) -> None:
        try:
            row_index = int(row)
        except (TypeError, ValueError):
            return
        label = labels.setdefault(row_index, {"category": category})
        label.setdefault("category", category)
        if name is not None:
            label.setdefault("name", name)
        for key, value in extra.items():
            if value is not None:
                label.setdefault(key, value)

    for check_index, row in dict(timing_model.get("path_budget_rows", {})).items():
        add_label(
            row,
            "path_budget",
            str(check_index),
            unit="ps",
            check_index=_optional_int(check_index),
        )
    for point_key, row in dict(timing_model.get("arrival_recurrence_rows", {})).items():
        add_label(row, "arrival_recurrence", str(point_key), unit="ps", point_key=str(point_key))
    endpoint_points = dict(timing_model.get("arrival_endpoint_points", {}))
    for endpoint_key, row in dict(timing_model.get("arrival_endpoint_rows", {})).items():
        add_label(
            row,
            "arrival_endpoint",
            str(endpoint_key),
            unit="ps",
            point_key=str(endpoint_points.get(endpoint_key, "")) or None,
        )
    for point_key, row in dict(slew_model.get("sampled_output_slew_limit_rows", {})).items():
        add_label(row, "sampled_output_slew_limit", str(point_key), unit="ps", point_key=str(point_key))
    for point_key, row in dict(slew_model.get("liberty_max_transition_rows", {})).items():
        add_label(row, "liberty_max_transition", str(point_key), unit="ps", point_key=str(point_key))
    for point_key, row in dict(cap_model.get("liberty_max_capacitance_rows", {})).items():
        add_label(row, "liberty_max_capacitance", str(point_key), unit="ff", point_key=str(point_key))

    counts = artifact.summary.get("counts", {})
    row_cursor = int(counts.get("timing_row_count", 0) or 0) + int(
        counts.get("arrival_recurrence_row_count", 0) or 0
    )
    row_cursor += int(counts.get("sampled_output_slew_limit_row_count", 0) or 0)
    row_cursor += int(counts.get("liberty_max_transition_row_count", 0) or 0)
    row_cursor += int(counts.get("liberty_max_capacitance_row_count", 0) or 0)

    for instance in artifact.instance_order:
        add_label(row_cursor, "instance_sum_limit", instance, unit="fraction", instance=instance)
        row_cursor += 1
    for candidate in artifact.candidates:
        add_label(
            row_cursor,
            "candidate_nonnegative_bound",
            f"{candidate.instance}:{candidate.candidate_cell}",
            unit="fraction",
            candidate_index=candidate.index,
            instance=candidate.instance,
        )
        row_cursor += 1
    for point_key in list(timing_model.get("arrival_point_order", [])):
        add_label(row_cursor, "arrival_nonnegative_bound", str(point_key), unit="ps", point_key=str(point_key))
        row_cursor += 1
    return labels


def summarize_dual_certificate(
    problem: ConicProblem,
    x: np.ndarray,
    dual: np.ndarray | None,
    *,
    top_count: int = 25,
) -> dict[str, Any]:
    """Summarize local-GP timing-row duals as slack prices.

    The local GP encodes timing constraints as `A x <= b` rows in picoseconds
    at the front of the nonnegative cone block. For such rows, a positive dual
    value is the local objective sensitivity: one additional picosecond of
    timing budget on that sampled path is predicted to reduce the minimized
    surrogate leakage by roughly that many Liberty leakage units.
    """

    if dual is None:
        return {"dual_available": False}

    metadata = problem.metadata or {}
    variable_order = metadata.get("variable_order", {})
    start = int(variable_order.get("candidate_fraction_start", 0))
    count = int(variable_order.get("candidate_fraction_count", 0))
    candidates = list(metadata.get("candidates", []))
    if count <= 0:
        count = len(candidates)
    fractions = np.asarray(x[start : start + count], dtype=float)
    dual_values = np.asarray(dual, dtype=float).reshape(-1)
    if dual_values.shape[0] != problem.n_rows:
        raise ValueError(f"dual vector length {dual_values.shape[0]} does not match conic rows {problem.n_rows}")

    time_unit_seconds = float(metadata.get("constraint_time_unit_seconds", CONSTRAINT_TIME_UNIT_SECONDS))
    timing_model = metadata.get("timing_model", {})
    if timing_model.get("mode") == "sampled_arrival_recurrence":
        return _summarize_sampled_arrival_dual_certificate(
            problem,
            np.asarray(x, dtype=float),
            fractions,
            dual_values,
            candidates,
            timing_model,
            time_unit_seconds=time_unit_seconds,
            top_count=top_count,
        )

    timing_check_indices = sorted(
        {
            int(check_index)
            for candidate in candidates
            for check_index, delta in candidate.get("path_deltas_seconds", {}).items()
            if float(delta) > 0.0
        }
    )
    timing_rows = {check_index: row for row, check_index in enumerate(timing_check_indices)}
    timing_row_count = len(timing_check_indices)
    if timing_row_count > int(problem.cone.get("nonnegative", 0) or 0):
        raise ValueError("reconstructed timing row count exceeds nonnegative cone rows")

    path_usage_ps = {check_index: 0.0 for check_index in timing_check_indices}
    candidate_debts = []
    for idx, candidate in enumerate(candidates[:count]):
        frac = float(fractions[idx]) if idx < fractions.shape[0] else 0.0
        timing_price_debt = 0.0
        for check_index_text, delta_seconds in candidate.get("path_deltas_seconds", {}).items():
            check_index = int(check_index_text)
            row = timing_rows.get(check_index)
            if row is None:
                continue
            delta_ps = float(delta_seconds) / time_unit_seconds
            path_usage_ps[check_index] = path_usage_ps.get(check_index, 0.0) + delta_ps * frac
            timing_price_debt += max(0.0, float(dual_values[row])) * delta_ps
        current_leakage = _optional_float(candidate.get("current_leakage")) or 0.0
        candidate_leakage = _optional_float(candidate.get("candidate_leakage")) or 0.0
        leakage_saving = current_leakage - candidate_leakage
        candidate_debts.append(
            {
                "index": int(candidate.get("index", idx)),
                "fraction": frac,
                "instance": str(candidate.get("instance", "")),
                "current_cell": str(candidate.get("current_cell", "")),
                "candidate_cell": str(candidate.get("candidate_cell", "")),
                "current_leakage": current_leakage,
                "candidate_leakage": candidate_leakage,
                "candidate_leakage_saving": leakage_saving,
                "max_delta_ps": float(candidate.get("max_delta_ps", 0.0)),
                "timing_price_debt_leakage_units": timing_price_debt,
                "timing_price_debt_per_fraction_leakage_units": timing_price_debt * frac,
            }
        )

    path_rows = []
    for check_index in timing_check_indices:
        row = timing_rows[check_index]
        budget_ps = float(problem.b[row])
        usage_ps = float(path_usage_ps.get(check_index, 0.0))
        path_rows.append(
            {
                "check_index": check_index,
                "row_index": row,
                "budget_ps": budget_ps,
                "usage_ps": usage_ps,
                "remaining_ps": budget_ps - usage_ps,
                "utilization": usage_ps / budget_ps if budget_ps > 0.0 else None,
                "price_leakage_units_per_ps": max(0.0, float(dual_values[row])),
                "raw_dual": float(dual_values[row]),
            }
        )

    positive_prices = [
        row["price_leakage_units_per_ps"]
        for row in path_rows
        if float(row["price_leakage_units_per_ps"]) > 1.0e-9
    ]
    material_prices = [
        row["price_leakage_units_per_ps"]
        for row in path_rows
        if float(row["price_leakage_units_per_ps"]) > 1.0e-3
    ]
    path_rows.sort(
        key=lambda row: (
            -float(row["price_leakage_units_per_ps"]),
            -float(row["utilization"] or 0.0),
            int(row["check_index"]),
        )
    )
    candidate_debts.sort(
        key=lambda item: (
            -float(item["timing_price_debt_per_fraction_leakage_units"]),
            -float(item["timing_price_debt_leakage_units"]),
            -float(item["fraction"]),
            str(item["instance"]),
        )
    )

    return {
        "dual_available": True,
        "unit_note": (
            "For timing rows encoded as Ax <= b in picoseconds, a positive row dual is the "
            "local reduction in minimized surrogate leakage for one additional picosecond of "
            "budget on that sampled path."
        ),
        "timing_row_count": timing_row_count,
        "zero_budget_timing_row_count": sum(1 for row in path_rows if abs(float(row["budget_ps"])) <= 1.0e-9),
        "positive_timing_price_count": len(positive_prices),
        "material_timing_price_count": len(material_prices),
        "timing_price_leakage_units_per_ps": _numeric_summary(positive_prices),
        "material_timing_price_leakage_units_per_ps": _numeric_summary(material_prices),
        "candidate_timing_price_debts": candidate_debts,
        "top_timing_prices": path_rows[:top_count],
        "top_candidate_timing_price_debts": candidate_debts[:top_count],
    }


def _summarize_sampled_arrival_dual_certificate(
    problem: ConicProblem,
    x: np.ndarray,
    fractions: np.ndarray,
    dual_values: np.ndarray,
    candidates: list[dict[str, Any]],
    timing_model: dict[str, Any],
    *,
    time_unit_seconds: float,
    top_count: int,
) -> dict[str, Any]:
    recurrence_rows = {
        str(point_key): int(row)
        for point_key, row in dict(timing_model.get("arrival_recurrence_rows", {})).items()
    }
    endpoint_rows = {
        str(endpoint_key): int(row)
        for endpoint_key, row in dict(timing_model.get("arrival_endpoint_rows", {})).items()
    }
    endpoint_points = {
        str(endpoint_key): str(point_key)
        for endpoint_key, point_key in dict(timing_model.get("arrival_endpoint_points", {})).items()
    }
    point_order = [str(point_key) for point_key in timing_model.get("arrival_point_order", [])]
    variable_order = problem.metadata.get("variable_order", {}) if problem.metadata else {}
    arrival_start = int(variable_order.get("arrival_delta_start", 0))
    arrival_col_by_point = {
        point_key: arrival_start + offset
        for offset, point_key in enumerate(point_order)
    }

    point_rows = []
    for point_key, row in recurrence_rows.items():
        point_rows.append(
            {
                "point_key": point_key,
                "row_index": row,
                "price_leakage_units_per_ps": max(0.0, float(dual_values[row])),
                "raw_dual": float(dual_values[row]),
            }
        )

    candidate_debts = []
    for idx, candidate in enumerate(candidates):
        frac = float(fractions[idx]) if idx < fractions.shape[0] else 0.0
        timing_price_debt = 0.0
        for point_key, delta_seconds in candidate.get("point_deltas_seconds", {}).items():
            row = recurrence_rows.get(str(point_key))
            if row is None:
                continue
            delta_ps = float(delta_seconds) / time_unit_seconds
            timing_price_debt += max(0.0, float(dual_values[row])) * delta_ps
        current_leakage = _optional_float(candidate.get("current_leakage")) or 0.0
        candidate_leakage = _optional_float(candidate.get("candidate_leakage")) or 0.0
        leakage_saving = current_leakage - candidate_leakage
        candidate_debts.append(
            {
                "index": int(candidate.get("index", idx)),
                "fraction": frac,
                "instance": str(candidate.get("instance", "")),
                "current_cell": str(candidate.get("current_cell", "")),
                "candidate_cell": str(candidate.get("candidate_cell", "")),
                "current_leakage": current_leakage,
                "candidate_leakage": candidate_leakage,
                "candidate_leakage_saving": leakage_saving,
                "max_delta_ps": float(candidate.get("max_delta_ps", 0.0)),
                "timing_price_debt_leakage_units": timing_price_debt,
                "timing_price_debt_per_fraction_leakage_units": timing_price_debt * frac,
            }
        )

    path_rows = []
    for endpoint_key, row in endpoint_rows.items():
        point_key = endpoint_points.get(endpoint_key)
        arrival_col = arrival_col_by_point.get(point_key or "")
        usage_ps = float(x[arrival_col]) if arrival_col is not None and arrival_col < x.shape[0] else 0.0
        path_rows.append(
            {
                "endpoint_key": endpoint_key,
                "point_key": point_key,
                "row_index": row,
                "budget_ps": float(problem.b[row]),
                "usage_ps": usage_ps,
                "remaining_ps": float(problem.b[row]) - usage_ps,
                "utilization": usage_ps / float(problem.b[row]) if float(problem.b[row]) > 0.0 else None,
                "price_leakage_units_per_ps": max(0.0, float(dual_values[row])),
                "raw_dual": float(dual_values[row]),
            }
        )

    positive_endpoint_prices = [
        row["price_leakage_units_per_ps"]
        for row in path_rows
        if float(row["price_leakage_units_per_ps"]) > 1.0e-9
    ]
    material_endpoint_prices = [
        row["price_leakage_units_per_ps"]
        for row in path_rows
        if float(row["price_leakage_units_per_ps"]) > 1.0e-3
    ]
    positive_point_prices = [
        row["price_leakage_units_per_ps"]
        for row in point_rows
        if float(row["price_leakage_units_per_ps"]) > 1.0e-9
    ]
    material_point_prices = [
        row["price_leakage_units_per_ps"]
        for row in point_rows
        if float(row["price_leakage_units_per_ps"]) > 1.0e-3
    ]
    path_rows.sort(
        key=lambda row: (
            -float(row["price_leakage_units_per_ps"]),
            -float(row["utilization"] or 0.0),
            str(row["endpoint_key"]),
        )
    )
    point_rows.sort(
        key=lambda row: (
            -float(row["price_leakage_units_per_ps"]),
            str(row["point_key"]),
        )
    )
    candidate_debts.sort(
        key=lambda item: (
            -float(item["timing_price_debt_per_fraction_leakage_units"]),
            -float(item["timing_price_debt_leakage_units"]),
            -float(item["fraction"]),
            str(item["instance"]),
        )
    )

    return {
        "dual_available": True,
        "unit_note": (
            "Sampled-arrival mode prices endpoint timing budgets and per-point arrival "
            "recurrence rows in leakage units per picosecond; candidate timing debt is "
            "computed from recurrence-row prices at the sampled points where each candidate "
            "adds positive delay."
        ),
        "timing_model_mode": "sampled_arrival_recurrence",
        "timing_row_count": len(endpoint_rows),
        "arrival_recurrence_row_count": len(recurrence_rows),
        "zero_budget_timing_row_count": sum(1 for row in path_rows if abs(float(row["budget_ps"])) <= 1.0e-9),
        "positive_timing_price_count": len(positive_endpoint_prices),
        "material_timing_price_count": len(material_endpoint_prices),
        "positive_arrival_recurrence_price_count": len(positive_point_prices),
        "material_arrival_recurrence_price_count": len(material_point_prices),
        "timing_price_leakage_units_per_ps": _numeric_summary(positive_endpoint_prices),
        "material_timing_price_leakage_units_per_ps": _numeric_summary(material_endpoint_prices),
        "arrival_recurrence_price_leakage_units_per_ps": _numeric_summary(positive_point_prices),
        "material_arrival_recurrence_price_leakage_units_per_ps": _numeric_summary(material_point_prices),
        "candidate_timing_price_debts": candidate_debts,
        "top_timing_prices": path_rows[:top_count],
        "top_arrival_recurrence_prices": point_rows[:top_count],
        "top_candidate_timing_price_debts": candidate_debts[:top_count],
    }


def _gp_candidates(raw_candidates: list[dict[str, Any]]) -> tuple[list[GpCandidate], dict[str, int]]:
    skipped = {"nonpositive_current_leakage": 0, "nonpositive_candidate_leakage": 0}
    candidates: list[GpCandidate] = []
    for item in raw_candidates:
        current_leakage = float(item["current_leakage"])
        candidate_leakage = float(item["candidate_leakage"])
        if current_leakage <= 0.0:
            skipped["nonpositive_current_leakage"] += 1
            continue
        if candidate_leakage <= 0.0:
            skipped["nonpositive_candidate_leakage"] += 1
            continue
        path_deltas = {int(k): float(v) for k, v in item.get("path_deltas_seconds", {}).items()}
        candidates.append(
            GpCandidate(
                index=len(candidates),
                instance=str(item["instance"]),
                current_cell=str(item["current_cell"]),
                candidate_cell=str(item["candidate_cell"]),
                current_leakage=current_leakage,
                candidate_leakage=candidate_leakage,
                log_leakage_ratio=float(np.log(candidate_leakage / current_leakage)),
                path_deltas_seconds=path_deltas,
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
                    str(k): float(v)
                    for k, v in item.get("point_max_transition_margin_deltas_seconds", {}).items()
                },
                point_max_capacitance_margin_deltas_farads={
                    str(k): float(v)
                    for k, v in item.get("point_max_capacitance_margin_deltas_farads", {}).items()
                },
            )
        )
    return candidates, skipped


def _sampled_arrival_groups(payload: dict[str, Any]) -> list[dict[str, Any]]:
    groups: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for point in payload.get("operating_points", {}).get("points", []):
        check_index = _optional_int(point.get("check_index"))
        if check_index is None:
            continue
        path_key = str(point.get("path_key") or "")
        groups.setdefault((check_index, path_key), []).append(point)

    result = []
    for (check_index, path_key), points in sorted(groups.items()):
        ordered = sorted(points, key=lambda point: (_optional_int(point.get("entry_index")) or 0))
        point_keys = [_point_key(point) for point in ordered]
        if point_keys:
            result.append({"check_index": check_index, "path_key": path_key, "point_keys": point_keys})
    return result


def _point_key(point: dict[str, Any]) -> str:
    check_index = _optional_int(point.get("check_index"))
    entry_index = _optional_int(point.get("entry_index"))
    path_key = str(point.get("path_key") or "")
    instance = str(point.get("instance") or "")
    from_pin = str(point.get("from_pin") or "")
    to_pin = str(point.get("to_pin") or "")
    return f"{check_index}:{path_key}:{entry_index}:{instance}:{from_pin}:{to_pin}"


def _candidate_deltas_by_point(candidates: list[GpCandidate]) -> dict[str, list[tuple[int, float]]]:
    by_point: dict[str, list[tuple[int, float]]] = {}
    for candidate in candidates:
        for point_key, delta_seconds in (candidate.point_deltas_seconds or {}).items():
            if delta_seconds <= 0.0:
                continue
            by_point.setdefault(point_key, []).append((candidate.index, delta_seconds))
    return by_point


def _candidate_output_slew_deltas_by_point(candidates: list[GpCandidate]) -> dict[str, list[tuple[int, float]]]:
    by_point: dict[str, list[tuple[int, float]]] = {}
    for candidate in candidates:
        for point_key, delta_seconds in (candidate.point_output_slew_deltas_seconds or {}).items():
            if delta_seconds <= 0.0:
                continue
            by_point.setdefault(point_key, []).append((candidate.index, delta_seconds))
    return by_point


def _candidate_max_transition_margin_deltas_by_point(
    candidates: list[GpCandidate],
) -> dict[str, list[tuple[int, float]]]:
    by_point: dict[str, list[tuple[int, float]]] = {}
    for candidate in candidates:
        for point_key, delta_seconds in (candidate.point_max_transition_margin_deltas_seconds or {}).items():
            if delta_seconds <= 0.0:
                continue
            by_point.setdefault(point_key, []).append((candidate.index, delta_seconds))
    return by_point


def _candidate_max_capacitance_margin_deltas_by_point(
    candidates: list[GpCandidate],
) -> dict[str, list[tuple[int, float]]]:
    by_point: dict[str, list[tuple[int, float]]] = {}
    for candidate in candidates:
        for point_key, delta_farads in (candidate.point_max_capacitance_margin_deltas_farads or {}).items():
            if delta_farads <= 0.0:
                continue
            by_point.setdefault(point_key, []).append((candidate.index, delta_farads))
    return by_point


def _sampled_output_slew_limit_budgets(
    payload: dict[str, Any],
    *,
    limit_factor: float,
    guard_seconds: float,
) -> dict[str, float]:
    budgets: dict[str, float] = {}
    for point in payload.get("operating_points", {}).get("points", []):
        output_slew = _optional_float(point.get("output_slew"))
        if output_slew is None or output_slew < 0.0:
            continue
        budget = max(0.0, output_slew * (limit_factor - 1.0) + guard_seconds)
        point_key = _point_key(point)
        existing = budgets.get(point_key)
        budgets[point_key] = budget if existing is None else min(existing, budget)
    return budgets


def _liberty_max_transition_budgets(
    recover_summary: dict[str, Any],
    *,
    guard_seconds: float,
) -> dict[str, float]:
    raw_budgets = recover_summary.get("point_max_transition_budgets_seconds", {})
    if not isinstance(raw_budgets, dict):
        return {}
    budgets: dict[str, float] = {}
    for point_key, value in raw_budgets.items():
        budget = _optional_float(value)
        if budget is None or budget < 0.0:
            continue
        budgets[str(point_key)] = budget + guard_seconds
    return budgets


def _liberty_max_capacitance_budgets(
    recover_summary: dict[str, Any],
    *,
    guard_farads: float,
) -> dict[str, float]:
    raw_budgets = recover_summary.get("point_max_capacitance_budgets_farads", {})
    if not isinstance(raw_budgets, dict):
        return {}
    budgets: dict[str, float] = {}
    for point_key, value in raw_budgets.items():
        budget = _optional_float(value)
        if budget is None or budget < 0.0:
            continue
        budgets[str(point_key)] = budget + guard_farads
    return budgets


def _path_slacks(payload: dict[str, Any]) -> dict[int, float]:
    path_slacks: dict[int, float] = {}
    for point in payload.get("operating_points", {}).get("points", []):
        check_index = _optional_int(point.get("check_index"))
        slack = _optional_float(point.get("slack"))
        if check_index is None or slack is None:
            continue
        path_slacks[check_index] = min(slack, path_slacks.get(check_index, slack))
    return path_slacks


def _current_leakage_by_instance(candidates: list[GpCandidate]) -> dict[str, float]:
    leakage: dict[str, float] = {}
    for candidate in candidates:
        existing = leakage.setdefault(candidate.instance, candidate.current_leakage)
        if abs(existing - candidate.current_leakage) > max(1.0e-9, 1.0e-9 * abs(existing)):
            raise ValueError(f"Conflicting current leakage for instance {candidate.instance}")
    return leakage


def _problem_name(payload: dict[str, Any]) -> str:
    design = payload.get("design", {})
    nickname = design.get("design_nickname") or design.get("design_name") or "rsz"
    return f"{nickname}_recover_local_gp"


def _compact_recover_summary(summary: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "schema",
        "source_operating_points",
        "parameters",
        "counts",
        "path_slack_ps",
        "path_budget_ps",
        "candidate_leakage_saving",
        "candidate_max_delay_delta_ps",
        "candidate_self_delay_delta_ps",
        "candidate_input_cap_load_delta_ps",
        "candidate_input_slew_load_delta_ps",
        "candidate_output_slew_load_delta_ps",
        "candidate_successor_net_delay_delta_ps",
        "candidate_point_delta_ps",
        "candidate_point_output_slew_delta_ps",
        "candidate_point_max_transition_margin_delta_ps",
        "candidate_point_max_capacitance_margin_delta_ff",
        "point_max_transition_budget_ps",
        "point_max_capacitance_budget_ff",
        "max_transition_limits",
        "max_capacitance_limits",
        "input_cap_propagation",
        "input_slew_propagation",
        "output_slew_propagation",
        "successor_net_delay_propagation",
        "observed_delay_calibration",
        "observed_slew_calibration",
    ]
    return {key: summary[key] for key in keys if key in summary}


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


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build an RSZ recover_power local GP exp-cone artifact.")
    parser.add_argument("--operating-points", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--conic-out", type=Path)
    parser.add_argument("--liberty-files", default="")
    parser.add_argument("--slack-guard-ps", type=float, default=5.0)
    parser.add_argument("--delay-margin-factor", type=float, default=1.25)
    parser.add_argument("--max-area-ratio", type=float, default=1.0)
    parser.add_argument(
        "--formulation-policy",
        choices=sorted(GP_FORMULATION_POLICIES),
        help=(
            "Use a named GP formulation bundle. "
            "m3-nonjpeg-combined-sampled-rules-depth2-cap0p10 enables the current "
            "sampled-arrival, sampled slew/max-rule, observed calibration, depth-2 "
            "successor-net-delay cap0p10, and non-JPEG setup-margin checkpoint policy."
        ),
    )
    parser.add_argument("--respect-dont-use", action="store_true")
    parser.add_argument("--require-same-footprint", action="store_true")
    parser.add_argument("--max-input-cap-ratio", type=float)
    setup_slack_group = parser.add_mutually_exclusive_group()
    setup_slack_group.add_argument(
        "--min-setup-slack-margin-ps",
        type=float,
        help=(
            "Reject candidates before conic artifact construction when aggregate modeled "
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
            "Reject candidates whose detected VT class differs from the current cell before "
            "building the conic artifact. Unknown classes are allowed unless "
            "--require-known-vt-class is also set."
        ),
    )
    parser.add_argument(
        "--require-known-vt-class",
        action="store_true",
        help="Reject candidates when either current or candidate cell has no detected VT class.",
    )
    parser.add_argument("--require-openroad-master-compatibility", action="store_true")
    parser.add_argument(
        "--include-input-cap-load-deltas",
        action="store_true",
        help=(
            "Conservatively add positive one-hop predecessor delay deltas caused by candidate "
            "input-capacitance increases before building the conic artifact."
        ),
    )
    parser.add_argument(
        "--include-input-slew-load-deltas",
        action="store_true",
        help=(
            "Conservatively add positive candidate-delay deltas caused by predecessor "
            "load-driven input-slew increases before building the conic artifact."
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
            "output-slew increases before building the conic artifact."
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
            "candidate output-slew increases before building the conic artifact."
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
            "of captured OpenSTA arc_delay to current Liberty-model delay before building the conic artifact."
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
            "of captured OpenSTA output_slew to current Liberty-model output slew before building "
            "sampled slew-limit/max-transition/successor-propagation rows."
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
    parser.add_argument(
        "--use-sampled-arrival-recurrence",
        action="store_true",
        help=(
            "Replace direct per-path timing-budget rows with explicit cumulative arrival-delta "
            "recurrence variables over the sampled timing paths."
        ),
    )
    parser.add_argument(
        "--include-sampled-output-slew-limit-rows",
        action="store_true",
        help=(
            "Add opt-in sampled output-slew preservation rows using positive candidate output-slew "
            "deltas at captured timing points."
        ),
    )
    parser.add_argument(
        "--sampled-output-slew-limit-factor",
        type=float,
        default=1.0,
        help=(
            "Allowed factor over each captured output slew for --include-sampled-output-slew-limit-rows. "
            "The row budget is output_slew * (factor - 1) plus --sampled-output-slew-limit-guard-ps."
        ),
    )
    parser.add_argument(
        "--sampled-output-slew-limit-guard-ps",
        type=float,
        default=0.0,
        help="Additive picosecond guard for sampled output-slew limit rows.",
    )
    parser.add_argument(
        "--include-liberty-max-transition-rows",
        action="store_true",
        help=(
            "Add opt-in sampled max-transition rows using parsed Liberty max_transition/default_max_transition "
            "limits and modeled candidate output-slew margin deltas."
        ),
    )
    parser.add_argument(
        "--liberty-max-transition-guard-ps",
        type=float,
        default=0.0,
        help="Additive picosecond guard for Liberty max-transition rows.",
    )
    parser.add_argument(
        "--include-liberty-max-capacitance-rows",
        action="store_true",
        help=(
            "Add opt-in sampled max-capacitance rows using parsed Liberty max_capacitance/default_max_capacitance "
            "limits and modeled candidate load-cap margin deltas."
        ),
    )
    parser.add_argument(
        "--liberty-max-capacitance-guard-ff",
        type=float,
        default=0.0,
        help="Additive femtofarad guard for Liberty max-capacitance rows.",
    )
    parser.add_argument("--allow-openroad-site-mismatch", action="store_true")
    parser.add_argument("--allow-openroad-height-mismatch", action="store_true")
    parser.add_argument("--allow-wider-openroad-master", action="store_true")
    parser.add_argument("--allow-non-core-openroad-master", action="store_true")
    parser.add_argument("--solve-backends", default="")
    parser.add_argument("--tol", type=float, default=1.0e-8)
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
            else args.min_setup_slack_margin_ps * CONSTRAINT_TIME_UNIT_SECONDS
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
    artifact = build_local_gp_surrogate(
        payload,
        liberty_paths=liberty_paths,
        slack_guard_seconds=args.slack_guard_ps * CONSTRAINT_TIME_UNIT_SECONDS,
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
        use_sampled_arrival_recurrence=args.use_sampled_arrival_recurrence,
        include_sampled_output_slew_limit_rows=args.include_sampled_output_slew_limit_rows,
        sampled_output_slew_limit_factor=args.sampled_output_slew_limit_factor,
        sampled_output_slew_limit_guard_seconds=(
            args.sampled_output_slew_limit_guard_ps * CONSTRAINT_TIME_UNIT_SECONDS
        ),
        include_liberty_max_transition_rows=args.include_liberty_max_transition_rows,
        liberty_max_transition_guard_seconds=(
            args.liberty_max_transition_guard_ps * CONSTRAINT_TIME_UNIT_SECONDS
        ),
        include_liberty_max_capacitance_rows=args.include_liberty_max_capacitance_rows,
        liberty_max_capacitance_guard_farads=(
            args.liberty_max_capacitance_guard_ff * CONSTRAINT_CAP_UNIT_FARADS
        ),
        formulation_policy=args.formulation_policy,
    )
    summary = dict(artifact.summary)
    if args.conic_out is not None:
        save_conic(artifact.problem, args.conic_out)
        summary["conic_artifact"] = str(args.conic_out)

    backends = [backend.strip() for backend in args.solve_backends.split(",") if backend.strip()]
    if backends:
        solves = {}
        for backend in backends:
            result = solve_conic(artifact.problem, backend, args.tol)
            record = result.to_jsonable(include_solution=False)
            if result.success and result.x is not None:
                record["solution_summary"] = summarize_solution(result.x, artifact)
            solves[backend] = record
        summary["solves"] = solves

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "out": str(args.out),
                "conic_out": None if args.conic_out is None else str(args.conic_out),
                "candidate_variables": summary["counts"]["gp_candidate_variable_count"],
                "candidate_instances": summary["counts"]["candidate_instance_count"],
                "exp_cones": summary["counts"]["exp_cone_count"],
                "conic_rows": summary["counts"]["conic_rows"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
