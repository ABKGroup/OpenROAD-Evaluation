from __future__ import annotations

import numpy as np

from solvers.conic import solve_conic
from solvers.rsz_gp import build_local_gp_surrogate, summarize_dual_certificate, summarize_solution
from solvers.rsz_recover import CandidateFilterOptions
from tests.test_rsz_recover import TOY_LIBERTY, _three_arc_output_slew_payload, _two_arc_output_slew_payload


def _toy_payload(liberty_path, slack_seconds: float) -> dict:
    return {
        "design": {"design_name": "toy", "design_nickname": "toy"},
        "liberty_coverage": {"liberty_files": [str(liberty_path)]},
        "operating_points": {
            "points": [
                {
                    "check_index": 0,
                    "instance": "u1",
                    "cell": "INV_X2",
                    "from_pin": "A",
                    "to_pin": "Y",
                    "transition": "rise",
                    "input_slew": 1.0e-11,
                    "load_capacitance": 1.0e-15,
                    "slack": slack_seconds,
                }
            ]
        },
    }


def _two_point_payload(liberty_path, slack_seconds: float = 5.0e-11) -> dict:
    return {
        "design": {"design_name": "toy", "design_nickname": "toy"},
        "liberty_coverage": {"liberty_files": [str(liberty_path)]},
        "operating_points": {
            "points": [
                {
                    "check_index": 0,
                    "path_key": "timing_paths",
                    "entry_index": 0,
                    "instance": "u0",
                    "cell": "BUF_X1",
                    "from_pin": "A",
                    "to_pin": "Y",
                    "transition": "rise",
                    "input_slew": 1.0e-11,
                    "load_capacitance": 1.0e-15,
                    "slack": slack_seconds,
                },
                {
                    "check_index": 0,
                    "path_key": "timing_paths",
                    "entry_index": 1,
                    "instance": "u1",
                    "cell": "INV_X2",
                    "from_pin": "A",
                    "to_pin": "Y",
                    "transition": "rise",
                    "input_slew": 1.0e-11,
                    "load_capacitance": 1.0e-15,
                    "slack": slack_seconds,
                },
            ]
        },
    }


def test_build_local_gp_surrogate_shape(tmp_path):
    liberty = tmp_path / "toy.lib"
    liberty.write_text(TOY_LIBERTY)

    artifact = build_local_gp_surrogate(
        _toy_payload(liberty, 5.0e-11),
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
    )

    assert artifact.problem.n_vars == 2
    assert artifact.problem.cone["nonnegative"] == 3
    assert artifact.problem.cone["exp"] == 1
    assert artifact.summary["counts"]["gp_candidate_variable_count"] == 1
    assert artifact.summary["counts"]["candidate_instance_count"] == 1
    assert artifact.summary["baseline_candidate_instance_leakage"] == 3.0
    np.testing.assert_allclose(artifact.problem.q, [0.0, 1.0])


def test_build_local_gp_surrogate_can_use_sampled_arrival_recurrence(tmp_path):
    liberty = tmp_path / "toy.lib"
    liberty.write_text(TOY_LIBERTY)

    artifact = build_local_gp_surrogate(
        _two_point_payload(liberty, 5.0e-11),
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
        use_sampled_arrival_recurrence=True,
    )

    assert artifact.problem.n_vars == 4
    assert artifact.problem.cone["nonnegative"] == 7
    assert artifact.problem.cone["exp"] == 1
    assert artifact.summary["counts"]["arrival_variable_count"] == 2
    assert artifact.summary["counts"]["arrival_recurrence_row_count"] == 2
    assert artifact.summary["counts"]["arrival_endpoint_row_count"] == 1
    assert artifact.summary["parameters"]["use_sampled_arrival_recurrence"] is True
    assert artifact.problem.metadata["timing_model"]["mode"] == "sampled_arrival_recurrence"

    result = solve_conic(artifact.problem, "clarabel", tol=1e-8)

    assert result.success, result.message
    assert result.x is not None
    assert result.x[0] > 0.999
    assert summarize_solution(result.x, artifact)["constraint_violation_count"] == 0
    certificate = summarize_dual_certificate(artifact.problem, result.x, result.dual, top_count=3)
    assert certificate["timing_model_mode"] == "sampled_arrival_recurrence"
    assert certificate["arrival_recurrence_row_count"] == 2
    assert certificate["top_candidate_timing_price_debts"][0]["instance"] == "u1"


def test_build_local_gp_surrogate_can_add_sampled_output_slew_limit_rows(tmp_path):
    liberty = tmp_path / "toy.lib"
    liberty.write_text(TOY_LIBERTY)
    payload = _toy_payload(liberty, 5.0e-11)
    payload["operating_points"]["points"][0]["output_slew"] = 1.5e-11

    artifact = build_local_gp_surrogate(
        payload,
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
        include_sampled_output_slew_limit_rows=True,
        sampled_output_slew_limit_guard_seconds=2.5e-12,
    )

    assert artifact.problem.n_vars == 2
    assert artifact.problem.cone["nonnegative"] == 4
    assert artifact.problem.cone["exp"] == 1
    assert artifact.summary["counts"]["sampled_output_slew_limit_row_count"] == 1
    assert artifact.summary["parameters"]["include_sampled_output_slew_limit_rows"] is True
    assert artifact.problem.metadata["slew_model"]["sampled_output_slew_limit_enabled"] is True
    assert len(artifact.summary["sampled_output_slew_limit_rows"]) == 1

    result = solve_conic(artifact.problem, "clarabel", tol=1e-8)

    assert result.success, result.message
    assert result.x is not None
    assert abs(result.x[0] - 0.5) < 1e-5


def test_build_local_gp_surrogate_records_successor_ratio_cap_policy(tmp_path):
    liberty = tmp_path / "toy.lib"
    liberty.write_text(TOY_LIBERTY)
    payload = _two_arc_output_slew_payload(liberty)
    payload["operating_points"]["points"][0]["output_slew"] = 1.0e-11
    payload["operating_points"]["points"][0]["successor_net_delay"] = 2.0e-12

    artifact = build_local_gp_surrogate(
        payload,
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
        include_successor_net_delay_deltas=True,
        successor_net_delay_ratio_cap_policy="m3-medium-large-clarabel-clean",
    )

    assert artifact.summary["parameters"]["successor_net_delay_ratio_cap"] == 0.1
    assert (
        artifact.summary["parameters"]["successor_net_delay_ratio_cap_policy"]
        == "m3-medium-large-clarabel-clean"
    )
    recover = artifact.summary["recover_candidate_summary"]
    assert recover["parameters"]["successor_net_delay_ratio_cap"] == 0.1
    assert recover["successor_net_delay_propagation"]["ratio_cap"] == 0.1


def test_summarize_solution_checks_conic_linear_rows(tmp_path):
    liberty = tmp_path / "toy.lib"
    liberty.write_text(TOY_LIBERTY)
    payload = _toy_payload(liberty, 5.0e-11)
    payload["operating_points"]["points"][0]["output_slew"] = 1.5e-11

    artifact = build_local_gp_surrogate(
        payload,
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
        include_sampled_output_slew_limit_rows=True,
        sampled_output_slew_limit_guard_seconds=2.5e-12,
    )
    x = np.zeros(artifact.problem.n_vars)
    x[0] = 1.0

    summary = summarize_solution(x, artifact)

    assert summary["path_budget_violation_count"] == 0
    assert summary["constraint_violation_count"] == 1
    assert summary["linear_constraint_violation_count"] == 1
    example = summary["linear_constraint_violation_examples"][0]
    assert example["category"] == "sampled_output_slew_limit"
    assert example["unit"] == "ps"
    assert abs(example["usage"] - 5.0) < 1e-9
    assert abs(example["budget"] - 2.5) < 1e-9


def test_build_local_gp_surrogate_can_add_liberty_max_transition_rows(tmp_path):
    liberty = tmp_path / "toy.lib"
    liberty.write_text(TOY_LIBERTY)
    payload = _toy_payload(liberty, 5.0e-11)
    payload["operating_points"]["points"][0]["output_slew"] = 1.5e-11

    artifact = build_local_gp_surrogate(
        payload,
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
        include_liberty_max_transition_rows=True,
    )

    assert artifact.problem.n_vars == 2
    assert artifact.problem.cone["nonnegative"] == 4
    assert artifact.problem.cone["exp"] == 1
    assert artifact.summary["counts"]["liberty_max_transition_row_count"] == 1
    assert artifact.summary["parameters"]["include_liberty_max_transition_rows"] is True
    assert artifact.problem.metadata["slew_model"]["liberty_max_transition_enabled"] is True
    assert len(artifact.summary["liberty_max_transition_rows"]) == 1

    result = solve_conic(artifact.problem, "clarabel", tol=1e-8)

    assert result.success, result.message
    assert result.x is not None
    assert abs(result.x[0] - 0.6) < 1e-5


def test_build_local_gp_surrogate_can_add_liberty_max_capacitance_rows(tmp_path):
    liberty = tmp_path / "toy.lib"
    liberty.write_text(TOY_LIBERTY)
    payload = _toy_payload(liberty, 5.0e-11)
    payload["operating_points"]["points"][0]["load_capacitance"] = 3.0e-15

    artifact = build_local_gp_surrogate(
        payload,
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
        include_liberty_max_capacitance_rows=True,
    )

    assert artifact.problem.n_vars == 2
    assert artifact.problem.cone["nonnegative"] == 4
    assert artifact.problem.cone["exp"] == 1
    assert artifact.summary["counts"]["liberty_max_capacitance_row_count"] == 1
    assert artifact.summary["parameters"]["include_liberty_max_capacitance_rows"] is True
    assert artifact.problem.metadata["cap_model"]["liberty_max_capacitance_enabled"] is True
    assert len(artifact.summary["liberty_max_capacitance_rows"]) == 1

    result = solve_conic(artifact.problem, "clarabel", tol=1e-8)

    assert result.success, result.message
    assert result.x is not None
    assert abs(result.x[0] - 0.5) < 1e-5


def test_sampled_arrival_recurrence_uses_granular_multihop_point_deltas(tmp_path):
    liberty = tmp_path / "toy.lib"
    old_rise = 'cell_rise(Timing_2_2) { values ("0.04, 0.04", "0.04, 0.04"); }'
    old_transition = 'rise_transition(Timing_2_2) { values ("0.02, 0.02", "0.02, 0.02"); }'
    text = TOY_LIBERTY
    prefix, suffix = text.rsplit(old_rise, 1)
    text = prefix + 'cell_rise(Timing_2_2) { values ("0.02, 0.02", "0.05, 0.05"); }' + suffix
    prefix, suffix = text.rsplit(old_transition, 1)
    liberty.write_text(
        prefix + 'rise_transition(Timing_2_2) { values ("0.02, 0.02", "0.05, 0.05"); }' + suffix
    )

    artifact = build_local_gp_surrogate(
        _three_arc_output_slew_payload(liberty),
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
        include_output_slew_load_deltas=True,
        output_slew_propagation_depth=2,
        use_sampled_arrival_recurrence=True,
    )

    candidate = next(item for item in artifact.summary["candidates"] if item["instance"] == "u0")
    point_deltas = candidate["point_deltas_seconds"]
    assert abs(point_deltas["0:timing_paths:0:u0:A:Y"] * 1.0e12 - 20.0) < 1e-9
    assert abs(point_deltas["0:timing_paths:1:u1:A:Y"] * 1.0e12 - 5.0) < 1e-9
    assert abs(point_deltas["0:timing_paths:2:u2:A:Y"] * 1.0e12 - 5.0) < 1e-9

    recurrence_rows = artifact.problem.metadata["timing_model"]["arrival_recurrence_rows"]
    matrix = artifact.problem.a.tocsr()
    candidate_col = int(candidate["index"])
    assert abs(float(matrix[recurrence_rows["0:timing_paths:0:u0:A:Y"], candidate_col]) - 20.0) < 1e-9
    assert abs(float(matrix[recurrence_rows["0:timing_paths:1:u1:A:Y"], candidate_col]) - 5.0) < 1e-9
    assert abs(float(matrix[recurrence_rows["0:timing_paths:2:u2:A:Y"], candidate_col]) - 5.0) < 1e-9


def test_build_local_gp_surrogate_records_candidate_filters(tmp_path):
    liberty = tmp_path / "toy.lib"
    liberty.write_text(TOY_LIBERTY)

    artifact = build_local_gp_surrogate(
        _toy_payload(liberty, 5.0e-11),
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
        filter_options=CandidateFilterOptions(
            respect_dont_use=True,
            max_input_cap_ratio=1.0,
            min_setup_slack_margin_seconds=1.0e-11,
        ),
    )

    assert artifact.summary["parameters"]["candidate_filter_options"]["respect_dont_use"] is True
    assert artifact.summary["parameters"]["candidate_filter_options"]["max_input_cap_ratio"] == 1.0
    assert artifact.summary["parameters"]["candidate_filter_options"]["min_setup_slack_margin_ps"] == 10.0


def test_build_local_gp_surrogate_records_setup_slack_margin_policy(tmp_path):
    liberty = tmp_path / "toy.lib"
    liberty.write_text(TOY_LIBERTY)

    artifact = build_local_gp_surrogate(
        _toy_payload(liberty, 5.0e-11),
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
        filter_options=CandidateFilterOptions(
            min_setup_slack_margin_policy="m3-conditioned-nonjpeg-25ps"
        ),
    )

    filter_options = artifact.summary["parameters"]["candidate_filter_options"]
    assert filter_options["min_setup_slack_margin_ps"] == 25.0
    assert filter_options["min_setup_slack_margin_policy"] == "m3-conditioned-nonjpeg-25ps"
    recover_filter_options = artifact.summary["recover_candidate_summary"]["parameters"][
        "candidate_filter_options"
    ]
    assert recover_filter_options["min_setup_slack_margin_ps"] == 25.0
    assert recover_filter_options["min_setup_slack_margin_policy"] == "m3-conditioned-nonjpeg-25ps"


def test_build_local_gp_surrogate_formulation_policy_records_checkpoint_bundle(tmp_path):
    liberty = tmp_path / "toy.lib"
    liberty.write_text(TOY_LIBERTY)
    payload = _toy_payload(liberty, 1.0e-10)
    point = payload["operating_points"]["points"][0]
    point["arc_delay"] = 6.0e-11
    point["output_slew"] = 1.5e-11
    point["load_capacitance"] = 3.0e-15

    artifact = build_local_gp_surrogate(
        payload,
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
        formulation_policy="m3-nonjpeg-combined-sampled-rules-depth2-cap0p10",
    )

    params = artifact.summary["parameters"]
    assert params["formulation_policy"] == "m3-nonjpeg-combined-sampled-rules-depth2-cap0p10"
    assert params["use_sampled_arrival_recurrence"] is True
    assert params["include_sampled_output_slew_limit_rows"] is True
    assert params["sampled_output_slew_limit_factor"] == 1.1
    assert params["include_liberty_max_transition_rows"] is True
    assert params["include_liberty_max_capacitance_rows"] is True
    assert params["calibrate_candidate_delay_with_observed_arc_delay"] is True
    assert params["calibrate_candidate_slew_with_observed_output_slew"] is True
    assert params["include_successor_net_delay_deltas"] is True
    assert params["successor_net_delay_propagation_depth"] == 2
    assert params["successor_net_delay_ratio_cap"] == 0.1
    assert params["successor_net_delay_ratio_cap_policy"] == "m3-medium-large-clarabel-clean"
    assert params["candidate_filter_options"]["min_setup_slack_margin_ps"] == 25.0
    assert (
        params["candidate_filter_options"]["min_setup_slack_margin_policy"]
        == "m3-conditioned-nonjpeg-25ps"
    )
    assert artifact.problem.metadata["formulation_policy"] == params["formulation_policy"]
    recover = artifact.summary["recover_candidate_summary"]
    assert recover["parameters"]["successor_net_delay_ratio_cap"] == 0.1
    assert (
        recover["parameters"]["candidate_filter_options"]["min_setup_slack_margin_policy"]
        == "m3-conditioned-nonjpeg-25ps"
    )
    assert artifact.summary["counts"]["arrival_variable_count"] == 1
    assert artifact.summary["counts"]["sampled_output_slew_limit_row_count"] == 1
    assert artifact.summary["counts"]["liberty_max_transition_row_count"] == 1
    assert artifact.summary["counts"]["liberty_max_capacitance_row_count"] == 1


def test_build_local_gp_surrogate_records_input_cap_propagation_option(tmp_path):
    liberty = tmp_path / "toy.lib"
    liberty.write_text(TOY_LIBERTY)

    artifact = build_local_gp_surrogate(
        _toy_payload(liberty, 5.0e-11),
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
        include_input_cap_load_deltas=True,
    )

    recover = artifact.summary["recover_candidate_summary"]
    assert artifact.summary["parameters"]["include_input_cap_load_deltas"] is True
    assert recover["parameters"]["include_input_cap_load_deltas"] is True
    assert recover["input_cap_propagation"]["enabled"] is True


def test_build_local_gp_surrogate_records_output_slew_propagation_option(tmp_path):
    liberty = tmp_path / "toy.lib"
    liberty.write_text(TOY_LIBERTY)

    artifact = build_local_gp_surrogate(
        _toy_payload(liberty, 5.0e-11),
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
        include_output_slew_load_deltas=True,
        output_slew_propagation_depth=2,
    )

    recover = artifact.summary["recover_candidate_summary"]
    assert artifact.summary["parameters"]["include_output_slew_load_deltas"] is True
    assert artifact.summary["parameters"]["output_slew_propagation_depth"] == 2
    assert recover["parameters"]["include_output_slew_load_deltas"] is True
    assert recover["parameters"]["output_slew_propagation_depth"] == 2
    assert recover["output_slew_propagation"]["enabled"] is True
    assert recover["output_slew_propagation"]["max_depth"] == 2


def test_build_local_gp_surrogate_records_successor_net_delay_option(tmp_path):
    liberty = tmp_path / "toy.lib"
    liberty.write_text(TOY_LIBERTY)
    payload = _two_arc_output_slew_payload(liberty)
    payload["operating_points"]["points"][0]["output_slew"] = 1.0e-11
    payload["operating_points"]["points"][0]["successor_net_delay"] = 2.0e-12

    artifact = build_local_gp_surrogate(
        payload,
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
        include_successor_net_delay_deltas=True,
        successor_net_delay_propagation_depth=2,
        successor_net_delay_ratio_cap=0.5,
        use_sampled_arrival_recurrence=True,
    )

    recover = artifact.summary["recover_candidate_summary"]
    candidate = next(item for item in artifact.summary["candidates"] if item["instance"] == "u0")
    assert artifact.summary["parameters"]["include_successor_net_delay_deltas"] is True
    assert artifact.summary["parameters"]["successor_net_delay_propagation_depth"] == 2
    assert artifact.summary["parameters"]["successor_net_delay_ratio_cap"] == 0.5
    assert recover["parameters"]["include_successor_net_delay_deltas"] is True
    assert recover["parameters"]["successor_net_delay_propagation_depth"] == 2
    assert recover["successor_net_delay_propagation"]["enabled"] is True
    assert recover["successor_net_delay_propagation"]["max_depth"] == 2
    assert artifact.problem.metadata["include_successor_net_delay_deltas"] is True
    assert artifact.problem.metadata["successor_net_delay_propagation_depth"] == 2
    assert abs(candidate["successor_net_delay_deltas_seconds"]["0"] * 1.0e12 - 1.0) < 1e-9
    assert abs(candidate["point_deltas_seconds"]["0:timing_paths:1:u1:A:Y"] * 1.0e12 - 1.0) < 1e-9


def test_build_local_gp_surrogate_records_input_slew_propagation_option(tmp_path):
    liberty = tmp_path / "toy.lib"
    liberty.write_text(TOY_LIBERTY)

    artifact = build_local_gp_surrogate(
        _toy_payload(liberty, 5.0e-11),
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
        include_input_slew_load_deltas=True,
        input_slew_propagation_depth=2,
    )

    recover = artifact.summary["recover_candidate_summary"]
    assert artifact.summary["parameters"]["include_input_slew_load_deltas"] is True
    assert artifact.summary["parameters"]["input_slew_propagation_depth"] == 2
    assert recover["parameters"]["include_input_slew_load_deltas"] is True
    assert recover["parameters"]["input_slew_propagation_depth"] == 2
    assert recover["input_slew_propagation"]["enabled"] is True
    assert recover["input_slew_propagation"]["max_depth"] == 2


def test_build_local_gp_surrogate_records_observed_delay_calibration_option(tmp_path):
    liberty = tmp_path / "toy.lib"
    liberty.write_text(TOY_LIBERTY)
    payload = _toy_payload(liberty, 5.0e-11)
    payload["operating_points"]["points"][0]["arc_delay"] = 6.0e-11

    artifact = build_local_gp_surrogate(
        payload,
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
        calibrate_candidate_delay_with_observed_arc_delay=True,
        observed_delay_ratio_cap=1.5,
    )

    recover = artifact.summary["recover_candidate_summary"]
    candidate = artifact.summary["candidates"][0]
    assert artifact.summary["parameters"]["calibrate_candidate_delay_with_observed_arc_delay"] is True
    assert artifact.summary["parameters"]["observed_delay_ratio_cap"] == 1.5
    assert recover["parameters"]["calibrate_candidate_delay_with_observed_arc_delay"] is True
    assert recover["observed_delay_calibration"]["enabled"] is True
    assert recover["observed_delay_calibration"]["capped_scale_count"] == 1
    assert artifact.problem.metadata["calibrate_candidate_delay_with_observed_arc_delay"] is True
    assert artifact.problem.metadata["observed_delay_ratio_cap"] == 1.5
    assert abs(candidate["max_delta_ps"] - 30.0) < 1e-9


def test_build_local_gp_surrogate_records_observed_slew_calibration_option(tmp_path):
    liberty = tmp_path / "toy.lib"
    liberty.write_text(TOY_LIBERTY)
    payload = _toy_payload(liberty, 5.0e-11)
    payload["operating_points"]["points"][0]["output_slew"] = 4.5e-11

    artifact = build_local_gp_surrogate(
        payload,
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
        calibrate_candidate_slew_with_observed_output_slew=True,
        observed_slew_ratio_cap=1.5,
    )

    recover = artifact.summary["recover_candidate_summary"]
    candidate = artifact.summary["candidates"][0]
    point_key = "0::None:u1:A:Y"
    assert artifact.summary["parameters"]["calibrate_candidate_slew_with_observed_output_slew"] is True
    assert artifact.summary["parameters"]["observed_slew_ratio_cap"] == 1.5
    assert recover["parameters"]["calibrate_candidate_slew_with_observed_output_slew"] is True
    assert recover["observed_slew_calibration"]["enabled"] is True
    assert recover["observed_slew_calibration"]["capped_scale_count"] >= 1
    assert artifact.problem.metadata["calibrate_candidate_slew_with_observed_output_slew"] is True
    assert artifact.problem.metadata["observed_slew_ratio_cap"] == 1.5
    assert abs(candidate["point_output_slew_deltas_seconds"][point_key] * 1.0e12 - 7.5) < 1e-9


def test_clarabel_solves_local_gp_surrogate_full_swap(tmp_path):
    liberty = tmp_path / "toy.lib"
    liberty.write_text(TOY_LIBERTY)
    artifact = build_local_gp_surrogate(
        _toy_payload(liberty, 5.0e-11),
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
    )

    result = solve_conic(artifact.problem, "clarabel", tol=1e-8)

    assert result.success, result.message
    assert result.x is not None
    assert result.x[0] > 0.999
    assert abs(result.objective - 1.0) < 1e-6
    solution_summary = summarize_solution(result.x, artifact)
    assert solution_summary["surrogate_leakage_reduction"] > 1.99
    assert solution_summary["constraint_violation_count"] == 0


def test_clarabel_solves_local_gp_surrogate_fractional_timing_limit(tmp_path):
    liberty = tmp_path / "toy.lib"
    liberty.write_text(TOY_LIBERTY)
    artifact = build_local_gp_surrogate(
        _toy_payload(liberty, 1.5e-11),
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
    )

    result = solve_conic(artifact.problem, "clarabel", tol=1e-8)

    assert result.success, result.message
    assert result.x is not None
    assert abs(result.x[0] - 0.5) < 1e-5
    assert abs(result.objective - np.sqrt(3.0)) < 1e-5


def test_dual_certificate_reports_timing_slack_price(tmp_path):
    liberty = tmp_path / "toy.lib"
    liberty.write_text(TOY_LIBERTY)
    artifact = build_local_gp_surrogate(
        _toy_payload(liberty, 1.5e-11),
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
    )

    result = solve_conic(artifact.problem, "clarabel", tol=1e-8)

    assert result.success, result.message
    assert result.x is not None
    assert result.dual is not None
    certificate = summarize_dual_certificate(artifact.problem, result.x, result.dual, top_count=3)
    assert certificate["dual_available"] is True
    assert certificate["positive_timing_price_count"] == 1
    top_path = certificate["top_timing_prices"][0]
    assert top_path["check_index"] == 0
    assert abs(top_path["budget_ps"] - 10.0) < 1e-9
    assert abs(top_path["usage_ps"] - 10.0) < 1e-5
    assert abs(top_path["price_leakage_units_per_ps"] - 0.09514336) < 1e-5
    top_candidate = certificate["top_candidate_timing_price_debts"][0]
    assert top_candidate["instance"] == "u1"
    assert abs(top_candidate["timing_price_debt_leakage_units"] - 1.902867) < 1e-4
