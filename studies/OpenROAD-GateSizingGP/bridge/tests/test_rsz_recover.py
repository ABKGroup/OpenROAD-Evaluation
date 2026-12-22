from __future__ import annotations

from solvers.lp import solve_lp
from solvers.rsz_recover import (
    CandidateFilterOptions,
    build_recover_problem,
    infer_cell_vt_class,
    resolve_min_setup_slack_margin,
    resolve_successor_net_delay_ratio_cap,
)


TOY_LIBERTY = """
library (toy) {
  time_unit : "1ns";
  capacitive_load_unit (1,ff);
  default_max_transition : 0.018;
  lu_table_template (Timing_2_2) {
    variable_1 : input_net_transition;
    variable_2 : total_output_net_capacitance;
    index_1 ("0.01, 0.04");
    index_2 ("1.0, 4.0");
  }
  cell (INV_X1) {
    area : 1.0;
    cell_leakage_power : 1.0;
    pin (A) { direction : input; capacitance : 1.0; }
    pin (Y) {
      direction : output;
      function : "!A";
      max_capacitance : 2.0;
      timing () {
        related_pin : "A";
        timing_sense : negative_unate;
        cell_rise(Timing_2_2) { values ("0.04, 0.04", "0.04, 0.04"); }
        cell_fall(Timing_2_2) { values ("0.05, 0.05", "0.05, 0.05"); }
        rise_transition(Timing_2_2) { values ("0.02, 0.02", "0.02, 0.02"); }
        fall_transition(Timing_2_2) { values ("0.03, 0.03", "0.03, 0.03"); }
      }
    }
  }
  cell (INV_X2) {
    area : 2.0;
    cell_leakage_power : 3.0;
    pin (A) { direction : input; capacitance : 2.0; }
    pin (Y) {
      direction : output;
      function : "!A";
      max_capacitance : 4.0;
      timing () {
        related_pin : "A";
        timing_sense : negative_unate;
        cell_rise(Timing_2_2) { values ("0.02, 0.02", "0.02, 0.02"); }
        cell_fall(Timing_2_2) { values ("0.025, 0.025", "0.025, 0.025"); }
        rise_transition(Timing_2_2) { values ("0.015, 0.015", "0.015, 0.015"); }
        fall_transition(Timing_2_2) { values ("0.02, 0.02", "0.02, 0.02"); }
      }
    }
  }
  cell (BUF_X1) {
    area : 1.0;
    cell_leakage_power : 0.5;
    pin (A) { direction : input; capacitance : 1.0; }
    pin (Y) {
      direction : output;
      function : "A";
      max_capacitance : 2.0;
      timing () {
        related_pin : "A";
        timing_sense : negative_unate;
        cell_rise(Timing_2_2) { values ("0.04, 0.04", "0.04, 0.04"); }
        cell_fall(Timing_2_2) { values ("0.05, 0.05", "0.05, 0.05"); }
        rise_transition(Timing_2_2) { values ("0.02, 0.02", "0.02, 0.02"); }
        fall_transition(Timing_2_2) { values ("0.03, 0.03", "0.03, 0.03"); }
      }
    }
  }
}
"""


def _payload(liberty_path, cell: str = "INV_X2", slack: float = 5.0e-11) -> dict:
    return {
        "design": {"design_name": "toy", "design_nickname": "toy"},
        "liberty_coverage": {"liberty_files": [str(liberty_path)]},
        "operating_points": {
            "points": [
                {
                    "check_index": 0,
                    "instance": "u1",
                    "cell": cell,
                    "from_pin": "A",
                    "to_pin": "Y",
                    "transition": "rise",
                    "input_slew": 1.0e-11,
                    "load_capacitance": 1.0e-15,
                    "slack": slack,
                }
            ]
        },
    }


def _two_arc_payload(liberty_path, slack: float = 8.0e-11) -> dict:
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
                    "slack": slack,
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
                    "slack": slack,
                },
            ]
        },
    }


def _two_arc_output_slew_payload(liberty_path, slack: float = 8.0e-11) -> dict:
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
                    "cell": "INV_X2",
                    "from_pin": "A",
                    "to_pin": "Y",
                    "transition": "rise",
                    "input_slew": 1.0e-11,
                    "load_capacitance": 1.0e-15,
                    "slack": slack,
                },
                {
                    "check_index": 0,
                    "path_key": "timing_paths",
                    "entry_index": 1,
                    "instance": "u1",
                    "cell": "BUF_X1",
                    "from_pin": "A",
                    "to_pin": "Y",
                    "transition": "rise",
                    "input_slew": 1.5e-11,
                    "load_capacitance": 1.0e-15,
                    "slack": slack,
                },
            ]
        },
    }


def _three_arc_output_slew_payload(liberty_path, slack: float = 8.0e-11) -> dict:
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
                    "cell": "INV_X2",
                    "from_pin": "A",
                    "to_pin": "Y",
                    "transition": "rise",
                    "input_slew": 1.0e-11,
                    "load_capacitance": 1.0e-15,
                    "slack": slack,
                },
                {
                    "check_index": 0,
                    "path_key": "timing_paths",
                    "entry_index": 1,
                    "instance": "u1",
                    "cell": "BUF_X1",
                    "from_pin": "A",
                    "to_pin": "Y",
                    "transition": "rise",
                    "input_slew": 1.5e-11,
                    "load_capacitance": 1.0e-15,
                    "slack": slack,
                },
                {
                    "check_index": 0,
                    "path_key": "timing_paths",
                    "entry_index": 2,
                    "instance": "u2",
                    "cell": "BUF_X1",
                    "from_pin": "A",
                    "to_pin": "Y",
                    "transition": "rise",
                    "input_slew": 1.5e-11,
                    "load_capacitance": 1.0e-15,
                    "slack": slack,
                },
            ]
        },
    }


def _three_arc_input_slew_payload(liberty_path, slack: float = 8.0e-11) -> dict:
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
                    "slack": slack,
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
                    "slack": slack,
                },
                {
                    "check_index": 0,
                    "path_key": "timing_paths",
                    "entry_index": 2,
                    "instance": "u2",
                    "cell": "BUF_X1",
                    "from_pin": "A",
                    "to_pin": "Y",
                    "transition": "rise",
                    "input_slew": 1.0e-11,
                    "load_capacitance": 1.0e-15,
                    "slack": slack,
                },
            ]
        },
    }


def _insert_before_library_end(base: str, extra_cells: str) -> str:
    prefix, suffix = base.rsplit("\n}", 1)
    return prefix + "\n" + extra_cells + "\n}" + suffix


def test_build_recover_problem_and_solve_lp(tmp_path):
    liberty = tmp_path / "toy.lib"
    liberty.write_text(TOY_LIBERTY)
    payload = _payload(liberty)

    lp, summary = build_recover_problem(payload, slack_guard_seconds=5.0e-12, delay_margin_factor=1.0)

    assert summary["counts"]["candidate_variable_count"] == 1
    assert summary["counts"]["candidate_instance_count"] == 1
    candidate = summary["candidates"][0]
    assert candidate["current_cell"] == "INV_X2"
    assert candidate["candidate_cell"] == "INV_X1"
    assert candidate["leakage_saving"] == 2.0
    assert abs(candidate["max_delta_ps"] - 20.0) < 1e-9
    assert abs(candidate["point_deltas_seconds"]["0::None:u1:A:Y"] * 1.0e12 - 20.0) < 1e-9
    assert abs(candidate["point_output_slew_deltas_seconds"]["0::None:u1:A:Y"] * 1.0e12 - 5.0) < 1e-9
    assert abs(summary["candidate_point_delta_ps"]["median"] - 20.0) < 1e-9
    assert abs(summary["candidate_point_output_slew_delta_ps"]["median"] - 5.0) < 1e-9

    result = solve_lp(lp, "scipy-highs", tol=1e-8)
    assert result.success
    assert result.x is not None
    assert result.x[0] > 0.999
    assert abs(result.objective + 2.0) < 1e-9


def test_recover_problem_can_calibrate_candidate_delay_with_observed_arc_delay(tmp_path):
    liberty = tmp_path / "toy.lib"
    liberty.write_text(TOY_LIBERTY)
    payload = _payload(liberty)
    payload["operating_points"]["points"][0]["arc_delay"] = 6.0e-11

    _, local_summary = build_recover_problem(
        payload,
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
    )
    _, calibrated_summary = build_recover_problem(
        payload,
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
        calibrate_candidate_delay_with_observed_arc_delay=True,
        observed_delay_ratio_cap=1.5,
    )

    local_candidate = local_summary["candidates"][0]
    calibrated_candidate = calibrated_summary["candidates"][0]
    point_key = "0::None:u1:A:Y"
    assert abs(local_candidate["max_delta_ps"] - 20.0) < 1e-9
    assert abs(calibrated_candidate["max_delta_ps"] - 30.0) < 1e-9
    assert abs(calibrated_candidate["point_deltas_seconds"][point_key] * 1.0e12 - 30.0) < 1e-9
    calibration = calibrated_summary["observed_delay_calibration"]
    assert calibration["enabled"] is True
    assert calibration["ratio_cap"] == 1.5
    assert calibration["candidate_point_count"] == 1
    assert calibration["capped_scale_count"] == 1
    assert abs(calibration["raw_delay_ratio"]["median"] - 3.0) < 1e-9
    assert abs(calibration["applied_delay_scale"]["median"] - 1.5) < 1e-9


def test_recover_problem_observed_delay_calibration_missing_arc_delay_keeps_default_delta(tmp_path):
    liberty = tmp_path / "toy.lib"
    liberty.write_text(TOY_LIBERTY)

    _, summary = build_recover_problem(
        _payload(liberty),
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
        calibrate_candidate_delay_with_observed_arc_delay=True,
    )

    candidate = summary["candidates"][0]
    assert abs(candidate["max_delta_ps"] - 20.0) < 1e-9
    calibration = summary["observed_delay_calibration"]
    assert calibration["enabled"] is True
    assert calibration["candidate_point_count"] == 1
    assert calibration["missing_observed_arc_delay_count"] == 1
    assert calibration["applied_delay_scale"]["count"] == 0


def test_recover_problem_can_calibrate_candidate_slew_with_observed_output_slew(tmp_path):
    liberty = tmp_path / "toy.lib"
    liberty.write_text(TOY_LIBERTY)
    payload = _payload(liberty)
    payload["operating_points"]["points"][0]["output_slew"] = 4.5e-11

    _, local_summary = build_recover_problem(
        payload,
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
    )
    _, calibrated_summary = build_recover_problem(
        payload,
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
        calibrate_candidate_slew_with_observed_output_slew=True,
        observed_slew_ratio_cap=1.5,
    )

    point_key = "0::None:u1:A:Y"
    local_candidate = local_summary["candidates"][0]
    calibrated_candidate = calibrated_summary["candidates"][0]
    assert abs(local_candidate["point_output_slew_deltas_seconds"][point_key] * 1.0e12 - 5.0) < 1e-9
    assert abs(calibrated_candidate["point_output_slew_deltas_seconds"][point_key] * 1.0e12 - 7.5) < 1e-9
    calibration = calibrated_summary["observed_slew_calibration"]
    assert calibration["enabled"] is True
    assert calibration["ratio_cap"] == 1.5
    assert calibration["candidate_point_count"] >= 1
    assert calibration["capped_scale_count"] >= 1
    assert abs(calibration["raw_slew_ratio"]["max"] - 3.0) < 1e-9
    assert abs(calibration["applied_slew_scale"]["max"] - 1.5) < 1e-9


def test_recover_problem_has_no_candidate_for_min_cell(tmp_path):
    liberty = tmp_path / "toy.lib"
    liberty.write_text(TOY_LIBERTY)
    payload = _payload(liberty, cell="INV_X1")

    _, summary = build_recover_problem(payload, slack_guard_seconds=5.0e-12, delay_margin_factor=1.0)

    assert summary["counts"]["candidate_variable_count"] == 0
    assert summary["counts"]["skipped_instances"]["no_lower_leakage_candidate"] == 1


def test_recover_problem_timing_constraint_blocks_tight_slack(tmp_path):
    liberty = tmp_path / "toy.lib"
    liberty.write_text(TOY_LIBERTY)
    payload = _payload(liberty, slack=4.0e-12)

    lp, summary = build_recover_problem(payload, slack_guard_seconds=5.0e-12, delay_margin_factor=1.0)

    assert summary["counts"]["candidate_variable_count"] == 1
    assert abs(summary["candidates"][0]["max_delta_ps"] - 20.0) < 1e-9
    result = solve_lp(lp, "scipy-highs", tol=1e-8)
    assert result.success
    assert result.x is not None
    assert result.x[0] < 1e-9
    assert abs(result.objective) < 1e-9


def test_recover_problem_can_filter_candidate_by_setup_slack_margin(tmp_path):
    liberty = tmp_path / "toy.lib"
    liberty.write_text(TOY_LIBERTY)
    payload = _payload(liberty, slack=4.0e-11)

    _, unfiltered_summary = build_recover_problem(
        payload,
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
    )
    _, filtered_summary = build_recover_problem(
        payload,
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
        filter_options=CandidateFilterOptions(min_setup_slack_margin_seconds=2.5e-11),
    )

    assert unfiltered_summary["counts"]["candidate_variable_count"] == 1
    assert abs(unfiltered_summary["candidates"][0]["max_delta_ps"] - 20.0) < 1e-9
    assert filtered_summary["counts"]["candidate_variable_count"] == 0
    assert filtered_summary["counts"]["skipped_candidates"]["setup_slack_margin"] == 1
    filter_options = filtered_summary["parameters"]["candidate_filter_options"]
    assert filter_options["min_setup_slack_margin_ps"] == 25.0


def test_setup_slack_margin_policy_uses_m3_conditional_margin(tmp_path):
    assert resolve_min_setup_slack_margin() == (None, None)
    assert resolve_min_setup_slack_margin(1.0e-11) == (1.0e-11, None)
    assert resolve_min_setup_slack_margin(
        policy="m3-conditioned-nonjpeg-25ps"
    ) == (25.0e-12, "m3-conditioned-nonjpeg-25ps")

    liberty = tmp_path / "toy.lib"
    liberty.write_text(TOY_LIBERTY)
    payload = _payload(liberty, slack=4.0e-11)

    _, summary = build_recover_problem(
        payload,
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
        filter_options=CandidateFilterOptions(
            min_setup_slack_margin_policy="m3-conditioned-nonjpeg-25ps"
        ),
    )

    assert summary["counts"]["candidate_variable_count"] == 0
    assert summary["counts"]["skipped_candidates"]["setup_slack_margin"] == 1
    filter_options = summary["parameters"]["candidate_filter_options"]
    assert filter_options["min_setup_slack_margin_ps"] == 25.0
    assert filter_options["min_setup_slack_margin_policy"] == "m3-conditioned-nonjpeg-25ps"


def test_recover_problem_records_liberty_max_transition_margin_deltas(tmp_path):
    liberty = tmp_path / "toy.lib"
    liberty.write_text(TOY_LIBERTY)
    payload = _payload(liberty)
    payload["operating_points"]["points"][0]["output_slew"] = 1.5e-11

    _, summary = build_recover_problem(payload, slack_guard_seconds=5.0e-12, delay_margin_factor=1.0)

    candidate = summary["candidates"][0]
    point_key = "0::None:u1:A:Y"
    assert abs(candidate["point_max_transition_margin_deltas_seconds"][point_key] * 1.0e12 - 5.0) < 1e-9
    assert abs(summary["point_max_transition_budget_ps"][point_key] - 3.0) < 1e-9
    assert abs(summary["candidate_point_max_transition_margin_delta_ps"]["median"] - 5.0) < 1e-9
    assert summary["max_transition_limits"]["positive_margin_delta_count"] == 1


def test_recover_problem_records_liberty_max_capacitance_margin_deltas(tmp_path):
    liberty = tmp_path / "toy.lib"
    liberty.write_text(TOY_LIBERTY)
    payload = _payload(liberty)
    payload["operating_points"]["points"][0]["load_capacitance"] = 3.0e-15

    _, summary = build_recover_problem(payload, slack_guard_seconds=5.0e-12, delay_margin_factor=1.0)

    candidate = summary["candidates"][0]
    point_key = "0::None:u1:A:Y"
    assert abs(candidate["point_max_capacitance_margin_deltas_farads"][point_key] * 1.0e15 - 2.0) < 1e-9
    assert abs(summary["point_max_capacitance_budget_ff"][point_key] - 1.0) < 1e-9
    assert abs(summary["candidate_point_max_capacitance_margin_delta_ff"]["median"] - 2.0) < 1e-9
    assert summary["max_capacitance_limits"]["positive_margin_delta_count"] == 1


def test_recover_problem_can_exclude_dont_use_candidates(tmp_path):
    liberty = tmp_path / "toy.lib"
    liberty.write_text(
        _insert_before_library_end(
            TOY_LIBERTY,
            """
  cell (INV_DONT_X1) {
    dont_use : true;
    area : 1.0;
    cell_leakage_power : 0.25;
    pin (A) { direction : input; capacitance : 1.0; }
    pin (Y) {
      direction : output;
      function : "!A";
      timing () {
        related_pin : "A";
        timing_sense : negative_unate;
        cell_rise(Timing_2_2) { values ("0.04, 0.04", "0.04, 0.04"); }
        cell_fall(Timing_2_2) { values ("0.05, 0.05", "0.05, 0.05"); }
        rise_transition(Timing_2_2) { values ("0.02, 0.02", "0.02, 0.02"); }
        fall_transition(Timing_2_2) { values ("0.03, 0.03", "0.03, 0.03"); }
      }
    }
  }
""",
        )
    )

    _, summary = build_recover_problem(
        _payload(liberty),
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
        filter_options=CandidateFilterOptions(respect_dont_use=True),
    )

    candidate_cells = {item["candidate_cell"] for item in summary["candidates"]}
    assert "INV_DONT_X1" not in candidate_cells
    assert summary["counts"]["skipped_candidates"]["candidate_dont_use"] == 1


def test_recover_problem_can_require_matching_footprint(tmp_path):
    liberty = tmp_path / "toy.lib"
    liberty.write_text(
        TOY_LIBERTY.replace("cell (INV_X1) {", "cell (INV_X1) {\n    cell_footprint : inv;").replace(
            "cell (INV_X2) {", "cell (INV_X2) {\n    cell_footprint : other_inv;"
        )
    )

    _, summary = build_recover_problem(
        _payload(liberty),
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
        filter_options=CandidateFilterOptions(require_same_footprint=True),
    )

    assert summary["counts"]["candidate_variable_count"] == 0
    assert summary["counts"]["skipped_candidates"]["footprint_mismatch"] == 1


def test_recover_problem_can_require_same_detected_vt_class(tmp_path):
    liberty = tmp_path / "toy.lib"
    liberty.write_text(
        TOY_LIBERTY.replace("INV_X1", "INVx1_ASAP7_75t_L").replace(
            "INV_X2", "INVx2_ASAP7_75t_R"
        )
    )

    _, summary = build_recover_problem(
        _payload(liberty, cell="INVx2_ASAP7_75t_R"),
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
        filter_options=CandidateFilterOptions(require_same_vt_class=True),
    )

    assert infer_cell_vt_class("INVx2_ASAP7_75t_R") == "RVT"
    assert infer_cell_vt_class("INVx1_ASAP7_75t_L") == "LVT"
    assert infer_cell_vt_class("INVx1_ASAP7_75t_SL") == "SLVT"
    assert summary["counts"]["candidate_variable_count"] == 0
    assert summary["counts"]["skipped_candidates"]["vt_class_mismatch"] == 1


def test_recover_problem_can_require_known_vt_class(tmp_path):
    liberty = tmp_path / "toy.lib"
    liberty.write_text(TOY_LIBERTY)

    _, summary = build_recover_problem(
        _payload(liberty),
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
        filter_options=CandidateFilterOptions(require_known_vt_class=True),
    )

    assert infer_cell_vt_class("INV_X2") is None
    assert summary["counts"]["candidate_variable_count"] == 0
    assert summary["counts"]["skipped_candidates"]["missing_vt_class"] == 1


def test_recover_problem_can_reject_input_cap_increase(tmp_path):
    liberty = tmp_path / "toy.lib"
    liberty.write_text(TOY_LIBERTY.replace("cell (INV_X1) {", "cell (INV_X1) {").replace("pin (A) { direction : input; capacitance : 1.0; }", "pin (A) { direction : input; capacitance : 3.0; }", 1))

    _, summary = build_recover_problem(
        _payload(liberty),
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
        filter_options=CandidateFilterOptions(max_input_cap_ratio=1.0),
    )

    assert summary["counts"]["candidate_variable_count"] == 0
    assert summary["counts"]["skipped_candidates"]["input_cap_increase"] == 1


def test_recover_problem_can_charge_one_hop_input_cap_load_delta(tmp_path):
    liberty = tmp_path / "toy.lib"
    text = TOY_LIBERTY.replace(
        "pin (A) { direction : input; capacitance : 1.0; }",
        "pin (A) { direction : input; capacitance : 3.0; }",
        1,
    )
    old_rise = 'cell_rise(Timing_2_2) { values ("0.04, 0.04", "0.04, 0.04"); }'
    prefix, suffix = text.rsplit(old_rise, 1)
    liberty.write_text(prefix + 'cell_rise(Timing_2_2) { values ("0.02, 0.05", "0.02, 0.05"); }' + suffix)

    _, local_summary = build_recover_problem(
        _two_arc_payload(liberty),
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
    )
    _, propagated_summary = build_recover_problem(
        _two_arc_payload(liberty),
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
        include_input_cap_load_deltas=True,
    )

    local_u1 = next(item for item in local_summary["candidates"] if item["instance"] == "u1")
    propagated_u1 = next(item for item in propagated_summary["candidates"] if item["instance"] == "u1")
    assert abs(local_u1["max_delta_ps"] - 20.0) < 1e-9
    assert abs(propagated_u1["self_path_deltas_seconds"]["0"] * 1.0e12 - 20.0) < 1e-9
    assert abs(propagated_u1["input_cap_load_deltas_seconds"]["0"] * 1.0e12 - 10.0) < 1e-9
    assert abs(propagated_u1["max_delta_ps"] - 30.0) < 1e-9
    assert propagated_summary["input_cap_propagation"]["positive_delta_count"] >= 1


def test_recover_problem_can_charge_input_slew_load_delta(tmp_path):
    liberty = tmp_path / "toy.lib"
    text = TOY_LIBERTY.replace(
        "pin (A) { direction : input; capacitance : 1.0; }",
        "pin (A) { direction : input; capacitance : 3.0; }",
        1,
    )
    old_rise = 'cell_rise(Timing_2_2) { values ("0.04, 0.04", "0.04, 0.04"); }'
    text = text.replace(old_rise, 'cell_rise(Timing_2_2) { values ("0.04, 0.04", "0.07, 0.07"); }', 1)
    old_transition = 'rise_transition(Timing_2_2) { values ("0.02, 0.02", "0.02, 0.02"); }'
    prefix, suffix = text.rsplit(old_transition, 1)
    liberty.write_text(
        prefix + 'rise_transition(Timing_2_2) { values ("0.01, 0.04", "0.01, 0.04"); }' + suffix
    )

    _, local_summary = build_recover_problem(
        _two_arc_payload(liberty),
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
    )
    _, propagated_summary = build_recover_problem(
        _two_arc_payload(liberty),
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
        include_input_slew_load_deltas=True,
    )

    local_u1 = next(item for item in local_summary["candidates"] if item["instance"] == "u1")
    propagated_u1 = next(item for item in propagated_summary["candidates"] if item["instance"] == "u1")
    assert abs(local_u1["max_delta_ps"] - 20.0) < 1e-9
    assert abs(propagated_u1["self_path_deltas_seconds"]["0"] * 1.0e12 - 20.0) < 1e-9
    assert abs(propagated_u1["input_slew_load_deltas_seconds"]["0"] * 1.0e12 - 10.0) < 1e-9
    assert abs(propagated_u1["max_delta_ps"] - 30.0) < 1e-9
    propagation = propagated_summary["input_slew_propagation"]
    assert propagation["positive_predecessor_slew_delta_count"] >= 1
    assert propagation["positive_own_delay_delta_count"] >= 1
    assert abs(propagation["predecessor_slew_delta_ps"]["max"] - 10.0) < 1e-9


def test_recover_problem_can_charge_bounded_input_slew_successor_delta(tmp_path):
    liberty = tmp_path / "toy.lib"
    text = TOY_LIBERTY.replace(
        "pin (A) { direction : input; capacitance : 1.0; }",
        "pin (A) { direction : input; capacitance : 3.0; }",
        1,
    )
    old_rise = 'cell_rise(Timing_2_2) { values ("0.04, 0.04", "0.04, 0.04"); }'
    text = text.replace(old_rise, 'cell_rise(Timing_2_2) { values ("0.04, 0.04", "0.07, 0.07"); }', 1)
    prefix, suffix = text.rsplit(old_rise, 1)
    text = prefix + 'cell_rise(Timing_2_2) { values ("0.04, 0.04", "0.07, 0.07"); }' + suffix
    old_transition = 'rise_transition(Timing_2_2) { values ("0.02, 0.02", "0.02, 0.02"); }'
    text = text.replace(old_transition, 'rise_transition(Timing_2_2) { values ("0.02, 0.02", "0.05, 0.05"); }', 1)
    prefix, suffix = text.rsplit(old_transition, 1)
    liberty.write_text(
        prefix + 'rise_transition(Timing_2_2) { values ("0.01, 0.04", "0.01, 0.04"); }' + suffix
    )

    _, depth1_summary = build_recover_problem(
        _three_arc_input_slew_payload(liberty),
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
        include_input_slew_load_deltas=True,
    )
    _, depth2_summary = build_recover_problem(
        _three_arc_input_slew_payload(liberty),
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
        include_input_slew_load_deltas=True,
        input_slew_propagation_depth=2,
    )

    depth1_u1 = next(item for item in depth1_summary["candidates"] if item["instance"] == "u1")
    depth2_u1 = next(item for item in depth2_summary["candidates"] if item["instance"] == "u1")
    assert abs(depth1_u1["input_slew_load_deltas_seconds"]["0"] * 1.0e12 - 10.0) < 1e-9
    assert abs(depth1_u1["max_delta_ps"] - 30.0) < 1e-9
    assert abs(depth2_u1["input_slew_load_deltas_seconds"]["0"] * 1.0e12 - 20.0) < 1e-9
    assert abs(depth2_u1["max_delta_ps"] - 40.0) < 1e-9
    depth2_point_deltas = depth2_u1["point_deltas_seconds"]
    assert abs(depth2_point_deltas["0:timing_paths:1:u1:A:Y"] * 1.0e12 - 30.0) < 1e-9
    assert abs(depth2_point_deltas["0:timing_paths:2:u2:A:Y"] * 1.0e12 - 10.0) < 1e-9
    propagation = depth2_summary["input_slew_propagation"]
    assert propagation["max_depth"] == 2
    assert propagation["positive_candidate_output_slew_delta_count"] >= 1
    assert propagation["positive_successor_delta_count"] >= 1
    assert propagation["applied_depth"]["max"] == 2.0


def test_recover_problem_can_charge_one_hop_output_slew_load_delta(tmp_path):
    liberty = tmp_path / "toy.lib"
    old_rise = 'cell_rise(Timing_2_2) { values ("0.04, 0.04", "0.04, 0.04"); }'
    prefix, suffix = TOY_LIBERTY.rsplit(old_rise, 1)
    liberty.write_text(prefix + 'cell_rise(Timing_2_2) { values ("0.02, 0.02", "0.05, 0.05"); }' + suffix)

    _, local_summary = build_recover_problem(
        _two_arc_output_slew_payload(liberty),
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
    )
    _, propagated_summary = build_recover_problem(
        _two_arc_output_slew_payload(liberty),
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
        include_output_slew_load_deltas=True,
    )

    local_u0 = next(item for item in local_summary["candidates"] if item["instance"] == "u0")
    propagated_u0 = next(item for item in propagated_summary["candidates"] if item["instance"] == "u0")
    assert abs(local_u0["max_delta_ps"] - 20.0) < 1e-9
    assert abs(propagated_u0["self_path_deltas_seconds"]["0"] * 1.0e12 - 20.0) < 1e-9
    assert abs(propagated_u0["output_slew_load_deltas_seconds"]["0"] * 1.0e12 - 5.0) < 1e-9
    assert abs(propagated_u0["max_delta_ps"] - 25.0) < 1e-9
    assert propagated_summary["output_slew_propagation"]["positive_slew_delta_count"] >= 1
    assert propagated_summary["output_slew_propagation"]["positive_delta_count"] >= 1


def test_recover_problem_can_charge_successor_net_delay_delta(tmp_path):
    liberty = tmp_path / "toy.lib"
    liberty.write_text(TOY_LIBERTY)
    payload = _two_arc_output_slew_payload(liberty)
    payload["operating_points"]["points"][0]["output_slew"] = 1.0e-11
    payload["operating_points"]["points"][0]["successor_net_delay"] = 2.0e-12

    _, summary = build_recover_problem(
        payload,
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
        include_successor_net_delay_deltas=True,
    )

    candidate = next(item for item in summary["candidates"] if item["instance"] == "u0")
    assert abs(candidate["successor_net_delay_deltas_seconds"]["0"] * 1.0e12 - 1.0) < 1e-9
    assert abs(candidate["point_deltas_seconds"]["0:timing_paths:1:u1:A:Y"] * 1.0e12 - 1.0) < 1e-9
    assert abs(candidate["max_delta_ps"] - 21.0) < 1e-9
    assert abs(summary["candidate_successor_net_delay_delta_ps"]["max"] - 1.0) < 1e-9
    propagation = summary["successor_net_delay_propagation"]
    assert propagation["enabled"] is True
    assert propagation["positive_slew_delta_count"] >= 1
    assert propagation["positive_delta_count"] >= 1
    assert abs(propagation["net_delay_ratio"]["max"] - 0.2) < 1e-9


def test_successor_net_delay_ratio_cap_policy_uses_m3_guard_band(tmp_path):
    assert resolve_successor_net_delay_ratio_cap()[0] == 1.0
    assert resolve_successor_net_delay_ratio_cap(0.25)[0] == 0.25
    assert resolve_successor_net_delay_ratio_cap(
        policy="m3-medium-large-clarabel-clean"
    ) == (0.1, "m3-medium-large-clarabel-clean")

    liberty = tmp_path / "toy.lib"
    liberty.write_text(TOY_LIBERTY)
    payload = _two_arc_output_slew_payload(liberty)
    payload["operating_points"]["points"][0]["output_slew"] = 1.0e-11
    payload["operating_points"]["points"][0]["successor_net_delay"] = 2.0e-12

    _, summary = build_recover_problem(
        payload,
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
        include_successor_net_delay_deltas=True,
        successor_net_delay_ratio_cap_policy="m3-medium-large-clarabel-clean",
    )

    candidate = next(item for item in summary["candidates"] if item["instance"] == "u0")
    assert abs(candidate["successor_net_delay_deltas_seconds"]["0"] * 1.0e12 - 0.5) < 1e-9
    assert summary["parameters"]["successor_net_delay_ratio_cap"] == 0.1
    assert (
        summary["parameters"]["successor_net_delay_ratio_cap_policy"]
        == "m3-medium-large-clarabel-clean"
    )
    propagation = summary["successor_net_delay_propagation"]
    assert propagation["ratio_cap"] == 0.1
    assert propagation["capped_ratio_count"] >= 1


def test_recover_problem_can_charge_bounded_multihop_successor_net_delay_delta(tmp_path):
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
    payload = _three_arc_output_slew_payload(liberty)
    payload["operating_points"]["points"][0]["output_slew"] = 1.0e-11
    payload["operating_points"]["points"][0]["successor_net_delay"] = 2.0e-12
    payload["operating_points"]["points"][1]["output_slew"] = 1.0e-11
    payload["operating_points"]["points"][1]["successor_net_delay"] = 4.0e-12

    _, depth1_summary = build_recover_problem(
        payload,
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
        include_successor_net_delay_deltas=True,
    )
    _, depth2_summary = build_recover_problem(
        payload,
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
        include_successor_net_delay_deltas=True,
        successor_net_delay_propagation_depth=2,
    )

    depth1_u0 = next(item for item in depth1_summary["candidates"] if item["instance"] == "u0")
    depth2_u0 = next(item for item in depth2_summary["candidates"] if item["instance"] == "u0")
    assert abs(depth1_u0["successor_net_delay_deltas_seconds"]["0"] * 1.0e12 - 1.0) < 1e-9
    assert abs(depth1_u0["max_delta_ps"] - 21.0) < 1e-9
    assert abs(depth2_u0["successor_net_delay_deltas_seconds"]["0"] * 1.0e12 - 3.0) < 1e-9
    assert abs(depth2_u0["max_delta_ps"] - 23.0) < 1e-9
    depth2_point_deltas = depth2_u0["point_deltas_seconds"]
    assert abs(depth2_point_deltas["0:timing_paths:0:u0:A:Y"] * 1.0e12 - 20.0) < 1e-9
    assert abs(depth2_point_deltas["0:timing_paths:1:u1:A:Y"] * 1.0e12 - 1.0) < 1e-9
    assert abs(depth2_point_deltas["0:timing_paths:2:u2:A:Y"] * 1.0e12 - 2.0) < 1e-9
    propagation = depth2_summary["successor_net_delay_propagation"]
    assert propagation["max_depth"] == 2
    assert propagation["positive_delta_count"] >= 2
    assert propagation["positive_propagated_slew_delta_count"] >= 1
    assert propagation["applied_depth"]["max"] == 2.0


def test_recover_problem_can_charge_bounded_multihop_output_slew_load_delta(tmp_path):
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

    _, depth1_summary = build_recover_problem(
        _three_arc_output_slew_payload(liberty),
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
        include_output_slew_load_deltas=True,
    )
    _, depth2_summary = build_recover_problem(
        _three_arc_output_slew_payload(liberty),
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
        include_output_slew_load_deltas=True,
        output_slew_propagation_depth=2,
    )

    depth1_u0 = next(item for item in depth1_summary["candidates"] if item["instance"] == "u0")
    depth2_u0 = next(item for item in depth2_summary["candidates"] if item["instance"] == "u0")
    assert abs(depth1_u0["output_slew_load_deltas_seconds"]["0"] * 1.0e12 - 5.0) < 1e-9
    assert abs(depth1_u0["max_delta_ps"] - 25.0) < 1e-9
    assert abs(depth2_u0["output_slew_load_deltas_seconds"]["0"] * 1.0e12 - 10.0) < 1e-9
    assert abs(depth2_u0["max_delta_ps"] - 30.0) < 1e-9
    depth2_point_deltas = depth2_u0["point_deltas_seconds"]
    assert abs(depth2_point_deltas["0:timing_paths:0:u0:A:Y"] * 1.0e12 - 20.0) < 1e-9
    assert abs(depth2_point_deltas["0:timing_paths:1:u1:A:Y"] * 1.0e12 - 5.0) < 1e-9
    assert abs(depth2_point_deltas["0:timing_paths:2:u2:A:Y"] * 1.0e12 - 5.0) < 1e-9
    propagation = depth2_summary["output_slew_propagation"]
    assert propagation["max_depth"] == 2
    assert propagation["positive_delta_count"] >= 2
    assert propagation["positive_propagated_slew_delta_count"] >= 1
    assert propagation["applied_depth"]["max"] == 2.0


def test_recover_problem_calibrates_multihop_propagated_output_slew_delta(tmp_path):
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
    payload = _three_arc_output_slew_payload(liberty)
    payload["operating_points"]["points"][1]["output_slew"] = 5.0e-11

    _, local_summary = build_recover_problem(
        payload,
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
        include_output_slew_load_deltas=True,
        output_slew_propagation_depth=2,
    )
    _, calibrated_summary = build_recover_problem(
        payload,
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
        include_output_slew_load_deltas=True,
        output_slew_propagation_depth=2,
        calibrate_candidate_slew_with_observed_output_slew=True,
        observed_slew_ratio_cap=1.5,
    )

    local_u0 = next(item for item in local_summary["candidates"] if item["instance"] == "u0")
    calibrated_u0 = next(item for item in calibrated_summary["candidates"] if item["instance"] == "u0")
    assert abs(local_u0["output_slew_load_deltas_seconds"]["0"] * 1.0e12 - 10.0) < 1e-9
    assert abs(calibrated_u0["output_slew_load_deltas_seconds"]["0"] * 1.0e12 - 12.5) < 1e-9
    assert abs(calibrated_u0["point_deltas_seconds"]["0:timing_paths:2:u2:A:Y"] * 1.0e12 - 7.5) < 1e-9
    calibration = calibrated_summary["observed_slew_calibration"]
    assert calibration["enabled"] is True
    assert calibration["applied_scale_above_unity_count"] >= 1
    assert abs(calibration["raw_slew_ratio"]["max"] - 2.0) < 1e-9
    assert abs(calibration["applied_slew_scale"]["max"] - 1.5) < 1e-9


def test_recover_problem_can_require_openroad_master_compatibility(tmp_path):
    liberty = tmp_path / "toy.lib"
    liberty.write_text(TOY_LIBERTY)
    payload = _payload(liberty)
    payload["openroad_cell_masters"] = {
        "cells": {
            "INV_X2": {"site_name": "FreePDK45_38x28_10R_NP_162NW_34O", "width_dbu": 200, "height_dbu": 100, "is_core": True},
            "INV_X1": {"site_name": "FreePDK45_38x28_10R_NP_162NW_34O", "width_dbu": 300, "height_dbu": 100, "is_core": True},
        }
    }

    _, summary = build_recover_problem(
        payload,
        slack_guard_seconds=5.0e-12,
        delay_margin_factor=1.0,
        filter_options=CandidateFilterOptions(require_openroad_master_compatibility=True),
    )

    assert summary["counts"]["candidate_variable_count"] == 0
    assert summary["counts"]["skipped_candidates"]["wider_candidate"] == 1
