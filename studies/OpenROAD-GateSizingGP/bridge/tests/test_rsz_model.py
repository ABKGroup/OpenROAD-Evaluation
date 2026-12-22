from __future__ import annotations

from solvers.rsz_model import analyze_operating_points


TOY_LIBERTY = """
library (toy) {
  time_unit : "1ns";
  capacitive_load_unit (1,ff);
  lu_table_template (Timing_2_2) {
    variable_1 : input_net_transition;
    variable_2 : total_output_net_capacitance;
    index_1 ("0.01, 0.04");
    index_2 ("1.0, 4.0");
  }
  cell (INV_X1) {
    area : 1.0;
    pin (A) {
      direction : input;
      capacitance : 1.0;
    }
    pin (Y) {
      direction : output;
      timing () {
        related_pin : "A";
        cell_rise(Timing_2_2) {
          values ("0.02, 0.04", "0.08, 0.16");
        }
        cell_fall(Timing_2_2) {
          values ("0.05, 0.10", "0.20, 0.40");
        }
        rise_transition(Timing_2_2) {
          values ("0.03, 0.06", "0.12, 0.24");
        }
        fall_transition(Timing_2_2) {
          values ("0.07, 0.14", "0.28, 0.56");
        }
      }
    }
  }
}
"""


def test_analyze_operating_points_best_transition_and_local_fit(tmp_path):
    liberty = tmp_path / "toy.lib"
    liberty.write_text(TOY_LIBERTY)
    payload = {
        "design": {"design_name": "toy"},
        "liberty_coverage": {"liberty_files": [str(liberty)]},
        "operating_points": {
            "points": [
                {
                    "check_index": 0,
                    "instance": "u1",
                    "cell": "INV_X1",
                    "from_pin": "A",
                    "to_pin": "Y",
                    "input_slew": 1.0e-11,
                    "load_capacitance": 1.0e-15,
                    "arc_delay": 2.0e-11,
                    "output_slew": 3.0e-11,
                }
            ]
        },
    }

    result = analyze_operating_points(payload)

    assert result["counts"]["operating_point_count"] == 1
    assert result["counts"]["delay_point_count"] == 1
    assert result["delay_vs_sta_best_transition"]["relative_error"]["median"] < 1e-12
    assert result["delay_vs_sta_transition_envelope"]["relative_error"]["median"] < 1e-12
    assert result["output_slew_vs_sta_best_transition"]["relative_error"]["median"] < 1e-12
    assert result["delay_local_log_affine_vs_liberty_interpolation"]["relative_error"]["median"] < 1e-12
    assert result["same_cell_path_delay_replay"]["interpolated_relative_error"]["median"] < 1e-12


def test_analyze_operating_points_uses_declared_transition(tmp_path):
    liberty = tmp_path / "toy.lib"
    liberty.write_text(TOY_LIBERTY)
    payload = {
        "design": {"design_name": "toy"},
        "liberty_coverage": {"liberty_files": [str(liberty)]},
        "operating_points": {
            "points": [
                {
                    "check_index": 0,
                    "instance": "u1",
                    "cell": "INV_X1",
                    "from_pin": "A",
                    "to_pin": "Y",
                    "transition": "fall",
                    "input_slew": 1.0e-11,
                    "load_capacitance": 1.0e-15,
                    "arc_delay": 5.0e-11,
                    "output_slew": 7.0e-11,
                }
            ]
        },
    }

    result = analyze_operating_points(payload, include_records=True)

    assert result["transition_mode"] == "exact"
    assert result["counts"]["transition_aware_point_count"] == 1
    assert result["delay_vs_sta_best_transition"]["relative_error"]["median"] < 1e-12
    assert result["output_slew_vs_sta_best_transition"]["relative_error"]["median"] < 1e-12
    record = result["point_records"][0]
    assert [pred["table_id"] for pred in record["delay_predictions"]] == ["toy/INV_X1/A->Y/cell_fall"]
    assert [pred["table_id"] for pred in record["slew_predictions"]] == ["toy/INV_X1/A->Y/fall_transition"]
