from __future__ import annotations

import gzip

import numpy as np

from solvers.liberty import (
    extract_cell_summaries,
    extract_library_units,
    extract_nldm_tables,
    fit_log_affine,
    interpolate_table,
    local_log_affine_leave_one_out,
    local_log_affine_predict,
    parse_liberty_file,
    parse_liberty_text,
    summarize_fit_errors,
    summarize_liberty_path,
    summarize_local_fit_errors,
)


SAMPLE_LIBERTY = """
library (toy) {
  time_unit : "1ns";
  capacitive_load_unit (1,ff);
  default_max_transition : 0.2;
  lu_table_template (Timing_2_2) {
    variable_1 : input_net_transition;
    variable_2 : total_output_net_capacitance;
    index_1 ("0.01, 0.04");
    index_2 ("1.0, 4.0");
  }
  cell (INV_X1) {
    area : 1.25;
    cell_leakage_power : 0.003;
    pin (A) {
      direction : input;
      capacitance : 0.5;
    }
    pin (Y) {
      direction : output;
      max_capacitance : 3.5;
      timing () {
        related_pin : "A";
        timing_sense : negative_unate;
        cell_rise(Timing_2_2) {
          values ("0.02, 0.04", "0.08, 0.16");
        }
        fall_transition(Timing_2_2) {
          index_1 ("0.01, 0.04");
          index_2 ("1.0, 4.0");
          values ("0.03, 0.06", \
                  "0.12, 0.24");
        }
      }
    }
  }
}
"""


def test_parse_liberty_cell_and_pin_summary():
    root = parse_liberty_text(SAMPLE_LIBERTY)
    cells = extract_cell_summaries(root)

    assert len(cells) == 1
    assert cells[0].name == "INV_X1"
    assert cells[0].area == 1.25
    assert cells[0].leakage_power == 0.003
    assert cells[0].pin_capacitance == {"A": 0.5}
    assert cells[0].pin_max_transition == {"A": 0.2, "Y": 0.2}
    assert cells[0].pin_max_capacitance == {"Y": 3.5}


def test_parse_library_units():
    units = extract_library_units(parse_liberty_text(SAMPLE_LIBERTY))["toy"]

    assert units.time_unit_seconds == 1e-9
    assert units.capacitance_unit_farads == 1e-15


def test_parse_gzipped_liberty(tmp_path):
    path = tmp_path / "toy.lib.gz"
    with gzip.open(path, "wt") as file:
        file.write(SAMPLE_LIBERTY)

    cells = extract_cell_summaries(parse_liberty_file(path))
    assert cells[0].name == "INV_X1"


def test_parse_attribute_missing_semicolon_before_group():
    text = SAMPLE_LIBERTY.replace("area : 1.25;", "area : 1.25")
    root = parse_liberty_text(text)

    cells = extract_cell_summaries(root)
    tables = extract_nldm_tables(root)
    assert cells[0].area == 1.25
    assert len(tables) == 2


def test_extract_nldm_tables_uses_template_and_local_indexes():
    root = parse_liberty_text(SAMPLE_LIBERTY)
    tables = extract_nldm_tables(root)

    assert [table.table_kind for table in tables] == ["cell_rise", "fall_transition"]
    assert tables[0].library == "toy"
    assert tables[0].cell == "INV_X1"
    assert tables[0].pin == "Y"
    assert tables[0].related_pin == "A"
    assert tables[0].axis_1_variable == "input_net_transition"
    np.testing.assert_allclose(tables[0].index_1, [0.01, 0.04])
    np.testing.assert_allclose(tables[0].index_2, [1.0, 4.0])
    np.testing.assert_allclose(tables[0].values, [[0.02, 0.04], [0.08, 0.16]])


def test_fit_log_affine_exact_monomial_table():
    table = extract_nldm_tables(parse_liberty_text(SAMPLE_LIBERTY))[0]
    fit = fit_log_affine(table)

    assert fit.samples == 4
    assert fit.max_relative_error < 1e-12
    assert fit.p95_relative_error < 1e-12

    x1 = np.asarray([0.02])
    x2 = np.asarray([4.0])
    np.testing.assert_allclose(fit.predict(x1, x2), [0.08], rtol=1e-12)


def test_interpolate_table_bilinear():
    table = extract_nldm_tables(parse_liberty_text(SAMPLE_LIBERTY))[0]

    np.testing.assert_allclose(interpolate_table(table, 0.025, 2.5), 0.075, rtol=1e-12)


def test_local_log_affine_predict_exact_monomial_table():
    table = extract_nldm_tables(parse_liberty_text(SAMPLE_LIBERTY))[0]
    pred = local_log_affine_predict(table, 0.02, 4.0)

    assert pred.samples == 4
    np.testing.assert_allclose(pred.value, 0.08, rtol=1e-12)


def test_summarize_fit_errors():
    tables = extract_nldm_tables(parse_liberty_text(SAMPLE_LIBERTY))
    summary = summarize_fit_errors(fit_log_affine(table) for table in tables)

    assert summary["table_count"] == 2
    assert summary["max_relative_error_max"] < 1e-12


def test_local_leave_one_out_exact_monomial_table():
    table = extract_nldm_tables(parse_liberty_text(SAMPLE_LIBERTY))[0]
    summary = local_log_affine_leave_one_out(table)

    assert summary.radius == 1
    assert summary.evaluated_points == 4
    assert summary.skipped_points == 0
    assert summary.max_relative_error < 1e-12


def test_summarize_local_fit_errors():
    tables = extract_nldm_tables(parse_liberty_text(SAMPLE_LIBERTY))
    summary = summarize_local_fit_errors(local_log_affine_leave_one_out(table) for table in tables)

    assert summary["table_count"] == 2
    assert summary["evaluated_points"] == 8
    assert summary["max_relative_error_max"] < 1e-12


def test_summarize_liberty_path(tmp_path):
    path = tmp_path / "toy.lib"
    path.write_text(SAMPLE_LIBERTY)

    summary = summarize_liberty_path(path)
    assert summary["cell_count"] == 1
    assert summary["timing_table_count"] == 2
    assert summary["fit_table_count"] == 2
    assert summary["local_fit_summary"]["evaluated_points"] == 8
