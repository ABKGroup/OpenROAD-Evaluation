from __future__ import annotations

import numpy as np
import pytest

from orfs.apply_dpl import (
    HOOK_SCHEMA,
    PlacementArrays,
    PlacementRecord,
    RowFragment,
    load_cell_name_set,
    select_placement_indices,
    format_tcl_number,
    location_dbu,
    require_integral_site,
    tcl_brace,
    row_fragment_for_cell,
    tcl_double_quote,
    write_placement_tcl,
)


def test_require_integral_site_accepts_tiny_float_noise():
    assert require_integral_site(12.0000001, label="x") == 12


def test_require_integral_site_rejects_fractional_site():
    with pytest.raises(ValueError, match="site-aligned"):
        require_integral_site(12.25, label="x")


def test_row_fragment_for_cell_uses_logical_row_and_containment():
    fragments = [
        RowFragment(index=0, name="ROW_0_a", x0_site=0, x1_site=10, y_dbu=1000, orient="R0"),
        RowFragment(index=0, name="ROW_0_b", x0_site=20, x1_site=40, y_dbu=1000, orient="R0"),
        RowFragment(index=1, name="ROW_1", x0_site=0, x1_site=40, y_dbu=2000, orient="MX"),
    ]

    chosen = row_fragment_for_cell(fragments, row_index=0, left_site=22, width_sites=4)

    assert chosen.name == "ROW_0_b"
    assert chosen.y_dbu == 1000
    assert chosen.orient == "R0"


def test_row_fragment_for_cell_rejects_gap_between_fragments():
    fragments = [
        RowFragment(index=0, name="ROW_0_a", x0_site=0, x1_site=10, y_dbu=1000, orient="R0"),
        RowFragment(index=0, name="ROW_0_b", x0_site=20, x1_site=40, y_dbu=1000, orient="R0"),
    ]

    with pytest.raises(ValueError, match="outside row"):
        row_fragment_for_cell(fragments, row_index=0, left_site=12, width_sites=3)


def test_location_dbu_uses_core_offset_and_site_width():
    manifest = {
        "core": {"x0": 20140, "y0": 22400, "x1": 0, "y1": 0},
        "site_width_dbu": 380,
    }

    assert location_dbu(manifest, left_site=5, row_y_dbu=36400) == (22040, 36400)


def test_tcl_double_quote_escapes_substitution_characters():
    assert tcl_double_quote('u[3]/$x"\\') == '"u\\[3\\]/\\$x\\"\\\\"'


def test_tcl_brace_escapes_closing_brace_and_backslash():
    assert tcl_brace(r"path\with}brace") == r"{path\\with\}brace}"


def test_format_tcl_number_strips_noise():
    assert format_tcl_number(11.0200000001) == "11.02"
    assert format_tcl_number(-0.0) == "0"


def test_select_placement_indices_can_filter_displacement_window():
    placements = PlacementArrays(
        cell_names=np.asarray(["u0", "u1", "u2", "u3"]),
        cell_left_site=np.asarray([0.0, 1.0, 2.0, 3.0]),
        cell_row=np.asarray([0, 0, 0, 0]),
        displacement_microns=np.asarray([0.1, 0.5, 1.2, np.nan]),
    )

    selection = select_placement_indices(
        placements,
        min_displacement_microns=0.2,
        max_displacement_microns=1.0,
    )

    assert selection.indices.tolist() == [1]
    assert selection.summary["mode"] == "filtered"
    assert selection.summary["input_count"] == 4
    assert selection.summary["selected_count"] == 1
    assert selection.summary["skipped_by_selection"] == 3
    assert selection.summary["selected_displacement"]["max_microns"] == 0.5


def test_select_placement_indices_caps_lowest_displacement_records():
    placements = PlacementArrays(
        cell_names=np.asarray(["u0", "u1", "u2", "u3"]),
        cell_left_site=np.asarray([0.0, 1.0, 2.0, 3.0]),
        cell_row=np.asarray([0, 0, 0, 0]),
        displacement_microns=np.asarray([0.4, 0.2, 0.8, 0.1]),
    )

    selection = select_placement_indices(placements, max_records=2)

    assert selection.indices.tolist() == [1, 3]
    assert selection.summary["pre_cap_selected_count"] == 4
    assert selection.summary["criteria"] == {"max_records": 2}


def test_load_cell_name_set_ignores_blank_lines_and_comments(tmp_path):
    path = tmp_path / "cells.txt"
    path.write_text("\n# critical endpoints\nu0\n  u1  \n\n")

    assert load_cell_name_set(path) == {"u0", "u1"}


def test_select_placement_indices_can_include_and_exclude_cell_names():
    placements = PlacementArrays(
        cell_names=np.asarray(["u0", "u1", "u2", "u3"]),
        cell_left_site=np.asarray([0.0, 1.0, 2.0, 3.0]),
        cell_row=np.asarray([0, 0, 0, 0]),
        displacement_microns=np.asarray([0.1, 0.5, 1.2, 0.2]),
    )

    selection = select_placement_indices(
        placements,
        include_cell_names={"u0", "u2", "missing"},
        exclude_cell_names={"u2"},
    )

    assert selection.indices.tolist() == [0]
    assert selection.summary["criteria"]["include_cell_list_count"] == 3
    assert selection.summary["criteria"]["include_cell_list_matched_count"] == 2
    assert selection.summary["criteria"]["exclude_cell_list_count"] == 1
    assert selection.summary["criteria"]["exclude_cell_list_matched_count"] == 1


def test_write_placement_tcl_emits_place_inst_commands(tmp_path):
    out = tmp_path / "hook.tcl"
    manifest = {"dbu_per_micron": 2000}
    records = [
        PlacementRecord(
            name="u[0]/inst",
            left_site=5,
            row_index=2,
            width_sites=3,
            x_dbu=22040,
            y_dbu=36400,
            orient="MX",
        )
    ]

    write_placement_tcl(out, records, manifest, set_orient=True, set_status=True)

    text = out.read_text()
    assert "PRE_DETAIL_PLACE_TCL" in text
    assert f"Schema: {HOOK_SCHEMA}" in text
    assert 'place_inst -name "u\\[0\\]/inst" -location "11.02 18.2" -orientation MX -status PLACED' in text
    assert "gpu_boyd_m1dpl_expected_count 1" in text
    assert "GPU_BOYD_M1DPL_HOOK_REPORT" in text
    assert "REPORTS_DIR" in text
    assert f"schema\t{HOOK_SCHEMA}" in text
    assert "expected_count\t1" in text
    assert "applied_count\t$::gpu_boyd_m1dpl_applied_count" in text
    assert "gpu_boyd_m1dpl_pre_detail_place_hook.rpt" in text


def test_write_placement_tcl_records_selection_metadata(tmp_path):
    out = tmp_path / "hook.tcl"
    manifest = {"dbu_per_micron": 2000}
    records = [
        PlacementRecord(
            name="u0",
            left_site=5,
            row_index=2,
            width_sites=3,
            x_dbu=22040,
            y_dbu=36400,
            orient="MX",
        )
    ]

    write_placement_tcl(
        out,
        records,
        manifest,
        set_orient=True,
        set_status=True,
        selection_summary={
            "mode": "filtered",
            "input_count": 4,
            "selected_count": 1,
            "criteria": {
                "max_displacement_microns": 0.5,
                "max_records": 1,
                "exclude_cell_list_path": "/tmp/critical.txt",
                "exclude_cell_list_count": 2,
                "exclude_cell_list_matched_count": 1,
            },
        },
    )

    text = out.read_text()
    assert "selection_mode\tfiltered" in text
    assert "selection_input_count\t4" in text
    assert "selection_selected_count\t1" in text
    assert "selection_max_displacement_microns\t0.5" in text
    assert "selection_max_records\t1" in text
    assert "selection_exclude_cell_list_path\t/tmp/critical.txt" in text
    assert "selection_exclude_cell_list_count\t2" in text
    assert "selection_exclude_cell_list_matched_count\t1" in text
