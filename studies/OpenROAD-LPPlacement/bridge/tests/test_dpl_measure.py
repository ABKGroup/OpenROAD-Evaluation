from __future__ import annotations

import json

import numpy as np

from orfs.measure_dpl import clump_segment, main


def test_measure_dpl_rounds_and_compares(tmp_path):
    maps_path = tmp_path / "maps.npz"
    np.savez_compressed(
        maps_path,
        schema=np.asarray("gpu-boyd.dpl.transport.v0"),
        cell_names=np.asarray(["u0", "u1"]),
        cell_masters=np.asarray(["A", "B"]),
        cell_x_site=np.asarray([0.0, 2.0]),
        cell_y_row=np.asarray([0.0, 0.0]),
        cell_width_sites=np.asarray([2, 1], dtype=np.int64),
        cell_effective_width_sites=np.asarray([2, 1], dtype=np.int64),
        cell_regions=np.asarray(["", ""]),
        segment_row=np.asarray([0], dtype=np.int64),
        segment_x0_site=np.asarray([0], dtype=np.int64),
        segment_x1_site=np.asarray([3], dtype=np.int64),
        segment_capacity_sites=np.asarray([3], dtype=np.int64),
        segment_regions=np.asarray([""]),
        var_cell=np.asarray([0, 1], dtype=np.int64),
        var_segment=np.asarray([0, 0], dtype=np.int64),
        var_cost=np.asarray([0.0, 0.0]),
        var_nearest_x_site=np.asarray([0.0, 2.0]),
        var_dx_sites=np.asarray([0.0, 0.0]),
        var_dy_rows=np.asarray([0.0, 0.0]),
    )
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "site_width_dbu": 100,
                "row_height_dbu": 500,
                "dbu_per_micron": 1000,
                "padding": {"left_sites": 0, "right_sites": 0},
                "max_displacement": {"x_sites": 500, "y_rows": 100},
            }
        )
    )
    solution_path = tmp_path / "solution.npz"
    np.savez_compressed(
        solution_path,
        schema=np.asarray("gpu-boyd.lp.solution.v1"),
        x=np.asarray([2.0, 1.0]),
        metadata_json=np.asarray(json.dumps({"backend": "test", "success": True})),
    )
    log_path = tmp_path / "3_5_place_dp.log"
    log_path.write_text(
        "\n".join(
            [
                "Total cells:                       2",
                "Diamond Move Failure:              0",
                "Total Placement Failures:          0",
                "total displacement          1.0 u",
                "average displacement        0.5 u",
                "max displacement            1.0 u",
            ]
        )
    )
    out = tmp_path / "measure.json"

    assert main(
        [
            "--maps",
            str(maps_path),
            "--manifest",
            str(manifest_path),
            "--solution",
            str(solution_path),
            "--heuristic-log",
            str(log_path),
            "--out",
            str(out),
        ]
    ) == 0
    data = json.loads(out.read_text())
    assert data["counts"]["assigned_cells"] == 2
    assert data["counts"]["unassigned_cells"] == 0
    assert data["assignment"]["clump_order"] == "target_left"
    assert data["displacement"]["total_microns"] == 0.0
    assert data["comparison"]["total_displacement_delta_microns"] == -1.0


def test_clump_segment_can_order_by_target_center():
    targets = np.asarray([0.0, 2.0])
    widths = np.asarray([8, 1], dtype=np.int64)

    left_positions, left_ok = clump_segment([0, 1], targets, widths, 0, 9)
    center_positions, center_ok = clump_segment([0, 1], targets, widths, 0, 9, clump_order="target_center")

    assert left_ok
    assert center_ok
    assert left_positions == {0: 0, 1: 8}
    assert center_positions == {1: 0, 0: 1}


def test_measure_dpl_rounds_with_local_capacity_rows(tmp_path):
    maps_path = tmp_path / "local_cap_maps.npz"
    np.savez_compressed(
        maps_path,
        schema=np.asarray("gpu-boyd.dpl.transport.v0"),
        cell_names=np.asarray(["wide"]),
        cell_masters=np.asarray(["A"]),
        cell_x_site=np.asarray([0.0]),
        cell_y_row=np.asarray([0.0]),
        cell_width_sites=np.asarray([4], dtype=np.int64),
        cell_effective_width_sites=np.asarray([4], dtype=np.int64),
        cell_regions=np.asarray([""]),
        segment_row=np.asarray([0], dtype=np.int64),
        segment_x0_site=np.asarray([0], dtype=np.int64),
        segment_x1_site=np.asarray([4], dtype=np.int64),
        segment_capacity_sites=np.asarray([4], dtype=np.int64),
        segment_regions=np.asarray([""]),
        capacity_row=np.asarray([0, 0], dtype=np.int64),
        capacity_x0_site=np.asarray([0, 2], dtype=np.int64),
        capacity_x1_site=np.asarray([2, 4], dtype=np.int64),
        capacity_capacity_sites=np.asarray([2, 2], dtype=np.int64),
        capacity_regions=np.asarray(["", ""]),
        var_cell=np.asarray([0], dtype=np.int64),
        var_segment=np.asarray([0], dtype=np.int64),
        var_cost=np.asarray([0.0]),
        var_nearest_x_site=np.asarray([0.0]),
        var_interval_x0_site=np.asarray([0.0]),
        var_interval_x1_site=np.asarray([4.0]),
        var_dx_sites=np.asarray([0.0]),
        var_dy_rows=np.asarray([0.0]),
        var_capacity_indptr=np.asarray([0, 2], dtype=np.int64),
        var_capacity_indices=np.asarray([0, 1], dtype=np.int64),
        var_capacity_data=np.asarray([0.5, 0.5]),
        var_capacity_overlap_sites=np.asarray([2.0, 2.0]),
    )
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "site_width_dbu": 100,
                "row_height_dbu": 500,
                "dbu_per_micron": 1000,
                "padding": {"left_sites": 0, "right_sites": 0},
                "max_displacement": {"x_sites": 500, "y_rows": 100},
            }
        )
    )
    solution_path = tmp_path / "solution.npz"
    np.savez_compressed(
        solution_path,
        schema=np.asarray("gpu-boyd.lp.solution.v1"),
        x=np.asarray([4.0]),
        metadata_json=np.asarray(json.dumps({"backend": "test", "success": True})),
    )
    out = tmp_path / "measure.json"

    assert main(
        [
            "--maps",
            str(maps_path),
            "--manifest",
            str(manifest_path),
            "--solution",
            str(solution_path),
            "--out",
            str(out),
        ]
    ) == 0
    data = json.loads(out.read_text())
    assert data["counts"]["assigned_cells"] == 1
    assert data["counts"]["capacity_rows"] == 2
    assert data["counts"]["overflow_capacity_rows"] == 0
    assert data["assignment"]["max_capacity_overflow_sites"] == 0.0
    assert data["displacement"]["total_microns"] == 0.0


def test_measure_dpl_repair_moves_blocker_for_unassigned_cell(tmp_path):
    maps_path = tmp_path / "repair_maps.npz"
    np.savez_compressed(
        maps_path,
        schema=np.asarray("gpu-boyd.dpl.transport.v0"),
        cell_names=np.asarray(["a", "b"]),
        cell_masters=np.asarray(["A", "B"]),
        cell_x_site=np.asarray([0.0, 0.0]),
        cell_y_row=np.asarray([0.0, 0.0]),
        cell_width_sites=np.asarray([2, 2], dtype=np.int64),
        cell_effective_width_sites=np.asarray([2, 2], dtype=np.int64),
        cell_regions=np.asarray(["", ""]),
        segment_row=np.asarray([0], dtype=np.int64),
        segment_x0_site=np.asarray([0], dtype=np.int64),
        segment_x1_site=np.asarray([4], dtype=np.int64),
        segment_capacity_sites=np.asarray([4], dtype=np.int64),
        segment_regions=np.asarray([""]),
        capacity_row=np.asarray([0, 0], dtype=np.int64),
        capacity_x0_site=np.asarray([0, 2], dtype=np.int64),
        capacity_x1_site=np.asarray([2, 4], dtype=np.int64),
        capacity_capacity_sites=np.asarray([2, 2], dtype=np.int64),
        capacity_regions=np.asarray(["", ""]),
        var_cell=np.asarray([0, 0, 1, 1], dtype=np.int64),
        var_segment=np.asarray([0, 0, 0, 0], dtype=np.int64),
        var_cost=np.asarray([0.0, 2.0, 0.0, 3.0]),
        var_nearest_x_site=np.asarray([0.0, 2.0, 0.0, 2.0]),
        var_interval_x0_site=np.asarray([0.0, 2.0, 0.0, 2.0]),
        var_interval_x1_site=np.asarray([2.0, 4.0, 2.0, 4.0]),
        var_dx_sites=np.asarray([0.0, 2.0, 0.0, 2.0]),
        var_dy_rows=np.asarray([0.0, 0.0, 0.0, 0.0]),
        var_capacity_indptr=np.asarray([0, 1, 2, 3, 4], dtype=np.int64),
        var_capacity_indices=np.asarray([0, 1, 0, 1], dtype=np.int64),
        var_capacity_data=np.asarray([1.0, 1.0, 1.0, 1.0]),
        var_capacity_overlap_sites=np.asarray([2.0, 2.0, 2.0, 3.0]),
    )
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "site_width_dbu": 100,
                "row_height_dbu": 500,
                "dbu_per_micron": 1000,
                "padding": {"left_sites": 0, "right_sites": 0},
                "max_displacement": {"x_sites": 500, "y_rows": 100},
            }
        )
    )
    solution_path = tmp_path / "solution.npz"
    np.savez_compressed(
        solution_path,
        schema=np.asarray("gpu-boyd.lp.solution.v1"),
        x=np.asarray([2.0, 0.0, 2.0, 0.0]),
        metadata_json=np.asarray(json.dumps({"backend": "test", "success": True})),
    )
    out = tmp_path / "measure.json"

    assert main(
        [
            "--maps",
            str(maps_path),
            "--manifest",
            str(manifest_path),
            "--solution",
            str(solution_path),
            "--out",
            str(out),
            "--round-order",
            "wide_first",
            "--repair-unassigned",
            "--repair-depth",
            "1",
        ]
    ) == 0
    data = json.loads(out.read_text())
    assert data["counts"]["assigned_cells"] == 2
    assert data["counts"]["unassigned_cells"] == 0
    assert data["counts"]["overflow_capacity_rows"] == 0
    assert data["repair"]["repaired"] == 1
    assert data["repair"]["moved_assigned_cells"] == 1


def test_measure_dpl_segment_fill_completes_clump_feasible_assignment(tmp_path):
    maps_path = tmp_path / "fill_maps.npz"
    np.savez_compressed(
        maps_path,
        schema=np.asarray("gpu-boyd.dpl.transport.v0"),
        cell_names=np.asarray(["a", "b"]),
        cell_masters=np.asarray(["A", "B"]),
        cell_x_site=np.asarray([0.0, 0.0]),
        cell_y_row=np.asarray([0.0, 0.0]),
        cell_width_sites=np.asarray([2, 2], dtype=np.int64),
        cell_effective_width_sites=np.asarray([2, 2], dtype=np.int64),
        cell_regions=np.asarray(["", ""]),
        segment_row=np.asarray([0], dtype=np.int64),
        segment_x0_site=np.asarray([0], dtype=np.int64),
        segment_x1_site=np.asarray([4], dtype=np.int64),
        segment_capacity_sites=np.asarray([4], dtype=np.int64),
        segment_regions=np.asarray([""]),
        capacity_row=np.asarray([0, 0], dtype=np.int64),
        capacity_x0_site=np.asarray([0, 2], dtype=np.int64),
        capacity_x1_site=np.asarray([2, 4], dtype=np.int64),
        capacity_capacity_sites=np.asarray([2, 2], dtype=np.int64),
        capacity_regions=np.asarray(["", ""]),
        var_cell=np.asarray([0, 0, 1, 1], dtype=np.int64),
        var_segment=np.asarray([0, 0, 0, 0], dtype=np.int64),
        var_cost=np.asarray([0.0, 2.0, 0.0, 3.0]),
        var_nearest_x_site=np.asarray([0.0, 2.0, 0.0, 2.0]),
        var_interval_x0_site=np.asarray([0.0, 2.0, 0.0, 2.0]),
        var_interval_x1_site=np.asarray([2.0, 4.0, 2.0, 4.0]),
        var_dx_sites=np.asarray([0.0, 2.0, 0.0, 2.0]),
        var_dy_rows=np.asarray([0.0, 0.0, 0.0, 0.0]),
        var_capacity_indptr=np.asarray([0, 1, 2, 3, 4], dtype=np.int64),
        var_capacity_indices=np.asarray([0, 1, 0, 1], dtype=np.int64),
        var_capacity_data=np.asarray([1.0, 1.0, 1.0, 1.0]),
        var_capacity_overlap_sites=np.asarray([2.0, 2.0, 2.0, 3.0]),
    )
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "site_width_dbu": 100,
                "row_height_dbu": 500,
                "dbu_per_micron": 1000,
                "padding": {"left_sites": 0, "right_sites": 0},
                "max_displacement": {"x_sites": 500, "y_rows": 100},
            }
        )
    )
    solution_path = tmp_path / "solution.npz"
    np.savez_compressed(
        solution_path,
        schema=np.asarray("gpu-boyd.lp.solution.v1"),
        x=np.asarray([2.0, 0.0, 2.0, 0.0]),
        metadata_json=np.asarray(json.dumps({"backend": "test", "success": True})),
    )
    out = tmp_path / "measure.json"

    assert main(
        [
            "--maps",
            str(maps_path),
            "--manifest",
            str(manifest_path),
            "--solution",
            str(solution_path),
            "--out",
            str(out),
            "--round-order",
            "wide_first",
            "--fill-unassigned-for-clump",
        ]
    ) == 0
    data = json.loads(out.read_text())
    assert data["counts"]["assigned_cells"] == 2
    assert data["counts"]["unassigned_cells"] == 0
    assert data["counts"]["overflow_capacity_rows"] == 0
    assert data["repair"]["segment_fill"]["filled"] == 1
    assert data["repair"]["segment_fill"]["negative_capacity_rows_before_clump"] == 1


def test_measure_dpl_max_repair_swaps_blocker_to_reduce_max(tmp_path):
    maps_path = tmp_path / "max_repair_maps.npz"
    np.savez_compressed(
        maps_path,
        schema=np.asarray("gpu-boyd.dpl.transport.v0"),
        cell_names=np.asarray(["a", "b"]),
        cell_masters=np.asarray(["A", "B"]),
        cell_x_site=np.asarray([2.0, 0.0]),
        cell_y_row=np.asarray([0.0, 0.0]),
        cell_width_sites=np.asarray([2, 2], dtype=np.int64),
        cell_effective_width_sites=np.asarray([2, 2], dtype=np.int64),
        cell_regions=np.asarray(["", ""]),
        segment_row=np.asarray([0], dtype=np.int64),
        segment_x0_site=np.asarray([0], dtype=np.int64),
        segment_x1_site=np.asarray([4], dtype=np.int64),
        segment_capacity_sites=np.asarray([4], dtype=np.int64),
        segment_regions=np.asarray([""]),
        capacity_row=np.asarray([0, 0], dtype=np.int64),
        capacity_x0_site=np.asarray([0, 2], dtype=np.int64),
        capacity_x1_site=np.asarray([2, 4], dtype=np.int64),
        capacity_capacity_sites=np.asarray([2, 2], dtype=np.int64),
        capacity_regions=np.asarray(["", ""]),
        var_cell=np.asarray([0, 0, 1, 1], dtype=np.int64),
        var_segment=np.asarray([0, 0, 0, 0], dtype=np.int64),
        var_cost=np.asarray([2.0, 0.0, 0.0, 2.0]),
        var_nearest_x_site=np.asarray([0.0, 2.0, 0.0, 2.0]),
        var_interval_x0_site=np.asarray([0.0, 2.0, 0.0, 2.0]),
        var_interval_x1_site=np.asarray([2.0, 4.0, 2.0, 4.0]),
        var_dx_sites=np.asarray([2.0, 0.0, 0.0, 2.0]),
        var_dy_rows=np.asarray([0.0, 0.0, 0.0, 0.0]),
        var_capacity_indptr=np.asarray([0, 1, 2, 3, 4], dtype=np.int64),
        var_capacity_indices=np.asarray([0, 1, 0, 1], dtype=np.int64),
        var_capacity_data=np.asarray([1.0, 1.0, 1.0, 1.0]),
        var_capacity_overlap_sites=np.asarray([2.0, 2.0, 2.0, 2.0]),
    )
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "site_width_dbu": 100,
                "row_height_dbu": 500,
                "dbu_per_micron": 1000,
                "padding": {"left_sites": 0, "right_sites": 0},
                "max_displacement": {"x_sites": 500, "y_rows": 100},
            }
        )
    )
    solution_path = tmp_path / "solution.npz"
    np.savez_compressed(
        solution_path,
        schema=np.asarray("gpu-boyd.lp.solution.v1"),
        x=np.asarray([2.0, 0.0, 2.0, 0.0]),
        metadata_json=np.asarray(json.dumps({"backend": "test", "success": True})),
    )
    out = tmp_path / "measure.json"

    assert main(
        [
            "--maps",
            str(maps_path),
            "--manifest",
            str(manifest_path),
            "--solution",
            str(solution_path),
            "--out",
            str(out),
            "--round-order",
            "wide_first",
            "--repair-max-displacement",
            "--repair-max-threshold-microns",
            "0.01",
            "--repair-max-steps",
            "2",
            "--repair-max-depth",
            "1",
        ]
    ) == 0
    data = json.loads(out.read_text())
    assert data["counts"]["assigned_cells"] == 2
    assert data["counts"]["unassigned_cells"] == 0
    assert data["counts"]["overflow_capacity_rows"] == 0
    assert data["displacement"]["max_microns"] == 0.0
    assert data["repair"]["max_displacement_repair"]["accepted_moves"] == 1


def test_measure_dpl_clump_order_repair_swaps_adjacent_cells(tmp_path):
    maps_path = tmp_path / "clump_repair_maps.npz"
    np.savez_compressed(
        maps_path,
        schema=np.asarray("gpu-boyd.dpl.transport.v0"),
        cell_names=np.asarray(["wide", "narrow"]),
        cell_masters=np.asarray(["W", "N"]),
        cell_x_site=np.asarray([1.0, 0.0]),
        cell_y_row=np.asarray([0.0, 0.0]),
        cell_width_sites=np.asarray([8, 1], dtype=np.int64),
        cell_effective_width_sites=np.asarray([8, 1], dtype=np.int64),
        cell_regions=np.asarray(["", ""]),
        segment_row=np.asarray([0], dtype=np.int64),
        segment_x0_site=np.asarray([0], dtype=np.int64),
        segment_x1_site=np.asarray([9], dtype=np.int64),
        segment_capacity_sites=np.asarray([9], dtype=np.int64),
        segment_regions=np.asarray([""]),
        var_cell=np.asarray([0, 1], dtype=np.int64),
        var_segment=np.asarray([0, 0], dtype=np.int64),
        var_cost=np.asarray([0.0, 0.0]),
        var_nearest_x_site=np.asarray([0.0, 2.0]),
        var_dx_sites=np.asarray([1.0, 2.0]),
        var_dy_rows=np.asarray([0.0, 0.0]),
    )
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "site_width_dbu": 100,
                "row_height_dbu": 500,
                "dbu_per_micron": 1000,
                "padding": {"left_sites": 0, "right_sites": 0},
                "max_displacement": {"x_sites": 500, "y_rows": 100},
            }
        )
    )
    solution_path = tmp_path / "solution.npz"
    np.savez_compressed(
        solution_path,
        schema=np.asarray("gpu-boyd.lp.solution.v1"),
        x=np.asarray([8.0, 1.0]),
        metadata_json=np.asarray(json.dumps({"backend": "test", "success": True})),
    )
    out = tmp_path / "measure.json"

    assert main(
        [
            "--maps",
            str(maps_path),
            "--manifest",
            str(manifest_path),
            "--solution",
            str(solution_path),
            "--out",
            str(out),
            "--repair-clump-order",
            "--repair-clump-threshold-microns",
            "0.1",
            "--repair-clump-objective",
            "midrange",
            "--repair-clump-passes",
            "4",
        ]
    ) == 0
    data = json.loads(out.read_text())
    assert data["counts"]["assigned_cells"] == 2
    assert data["displacement"]["max_microns"] == 0.0
    assert data["repair"]["clump_order_repair"]["segments_repaired"] == 1
    assert data["repair"]["clump_order_repair"]["accepted_swaps"] == 1
