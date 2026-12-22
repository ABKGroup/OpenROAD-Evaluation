from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from orfs import apply_grt
from orfs.apply_grt import (
    GuideBox,
    boxes_overlap,
    boxes_for_candidate,
    choose_candidates,
    expand_guide_box,
    filter_selected_candidates_by_name,
    filter_selected_candidates_by_top_benefit,
    grid_boundary,
    grid_step,
    merge_guide_boxes,
    parse_guide_file,
    parse_layer_list,
    parse_name_filter,
    pin_access_boxes,
    repair_overflow,
    rounded_usage_report,
    select_union_boxes,
    select_layers,
    write_guide_file,
)
from orfs.extract_grt import CandidateTree, build_mcf_lp


def test_grid_boundary_extends_past_last_grid_point():
    grid = np.asarray([0, 10, 20], dtype=np.int64)

    assert grid_step(grid) == 10
    assert grid_boundary(grid, 0) == 0
    assert grid_boundary(grid, 2) == 20
    assert grid_boundary(grid, 3) == 30
    assert grid_boundary(grid, 4) == 40


def test_expand_guide_box_uses_gcell_margin_and_clamps_to_grid():
    x_grid = np.asarray([0, 10, 20], dtype=np.int64)
    y_grid = np.asarray([0, 5], dtype=np.int64)

    assert expand_guide_box(GuideBox(10, 0, 20, 5, "metal3"), x_grid, y_grid, 1) == GuideBox(
        0,
        0,
        30,
        10,
        "metal3",
    )
    assert expand_guide_box(GuideBox(0, 0, 10, 5, "metal2"), x_grid, y_grid, 2) == GuideBox(
        0,
        0,
        30,
        10,
        "metal2",
    )


def test_select_layers_uses_lowest_positive_capacity_direction_layers():
    metadata = {
        "layers": [
            {"name": "metal1", "direction": "HORIZONTAL", "routing_level": 1, "capacity_sum": 0},
            {"name": "metal2", "direction": "VERTICAL", "routing_level": 2, "capacity_sum": 10},
            {"name": "metal3", "direction": "HORIZONTAL", "routing_level": 3, "capacity_sum": 20},
            {"name": "metal4", "direction": "VERTICAL", "routing_level": 4, "capacity_sum": 30},
        ]
    }

    assert select_layers(metadata) == {"H": "metal3", "V": "metal2", "local": "metal2"}


def test_choose_candidates_tie_breaks_by_cost_then_local_index():
    maps = {
        "candidate_net": np.asarray([0, 0, 0], dtype=np.int64),
        "candidate_local_index": np.asarray([2, 1, 0], dtype=np.int64),
        "candidate_cost": np.asarray([7.0, 5.0, 4.0], dtype=float),
        "net_names": np.asarray(["net0"]),
    }
    route_x = np.asarray([0.5, 0.5, 0.25], dtype=float)

    selected, report = choose_candidates(maps, route_x, min_confidence=0.5)
    skipped, skipped_report = choose_candidates(maps, route_x, min_confidence=0.6)

    assert selected == [1]
    assert report["nets_emitted"] == 1
    assert skipped == [None]
    assert skipped_report["skipped_net_names_sample"] == ["net0"]


def test_boxes_for_candidate_emit_edge_span_endpoint_and_local_boxes():
    maps = {
        "x_grid": np.asarray([0, 10, 20], dtype=np.int64),
        "y_grid": np.asarray([0, 10, 20], dtype=np.int64),
        "edge_direction": np.asarray(["H", "V"]),
        "edge_x": np.asarray([0, 1], dtype=np.int64),
        "edge_y": np.asarray([0, 0], dtype=np.int64),
        "candidate_net": np.asarray([0, 1], dtype=np.int64),
        "candidate_edge_indptr": np.asarray([0, 1, 1], dtype=np.int64),
        "candidate_edge_indices": np.asarray([0], dtype=np.int64),
        "pin_net": np.asarray([1, 1], dtype=np.int64),
        "pin_gx": np.asarray([1, 1], dtype=np.int64),
        "pin_gy": np.asarray([0, 0], dtype=np.int64),
    }
    layers = {"H": "metal3", "V": "metal2", "local": "metal2"}

    assert boxes_for_candidate(maps, 0, layer_names=layers, include_endpoint_boxes=True) == [
        GuideBox(0, 0, 10, 10, "metal3"),
        GuideBox(0, 0, 20, 10, "metal3"),
        GuideBox(10, 0, 20, 10, "metal3"),
    ]
    assert boxes_for_candidate(maps, 1, layer_names=layers, include_endpoint_boxes=True) == [
        GuideBox(10, 0, 20, 10, "metal2"),
    ]


def test_pin_access_boxes_adds_unique_pin_cells_for_requested_layers():
    maps = {
        "x_grid": np.asarray([0, 10, 20], dtype=np.int64),
        "y_grid": np.asarray([0, 10, 20], dtype=np.int64),
        "pin_net": np.asarray([0, 0, 0], dtype=np.int64),
        "pin_gx": np.asarray([0, 0, 1], dtype=np.int64),
        "pin_gy": np.asarray([0, 0, 1], dtype=np.int64),
    }

    assert pin_access_boxes(maps, 0, ("metal1", "metal2")) == [
        GuideBox(0, 0, 10, 10, "metal1"),
        GuideBox(0, 0, 10, 10, "metal2"),
        GuideBox(10, 10, 20, 20, "metal1"),
        GuideBox(10, 10, 20, 20, "metal2"),
    ]


def test_boxes_for_candidate_can_add_pin_access_layers_to_routed_net():
    maps = {
        "x_grid": np.asarray([0, 10, 20], dtype=np.int64),
        "y_grid": np.asarray([0, 10], dtype=np.int64),
        "edge_direction": np.asarray(["H"]),
        "edge_x": np.asarray([0], dtype=np.int64),
        "edge_y": np.asarray([0], dtype=np.int64),
        "candidate_net": np.asarray([0], dtype=np.int64),
        "candidate_edge_indptr": np.asarray([0, 1], dtype=np.int64),
        "candidate_edge_indices": np.asarray([0], dtype=np.int64),
        "pin_net": np.asarray([0, 0], dtype=np.int64),
        "pin_gx": np.asarray([0, 1], dtype=np.int64),
        "pin_gy": np.asarray([0, 0], dtype=np.int64),
    }

    assert boxes_for_candidate(
        maps,
        0,
        layer_names={"H": "metal3", "V": "metal2", "local": "metal2"},
        include_endpoint_boxes=False,
        pin_access_layers=("metal1", "metal2"),
    ) == [
        GuideBox(0, 0, 10, 10, "metal1"),
        GuideBox(0, 0, 10, 10, "metal2"),
        GuideBox(0, 0, 20, 10, "metal3"),
        GuideBox(10, 0, 20, 10, "metal1"),
        GuideBox(10, 0, 20, 10, "metal2"),
    ]


def test_boxes_for_candidate_can_expand_guide_boxes_by_gcell_margin():
    maps = {
        "x_grid": np.asarray([0, 10, 20], dtype=np.int64),
        "y_grid": np.asarray([0, 10], dtype=np.int64),
        "edge_direction": np.asarray(["H"]),
        "edge_x": np.asarray([0], dtype=np.int64),
        "edge_y": np.asarray([0], dtype=np.int64),
        "candidate_net": np.asarray([0], dtype=np.int64),
        "candidate_edge_indptr": np.asarray([0, 1], dtype=np.int64),
        "candidate_edge_indices": np.asarray([0], dtype=np.int64),
        "pin_net": np.asarray([], dtype=np.int64),
        "pin_gx": np.asarray([], dtype=np.int64),
        "pin_gy": np.asarray([], dtype=np.int64),
    }

    assert boxes_for_candidate(
        maps,
        0,
        layer_names={"H": "metal3", "V": "metal2", "local": "metal2"},
        include_endpoint_boxes=False,
        guide_margin_gcells=1,
    ) == [GuideBox(0, 0, 30, 20, "metal3")]


def test_boxes_for_candidate_keeps_endpoint_boxes_unexpanded_as_grid_anchors():
    maps = {
        "x_grid": np.asarray([0, 10, 20], dtype=np.int64),
        "y_grid": np.asarray([0, 10], dtype=np.int64),
        "edge_direction": np.asarray(["H"]),
        "edge_x": np.asarray([0], dtype=np.int64),
        "edge_y": np.asarray([0], dtype=np.int64),
        "candidate_net": np.asarray([0], dtype=np.int64),
        "candidate_edge_indptr": np.asarray([0, 1], dtype=np.int64),
        "candidate_edge_indices": np.asarray([0], dtype=np.int64),
        "pin_net": np.asarray([], dtype=np.int64),
        "pin_gx": np.asarray([], dtype=np.int64),
        "pin_gy": np.asarray([], dtype=np.int64),
    }

    assert boxes_for_candidate(
        maps,
        0,
        layer_names={"H": "metal3", "V": "metal2", "local": "metal2"},
        include_endpoint_boxes=True,
        guide_margin_gcells=1,
    ) == [
        GuideBox(0, 0, 10, 10, "metal3"),
        GuideBox(0, 0, 30, 20, "metal3"),
        GuideBox(10, 0, 20, 10, "metal3"),
    ]


def test_boxes_for_candidate_does_not_expand_zero_edge_local_boxes():
    maps = {
        "x_grid": np.asarray([0, 10, 20], dtype=np.int64),
        "y_grid": np.asarray([0, 10, 20], dtype=np.int64),
        "edge_direction": np.asarray([], dtype=str),
        "edge_x": np.asarray([], dtype=np.int64),
        "edge_y": np.asarray([], dtype=np.int64),
        "candidate_net": np.asarray([0], dtype=np.int64),
        "candidate_edge_indptr": np.asarray([0, 0], dtype=np.int64),
        "candidate_edge_indices": np.asarray([], dtype=np.int64),
        "pin_net": np.asarray([0], dtype=np.int64),
        "pin_gx": np.asarray([1], dtype=np.int64),
        "pin_gy": np.asarray([1], dtype=np.int64),
    }

    assert boxes_for_candidate(
        maps,
        0,
        layer_names={"H": "metal3", "V": "metal2", "local": "metal1"},
        include_endpoint_boxes=True,
        guide_margin_gcells=1,
    ) == [GuideBox(10, 10, 20, 20, "metal1")]


def test_parse_layer_list_trims_commas():
    assert parse_layer_list(" metal1,metal2 ,, metal3 ") == ("metal1", "metal2", "metal3")


def test_parse_name_filter_trims_commas_and_deduplicates():
    assert parse_name_filter(" guide-file,hanan,,guide-file ") == ("guide-file", "hanan")


def test_filter_selected_candidates_by_name_skips_disallowed_names():
    maps = {
        "candidate_name": np.asarray(["guide-file", "hanan", "manhattan"]),
        "net_names": np.asarray(["net0", "net1", "net2"]),
    }

    selected, report = filter_selected_candidates_by_name(maps, [0, 1, None], ("guide-file",))

    assert selected == [0, None, None]
    assert report["enabled"]
    assert report["nets_before_filter"] == 2
    assert report["nets_after_filter"] == 1
    assert report["nets_skipped_by_filter"] == 1
    assert report["skipped_candidates_sample"] == [
        {"net": "net1", "candidate_index": 1, "candidate_name": "hanan"}
    ]


def test_filter_selected_candidates_by_top_benefit_keeps_best_improvements():
    maps = {
        "candidate_net": np.asarray([0, 0, 1, 1, 2, 2, 3], dtype=np.int64),
        "candidate_name": np.asarray(["guide-file", "hanan", "guide-file", "hv", "guide-file", "local", "hv"]),
        "candidate_cost": np.asarray([10.0, 7.0, 5.0, 6.0, 5.0, 3.0, 1.0], dtype=float),
        "net_names": np.asarray(["net0", "net1", "net2", "net3"]),
    }

    selected, report = filter_selected_candidates_by_top_benefit(
        maps,
        [1, 3, 5, 6],
        reference_candidate_name="guide-file",
        max_overlays=1,
    )

    assert selected == [1, None, None, None]
    assert report["positive_candidates"] == 2
    assert report["emitted_overlay_nets"] == 1
    assert report["benefit_sum_all_positive"] == 5.0
    assert report["benefit_sum_emitted"] == 3.0
    assert report["skipped_no_reference"] == 1
    assert report["skipped_nonpositive"] == 1
    assert report["overlay_sample"][0]["net"] == "net0"


def test_filter_selected_candidates_by_top_benefit_can_cap_raw_guide_boxes():
    maps = {
        "net_names": np.asarray(["large", "small", "source"]),
        "candidate_net": np.asarray([0, 0, 1, 1, 2], dtype=np.int64),
        "candidate_name": np.asarray(["guide-file", "wide", "guide-file", "compact", "guide-file"]),
        "candidate_cost": np.asarray([20.0, 5.0, 12.0, 4.0, 1.0], dtype=float),
        "candidate_edge_indptr": np.asarray([0, 0, 1, 1, 1, 1], dtype=np.int64),
        "candidate_edge_indices": np.asarray([0], dtype=np.int64),
        "x_grid": np.asarray([0, 10], dtype=np.int64),
        "y_grid": np.asarray([0, 10], dtype=np.int64),
        "edge_direction": np.asarray(["H"]),
        "edge_x": np.asarray([0], dtype=np.int64),
        "edge_y": np.asarray([0], dtype=np.int64),
        "pin_net": np.asarray([1], dtype=np.int64),
        "pin_gx": np.asarray([0], dtype=np.int64),
        "pin_gy": np.asarray([0], dtype=np.int64),
    }

    filtered, report = filter_selected_candidates_by_top_benefit(
        maps,
        [1, 3, 4],
        reference_candidate_name="guide-file",
        max_overlays=1,
        max_lp_raw_boxes=1,
        layer_names={"H": "metal3", "V": "metal4", "local": "metal2"},
        include_endpoint_boxes=True,
    )

    assert filtered == [None, 3, None]
    assert report["positive_candidates"] == 1
    assert report["skipped_lp_raw_boxes"] == 1
    assert report["skipped_lp_raw_boxes_sample"][0]["net"] == "large"
    assert report["skipped_lp_raw_boxes_sample"][0]["lp_raw_guide_boxes"] == 3
    assert report["overlay_sample"][0]["net"] == "small"
    assert report["overlay_sample"][0]["lp_raw_guide_boxes"] == 1


def test_parse_guide_file_reads_openroad_guide_blocks(tmp_path):
    guide_path = tmp_path / "stock.guide"
    guide_path.write_text(
        "net_a\n"
        "(\n"
        "0 0 10 10 metal2\n"
        "10 0 20 10 metal3\n"
        ")\n"
        "\n"
        "net_b\n"
        "(\n"
        "0 10 10 20 metal4\n"
        ")\n",
        encoding="utf-8",
    )

    assert parse_guide_file(guide_path) == {
        "net_a": [
            GuideBox(0, 0, 10, 10, "metal2"),
            GuideBox(10, 0, 20, 10, "metal3"),
        ],
        "net_b": [GuideBox(0, 10, 10, 20, "metal4")],
    }


def test_select_union_boxes_can_filter_by_overlap_and_layer():
    generated = [GuideBox(0, 0, 10, 10, "metal3")]
    source = [
        GuideBox(0, 0, 10, 10, "metal2"),
        GuideBox(0, 0, 10, 10, "metal3"),
        GuideBox(10, 0, 20, 10, "metal3"),
    ]

    assert boxes_overlap(source[0], generated[0])
    assert not boxes_overlap(source[0], generated[0], layer_sensitive=True)
    assert select_union_boxes(generated, source, mode="all") == source
    assert select_union_boxes(generated, source, mode="overlap") == source[:2]
    assert select_union_boxes(generated, source, mode="overlap", layer_sensitive=True) == [source[1]]


def test_merge_guide_boxes_merges_overlapping_strips_per_layer():
    boxes = [
        GuideBox(0, 0, 20, 10, "metal3"),
        GuideBox(10, 0, 30, 10, "metal3"),
        GuideBox(30, 0, 40, 10, "metal3"),
        GuideBox(30, 0, 40, 10, "metal2"),
        GuideBox(0, 10, 10, 20, "metal3"),
        GuideBox(0, 20, 10, 30, "metal3"),
    ]

    assert merge_guide_boxes(boxes) == [
        GuideBox(0, 0, 40, 10, "metal3"),
        GuideBox(0, 10, 10, 30, "metal3"),
        GuideBox(30, 0, 40, 10, "metal2"),
    ]


def test_rounded_usage_report_counts_capacity_overflow():
    candidates = [
        CandidateTree(0, 0, "a", (0,), 1.0),
        CandidateTree(1, 0, "b", (0,), 1.0),
    ]
    problem = build_mcf_lp(
        "tiny",
        n_nets=2,
        edge_capacity=np.asarray([1.0], dtype=float),
        candidates=candidates,
        metadata={"schema": "test", "route_variables": 2},
        overflow_penalty=100.0,
    )
    maps = {"capacity_edge_ids": np.asarray([0], dtype=np.int64)}

    report = rounded_usage_report(problem, maps, [0, 1])

    assert report["rounded_route_cost"] == 2.0
    assert report["total_usage"] == 2.0
    assert report["total_overflow"] == 1.0
    assert report["overflow_row_count"] == 1


def test_repair_overflow_switches_lowest_cost_alternative():
    candidates = [
        CandidateTree(0, 0, "a0", (0,), 1.0),
        CandidateTree(0, 1, "a1", (1,), 2.0),
        CandidateTree(1, 0, "b0", (0,), 1.0),
        CandidateTree(1, 1, "b1", (1,), 3.0),
    ]
    problem = build_mcf_lp(
        "tiny",
        n_nets=2,
        edge_capacity=np.asarray([1.0, 1.0], dtype=float),
        candidates=candidates,
        metadata={"schema": "test", "route_variables": 4},
        overflow_penalty=100.0,
    )
    maps = {
        "capacity_edge_ids": np.asarray([0, 1], dtype=np.int64),
        "candidate_net": np.asarray([0, 0, 1, 1], dtype=np.int64),
        "candidate_name": np.asarray(["a0", "a1", "b0", "b1"]),
        "candidate_cost": np.asarray([1.0, 2.0, 1.0, 3.0], dtype=float),
        "net_names": np.asarray(["net_a", "net_b"]),
    }

    selected, report = repair_overflow(problem, maps, [0, 2])
    usage = rounded_usage_report(problem, maps, selected)

    assert selected == [1, 2]
    assert report["status"] == "repaired"
    assert report["iterations"] == 1
    assert report["changes"][0]["net"] == "net_a"
    assert usage["total_overflow"] == 0.0


def test_repair_overflow_reports_stalled_when_no_switch_reduces_overflow():
    candidates = [
        CandidateTree(0, 0, "a0", (0,), 1.0),
        CandidateTree(0, 1, "a1", (0,), 2.0),
        CandidateTree(1, 0, "b0", (0,), 1.0),
    ]
    problem = build_mcf_lp(
        "tiny",
        n_nets=2,
        edge_capacity=np.asarray([1.0], dtype=float),
        candidates=candidates,
        metadata={"schema": "test", "route_variables": 3},
        overflow_penalty=100.0,
    )
    maps = {
        "capacity_edge_ids": np.asarray([0], dtype=np.int64),
        "candidate_net": np.asarray([0, 0, 1], dtype=np.int64),
        "candidate_name": np.asarray(["a0", "a1", "b0"]),
        "candidate_cost": np.asarray([1.0, 2.0, 1.0], dtype=float),
        "net_names": np.asarray(["net_a", "net_b"]),
    }

    selected, report = repair_overflow(problem, maps, [0, 2])

    assert selected == [0, 2]
    assert report["status"] == "stalled"
    assert report["iterations"] == 0
    assert report["final_total_overflow"] == 1.0


def test_write_guide_file_format(tmp_path):
    maps = {
        "x_grid": np.asarray([0, 10], dtype=np.int64),
        "y_grid": np.asarray([0, 10], dtype=np.int64),
        "edge_direction": np.asarray(["H"]),
        "edge_x": np.asarray([0], dtype=np.int64),
        "edge_y": np.asarray([0], dtype=np.int64),
        "net_names": np.asarray(["net0"]),
        "candidate_name": np.asarray(["hv"]),
        "candidate_net": np.asarray([0], dtype=np.int64),
        "candidate_edge_indptr": np.asarray([0, 1], dtype=np.int64),
        "candidate_edge_indices": np.asarray([0], dtype=np.int64),
        "pin_net": np.asarray([], dtype=np.int64),
        "pin_gx": np.asarray([], dtype=np.int64),
        "pin_gy": np.asarray([], dtype=np.int64),
    }
    guide_path = tmp_path / "rounded.guide"

    report = write_guide_file(
        guide_path,
        maps,
        [0],
        layer_names={"H": "metal3", "V": "metal2", "local": "metal2"},
        include_endpoint_boxes=False,
    )

    assert report["guide_boxes"] == 1
    assert guide_path.read_text() == "net0\n(\n0 0 20 10 metal3\n)\n"


def test_write_guide_file_can_merge_boxes(tmp_path):
    maps = {
        "x_grid": np.asarray([0, 10, 20], dtype=np.int64),
        "y_grid": np.asarray([0, 10], dtype=np.int64),
        "edge_direction": np.asarray(["H", "H"]),
        "edge_x": np.asarray([0, 1], dtype=np.int64),
        "edge_y": np.asarray([0, 0], dtype=np.int64),
        "net_names": np.asarray(["net0"]),
        "candidate_name": np.asarray(["long"]),
        "candidate_net": np.asarray([0], dtype=np.int64),
        "candidate_edge_indptr": np.asarray([0, 2], dtype=np.int64),
        "candidate_edge_indices": np.asarray([0, 1], dtype=np.int64),
        "pin_net": np.asarray([], dtype=np.int64),
        "pin_gx": np.asarray([], dtype=np.int64),
        "pin_gy": np.asarray([], dtype=np.int64),
    }
    guide_path = tmp_path / "merged.guide"

    report = write_guide_file(
        guide_path,
        maps,
        [0],
        layer_names={"H": "metal3", "V": "metal2", "local": "metal2"},
        include_endpoint_boxes=False,
        merge_boxes=True,
    )

    assert report["raw_guide_boxes"] == 2
    assert report["guide_boxes"] == 1
    assert guide_path.read_text() == "net0\n(\n0 0 30 10 metal3\n)\n"


def test_write_guide_file_records_pin_access_layers(tmp_path):
    maps = {
        "x_grid": np.asarray([0, 10], dtype=np.int64),
        "y_grid": np.asarray([0, 10], dtype=np.int64),
        "edge_direction": np.asarray(["H"]),
        "edge_x": np.asarray([0], dtype=np.int64),
        "edge_y": np.asarray([0], dtype=np.int64),
        "net_names": np.asarray(["net0"]),
        "candidate_name": np.asarray(["local"]),
        "candidate_net": np.asarray([0], dtype=np.int64),
        "candidate_edge_indptr": np.asarray([0, 0], dtype=np.int64),
        "candidate_edge_indices": np.asarray([], dtype=np.int64),
        "pin_net": np.asarray([0], dtype=np.int64),
        "pin_gx": np.asarray([0], dtype=np.int64),
        "pin_gy": np.asarray([0], dtype=np.int64),
    }

    report = write_guide_file(
        tmp_path / "pin-access.guide",
        maps,
        [0],
        layer_names={"H": "metal3", "V": "metal2", "local": "metal2"},
        include_endpoint_boxes=False,
        pin_access_layers=("metal1", "metal2"),
    )

    assert report["pin_access_layers"] == ["metal1", "metal2"]
    assert report["raw_guide_boxes"] == 2
    assert report["guide_boxes"] == 2


def test_write_guide_file_records_guide_margin(tmp_path):
    maps = {
        "x_grid": np.asarray([0, 10], dtype=np.int64),
        "y_grid": np.asarray([0, 10], dtype=np.int64),
        "edge_direction": np.asarray(["H"]),
        "edge_x": np.asarray([0], dtype=np.int64),
        "edge_y": np.asarray([0], dtype=np.int64),
        "net_names": np.asarray(["net0"]),
        "candidate_name": np.asarray(["h"]),
        "candidate_net": np.asarray([0], dtype=np.int64),
        "candidate_edge_indptr": np.asarray([0, 1], dtype=np.int64),
        "candidate_edge_indices": np.asarray([0], dtype=np.int64),
        "pin_net": np.asarray([], dtype=np.int64),
        "pin_gx": np.asarray([], dtype=np.int64),
        "pin_gy": np.asarray([], dtype=np.int64),
    }

    report = write_guide_file(
        tmp_path / "margin.guide",
        maps,
        [0],
        layer_names={"H": "metal3", "V": "metal2", "local": "metal2"},
        include_endpoint_boxes=False,
        guide_margin_gcells=1,
    )

    assert report["guide_margin_gcells"] == 1
    assert report["guide_boxes"] == 1


def test_write_guide_file_can_emit_fallback_stock_guides_for_skipped_nets(tmp_path):
    maps = {
        "x_grid": np.asarray([0, 10, 20], dtype=np.int64),
        "y_grid": np.asarray([0, 10], dtype=np.int64),
        "edge_direction": np.asarray(["H"]),
        "edge_x": np.asarray([0], dtype=np.int64),
        "edge_y": np.asarray([0], dtype=np.int64),
        "net_names": np.asarray(["lp_net", "fallback_net", "missing_net"]),
        "candidate_name": np.asarray(["guide-file"]),
        "candidate_net": np.asarray([0], dtype=np.int64),
        "candidate_edge_indptr": np.asarray([0, 1], dtype=np.int64),
        "candidate_edge_indices": np.asarray([0], dtype=np.int64),
        "pin_net": np.asarray([], dtype=np.int64),
        "pin_gx": np.asarray([], dtype=np.int64),
        "pin_gy": np.asarray([], dtype=np.int64),
    }
    guide_path = tmp_path / "fallback.guide"
    stock_path = tmp_path / "stock.guide"
    fallback_guides = {
        "fallback_net": [
            GuideBox(20, 0, 30, 10, "metal2"),
            GuideBox(30, 0, 40, 10, "metal2"),
        ],
        "unused_net": [GuideBox(100, 0, 110, 10, "metal4")],
    }

    report = write_guide_file(
        guide_path,
        maps,
        [0, None, None],
        layer_names={"H": "metal3", "V": "metal2", "local": "metal2"},
        include_endpoint_boxes=False,
        merge_boxes=True,
        guide_margin_gcells=1,
        fallback_guides=fallback_guides,
        fallback_guide_file=stock_path,
    )

    assert report["fallback_guide_file"] == str(stock_path)
    assert report["fallback_source_nets"] == 2
    assert report["fallback_source_boxes"] == 3
    assert report["fallback_nets_emitted"] == 1
    assert report["lp_raw_guide_boxes"] == 1
    assert report["fallback_raw_guide_boxes"] == 2
    assert report["raw_guide_boxes"] == 3
    assert report["guide_boxes"] == 3
    assert report["emitted_candidates_sample"][1]["source"] == "fallback-guide"
    assert guide_path.read_text() == (
        "lp_net\n"
        "(\n"
        "0 0 30 20 metal3\n"
        ")\n"
        "fallback_net\n"
        "(\n"
        "20 0 30 10 metal2\n"
        "30 0 40 10 metal2\n"
        ")\n"
    )


def test_write_guide_file_can_emit_fallback_nets_absent_from_lp_map(tmp_path):
    maps = {
        "x_grid": np.asarray([0, 10, 20], dtype=np.int64),
        "y_grid": np.asarray([0, 10], dtype=np.int64),
        "edge_direction": np.asarray(["H"]),
        "edge_x": np.asarray([0], dtype=np.int64),
        "edge_y": np.asarray([0], dtype=np.int64),
        "net_names": np.asarray(["lp_net"]),
        "candidate_name": np.asarray(["guide-file"]),
        "candidate_net": np.asarray([0], dtype=np.int64),
        "candidate_edge_indptr": np.asarray([0, 1], dtype=np.int64),
        "candidate_edge_indices": np.asarray([0], dtype=np.int64),
        "pin_net": np.asarray([], dtype=np.int64),
        "pin_gx": np.asarray([], dtype=np.int64),
        "pin_gy": np.asarray([], dtype=np.int64),
    }
    guide_path = tmp_path / "fallback-extra.guide"
    stock_path = tmp_path / "stock.guide"
    fallback_guides = {
        "fanout_skipped_net": [GuideBox(30, 0, 40, 10, "metal2")],
        "lp_net": [GuideBox(100, 0, 110, 10, "metal4")],
    }

    report = write_guide_file(
        guide_path,
        maps,
        [0],
        layer_names={"H": "metal3", "V": "metal2", "local": "metal2"},
        include_endpoint_boxes=False,
        fallback_guides=fallback_guides,
        fallback_guide_file=stock_path,
        emit_all_fallback_guide_nets=True,
    )

    assert report["emit_all_fallback_guide_nets"] is True
    assert report["fallback_nets_emitted"] == 1
    assert report["fallback_extra_nets_emitted"] == 1
    assert report["fallback_raw_guide_boxes"] == 1
    assert report["fallback_extra_raw_guide_boxes"] == 1
    assert "fanout_skipped_net\n" in guide_path.read_text()
    assert "100 0 110 10 metal4\n" not in guide_path.read_text()


def test_write_guide_file_can_emit_exact_source_for_selected_guide_candidate(tmp_path):
    maps = {
        "x_grid": np.asarray([0, 10, 20], dtype=np.int64),
        "y_grid": np.asarray([0, 10], dtype=np.int64),
        "edge_direction": np.asarray(["H"]),
        "edge_x": np.asarray([0], dtype=np.int64),
        "edge_y": np.asarray([0], dtype=np.int64),
        "net_names": np.asarray(["stock_net", "lp_net"]),
        "candidate_name": np.asarray(["guide-file", "hanan"]),
        "candidate_net": np.asarray([0, 1], dtype=np.int64),
        "candidate_edge_indptr": np.asarray([0, 1, 2], dtype=np.int64),
        "candidate_edge_indices": np.asarray([0, 0], dtype=np.int64),
        "pin_net": np.asarray([], dtype=np.int64),
        "pin_gx": np.asarray([], dtype=np.int64),
        "pin_gy": np.asarray([], dtype=np.int64),
    }
    guide_path = tmp_path / "exact.guide"
    source_path = tmp_path / "stock.guide"
    exact_source_guides = {
        "stock_net": [
            GuideBox(100, 0, 110, 10, "metal2"),
            GuideBox(110, 0, 120, 10, "metal3"),
        ]
    }

    report = write_guide_file(
        guide_path,
        maps,
        [0, 1],
        layer_names={"H": "metal5", "V": "metal4", "local": "metal1"},
        include_endpoint_boxes=False,
        merge_boxes=True,
        guide_margin_gcells=1,
        exact_source_guides=exact_source_guides,
        exact_source_guide_file=source_path,
        exact_source_candidate_names=("guide-file",),
    )

    assert report["exact_source_guide_file"] == str(source_path)
    assert report["exact_source_candidate_names"] == ["guide-file"]
    assert report["exact_source_nets_emitted"] == 1
    assert report["exact_source_raw_guide_boxes"] == 2
    assert report["lp_raw_guide_boxes"] == 1
    assert report["guide_boxes"] == 3
    assert report["emitted_candidates_sample"][0]["source"] == "exact-source-guide-candidate"
    assert guide_path.read_text() == (
        "stock_net\n"
        "(\n"
        "100 0 110 10 metal2\n"
        "110 0 120 10 metal3\n"
        ")\n"
        "lp_net\n"
        "(\n"
        "0 0 30 20 metal5\n"
        ")\n"
    )


def test_write_guide_file_errors_when_exact_source_candidate_is_missing(tmp_path):
    maps = {
        "x_grid": np.asarray([0, 10], dtype=np.int64),
        "y_grid": np.asarray([0, 10], dtype=np.int64),
        "edge_direction": np.asarray(["H"]),
        "edge_x": np.asarray([0], dtype=np.int64),
        "edge_y": np.asarray([0], dtype=np.int64),
        "net_names": np.asarray(["missing_net"]),
        "candidate_name": np.asarray(["guide-file"]),
        "candidate_net": np.asarray([0], dtype=np.int64),
        "candidate_edge_indptr": np.asarray([0, 1], dtype=np.int64),
        "candidate_edge_indices": np.asarray([0], dtype=np.int64),
        "pin_net": np.asarray([], dtype=np.int64),
        "pin_gx": np.asarray([], dtype=np.int64),
        "pin_gy": np.asarray([], dtype=np.int64),
    }

    with pytest.raises(ValueError, match="has no boxes in exact source guide file"):
        write_guide_file(
            tmp_path / "missing.guide",
            maps,
            [0],
            layer_names={"H": "metal3", "V": "metal2", "local": "metal2"},
            include_endpoint_boxes=False,
            exact_source_guides={},
            exact_source_candidate_names=("guide-file",),
        )


def test_write_guide_file_can_union_external_same_net_overlaps(tmp_path):
    maps = {
        "x_grid": np.asarray([0, 10], dtype=np.int64),
        "y_grid": np.asarray([0, 10], dtype=np.int64),
        "edge_direction": np.asarray(["H"]),
        "edge_x": np.asarray([0], dtype=np.int64),
        "edge_y": np.asarray([0], dtype=np.int64),
        "net_names": np.asarray(["net0", "other"]),
        "candidate_name": np.asarray(["h", "skip"]),
        "candidate_net": np.asarray([0, 1], dtype=np.int64),
        "candidate_edge_indptr": np.asarray([0, 1, 1], dtype=np.int64),
        "candidate_edge_indices": np.asarray([0], dtype=np.int64),
        "pin_net": np.asarray([], dtype=np.int64),
        "pin_gx": np.asarray([], dtype=np.int64),
        "pin_gy": np.asarray([], dtype=np.int64),
    }
    guide_path = tmp_path / "union.guide"
    source_path = tmp_path / "stock.guide"
    union_guides = {
        "net0": [
            GuideBox(0, 0, 10, 10, "metal2"),
            GuideBox(20, 0, 30, 10, "metal2"),
        ],
        "other": [GuideBox(0, 0, 10, 10, "metal2")],
    }

    report = write_guide_file(
        guide_path,
        maps,
        [0, None],
        layer_names={"H": "metal3", "V": "metal2", "local": "metal2"},
        include_endpoint_boxes=False,
        union_guides=union_guides,
        union_guide_file=source_path,
        union_guide_mode="overlap",
    )

    assert report["union_guide_file"] == str(source_path)
    assert report["union_guide_mode"] == "overlap"
    assert report["union_source_nets"] == 2
    assert report["union_source_boxes"] == 3
    assert report["union_source_boxes_considered"] == 2
    assert report["lp_raw_guide_boxes"] == 1
    assert report["union_raw_guide_boxes"] == 1
    assert report["raw_guide_boxes"] == 2
    assert guide_path.read_text() == "net0\n(\n0 0 20 10 metal3\n0 0 10 10 metal2\n)\n"


def test_write_guide_file_can_union_all_external_same_net_boxes(tmp_path):
    maps = {
        "x_grid": np.asarray([0, 10], dtype=np.int64),
        "y_grid": np.asarray([0, 10], dtype=np.int64),
        "edge_direction": np.asarray(["H"]),
        "edge_x": np.asarray([0], dtype=np.int64),
        "edge_y": np.asarray([0], dtype=np.int64),
        "net_names": np.asarray(["net0"]),
        "candidate_name": np.asarray(["h"]),
        "candidate_net": np.asarray([0], dtype=np.int64),
        "candidate_edge_indptr": np.asarray([0, 1], dtype=np.int64),
        "candidate_edge_indices": np.asarray([0], dtype=np.int64),
        "pin_net": np.asarray([], dtype=np.int64),
        "pin_gx": np.asarray([], dtype=np.int64),
        "pin_gy": np.asarray([], dtype=np.int64),
    }

    report = write_guide_file(
        tmp_path / "union-all.guide",
        maps,
        [0],
        layer_names={"H": "metal3", "V": "metal2", "local": "metal2"},
        include_endpoint_boxes=False,
        union_guides={"net0": [GuideBox(20, 0, 30, 10, "metal2")]},
        union_guide_mode="all",
    )

    assert report["union_raw_guide_boxes"] == 1
    assert report["guide_boxes"] == 2


def test_main_source_preserving_overlay_alias_keeps_same_net_source_guides(tmp_path, monkeypatch):
    problem_path = tmp_path / "problem.npz"
    maps_path = tmp_path / "maps.npz"
    solution_path = tmp_path / "solution.npz"
    guide_path = tmp_path / "out.guide"
    report_path = tmp_path / "report.json"
    source_guide = tmp_path / "source.guide"
    source_guide.write_text("net0\n(\n20 0 30 10 metal2\n)\n", encoding="utf-8")
    problem_path.write_bytes(b"stub")
    maps_path.write_bytes(b"stub")
    solution_path.write_bytes(b"stub")

    fake_problem = SimpleNamespace(
        n_vars=1,
        metadata={
            "route_variables": 1,
            "layers": [
                {"name": "metal2", "direction": "VERTICAL", "routing_level": 2, "capacity_sum": 1},
                {"name": "metal3", "direction": "HORIZONTAL", "routing_level": 3, "capacity_sum": 1},
            ],
        },
        c=np.asarray([1.0]),
        a_ub=None,
        b_ub=None,
    )
    fake_maps = {
        "candidate_net": np.asarray([0], dtype=np.int64),
        "candidate_local_index": np.asarray([0], dtype=np.int64),
        "candidate_cost": np.asarray([1.0], dtype=float),
        "net_names": np.asarray(["net0"]),
        "candidate_name": np.asarray(["lp"]),
        "candidate_edge_indptr": np.asarray([0, 1], dtype=np.int64),
        "candidate_edge_indices": np.asarray([0], dtype=np.int64),
        "x_grid": np.asarray([0, 10], dtype=np.int64),
        "y_grid": np.asarray([0, 10], dtype=np.int64),
        "edge_direction": np.asarray(["H"]),
        "edge_x": np.asarray([0], dtype=np.int64),
        "edge_y": np.asarray([0], dtype=np.int64),
        "pin_net": np.asarray([], dtype=np.int64),
        "pin_gx": np.asarray([], dtype=np.int64),
        "pin_gy": np.asarray([], dtype=np.int64),
    }
    fake_solution = {
        "success": np.asarray(True),
        "x": np.asarray([1.0]),
        "backend": np.asarray("test"),
        "status": np.asarray("optimal"),
        "objective": np.asarray(1.0),
    }

    monkeypatch.setattr(apply_grt, "load_lp", lambda path: fake_problem)
    monkeypatch.setattr(
        apply_grt,
        "load_npz",
        lambda path: fake_solution if path == solution_path else fake_maps,
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "apply_grt.py",
            "--problem",
            str(problem_path),
            "--maps",
            str(maps_path),
            "--solution",
            str(solution_path),
            "--guide-out",
            str(guide_path),
            "--report",
            str(report_path),
            "--source-preserving-overlay-guide-file",
            str(source_guide),
        ],
    )

    assert apply_grt.main() == 0

    text = guide_path.read_text(encoding="utf-8")
    assert "0 0 20 10 metal3\n" in text
    assert "20 0 30 10 metal2\n" in text
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["source_preserving_overlay"] == {
        "enabled": True,
        "guide_file": str(source_guide),
        "union_guide_mode": "all",
    }
    assert report["guide"]["union_guide_file"] == str(source_guide)
    assert report["guide"]["union_guide_mode"] == "all"
