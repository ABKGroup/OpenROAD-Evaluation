from __future__ import annotations

import numpy as np

from orfs.analyze_dpl import PlacementArrays, compare_placements, row_index_by_y, score_segments, summarize_scored_placement
from orfs.measure_dpl import DPLMaps


class FakeBBox:
    def __init__(self, x0: int, y0: int, x1: int, y1: int):
        self._x0 = x0
        self._y0 = y0
        self._x1 = x1
        self._y1 = y1

    def xMin(self) -> int:
        return self._x0

    def yMin(self) -> int:
        return self._y0

    def xMax(self) -> int:
        return self._x1

    def yMax(self) -> int:
        return self._y1


class FakeRow:
    def __init__(self, x0: int, y0: int, x1: int, y1: int):
        self._bbox = FakeBBox(x0, y0, x1, y1)

    def getBBox(self) -> FakeBBox:
        return self._bbox


class FakeBlock:
    def __init__(self, rows: list[FakeRow]):
        self._rows = rows

    def getRows(self) -> list[FakeRow]:
        return self._rows


def make_maps() -> DPLMaps:
    return DPLMaps(
        cell_names=np.asarray(["u0", "u1", "u2"]),
        cell_x_site=np.asarray([0.0, 2.0, 3.0]),
        cell_y_row=np.asarray([0.0, 0.0, 0.0]),
        cell_width_sites=np.asarray([2, 2, 2], dtype=np.int64),
        cell_effective_width_sites=np.asarray([2, 2, 2], dtype=np.int64),
        segment_row=np.asarray([0, 0], dtype=np.int64),
        segment_x0_site=np.asarray([0, 2], dtype=np.int64),
        segment_x1_site=np.asarray([2, 4], dtype=np.int64),
        segment_capacity_sites=np.asarray([2, 2], dtype=np.int64),
        var_cell=np.asarray([0, 1], dtype=np.int64),
        var_segment=np.asarray([0, 1], dtype=np.int64),
        var_cost=np.asarray([0.0, 0.0]),
        var_nearest_x_site=np.asarray([0.0, 2.0]),
    )


def make_manifest() -> dict:
    return {
        "site_width_dbu": 100,
        "row_height_dbu": 500,
        "dbu_per_micron": 1000,
        "padding": {"left_sites": 0, "right_sites": 0},
        "max_displacement": {"x_sites": 500, "y_rows": 100},
        "core": {"x0": 0, "y0": 0, "x1": 1000, "y1": 500},
    }


def test_row_index_by_y_uses_unique_physical_rows():
    block = FakeBlock(
        [
            FakeRow(0, 0, 100, 100),
            FakeRow(200, 0, 300, 100),
            FakeRow(0, 100, 100, 200),
        ]
    )

    assert row_index_by_y(block, row_height=100) == {0: 0, 100: 1}


def test_score_segments_flags_bin_crossing_and_candidate_membership():
    maps = make_maps()
    placement = PlacementArrays(
        source="test",
        cell_left_site=np.asarray([0.0, 2.0, 3.0]),
        envelope_left_site=np.asarray([0.0, 2.0, 3.0]),
        cell_row=np.asarray([0, 0, 0], dtype=np.int64),
    )

    score = score_segments(maps, placement)

    np.testing.assert_array_equal(score.cell_to_segment, [0, 1, -1])
    assert score.reason.tolist() == ["ok", "ok", "crosses_bin_boundary"]
    np.testing.assert_array_equal(score.segment_used_sites, [2, 2])
    np.testing.assert_array_equal(score.segment_overflow_sites, [0, 0])
    np.testing.assert_array_equal(score.in_candidate_graph, [True, True, False])


def test_summarize_and_compare_placements_reports_delta():
    maps = make_maps()
    manifest = make_manifest()
    reference = PlacementArrays(
        source="stock",
        cell_left_site=np.asarray([0.0, 2.0, 3.0]),
        envelope_left_site=np.asarray([0.0, 2.0, 3.0]),
        cell_row=np.asarray([0, 0, 0], dtype=np.int64),
    )
    candidate = PlacementArrays(
        source="lp",
        cell_left_site=np.asarray([1.0, 2.0, 3.0]),
        envelope_left_site=np.asarray([1.0, 2.0, 3.0]),
        cell_row=np.asarray([0, 0, 0], dtype=np.int64),
    )

    reference_summary = summarize_scored_placement("stock", maps, reference, manifest, top_n=3)
    candidate_summary = summarize_scored_placement("lp", maps, candidate, manifest, top_n=3)
    comparison = compare_placements(maps, reference, reference_summary, candidate, candidate_summary, top_n=3)

    assert reference_summary["counts"]["cells_not_contained_by_single_segment"] == 1
    assert candidate_summary["displacement"]["total_microns"] == 0.1
    assert comparison["candidate_minus_reference_displacement_microns"]["total"] == 0.1
    assert comparison["cells_candidate_worse"] == 1
