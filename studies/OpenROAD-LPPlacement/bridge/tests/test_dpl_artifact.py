from __future__ import annotations

import numpy as np

from orfs.extract_dpl import (
    Candidate,
    CellInfo,
    Rect,
    SegmentInfo,
    build_rows,
    build_candidate_capacity_links,
    build_transport_lp_arrays,
    generate_candidates,
    nearest_row_index,
    split_segments_into_bins,
    write_lp_npz,
)
from solvers.canon import load_lp
from solvers.lp import solve_lp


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


class FakeSite:
    def __init__(self, width: int, height: int):
        self._width = width
        self._height = height

    def getWidth(self) -> int:
        return self._width

    def getHeight(self) -> int:
        return self._height


class FakeRow:
    def __init__(self, name: str, x0: int, y0: int, x1: int, y1: int, site: FakeSite):
        self._name = name
        self._bbox = FakeBBox(x0, y0, x1, y1)
        self._site = site

    def getBBox(self) -> FakeBBox:
        return self._bbox

    def getName(self) -> str:
        return self._name

    def getOrient(self) -> str:
        return "R0"

    def getSite(self) -> FakeSite:
        return self._site


class FakeBlock:
    def __init__(self, rows: list[FakeRow]):
        self._rows = rows

    def getRows(self) -> list[FakeRow]:
        return self._rows


def test_dpl_transport_lp_artifact_roundtrip_and_solve(tmp_path):
    cells = [
        CellInfo(0, "u0", "A", 0.0, 0.0, 2, 2, None),
        CellInfo(1, "u1", "B", 2.0, 0.0, 1, 1, None),
    ]
    segments = [
        SegmentInfo(0, 0, 0, 2, 2, None),
        SegmentInfo(1, 0, 2, 3, 1, None),
    ]
    candidates = [
        Candidate(0, 0, 0.0, 0.0, 0.0, 0.0),
        Candidate(0, 1, 10.0, 2.0, 2.0, 0.0),
        Candidate(1, 0, 5.0, 1.0, 1.0, 0.0),
        Candidate(1, 1, 0.0, 2.0, 0.0, 0.0),
    ]
    arrays = build_transport_lp_arrays(
        "tiny_dpl",
        cells,
        segments,
        candidates,
        {"schema": "gpu-boyd.dpl.transport.v0"},
    )
    path = tmp_path / "tiny_dpl.npz"
    write_lp_npz(path, arrays)

    problem = load_lp(path)
    assert problem.n_vars == 4
    assert problem.n_rows == 4
    assert problem.nnz == 8
    np.testing.assert_allclose(problem.b_eq, [2.0, 1.0])
    np.testing.assert_allclose(problem.b_ub, [2.0, 1.0])

    result = solve_lp(problem, "scipy-highs", tol=1e-8)
    assert result.success, result.message
    assert result.objective == 0.0
    assert result.x is not None
    np.testing.assert_allclose(problem.a_eq @ result.x, problem.b_eq, atol=1e-8)
    assert np.all((problem.a_ub @ result.x) <= problem.b_ub + 1e-8)


def test_build_rows_uses_logical_y_rows_for_fragmented_db_rows():
    site = FakeSite(width=10, height=100)
    rows, site_width, row_height, skipped = build_rows(
        FakeBlock(
            [
                FakeRow("row0_a", 0, 0, 100, 100, site),
                FakeRow("row0_b", 200, 0, 300, 100, site),
                FakeRow("row1_a", 0, 100, 100, 200, site),
            ]
        ),
        Rect(0, 0, 300, 200),
    )

    assert site_width == 10
    assert row_height == 100
    assert skipped == []
    assert [(row.name, row.index, row.x0_site, row.x1_site) for row in rows] == [
        ("row0_a", 0, 0, 10),
        ("row0_b", 0, 20, 30),
        ("row1_a", 1, 0, 10),
    ]
    assert nearest_row_index(rows, 0) == 0.0
    assert nearest_row_index(rows, 100) == 1.0


def test_dpl_transport_lp_cell_unweighted_objective_scales_width_flow():
    cells = [CellInfo(0, "wide", "A", 0.0, 0.0, 4, 4, None)]
    segments = [SegmentInfo(0, 0, 0, 10, 10, None)]
    candidates = [Candidate(0, 0, 8.0, 8.0, 8.0, 0.0)]

    arrays = build_transport_lp_arrays(
        "tiny_dpl",
        cells,
        segments,
        candidates,
        {"schema": "gpu-boyd.dpl.transport.v0"},
        objective_mode="cell_unweighted",
    )
    np.testing.assert_allclose(arrays["c"], [2.0])

    width_weighted = build_transport_lp_arrays(
        "tiny_dpl",
        cells,
        segments,
        candidates,
        {"schema": "gpu-boyd.dpl.transport.v0"},
        objective_mode="width_weighted",
    )
    np.testing.assert_allclose(width_weighted["c"], [8.0])


def test_dpl_transport_lp_local_capacity_rows_charge_interval_overlap(tmp_path):
    cells = [CellInfo(0, "wide", "A", 0.0, 0.0, 4, 4, None)]
    placement_segments = [SegmentInfo(0, 0, 0, 4, 4, None)]
    capacity_segments = [
        SegmentInfo(0, 0, 0, 2, 2, None),
        SegmentInfo(1, 0, 2, 4, 2, None),
    ]
    candidates = [Candidate(0, 0, 0.0, 0.0, 0.0, 0.0)]
    links = build_candidate_capacity_links(cells, placement_segments, candidates, capacity_segments)

    arrays = build_transport_lp_arrays(
        "tiny_dpl_local_capacity",
        cells,
        placement_segments,
        candidates,
        {"schema": "gpu-boyd.dpl.transport.v0"},
        capacity_segments=capacity_segments,
        capacity_links=links,
    )
    path = tmp_path / "tiny_dpl_local_capacity.npz"
    write_lp_npz(path, arrays)
    problem = load_lp(path)

    assert problem.n_vars == 1
    assert problem.n_rows == 3
    assert problem.nnz == 3
    np.testing.assert_allclose(problem.b_eq, [4.0])
    np.testing.assert_allclose(problem.b_ub, [2.0, 2.0])
    np.testing.assert_allclose(problem.a_ub.toarray(), [[0.5], [0.5]])
    np.testing.assert_allclose(problem.a_ub @ np.asarray([4.0]), [2.0, 2.0])


def test_dpl_local_capacity_links_only_include_overlapping_bins():
    cells = [CellInfo(0, "wide", "A", 18.0, 0.0, 5, 5, None)]
    placement_segments = [SegmentInfo(0, 0, 0, 40, 40, None)]
    capacity_segments = [
        SegmentInfo(0, 0, 0, 10, 10, None),
        SegmentInfo(1, 0, 10, 20, 10, None),
        SegmentInfo(2, 0, 20, 30, 10, None),
        SegmentInfo(3, 0, 30, 40, 10, None),
    ]
    candidates = [Candidate(0, 0, 0.0, 18.0, 0.0, 0.0)]

    links = build_candidate_capacity_links(cells, placement_segments, candidates, capacity_segments)

    np.testing.assert_array_equal(links.indptr, [0, 2])
    np.testing.assert_array_equal(links.indices, [1, 2])
    np.testing.assert_allclose(links.overlap_sites, [2.0, 3.0])
    np.testing.assert_allclose(links.data, [0.4, 0.6])


def test_split_segments_into_bins_preserves_capacity_and_region():
    segments = [SegmentInfo(0, 3, 10, 21, 11, "r0")]

    binned = split_segments_into_bins(segments, bin_sites=4, min_bin_sites=1)

    assert [(seg.index, seg.row_index, seg.x0_site, seg.x1_site, seg.capacity_sites, seg.region) for seg in binned] == [
        (0, 3, 10, 14, 4, "r0"),
        (1, 3, 14, 18, 4, "r0"),
        (2, 3, 18, 21, 3, "r0"),
    ]


def test_capped_dpl_candidates_keep_nearest_segments():
    cells = [CellInfo(0, "u0", "A", 11.0, 0.0, 2, 2, None)]
    segments = [
        SegmentInfo(0, 0, 0, 4, 4, None),
        SegmentInfo(1, 0, 8, 12, 4, None),
        SegmentInfo(2, 0, 16, 20, 4, None),
        SegmentInfo(3, 1, 8, 12, 4, None),
    ]

    candidates, stats = generate_candidates(
        cells,
        segments,
        max_disp_x_sites=100.0,
        max_disp_y_rows=100.0,
        candidate_cap=2,
        x_weight=1.0,
        y_weight=10.0,
    )

    assert [candidate.segment_index for candidate in candidates] == [1, 2]
    assert stats["candidate_variables"] == 2
    assert stats["candidate_truncated_cell_count"] == 1


def test_local_capacity_candidate_anchors_can_be_narrower_than_cell_width():
    cells = [CellInfo(0, "wide", "A", 7.0, 0.0, 4, 4, None)]
    placement_segments = [SegmentInfo(0, 0, 0, 10, 10, None)]
    candidate_segments = [
        SegmentInfo(0, 0, 0, 2, 2, None),
        SegmentInfo(1, 0, 6, 8, 2, None),
    ]

    candidates, stats = generate_candidates(
        cells,
        candidate_segments,
        max_disp_x_sites=100.0,
        max_disp_y_rows=100.0,
        candidate_cap=0,
        x_weight=1.0,
        y_weight=10.0,
        placement_segments=placement_segments,
        candidate_segment_to_placement={0: 0, 1: 0},
        allow_wide_anchors=True,
    )

    assert stats["candidate_variables"] == 2
    assert [(candidate.segment_index, candidate.nearest_x_site) for candidate in candidates] == [(1, 6.0), (0, 1.0)]
