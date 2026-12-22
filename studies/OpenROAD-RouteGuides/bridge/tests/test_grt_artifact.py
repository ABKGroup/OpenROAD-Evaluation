from __future__ import annotations

import numpy as np

from orfs.extract_grt import (
    CandidateTree,
    GuideBox,
    GridGraph,
    NetInfo,
    PinInfo,
    add_guide_file_candidates,
    apply_capacity_mode_to_layer,
    capacity_audit,
    build_all_candidates,
    build_candidate_trees_for_net,
    build_mcf_lp,
    extract_signal_nets,
    grid_boundary,
    guide_box_edge_ids,
    h_edge_id,
    manhattan_edge_ids,
    parse_edge_capacity_csv,
    parse_grt_log,
    v_edge_id,
)
from orfs.analyze_grt import analyze_solution
from solvers.canon import save_lp
from solvers.lp import solve_lp, write_solution_npz


def test_manhattan_edge_ids_hv_and_vh():
    nx = 4
    ny = 3
    hv = manhattan_edge_ids((0, 0), (2, 2), nx, ny, "hv")
    vh = manhattan_edge_ids((0, 0), (2, 2), nx, ny, "vh")

    assert hv == [
        h_edge_id(0, 0, nx, ny),
        h_edge_id(1, 0, nx, ny),
        v_edge_id(2, 0, nx, ny),
        v_edge_id(2, 1, nx, ny),
    ]
    assert vh == [
        v_edge_id(0, 0, nx, ny),
        v_edge_id(0, 1, nx, ny),
        h_edge_id(0, 2, nx, ny),
        h_edge_id(1, 2, nx, ny),
    ]


def test_candidate_generation_dedupes_straight_two_pin_route():
    nx = 5
    ny = 5
    edge_lengths = np.ones((nx - 1) * ny + nx * (ny - 1), dtype=float)

    candidates = build_candidate_trees_for_net(
        0,
        [(1, 2), (4, 2)],
        nx,
        ny,
        edge_lengths,
        candidate_limit=8,
    )

    assert len(candidates) == 1
    assert candidates[0].cost == 3.0
    assert candidates[0].edge_ids == (
        h_edge_id(1, 2, nx, ny),
        h_edge_id(2, 2, nx, ny),
        h_edge_id(3, 2, nx, ny),
    )


def test_hanan_candidate_generation_adds_three_pin_steiner_topology():
    nx = 5
    ny = 5
    edge_lengths = np.ones((nx - 1) * ny + nx * (ny - 1), dtype=float)
    terminals = [(0, 0), (1, 3), (3, 1)]

    manhattan = build_candidate_trees_for_net(
        0,
        terminals,
        nx,
        ny,
        edge_lengths,
        candidate_limit=0,
    )
    hanan = build_candidate_trees_for_net(
        0,
        terminals,
        nx,
        ny,
        edge_lengths,
        candidate_limit=0,
        candidate_generator="hanan",
    )

    assert min(candidate.cost for candidate in manhattan) == 7.0
    best_hanan = min(hanan, key=lambda candidate: candidate.cost)
    assert best_hanan.cost == 6.0
    assert best_hanan.edge_ids == (
        h_edge_id(0, 0, nx, ny),
        h_edge_id(1, 1, nx, ny),
        h_edge_id(2, 1, nx, ny),
        v_edge_id(1, 0, nx, ny),
        v_edge_id(1, 1, nx, ny),
        v_edge_id(1, 2, nx, ny),
    )
    assert any(candidate.name.startswith("hanan") for candidate in hanan)


def test_build_all_candidates_adds_zero_edge_local_candidate():
    graph = GridGraph(
        x_grid=np.asarray([0, 10], dtype=np.int64),
        y_grid=np.asarray([0, 10], dtype=np.int64),
        edge_direction=np.asarray(["H", "H"]),
        edge_x=np.asarray([0, 0], dtype=np.int64),
        edge_y=np.asarray([0, 0], dtype=np.int64),
        edge_capacity=np.ones(2, dtype=float),
        edge_capacity_exported=np.ones(2, dtype=float),
        edge_length_microns=np.ones(2, dtype=float),
        capacity_mode="odb-exported",
        capacity_multiplier=1.0,
        capacity_source="test",
        layers=(),
    )
    nets = [
        NetInfo(
            0,
            "local_net",
            (
                PinInfo("u0/a", "iterm", 1, 1, 0, 0),
                PinInfo("u1/a", "iterm", 2, 2, 0, 0),
            ),
        )
    ]

    candidates, stats = build_all_candidates(
        nets,
        graph,
        candidate_limit=12,
        candidate_generator="hanan",
        hanan_point_limit=16,
    )

    assert candidates == [CandidateTree(0, 0, "local", (), 0.0)]
    assert stats["candidate_variables"] == 1
    assert stats["local_candidate_variables"] == 1
    assert stats["zero_candidate_net_count"] == 0

    problem = build_mcf_lp(
        "local_only",
        n_nets=1,
        edge_capacity=graph.edge_capacity,
        candidates=candidates,
        metadata={"schema": "test"},
        overflow_penalty=100.0,
    )
    assert problem.n_vars == 1
    assert problem.a_ub.shape == (0, 1)
    result = solve_lp(problem, "scipy-highs", tol=1e-8)
    assert result.success, result.message
    assert result.objective == 0.0


def test_guide_box_edge_ids_converts_multigcell_boxes_by_layer_direction():
    graph = GridGraph(
        x_grid=np.asarray([0, 10, 20, 30], dtype=np.int64),
        y_grid=np.asarray([0, 10, 20], dtype=np.int64),
        edge_direction=np.asarray(["H"] * 9 + ["V"] * 8),
        edge_x=np.zeros(17, dtype=np.int64),
        edge_y=np.zeros(17, dtype=np.int64),
        edge_capacity=np.ones(17, dtype=float),
        edge_capacity_exported=np.ones(17, dtype=float),
        edge_length_microns=np.ones(17, dtype=float),
        capacity_mode="odb-exported",
        capacity_multiplier=1.0,
        capacity_source="test",
        layers=(
            {"name": "metal3", "direction": "HORIZONTAL"},
            {"name": "metal4", "direction": "VERTICAL"},
        ),
    )

    assert guide_box_edge_ids(GuideBox(0, 0, 30, 10, "metal3"), graph, {"metal3": "HORIZONTAL"}) == (
        h_edge_id(0, 0, graph.nx, graph.ny),
        h_edge_id(1, 0, graph.nx, graph.ny),
    )
    assert guide_box_edge_ids(GuideBox(10, 0, 20, 20, "metal4"), graph, {"metal4": "VERTICAL"}) == (
        v_edge_id(1, 0, graph.nx, graph.ny),
    )
    assert guide_box_edge_ids(GuideBox(0, 0, 10, 10, "metal3"), graph, {"metal3": "HORIZONTAL"}) == ()


def test_guide_box_edge_ids_matches_reference_scan_on_boundary_cases():
    graph = GridGraph(
        x_grid=np.asarray([0, 10, 25, 40], dtype=np.int64),
        y_grid=np.asarray([0, 8, 18, 30], dtype=np.int64),
        edge_direction=np.asarray(["H"] * 12 + ["V"] * 12),
        edge_x=np.zeros(24, dtype=np.int64),
        edge_y=np.zeros(24, dtype=np.int64),
        edge_capacity=np.ones(24, dtype=float),
        edge_capacity_exported=np.ones(24, dtype=float),
        edge_length_microns=np.ones(24, dtype=float),
        capacity_mode="odb-exported",
        capacity_multiplier=1.0,
        capacity_source="test",
        layers=(
            {"name": "metal3", "direction": "HORIZONTAL"},
            {"name": "metal4", "direction": "VERTICAL"},
        ),
    )

    def reference(box: GuideBox, layer_directions: dict[str, str]) -> tuple[int, ...]:
        direction = layer_directions.get(box.layer)
        edges: list[int] = []
        if direction == "HORIZONTAL":
            for y in range(graph.ny):
                cell_y0 = grid_boundary(graph.y_grid, y)
                cell_y1 = grid_boundary(graph.y_grid, y + 1)
                if cell_y0 < box.y0 or cell_y1 > box.y1:
                    continue
                for x in range(graph.nx - 1):
                    edge_x0 = grid_boundary(graph.x_grid, x)
                    edge_x1 = grid_boundary(graph.x_grid, x + 2)
                    if edge_x0 >= box.x0 and edge_x1 <= box.x1:
                        edges.append(h_edge_id(x, y, graph.nx, graph.ny))
        elif direction == "VERTICAL":
            for x in range(graph.nx):
                cell_x0 = grid_boundary(graph.x_grid, x)
                cell_x1 = grid_boundary(graph.x_grid, x + 1)
                if cell_x0 < box.x0 or cell_x1 > box.x1:
                    continue
                for y in range(graph.ny - 1):
                    edge_y0 = grid_boundary(graph.y_grid, y)
                    edge_y1 = grid_boundary(graph.y_grid, y + 2)
                    if edge_y0 >= box.y0 and edge_y1 <= box.y1:
                        edges.append(v_edge_id(x, y, graph.nx, graph.ny))
        return tuple(sorted(set(edges)))

    layer_directions = {"metal3": "HORIZONTAL", "metal4": "VERTICAL"}
    boxes = [
        GuideBox(0, 0, 40, 8, "metal3"),
        GuideBox(10, 0, 40, 18, "metal3"),
        GuideBox(1, 0, 40, 18, "metal3"),
        GuideBox(0, 0, 25, 8, "metal3"),
        GuideBox(0, 8, 40, 30, "metal4"),
        GuideBox(10, 0, 25, 30, "metal4"),
        GuideBox(0, 1, 40, 30, "metal4"),
        GuideBox(0, 0, 10, 8, "metal3"),
        GuideBox(0, 0, 40, 8, "unknown"),
    ]

    for box in boxes:
        assert guide_box_edge_ids(box, graph, layer_directions) == reference(box, layer_directions)


def test_add_guide_file_candidates_adds_nonduplicate_source_topology(tmp_path):
    graph = GridGraph(
        x_grid=np.asarray([0, 10, 20, 30], dtype=np.int64),
        y_grid=np.asarray([0, 10], dtype=np.int64),
        edge_direction=np.asarray(["H"] * 6 + ["V"] * 4),
        edge_x=np.zeros(10, dtype=np.int64),
        edge_y=np.zeros(10, dtype=np.int64),
        edge_capacity=np.ones(10, dtype=float),
        edge_capacity_exported=np.ones(10, dtype=float),
        edge_length_microns=np.ones(10, dtype=float),
        capacity_mode="odb-exported",
        capacity_multiplier=1.0,
        capacity_source="test",
        layers=({"name": "metal3", "direction": "HORIZONTAL"},),
    )
    nets = [
        NetInfo(
            0,
            "net0",
            (
                PinInfo("a", "iterm", 0, 0, 0, 0),
                PinInfo("b", "iterm", 20, 0, 2, 0),
            ),
        ),
        NetInfo(
            1,
            "net1",
            (
                PinInfo("a", "iterm", 0, 0, 0, 0),
                PinInfo("b", "iterm", 0, 0, 0, 0),
            ),
        ),
    ]
    existing = [CandidateTree(0, 0, "hv", (h_edge_id(0, 0, graph.nx, graph.ny),), 1.0)]
    guide_path = tmp_path / "route.guide"
    guide_path.write_text(
        "net0\n"
        "(\n"
        "0 0 30 10 metal3\n"
        ")\n"
        "net1\n"
        "(\n"
        "0 0 10 10 metal3\n"
        ")\n",
        encoding="utf-8",
    )

    combined, stats = add_guide_file_candidates(existing, nets, graph, guide_path)

    assert len(combined) == 2
    assert combined[1].name == "guide-file"
    assert combined[1].edge_ids == (
        h_edge_id(0, 0, graph.nx, graph.ny),
        h_edge_id(1, 0, graph.nx, graph.ny),
    )
    assert stats["guide_candidate_variables_added"] == 1
    assert stats["guide_candidate_empty_edge_nets"] == 1
    assert stats["guide_candidate_duplicate_nets"] == 0


class _FakeGrid:
    def getGridX(self):
        return [0, 10]

    def getGridY(self):
        return [0, 10]

    def getXIdx(self, x):
        return 0 if x < 10 else 1

    def getYIdx(self, y):
        return 0 if y < 10 else 1


class _FakeITerm:
    def __init__(self, name, x, y):
        self._name = name
        self._x = x
        self._y = y

    def getName(self):
        return self._name

    def getAvgXY(self):
        return (True, self._x, self._y)


class _FakeNet:
    def __init__(self, name, *, guides, points, sigtype="SIGNAL"):
        self._name = name
        self._guides = guides
        self._points = points
        self._sigtype = sigtype

    def getName(self):
        return self._name

    def getSigType(self):
        return self._sigtype

    def getGuides(self):
        return range(self._guides)

    def getITerms(self):
        return [_FakeITerm(f"{self._name}/{idx}", x, y) for idx, (x, y) in enumerate(self._points)]

    def getBTerms(self):
        return []


class _FakeBlock:
    def __init__(self, nets):
        self._nets = nets
        self._grid = _FakeGrid()

    def getGCellGrid(self):
        return self._grid

    def getNets(self):
        return self._nets


def test_extract_signal_nets_can_filter_to_guided_local_nets():
    block = _FakeBlock(
        [
            _FakeNet("guided_local", guides=1, points=[(1, 1), (2, 2)]),
            _FakeNet("unguided_global", guides=0, points=[(1, 1), (11, 1)]),
            _FakeNet("guided_global", guides=1, points=[(1, 1), (11, 1)]),
            _FakeNet("vdd", guides=1, points=[(1, 1), (11, 1)], sigtype="POWER"),
        ]
    )

    nets, counts = extract_signal_nets(
        block,
        max_nets=0,
        max_pins=64,
        net_source="guides",
        include_local_nets=True,
    )

    assert [net.name for net in nets] == ["guided_global", "guided_local"]
    assert counts["no_guides_skipped"] == 1
    assert counts["non_signal_skipped"] == 1
    assert counts["local_nets_included"] == 1
    assert counts["small_or_collapsed_skipped"] == 0


def test_build_mcf_lp_with_overflow_slacks_solves():
    edge_capacity = np.ones(4, dtype=float)
    candidates = [
        CandidateTree(0, 0, "a", (0, 1), 2.0),
        CandidateTree(1, 0, "c", (0, 1), 2.0),
    ]
    problem = build_mcf_lp(
        "tiny_grt",
        n_nets=2,
        edge_capacity=edge_capacity,
        candidates=candidates,
        metadata={"schema": "test"},
        overflow_penalty=100.0,
    )

    assert problem.n_vars == 4
    assert problem.a_eq.shape == (2, 4)
    assert problem.a_ub.shape == (2, 4)
    assert problem.metadata["overflow_slack_variables"] == 2

    result = solve_lp(problem, "scipy-highs", tol=1e-8)
    assert result.success, result.message
    assert result.objective is not None
    assert result.objective == 204.0


def test_parse_grt_log(tmp_path):
    log = tmp_path / "5_1_grt.log"
    log.write_text(
        """
[INFO GRT-0096] Final congestion report:
Layer         Resource        Demand        Usage (%)    Max H / Max V / Total Congestion
metal2             957           543           56.74%             0 /  0 /  0
Total             6258          1382           22.08%             0 /  1 /  2
[INFO GRT-0053] Routing resources analysis:
Layer     Direction    Resources     Resources    Reduction (%)
metal2     Vertical         2013           957          52.46%
[INFO GRT-0018] Total wirelength: 6771 um
[INFO GRT-0014] Routed nets: 649
"""
    )

    parsed = parse_grt_log(log)
    assert parsed["total_wirelength_um"] == 6771.0
    assert parsed["routed_nets"] == 649
    assert parsed["final_congestion_total"]["resource"] == 6258
    assert parsed["final_congestion_total"]["total_overflow"] == 2
    assert parsed["routing_resources_by_layer"]["metal2"]["derated"] == 957
    assert parsed["final_congestion_by_layer"]["metal2"]["demand"] == 543

    audit = capacity_audit(
        ({"name": "metal2", "direction": "VERTICAL", "exported_capacity_sum": 2123.0},),
        parsed,
    )
    assert audit["layers"][0]["export_minus_derated"] == 1166.0
    assert audit["totals"]["log_derated_sum"] == 957.0
    assert audit["totals"]["used_capacity_sum"] == 2123.0


def test_log_derated_capacity_mode_scales_layer_to_fast_route_resource():
    exported = np.asarray([10.0, 20.0, 30.0])
    used, info = apply_capacity_mode_to_layer(
        exported,
        layer_name="metal2",
        capacity_mode="log-derated-scale",
        baseline={
            "final_congestion_by_layer": {
                "metal2": {
                    "resource": 30,
                }
            }
        },
    )

    assert np.allclose(used, np.asarray([5.0, 10.0, 15.0]))
    assert info["capacity_mode"] == "log-derated-scale"
    assert info["capacity_source"] == "log_final_resource"
    assert info["capacity_sum"] == 30.0
    assert info["capacity_scale"] == 0.5
    assert info["capacity_multiplier"] == 1.0
    assert info["capacity_sum_before_multiplier"] == 30.0


def test_capacity_multiplier_tightens_log_derated_layer_after_resource_scaling():
    exported = np.asarray([10.0, 20.0, 30.0])
    used, info = apply_capacity_mode_to_layer(
        exported,
        layer_name="metal2",
        capacity_mode="log-derated-scale",
        baseline={
            "final_congestion_by_layer": {
                "metal2": {
                    "resource": 30,
                }
            }
        },
        capacity_multiplier=0.8,
    )

    assert np.allclose(used, np.asarray([4.0, 8.0, 12.0]))
    assert info["capacity_sum_before_multiplier"] == 30.0
    assert info["capacity_multiplier"] == 0.8
    assert info["capacity_sum"] == 24.0


def test_parse_edge_capacity_csv(tmp_path):
    csv_path = tmp_path / "edges.csv"
    csv_path.write_text(
        "direction,x,y,layer,layer_name,capacity,reduction,real_capacity,usage,overflow\n"
        "H,0,1,3,metal3,7,2,9,5,0\n"
        "V,2,0,2,metal2,4,1,5,6,2\n",
        encoding="utf-8",
    )

    parsed = parse_edge_capacity_csv(csv_path)

    assert parsed[("H", 3)][(0, 1)]["layer_name"] == "metal3"
    assert parsed[("H", 3)][(0, 1)]["capacity"] == 7.0
    assert parsed[("H", 3)][(0, 1)]["reduction"] == 2.0
    assert parsed[("V", 2)][(2, 0)]["usage"] == 6.0
    assert parsed[("V", 2)][(2, 0)]["overflow"] == 2.0


def test_analyze_grt_solution_writes_usage_and_dual_summary(tmp_path):
    edge_capacity = np.ones(4, dtype=float)
    candidates = [
        CandidateTree(0, 0, "a", (0, 1), 2.0),
        CandidateTree(1, 0, "c", (0, 1), 2.0),
    ]
    problem = build_mcf_lp(
        "tiny_grt",
        n_nets=2,
        edge_capacity=edge_capacity,
        candidates=candidates,
        metadata={"schema": "test"},
        overflow_penalty=100.0,
    )
    problem_path = tmp_path / "tiny.lp.npz"
    save_lp(problem, problem_path)
    result = solve_lp(problem, "scipy-highs", tol=1e-8)
    assert result.success, result.message
    solution_path = tmp_path / "tiny.solution.npz"
    write_solution_npz(solution_path, problem, result, tol=1e-8)
    maps_path = tmp_path / "tiny.maps.npz"
    np.savez_compressed(
        maps_path,
        schema=np.asarray("gpu-boyd.grt.mcf.v0"),
        x_grid=np.asarray([0, 1, 2], dtype=np.int64),
        y_grid=np.asarray([0, 1], dtype=np.int64),
        edge_direction=np.asarray(["H", "H", "V", "V"]),
        edge_x=np.asarray([0, 1, 0, 1], dtype=np.int64),
        edge_y=np.asarray([0, 0, 0, 0], dtype=np.int64),
        edge_capacity=edge_capacity,
        edge_length_microns=np.ones(4, dtype=float),
        capacity_edge_ids=np.asarray([0, 1], dtype=np.int64),
    )

    analyzed = analyze_solution(problem_path, maps_path, solution_path)

    assert analyzed["summary"]["total_overflow"] == 2.0
    assert analyzed["summary"]["slack_cost"] == 200.0
    assert analyzed["summary"]["dual_prices_available"]
    assert analyzed["edges"][0]["usage"] == 2.0
    assert analyzed["edges"][2]["used_by_lp"] is False
