from __future__ import annotations

from orfs.extract_ppl import (
    ExtractedPin,
    ExtractedSlot,
    Point,
    Rect,
    build_payload,
    candidate_slots_for_pin,
    hpwl,
    hpwl_cost_for_slot,
    infer_edge,
)
from solvers.lp import solve_lp
from solvers.ppl_lp import build_ppl_assignment_lp, summarize_solution


def test_infer_edge_uses_nearest_die_side():
    die = Rect(0, 0, 1000, 800)

    assert infer_edge(Point(5, 300), die) == "left"
    assert infer_edge(Point(990, 300), die) == "right"
    assert infer_edge(Point(400, 12), die) == "bottom"
    assert infer_edge(Point(400, 790), die) == "top"


def test_hpwl_cost_for_slot_replaces_only_candidate_pin():
    pin = ExtractedPin(
        name="io",
        net_name="n",
        io_type="INPUT",
        sig_type="SIGNAL",
        layer="metal5",
        edge="left",
        point=Point(0, 0),
        fixed_net_points=(Point(100, 100), Point(250, 180)),
    )
    near = ExtractedSlot("near", "io", "metal5", "left", Point(0, 0))
    far = ExtractedSlot("far", "other", "metal5", "right", Point(500, 500))

    assert hpwl([Point(100, 100), Point(250, 180), Point(0, 0)]) == 430
    assert hpwl_cost_for_slot(pin, near, dbu_per_cost_unit=10.0) == 43.0
    assert hpwl_cost_for_slot(pin, far, dbu_per_cost_unit=10.0) == 80.0


def test_build_payload_emits_real_assignment_lp_fields():
    pins = [
        ExtractedPin(
            name="a",
            net_name="na",
            io_type="INPUT",
            sig_type="SIGNAL",
            layer="metal5",
            edge="left",
            point=Point(0, 100),
            fixed_net_points=(Point(20, 100),),
        ),
        ExtractedPin(
            name="b",
            net_name="nb",
            io_type="OUTPUT",
            sig_type="SIGNAL",
            layer="metal6",
            edge="bottom",
            point=Point(100, 0),
            fixed_net_points=(Point(100, 40),),
        ),
    ]
    slots = [
        ExtractedSlot("sa", "a", "metal5", "left", Point(0, 100)),
        ExtractedSlot("sb", "b", "metal6", "bottom", Point(100, 0)),
    ]

    payload = build_payload(
        pins,
        slots,
        platform="nangate45",
        design_name="unit",
        label="ppl-test",
        source_odb="unit.odb",
        dbu_per_micron=10,
        die=Rect(0, 0, 200, 200),
        same_layer_only=True,
    )
    problem, summary = build_ppl_assignment_lp(payload)

    assert payload["schema"] == "gpu-boyd.m5.ppl-extract.v0"
    assert payload["extraction"]["cost_count"] == 2
    assert payload["stock_assignment"]["objective"] == 6.0
    assert payload["constraints"]["allowed_slots_by_pin"] == {"a": ["sa"], "b": ["sb"]}
    assert problem.n_vars == 2
    assert summary["counts"]["pin_count"] == 2

    result = solve_lp(problem, "scipy-highs", tol=1e-9)
    assert result.success
    report = summarize_solution(problem, result.x)
    assert report["assignments"]["a"][0]["slot"] == "sa"
    assert report["assignments"]["b"][0]["slot"] == "sb"


def test_candidate_slot_cap_preserves_stock_slot_and_ranks_by_distance():
    pin = ExtractedPin(
        name="p0",
        net_name="n0",
        io_type="INPUT",
        sig_type="SIGNAL",
        layer="metal5",
        edge="left",
        point=Point(0, 0),
        fixed_net_points=(Point(10, 0),),
    )
    slots = [
        ExtractedSlot("stock", "p0", "metal5", "left", Point(100, 0)),
        ExtractedSlot("near", "p1", "metal5", "left", Point(1, 0)),
        ExtractedSlot("far", "p2", "metal5", "left", Point(200, 0)),
        ExtractedSlot("other_layer", "p3", "metal6", "left", Point(0, 1)),
    ]

    selected, candidate_count = candidate_slots_for_pin(
        pin,
        slots,
        same_layer_only=True,
        same_edge_only=True,
        max_candidate_slots_per_pin=2,
        stock_slot_name="stock",
    )

    assert candidate_count == 3
    assert [slot.name for slot in selected] == ["near", "stock"]


def test_build_payload_records_candidate_slot_pruning():
    pins = [
        ExtractedPin(
            name="p0",
            net_name="n0",
            io_type="INPUT",
            sig_type="SIGNAL",
            layer="metal5",
            edge="left",
            point=Point(0, 0),
            fixed_net_points=(Point(10, 0),),
        )
    ]
    slots = [
        ExtractedSlot("stock", "p0", "metal5", "left", Point(100, 0)),
        ExtractedSlot("near", "p1", "metal5", "left", Point(1, 0)),
        ExtractedSlot("far", "p2", "metal5", "left", Point(200, 0)),
    ]

    payload = build_payload(
        pins,
        slots,
        platform="nangate45",
        design_name="unit",
        label="ppl-pruned",
        source_odb="unit.odb",
        dbu_per_micron=10,
        die=Rect(0, 0, 200, 200),
        max_candidate_slots_per_pin=2,
    )

    assert payload["constraints"]["allowed_slots_by_pin"] == {"p0": ["near", "stock"]}
    assert payload["extraction"]["cost_count"] == 2
    assert payload["extraction"]["candidate_policy"]["max_candidate_slots_per_pin"] == 2
    assert payload["extraction"]["candidate_policy"]["total_candidate_slots_before_cap"] == 3
    assert payload["extraction"]["candidate_policy"]["dropped_candidate_slots"] == 1
    assert "stock slot forced" in payload["extraction"]["candidate_policy"]["selection"]


def test_build_payload_adds_stock_change_penalty_to_nonstock_slots():
    pins = [
        ExtractedPin(
            name="p0",
            net_name="n0",
            io_type="INPUT",
            sig_type="SIGNAL",
            layer="metal5",
            edge="left",
            point=Point(0, 0),
            fixed_net_points=(Point(10, 0),),
        )
    ]
    slots = [
        ExtractedSlot("stock", "p0", "metal5", "left", Point(0, 0)),
        ExtractedSlot("near", "p1", "metal5", "left", Point(1, 0)),
    ]

    payload = build_payload(
        pins,
        slots,
        platform="nangate45",
        design_name="unit",
        label="ppl-penalty",
        source_odb="unit.odb",
        dbu_per_micron=10,
        die=Rect(0, 0, 200, 200),
        stock_change_penalty=0.25,
    )

    costs = {(row["pin"], row["slot"]): row for row in payload["costs"]}
    assert costs[("p0", "stock")]["stock_change_penalty"] == 0.0
    assert costs[("p0", "stock")]["cost"] == costs[("p0", "stock")]["hpwl_cost"]
    assert costs[("p0", "near")]["stock_change_penalty"] == 0.25
    assert costs[("p0", "near")]["cost"] == costs[("p0", "near")]["hpwl_cost"] + 0.25
    assert payload["extraction"]["candidate_policy"]["stock_change_penalty"] == 0.25
