from __future__ import annotations

import numpy as np

from solvers.lp import solve_lp
from solvers.ppl_lp import build_ppl_assignment_lp, summarize_solution


def test_build_ppl_assignment_lp_from_cost_matrix():
    payload = {
        "label": "unit",
        "design": {"platform": "nangate45", "design_name": "toy"},
        "pins": [{"name": "a"}, {"name": "b"}, {"name": "c"}],
        "slots": [{"name": "s0"}, {"name": "s1"}, {"name": "s2"}, {"name": "s3"}],
        "cost_matrix": [
            [3.0, 1.0, 9.0, 9.0],
            [2.0, 8.0, 1.0, 9.0],
            [9.0, 9.0, 2.0, 1.0],
        ],
        "constraints": {
            "allowed_slots_by_pin": {
                "a": ["s0", "s1"],
                "b": ["s0", "s2"],
                "c": ["s2", "s3"],
            }
        },
    }

    problem, summary = build_ppl_assignment_lp(payload)

    assert problem.name == "nangate45-toy-unit"
    assert problem.n_vars == 6
    assert problem.n_rows == 7
    assert problem.nnz == 12
    assert summary["counts"]["pin_count"] == 3
    assert summary["counts"]["slot_capacity_row_count"] == 4
    assert summary["counts"]["infeasible_pin_count"] == 0
    assert problem.a_eq.shape == (3, 6)
    assert problem.a_ub.shape == (4, 6)

    result = solve_lp(problem, "scipy-highs", tol=1e-9)
    assert result.success
    assert result.objective == 3.0
    report = summarize_solution(problem, result.x)
    assert report["fractional_pin_count"] == 0
    assert report["assignments"]["a"][0]["slot"] == "s1"
    assert report["assignments"]["b"][0]["slot"] == "s2"
    assert report["assignments"]["c"][0]["slot"] == "s3"
    assert report["eq_lhs_minus_rhs"]["max"] == 0.0
    assert report["slot_capacity_excess"]["max"] <= 0.0


def test_build_ppl_assignment_lp_enforces_mirrored_pin_pair():
    payload = {
        "label": "mirror",
        "design": {"platform": "nangate45", "design_name": "toy"},
        "pins": ["left_pin", "right_pin"],
        "slots": [
            {"name": "L0", "mirror_slot": "R0"},
            {"name": "L1", "mirror_slot": "R1"},
            {"name": "R0", "mirror_slot": "L0"},
            {"name": "R1", "mirror_slot": "L1"},
        ],
        "costs": [
            {"pin": "left_pin", "slot": "L0", "cost": 0.0},
            {"pin": "left_pin", "slot": "L1", "cost": 10.0},
            {"pin": "right_pin", "slot": "R0", "cost": 5.0},
            {"pin": "right_pin", "slot": "R1", "cost": 0.0},
        ],
        "constraints": {
            "allowed_slots_by_pin": {
                "left_pin": ["L0", "L1"],
                "right_pin": ["R0", "R1"],
            },
            "mirrored_pin_pairs": [{"pin_a": "left_pin", "pin_b": "right_pin"}],
        },
    }

    problem, summary = build_ppl_assignment_lp(payload)

    assert problem.n_vars == 4
    assert summary["counts"]["mirrored_pair_count"] == 1
    assert summary["counts"]["mirrored_pair_row_count"] == 2

    result = solve_lp(problem, "scipy-highs", tol=1e-9)
    assert result.success
    assert result.objective == 5.0
    report = summarize_solution(problem, result.x)
    assert report["assignments"]["left_pin"][0]["slot"] == "L0"
    assert report["assignments"]["right_pin"][0]["slot"] == "R0"
    assert report["eq_lhs_minus_rhs"]["max"] == 0.0
    assert report["eq_lhs_minus_rhs"]["min"] == 0.0


def test_build_ppl_assignment_lp_marks_infeasible_pin():
    payload = {
        "pins": ["a"],
        "slots": ["s0"],
        "costs": [{"pin": "a", "slot": "s0", "cost": 1.0}],
        "constraints": {"excluded_slots": ["s0"]},
    }

    problem, summary = build_ppl_assignment_lp(payload)

    assert problem.n_vars == 0
    assert summary["counts"]["infeasible_pin_count"] == 1
    assert summary["infeasible_pins"] == ["a"]
    np.testing.assert_allclose(problem.b_eq, [1.0])
