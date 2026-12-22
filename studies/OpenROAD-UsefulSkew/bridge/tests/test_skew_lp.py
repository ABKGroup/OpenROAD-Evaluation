from __future__ import annotations

import numpy as np

from solvers.skew_lp import build_useful_skew_lp, summarize_solution


def _report(path_type: str, checks: list[dict]):
    rows = []
    for check in checks:
        rows.append(
            {
                "path_type": path_type,
                "path_group": "core_clock",
                "source_clock": "clk",
                "target_clock": "clk",
                "source_clock_edge": "rise",
                "target_clock_edge": "rise",
                **check,
            }
        )
    return {"checks": rows}


def test_build_useful_skew_lp_maximizes_common_sampled_slack():
    setup = _report(
        "max",
        [
            {
                "startpoint": "regA/Q",
                "endpoint": "regB/D",
                "slack": 10.0e-12,
            }
        ],
    )
    hold = _report(
        "min",
        [
            {
                "startpoint": "regA/Q",
                "endpoint": "regB/D",
                "slack": 0.0,
            }
        ],
    )

    problem, summary = build_useful_skew_lp(
        setup,
        hold,
        skew_bound_ps=10.0,
        problem_name="toy-skew",
    )

    assert problem.name == "toy-skew"
    assert problem.n_vars == 3
    assert problem.n_rows == 2
    assert problem.nnz == 6
    assert summary["counts"]["register_count"] == 2
    assert summary["counts"]["setup_constraint_count"] == 1
    assert summary["counts"]["hold_constraint_count"] == 1
    assert summary["slack_ps"]["current_common_slack_after_margin"]["min"] == 0.0

    dense = problem.a_ub.toarray()
    np.testing.assert_allclose(dense[0], [1.0, -1.0, 1.0])
    np.testing.assert_allclose(dense[1], [-1.0, 1.0, 1.0])
    np.testing.assert_allclose(problem.b_ub, [10.0, 0.0])
    np.testing.assert_allclose(problem.c, [0.0, 0.0, -1.0])

    report = summarize_solution(problem, np.asarray([2.5, -2.5, 5.0]))
    assert report["achieved_common_slack_ps"] == 5.0
    assert report["common_slack_improvement_ps"] == 5.0
    assert report["changed_register_count"] == 2
    assert report["timing_row_lhs_minus_rhs"]["max"] == 0.0
    assert len(report["binding_constraints"]) == 2


def test_useful_skew_lp_filters_nonsequential_and_wrong_group_checks():
    setup = _report(
        "max",
        [
            {"startpoint": "regA/Q", "endpoint": "out", "slack": 1.0e-12},
            {"startpoint": "regA/Q", "endpoint": "regB/D", "path_group": "async", "slack": 2.0e-12},
            {"startpoint": "regA/Q", "endpoint": "regB/D", "slack": 3.0e-12},
        ],
    )
    hold = _report("min", [{"startpoint": "regA/Q", "endpoint": "regB/D", "slack": 4.0e-12}])

    problem, summary = build_useful_skew_lp(setup, hold, skew_bound_ps=20.0)

    assert problem.n_rows == 2
    assert summary["counts"]["setup_constraint_count"] == 1
    assert summary["counts"]["dropped_setup_check_reasons"] == {
        "nonsequential_endpoint": 1,
        "wrong_path_group": 1,
    }
