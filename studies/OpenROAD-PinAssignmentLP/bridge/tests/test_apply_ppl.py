from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from orfs.apply_ppl import build_ppl_placements, load_l1_solution_x, write_place_pin_tcl
from solvers.ppl_lp import build_ppl_assignment_lp


def _payload() -> dict:
    return {
        "label": "apply",
        "design": {"platform": "nangate45", "design_name": "toy", "dbu_per_micron": 10},
        "pins": [{"name": "req_msg[0]"}, {"name": "resp"}],
        "slots": [
            {"name": "slot_0000_left_metal5_a", "layer": "metal5", "x_dbu": 0, "y_dbu": 20, "source_pin": "req_msg[0]"},
            {"name": "slot_0001_right_metal5_b", "layer": "metal5", "x_dbu": 100, "y_dbu": 40, "source_pin": "resp"},
        ],
        "costs": [
            {"pin": "req_msg[0]", "slot": "slot_0000_left_metal5_a", "cost": 1.0},
            {"pin": "req_msg[0]", "slot": "slot_0001_right_metal5_b", "cost": 9.0},
            {"pin": "resp", "slot": "slot_0000_left_metal5_a", "cost": 9.0},
            {"pin": "resp", "slot": "slot_0001_right_metal5_b", "cost": 2.0},
        ],
        "stock_assignment": {
            "objective": 3.0,
            "slot_by_pin": {"req_msg[0]": "slot_0000_left_metal5_a", "resp": "slot_0001_right_metal5_b"},
        },
    }


def test_build_ppl_placements_maps_integral_solution_to_slots():
    payload = _payload()
    problem, _ = build_ppl_assignment_lp(payload)
    x = np.asarray([1.0, 0.0, 0.0, 1.0])

    placements, summary = build_ppl_placements(payload=payload, problem=problem, x=x, tol=1e-6)

    assert summary["placement_count"] == 2
    assert summary["objective"] == 3.0
    assert summary["objective_delta_vs_stock"] == 0.0
    assert summary["changed_assignment_count_vs_stock"] == 0
    assert placements[0].pin == "req_msg[0]"
    assert placements[0].layer == "metal5"
    assert placements[0].x_um == 0.0
    assert placements[0].y_um == 2.0


def test_build_ppl_placements_reports_raw_hpwl_when_penalty_is_present():
    payload = _payload()
    for record in payload["costs"]:
        record["hpwl_cost"] = record["cost"]
        record["stock_change_penalty"] = 0.0
    # Make the non-stock slot for req_msg[0] carry an objective penalty while preserving raw HPWL.
    payload["costs"][1]["cost"] = 1.5
    payload["costs"][1]["hpwl_cost"] = 1.0
    payload["costs"][1]["stock_change_penalty"] = 0.5
    problem, _ = build_ppl_assignment_lp(payload)
    x = np.asarray([0.0, 1.0, 1.0, 0.0])

    placements, summary = build_ppl_placements(payload=payload, problem=problem, x=x, tol=1e-6)

    assert summary["changed_assignment_count_vs_stock"] == 2
    assert summary["objective"] == 10.5
    assert summary["hpwl_objective"] == 10.0
    assert summary["stock_hpwl_objective"] == 3.0
    assert summary["hpwl_objective_delta_vs_stock"] == 7.0
    assert {placement.pin for placement in placements} == {"req_msg[0]", "resp"}


def test_build_ppl_placements_rejects_fractional_solution():
    payload = _payload()
    problem, _ = build_ppl_assignment_lp(payload)
    x = np.asarray([0.5, 0.5, 0.0, 1.0])

    with pytest.raises(ValueError, match="fractional"):
        build_ppl_placements(payload=payload, problem=problem, x=x, tol=1e-6)


def test_write_place_pin_tcl_quotes_pin_names_and_checks_counts(tmp_path: Path):
    payload = _payload()
    problem, _ = build_ppl_assignment_lp(payload)
    placements, _ = build_ppl_placements(payload=payload, problem=problem, x=np.asarray([1.0, 0.0, 0.0, 1.0]), tol=1e-6)
    out = tmp_path / "apply.tcl"

    write_place_pin_tcl(out, placements, placed_status=True)

    text = out.read_text(encoding="utf-8")
    assert "set ::gpu_boyd_m5ppl_expected_pins 2" in text
    assert "place_pin -pin_name {req_msg[0]}" in text
    assert "-location [list 0 2]" in text
    assert "-placed_status" in text
    assert "all_pins_placed" in text


def test_load_l1_solution_x_reads_first_successful_non_warmup(tmp_path: Path):
    path = tmp_path / "results.json"
    path.write_text(
        json.dumps(
            {
                "raw_results": [
                    {"backend": "scipy-highs", "success": True, "warmup": True, "x": [9.0]},
                    {"backend": "scipy-highs", "success": True, "warmup": False, "x": [1.0, 0.0]},
                ]
            }
        ),
        encoding="utf-8",
    )

    np.testing.assert_allclose(load_l1_solution_x(path, backend="scipy-highs"), [1.0, 0.0])
