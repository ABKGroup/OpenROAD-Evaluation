from __future__ import annotations

import json
from pathlib import Path

import pytest

from orfs.emit_ppl_hook import emit_hook, load_validated_apply


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _apply_report(tmp_path: Path, tcl_path: Path, *, ok: bool = True) -> Path:
    path = tmp_path / "apply.json"
    _write_json(
        path,
        {
            "schema": "gpu-boyd.m5.ppl-apply.v0",
            "summary": {
                "placement_count": 2,
                "changed_assignment_count_vs_stock": 1,
                "objective": 10.0,
                "stock_objective": 12.0,
                "objective_delta_vs_stock": -2.0,
                "hpwl_objective": 9.5,
                "stock_hpwl_objective": 12.0,
                "hpwl_objective_delta_vs_stock": -2.5,
            },
            "tcl": str(tcl_path),
            "apply_result": {
                "ok": ok,
                "location_check": {"ok": ok},
            },
        },
    )
    return path


def test_emit_ppl_hook_wraps_validated_place_pin_tcl(tmp_path: Path):
    place_pin_tcl = tmp_path / "apply.tcl"
    place_pin_tcl.write_text("set ::gpu_boyd_m5ppl_expected_pins 2\n", encoding="utf-8")
    report_path = _apply_report(tmp_path, place_pin_tcl)

    report, source_tcl = load_validated_apply(report_path, allow_unvalidated=False)
    out = tmp_path / "post_iop.tcl"
    emit_hook(
        apply_report_path=report_path,
        apply_report=report,
        source_tcl=source_tcl,
        out=out,
        label="unit",
    )

    text = out.read_text(encoding="utf-8")
    assert "gpu-boyd m5ppl: applying 2 LP-selected IO pin placements (unit)" in text
    assert f"source {{{place_pin_tcl.resolve()}}}" in text
    assert "gpu_boyd_m5ppl_post_iop_hook.rpt" in text
    assert "all_pins_placed" in text
    assert "hpwl_objective\\t9.5" in text
    assert "stock_hpwl_objective\\t12.0" in text
    assert "hpwl_objective_delta_vs_stock\\t-2.5" in text
    assert "orfs_write_db $gpu_boyd_m5ppl_odb" in text
    assert "write_pin_placement \"$::env(RESULTS_DIR)/3_2_place_iop.tcl\" -placed_status" in text


def test_emit_ppl_hook_rejects_failed_validation(tmp_path: Path):
    place_pin_tcl = tmp_path / "apply.tcl"
    place_pin_tcl.write_text("", encoding="utf-8")
    report_path = _apply_report(tmp_path, place_pin_tcl, ok=False)

    with pytest.raises(ValueError, match="Refusing to emit hook"):
        load_validated_apply(report_path, allow_unvalidated=False)
