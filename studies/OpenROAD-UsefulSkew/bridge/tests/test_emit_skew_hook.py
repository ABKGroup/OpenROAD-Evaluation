from __future__ import annotations

import json
from pathlib import Path

import pytest

from orfs.emit_skew_hook import emit_hook, load_validated_plan


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _plan(tmp_path: Path, tcl_path: Path) -> Path:
    path = tmp_path / "plan.json"
    _write_json(
        path,
        {
            "schema": "gpu-boyd.m4.skew-apply.v0",
            "summary": {"planned_buffer_count": 2, "selected_register_count": 2},
            "ecos": [
                {
                    "register_index": 11,
                    "register": "u_reg_a",
                    "target_delta_ps": 4.0,
                    "buffer_count": 1,
                    "load_pin": "u_reg_a/CK",
                },
                {
                    "register_index": 12,
                    "register": "u_reg_b",
                    "target_delta_ps": 3.0,
                    "buffer_count": 1,
                    "load_pin": "u_reg_b/CK",
                },
            ],
            "tcl": str(tcl_path),
        },
    )
    return path


def _validated(tmp_path: Path, *, ok: bool = True, inserted: int = 2, failed: int = 0) -> Path:
    path = tmp_path / "validated.json"
    _write_json(
        path,
        {
            "schema": "gpu-boyd.m4.skew-apply.v0",
            "apply_result": {
                "ok": ok,
                "commands": [
                    {
                        "command": "source skew.tcl",
                        "ok": ok,
                        "expected_buffers": 2,
                        "inserted_buffers": inserted,
                        "failed_inserts": failed,
                    }
                ],
            },
        },
    )
    return path


def test_emit_skew_hook_wraps_validated_insert_tcl(tmp_path):
    insert_tcl = tmp_path / "insert.tcl"
    insert_tcl.write_text("set ::gpu_boyd_m4skew_expected_buffers 2\n", encoding="utf-8")
    plan = _plan(tmp_path, insert_tcl)
    validated = _validated(tmp_path)

    plan_report, validated_report, source_tcl = load_validated_plan(
        plan,
        validated_apply_report_path=validated,
        allow_unvalidated=False,
    )
    out = tmp_path / "post_cts.tcl"
    emit_hook(
        plan_report_path=plan,
        plan_report=plan_report,
        validated_apply_report_path=validated,
        validated_apply_report=validated_report,
        source_tcl=source_tcl,
        out=out,
        label="unit",
    )

    text = out.read_text(encoding="utf-8")
    assert "gpu-boyd m4skew: applying 2 planned skew buffers (unit)" in text
    assert f"source {{{insert_tcl.resolve()}}}" in text
    assert "gpu_boyd_m4skew_post_cts_hook.rpt" in text
    assert 'set gpu_boyd_m4skew_report_path "gpu_boyd_m4skew_post_cts_hook.rpt"' in text
    assert "info exists ::env(REPORTS_DIR)" in text
    assert "check_placement -verbose" in text
    assert "eco\t$gpu_boyd_m4skew_eco" not in text
    assert "u_reg_a/CK" in text


def test_emit_skew_hook_rejects_failed_validation(tmp_path):
    insert_tcl = tmp_path / "insert.tcl"
    insert_tcl.write_text("", encoding="utf-8")
    plan = _plan(tmp_path, insert_tcl)
    validated = _validated(tmp_path, ok=False, inserted=1, failed=1)

    with pytest.raises(ValueError, match="Refusing to emit hook"):
        load_validated_plan(plan, validated_apply_report_path=validated, allow_unvalidated=False)
