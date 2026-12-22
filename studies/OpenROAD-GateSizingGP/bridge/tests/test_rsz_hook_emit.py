from __future__ import annotations

import json

import pytest

from orfs.emit_rsz_hook import emit_hook, load_validated_swaps


def _apply_report(
    *,
    setup_delta: float = 0.0,
    check_placement_ok: bool = True,
    timing_gate: dict[str, object] | None = None,
) -> dict[str, object]:
    post_reload: dict[str, object] = {"check_placement": {"ok": check_placement_ok}}
    if timing_gate is not None:
        post_reload["timing_gate"] = timing_gate
    return {
        "schema": "gpu-boyd.rsz.apply.v0",
        "deltas": {"setup_wns": setup_delta, "setup_tns": 0.0, "hold_wns": -2.5e-12, "hold_tns": 0.0},
        "post_reload": post_reload,
        "apply": {
            "applied": [
                {
                    "instance": "_821_",
                    "current_cell": "NAND3_X2",
                    "candidate_cell": "NAND3_X1",
                    "leakage_saving": 18.10479,
                    "max_delta_ps": 0.5,
                }
            ]
        },
    }


def test_load_validated_swaps_rejects_unsafe_report(tmp_path):
    report = tmp_path / "apply.json"
    report.write_text(json.dumps(_apply_report(setup_delta=-10e-12)))

    with pytest.raises(ValueError, match="Refusing to emit hook"):
        load_validated_swaps(
            report,
            setup_wns_min_delta_ps=-0.001,
            setup_tns_min_delta_ps=-0.001,
            hold_wns_min_delta_ps=-5.0,
            hold_tns_min_delta_ps=-0.001,
            allow_unsafe=False,
        )


def test_load_validated_swaps_rejects_failed_timing_gate(tmp_path):
    report = tmp_path / "apply.json"
    report.write_text(
        json.dumps(
            _apply_report(
                timing_gate={
                    "ok": False,
                    "checks": {"setup_wns": True, "post_setup_wns": False},
                }
            )
        )
    )

    with pytest.raises(ValueError, match="timing_gate_failed:post_setup_wns"):
        load_validated_swaps(
            report,
            setup_wns_min_delta_ps=-0.001,
            setup_tns_min_delta_ps=-0.001,
            hold_wns_min_delta_ps=-5.0,
            hold_tns_min_delta_ps=-0.001,
            allow_unsafe=False,
        )


def test_load_validated_swaps_allows_failed_timing_gate_when_unsafe(tmp_path):
    report = tmp_path / "apply.json"
    report.write_text(json.dumps(_apply_report(timing_gate={"ok": False, "checks": {"post_setup_wns": False}})))

    _, swaps = load_validated_swaps(
        report,
        setup_wns_min_delta_ps=-0.001,
        setup_tns_min_delta_ps=-0.001,
        hold_wns_min_delta_ps=-5.0,
        hold_tns_min_delta_ps=-0.001,
        allow_unsafe=True,
    )

    assert len(swaps) == 1


def test_emit_hook_contains_static_swap_and_guards(tmp_path):
    report_path = tmp_path / "apply.json"
    report_path.write_text(json.dumps(_apply_report()))
    report, swaps = load_validated_swaps(
        report_path,
        setup_wns_min_delta_ps=-0.001,
        setup_tns_min_delta_ps=-0.001,
        hold_wns_min_delta_ps=-5.0,
        hold_tns_min_delta_ps=-0.001,
        allow_unsafe=False,
    )
    out = tmp_path / "hook.tcl"

    emit_hook(apply_report_path=report_path, apply_report=report, swaps=swaps, out=out, label="unit")

    text = out.read_text()
    assert "gpu-boyd.rsz.post_cts_hook.v0" in text
    assert "{{_821_} {NAND3_X2} {NAND3_X1}" in text
    assert "current_cell_mismatch" in text
    assert "check_placement -verbose" in text
    assert 'set gpu_boyd_rsz_report_path "gpu_boyd_rsz_post_cts_hook.rpt"' in text
    assert "info exists ::env(REPORTS_DIR)" in text
    assert "expected_swaps\\t1" in text
    assert "source_timing_gate_ok" in text


def test_emit_hook_preserves_backslash_escaped_instance_names(tmp_path):
    report_path = tmp_path / "apply.json"
    report = _apply_report()
    report["apply"]["applied"][0]["instance"] = r"alu_adder_result_ex\\ALU_33_0_33_0_33_unused_CO_X_Y\[0\]_HAN_CARLSON/place2568"
    report_path.write_text(json.dumps(report))
    report, swaps = load_validated_swaps(
        report_path,
        setup_wns_min_delta_ps=-0.001,
        setup_tns_min_delta_ps=-0.001,
        hold_wns_min_delta_ps=-5.0,
        hold_tns_min_delta_ps=-0.001,
        allow_unsafe=False,
    )
    out = tmp_path / "hook.tcl"

    emit_hook(apply_report_path=report_path, apply_report=report, swaps=swaps, out=out, label="unit")

    text = out.read_text()
    assert r"{{alu_adder_result_ex\\ALU_33_0_33_0_33_unused_CO_X_Y\[0\]_HAN_CARLSON/place2568}" in text
    assert r"{{alu_adder_result_ex\\\\ALU_33_0_33_0_33_unused_CO_X_Y\\[0\\]_HAN_CARLSON/place2568}" not in text
