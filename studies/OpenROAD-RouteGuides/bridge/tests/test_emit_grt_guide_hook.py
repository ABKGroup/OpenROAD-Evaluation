from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess

import pytest

from orfs.emit_grt_guide_hook import (
    APPLY_SCHEMA,
    DEFAULT_REPORT_NAME,
    HOOK_SCHEMA,
    load_validated_apply_report,
    write_grt_guide_hook_tcl,
)


def _write_apply_report(path: Path, guide: Path, *, overflow: float = 0.0) -> None:
    path.write_text(
        json.dumps(
            {
                "schema": APPLY_SCHEMA,
                "guide": {
                    "guide_file": str(guide),
                    "guide_boxes": 1,
                    "raw_guide_boxes": 1,
                    "fallback_nets_emitted": 0,
                    "fallback_extra_nets_emitted": 0,
                },
                "usage": {
                    "total_overflow": overflow,
                    "max_overflow": overflow,
                    "overflow_row_count": 1 if overflow else 0,
                    "max_utilization": 0.25,
                },
                "rounding": {
                    "nets_emitted": 1,
                    "nets_skipped": 0,
                },
                "top_benefit_overlay": {
                    "emitted_overlay_nets": 1,
                },
                "candidate_name_filter": {
                    "nets_after_filter": 1,
                },
                "overflow_repair": {
                    "status": "not_needed",
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )


def _write_guide(path: Path) -> None:
    path.write_text("net0\n(\n0 0 10 10 metal2\n)\n", encoding="utf-8")


def _write_multinet_guide(path: Path, names: list[str]) -> None:
    lines: list[str] = []
    for idx, name in enumerate(names):
        lines.extend(
            [
                name,
                "(",
                f"{idx} {idx} {idx + 10} {idx + 10} metal2",
                ")",
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_write_grt_guide_hook_tcl_loads_guides_and_writes_audit_report(tmp_path: Path):
    guide = tmp_path / "route.guide"
    _write_guide(guide)
    report_path = tmp_path / "apply.json"
    _write_apply_report(report_path, guide)
    apply_report = load_validated_apply_report(report_path)
    out = tmp_path / "post_global_route.tcl"

    manifest = write_grt_guide_hook_tcl(
        apply_report_path=report_path,
        apply_report=apply_report,
        out_path=out,
        label="unit-guide",
    )
    text = out.read_text(encoding="utf-8")

    assert manifest["schema"] == "gpu-boyd.m2.grt.guide-apply-hook.emit.v0"
    assert manifest["hook_schema"] == HOOK_SCHEMA
    assert manifest["guide_line_count"] == 4
    assert manifest["guide_net_count"] == 1
    assert manifest["rounded_overflow_rows"] == 0
    assert manifest["top_benefit_emitted_overlay_nets"] == 1
    assert "GPU_BOYD_M2GRT_GUIDE_REPORT" in text
    assert "REPORTS_DIR" in text
    assert DEFAULT_REPORT_NAME in text
    assert "gpu_boyd_m2grt_check_guide_nets" in text
    assert "gpu-boyd m2grt staleness" in text
    assert "read_guides $gpu_boyd_m2grt_source_guide" in text
    assert "write_guides $gpu_boyd_m2grt_route_guide_path" in text
    assert "write_db" not in text
    assert "orfs_write_db" not in text


def test_write_grt_guide_hook_tcl_can_run_with_stubbed_openroad_commands(tmp_path: Path):
    if shutil.which("tclsh") is None:
        pytest.skip("tclsh is not available")

    guide = tmp_path / "route.guide"
    _write_guide(guide)
    report_path = tmp_path / "apply.json"
    _write_apply_report(report_path, guide)
    out = tmp_path / "post_global_route.tcl"
    write_grt_guide_hook_tcl(
        apply_report_path=report_path,
        apply_report=load_validated_apply_report(report_path),
        out_path=out,
        label="stubbed-guide",
    )
    reports_dir = tmp_path / "reports"
    results_dir = tmp_path / "results"
    wrapper = tmp_path / "run_hook.tcl"
    wrapper.write_text(
        "\n".join(
            [
                "proc gpu_boyd_test_block {method net_name} {",
                "  if { $method ne \"findNet\" } { error \"unexpected block method $method\" }",
                "  return \"net:$net_name\"",
                "}",
                "namespace eval ord {",
                "  proc get_db_block {} { return gpu_boyd_test_block }",
                "}",
                "proc read_guides {path} {",
                "  set ::gpu_boyd_test_read_guides_path $path",
                "  return \"read-ok\"",
                "}",
                "proc write_guides {path} {",
                f"  set in [open {{{guide}}} r]",
                "  set data [read $in]",
                "  close $in",
                "  set out [open $path w]",
                "  puts -nonewline $out $data",
                "  close $out",
                "  return \"write-ok\"",
                "}",
                f"set ::env(REPORTS_DIR) {{{reports_dir}}}",
                f"set ::env(RESULTS_DIR) {{{results_dir}}}",
                f"source {{{out}}}",
                "",
            ]
        ),
        encoding="utf-8",
    )

    subprocess.run(["tclsh", str(wrapper)], check=True, cwd=tmp_path)

    hook_report = reports_dir / DEFAULT_REPORT_NAME
    route_guide = results_dir / "route.guide"
    assert route_guide.read_text(encoding="utf-8") == guide.read_text(encoding="utf-8")
    report_text = hook_report.read_text(encoding="utf-8")
    assert f"schema\t{HOOK_SCHEMA}" in report_text
    assert "source_guide_lines\t4" in report_text
    assert "expected_guide_net_count\t1" in report_text
    assert "staleness_check_status\t0" in report_text
    assert "staleness_check_message\tok" in report_text
    assert "guide_net_count\t1" in report_text
    assert "guide_missing_net_count\t0" in report_text
    assert "route_guide_lines\t4" in report_text
    assert "read_guides_status\t0" in report_text
    assert "write_guides_status\t0" in report_text
    assert "rounded_overflow_rows\t0" in report_text


def test_write_grt_guide_hook_tcl_fails_before_read_guides_for_stale_net(tmp_path: Path):
    if shutil.which("tclsh") is None:
        pytest.skip("tclsh is not available")

    guide = tmp_path / "route.guide"
    _write_multinet_guide(guide, ["net0", "stale_net", "net2"])
    report_path = tmp_path / "apply.json"
    _write_apply_report(report_path, guide)
    out = tmp_path / "post_global_route.tcl"
    write_grt_guide_hook_tcl(
        apply_report_path=report_path,
        apply_report=load_validated_apply_report(report_path),
        out_path=out,
        label="stale-guide",
    )
    reports_dir = tmp_path / "reports"
    results_dir = tmp_path / "results"
    wrapper_status = tmp_path / "wrapper_status.rpt"
    wrapper = tmp_path / "run_hook.tcl"
    wrapper.write_text(
        "\n".join(
            [
                "set ::gpu_boyd_test_read_guides_called 0",
                "proc gpu_boyd_test_block {method net_name} {",
                "  if { $method ne \"findNet\" } { error \"unexpected block method $method\" }",
                "  if { $net_name eq \"stale_net\" } { return \"NULL\" }",
                "  return \"net:$net_name\"",
                "}",
                "namespace eval ord {",
                "  proc get_db_block {} { return gpu_boyd_test_block }",
                "}",
                "proc read_guides {path} {",
                "  set ::gpu_boyd_test_read_guides_called 1",
                "  error \"read_guides should not run for stale guide\"",
                "}",
                "proc write_guides {path} {",
                "  error \"write_guides should not run for stale guide\"",
                "}",
                f"set ::env(REPORTS_DIR) {{{reports_dir}}}",
                f"set ::env(RESULTS_DIR) {{{results_dir}}}",
                f"set status [catch {{source {{{out}}}}} msg]",
                f"set fh [open {{{wrapper_status}}} w]",
                "puts $fh \"status\\t$status\"",
                "puts $fh \"message\\t$msg\"",
                "puts $fh \"read_guides_called\\t$::gpu_boyd_test_read_guides_called\"",
                "close $fh",
                "if { $status == 0 } { exit 2 }",
                "",
            ]
        ),
        encoding="utf-8",
    )

    subprocess.run(["tclsh", str(wrapper)], check=True, cwd=tmp_path)

    status_text = wrapper_status.read_text(encoding="utf-8")
    assert "status\t1" in status_text
    assert "gpu-boyd m2grt staleness" in status_text
    assert "first_missing=stale_net" in status_text
    assert "read_guides_called\t0" in status_text

    report_text = (reports_dir / DEFAULT_REPORT_NAME).read_text(encoding="utf-8")
    assert "expected_guide_net_count\t3" in report_text
    assert "staleness_check_status\t1" in report_text
    assert "guide_net_count\t3" in report_text
    assert "guide_missing_net_count\t1" in report_text
    assert "guide_missing_net_sample\tstale_net" in report_text
    assert "read_guides_status\tskipped" in report_text
    assert "write_guides_status\tskipped" in report_text


def test_load_validated_apply_report_rejects_wrong_schema(tmp_path: Path):
    guide = tmp_path / "route.guide"
    _write_guide(guide)
    report_path = tmp_path / "apply.json"
    report_path.write_text(json.dumps({"schema": "old", "guide": {"guide_file": str(guide)}}), encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported GRT apply schema"):
        load_validated_apply_report(report_path)


def test_load_validated_apply_report_rejects_overflow_by_default(tmp_path: Path):
    guide = tmp_path / "route.guide"
    _write_guide(guide)
    report_path = tmp_path / "apply.json"
    _write_apply_report(report_path, guide, overflow=1.0)

    with pytest.raises(ValueError, match="capacity overflow"):
        load_validated_apply_report(report_path)
    assert load_validated_apply_report(report_path, allow_overflow=True)["usage"]["overflow_row_count"] == 1
