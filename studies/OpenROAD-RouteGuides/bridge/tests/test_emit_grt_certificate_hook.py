from __future__ import annotations

import json
from pathlib import Path

import pytest

from bench.summarize_grt_dual_certificates import SCHEMA as SUMMARY_SCHEMA
from orfs.emit_grt_certificate_hook import (
    HOOK_SCHEMA,
    load_validated_summary,
    write_grt_certificate_hook_tcl,
)


def _write_summary(path: Path, *, schema: str = SUMMARY_SCHEMA, real_count: int = 1) -> None:
    path.write_text(
        json.dumps(
            {
                "schema": schema,
                "generated_at": "2026-06-14T00:00:00+00:00",
                "rollup": {
                    "row_count": 3,
                    "dual_prices_available_rows": 3,
                    "positive_dual_rows": real_count + 1,
                    "real_zero_overflow_positive_dual_rows": real_count,
                    "diagnostic_positive_dual_rows": 1,
                    "total_positive_dual_price_edges": 8,
                    "max_real_zero_overflow_dual_price": 8.55,
                    "max_real_zero_overflow_dual_price_label": "jpeg-real",
                    "real_zero_overflow_positive_dual_labels": ["jpeg-real"] if real_count else [],
                    "diagnostic_positive_dual_labels": ["ibex-tight50"],
                },
                "rows": [],
            }
        )
        + "\n",
        encoding="utf-8",
    )


def test_write_grt_certificate_hook_tcl_is_report_only_and_copies_sidecars(tmp_path: Path):
    summary_path = tmp_path / "m2-grt-dual-certificate-summary.json"
    _write_summary(summary_path)
    summary_path.with_suffix(".csv").write_text("label,status\n", encoding="utf-8")
    summary_path.with_suffix(".md").write_text("# summary\n", encoding="utf-8")
    summary = load_validated_summary(summary_path)
    out = tmp_path / "post_global_route.tcl"

    manifest = write_grt_certificate_hook_tcl(
        summary_path=summary_path,
        summary=summary,
        out_path=out,
        label="unit-cert",
    )
    text = out.read_text(encoding="utf-8")

    assert manifest["schema"] == "gpu-boyd.m2.grt.dual-certificate-hook.emit.v0"
    assert manifest["hook_schema"] == HOOK_SCHEMA
    assert manifest["row_count"] == 3
    assert manifest["real_zero_overflow_positive_dual_rows"] == 1
    assert manifest["diagnostic_positive_dual_rows"] == 1
    assert manifest["real_zero_overflow_positive_dual_labels"] == ["jpeg-real"]
    assert manifest["diagnostic_positive_dual_labels"] == ["ibex-tight50"]
    assert manifest["copy_sidecar_filenames"] == [
        "m2-grt-dual-certificate-summary.json",
        "m2-grt-dual-certificate-summary.csv",
        "m2-grt-dual-certificate-summary.md",
    ]
    assert "GPU_BOYD_M2GRT_CERT_REPORT" in text
    assert "REPORTS_DIR" in text
    assert "gpu_boyd_m2grt_dual_certificate_hook.rpt" in text
    assert f"schema\t{HOOK_SCHEMA}" in text
    assert "real_zero_overflow_positive_dual_rows\t1" in text
    assert "diagnostic_positive_dual_labels\tibex-tight50" in text
    assert "file copy -force" in text
    assert "read_guides" not in text
    assert "write_guides" not in text
    assert "write_db" not in text
    assert "orfs_write_db" not in text


def test_load_validated_summary_rejects_wrong_schema(tmp_path: Path):
    summary_path = tmp_path / "summary.json"
    _write_summary(summary_path, schema="old")

    with pytest.raises(ValueError, match="Unsupported GRT dual summary schema"):
        load_validated_summary(summary_path)


def test_load_validated_summary_requires_real_certificate_by_default(tmp_path: Path):
    summary_path = tmp_path / "summary.json"
    _write_summary(summary_path, real_count=0)

    with pytest.raises(ValueError, match="no real zero-overflow"):
        load_validated_summary(summary_path)
    assert load_validated_summary(summary_path, allow_no_real_certificate=True)["rollup"][
        "real_zero_overflow_positive_dual_rows"
    ] == 0
