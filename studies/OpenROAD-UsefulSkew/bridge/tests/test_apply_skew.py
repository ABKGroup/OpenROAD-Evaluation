from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from orfs.apply_skew import build_skew_ecos, write_insert_buffer_tcl


def _problem():
    return SimpleNamespace(
        n_vars=5,
        metadata={
            "variable_layout": {"delta_count": 4, "common_slack_index": 4},
            "registers": [
                {"index": 0, "name": "u_neg"},
                {"index": 1, "name": "u_small"},
                {"index": 2, "name": "u_big"},
                {"index": 3, "name": "u_mid"},
            ],
        },
    )


def test_build_skew_ecos_selects_positive_deltas_by_size():
    x = np.asarray([-3.0, 0.2, 9.0, 4.1, 12.0], dtype=float)
    ecos, summary = build_skew_ecos(
        _problem(),
        x,
        buffer_delay_ps=2.0,
        min_positive_skew_ps=0.5,
        max_buffers_per_register=3,
        max_total_buffers=4,
    )

    assert [(eco.register, eco.buffer_count) for eco in ecos] == [("u_big", 3)]
    assert summary["planned_buffer_count"] == 3
    assert summary["rejected_register_counts"]["negative_skew_not_realizable_by_delay"] == 1
    assert summary["rejected_register_counts"]["below_positive_skew_threshold"] == 1
    assert summary["rejected_register_counts"]["max_total_buffers"] == 1


def test_write_insert_buffer_tcl_uses_clock_pins(tmp_path):
    x = np.asarray([0.0, 0.0, 3.1, 1.2, 0.0], dtype=float)
    ecos, _ = build_skew_ecos(
        _problem(),
        x,
        buffer_delay_ps=8.0,
        min_positive_skew_ps=1.0,
        max_buffers_per_register=1,
    )
    out = tmp_path / "skew.tcl"
    write_insert_buffer_tcl(out, ecos, buffer_cell="CLKBUF_X3", run_post_checks=True)

    text = out.read_text(encoding="utf-8")
    assert "set ::gpu_boyd_m4skew_expected_buffers 2" in text
    assert "-load_pins [list {u_big/CK}]" in text
    assert "-load_pins [list {u_mid/CK}]" in text
    assert "-buffer_cell {CLKBUF_X3}" in text
    assert "check_placement -verbose" in text
