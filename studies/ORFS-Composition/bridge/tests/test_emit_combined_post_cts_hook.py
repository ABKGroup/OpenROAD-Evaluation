from __future__ import annotations

from pathlib import Path

from bench.l2_measure import parse_post_cts_hook
from orfs.emit_combined_post_cts_hook import emit_combined_hook


def test_emit_combined_post_cts_hook_strips_duplicate_epilogues(tmp_path: Path) -> None:
    insert_tcl = tmp_path / "insert.tcl"
    insert_tcl.write_text(
        """
puts "insert"
set ::gpu_boyd_m4skew_inserted_buffers 2
""",
        encoding="utf-8",
    )
    rsz_hook = tmp_path / "rsz.post_cts.tcl"
    rsz_hook.write_text(
        """
puts "rsz apply"
estimate_parasitics -placement
check_placement -verbose
report_wns
report_tns
puts "rsz done"
""",
        encoding="utf-8",
    )
    skew_hook = tmp_path / "skew.post_cts.tcl"
    skew_hook.write_text(
        f"""
puts "skew apply"
source {{{insert_tcl}}}
estimate_parasitics -placement
detailed_placement
check_placement -verbose
report_wns
report_wns -min
report_tns
report_tns -min
puts "skew done"
""",
        encoding="utf-8",
    )
    wrapper = tmp_path / "wrapper.post_cts.tcl"
    wrapper.write_text(
        f"""
source {{{rsz_hook}}}
source {{{skew_hook}}}
""",
        encoding="utf-8",
    )
    out = tmp_path / "singlepass.post_cts.tcl"

    manifest = emit_combined_hook(hook=wrapper, out=out, label="unit")

    text = out.read_text(encoding="utf-8")
    parsed = parse_post_cts_hook(out)
    assert manifest["stripped_epilogue_counts"]["estimate_parasitics -placement"] == 2
    assert manifest["stripped_epilogue_counts"]["check_placement -verbose"] == 2
    assert parsed["counts"]["estimate_parasitics_placement"] == 1
    assert parsed["counts"]["detailed_placement"] == 1
    assert parsed["counts"]["check_placement_verbose"] == 1
    assert parsed["counts"]["report_wns"] == 1
    assert parsed["counts"]["report_wns_min"] == 1
    assert parsed["counts"]["report_tns"] == 1
    assert parsed["counts"]["report_tns_min"] == 1
    assert 'source {' not in text
    assert 'puts "rsz done"' in text
    assert 'puts "skew done"' in text
