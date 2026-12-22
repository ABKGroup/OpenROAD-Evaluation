from __future__ import annotations

import json
from pathlib import Path

from bench.l2_measure import build_runtime_noise, parse_post_cts_hook, parse_stage_log, summarize_archive, summarize_run


def _write_run(
    root: Path,
    *,
    index: int,
    variant: str,
    repeat: int,
    total: int,
    route_seconds: int,
    drt_iterations: int,
    final_drt_violations: int,
    cts_resized: int,
) -> None:
    run_dir = root / f"run_{index}_{variant}_r{repeat}"
    run_dir.mkdir(parents=True)
    manifest = {
        "design": {
            "platform": "nangate45",
            "name": "gcd",
            "variant": variant,
            "repeat": repeat,
            "run_index": index,
            "target": "metadata",
            "threads": 16,
            "make_vars": [],
        },
        "git": {"bridge": {"sha": "abc", "dirty": False}},
    }
    metadata = {
        "total_elapsed_seconds": 20.5,
        "cts__cpu__total": 4.0,
        "cts__elapsed_seconds": 3.2,
        "globalroute__cpu__total": 10.0,
        "globalroute__elapsed_seconds": 5.0,
        "finish__cpu__total": 1.0,
        "finish__elapsed_seconds": 0.8,
        "cts__timing__setup__ws": -0.01 * cts_resized,
        "cts__timing__setup__tns": -0.02 * cts_resized,
        "cts__timing__hold__ws": 0.05,
        "cts__timing__hold__tns": 0.0,
        "cts__timing__drv__setup_violation_count": cts_resized,
        "cts__timing__drv__hold_violation_count": 0,
        "globalroute__timing__setup__ws": -0.02 * cts_resized,
        "globalroute__timing__setup__tns": -0.03 * cts_resized,
        "globalroute__timing__hold__ws": 0.04,
        "globalroute__timing__hold__tns": 0.0,
        "globalroute__timing__drv__setup_violation_count": cts_resized + 2,
        "globalroute__timing__drv__hold_violation_count": 0,
        "globalroute__timing__clock__slack": -0.02 * cts_resized,
        "finish__timing__setup__ws": -0.03,
        "finish__timing__setup__tns": -0.2,
        "finish__timing__hold__ws": 0.04,
        "finish__timing__hold__tns": 0.0,
        "detailedroute__route__drc_errors": 0,
        "detailedroute__route__wirelength": 1234,
        "detailedroute__route__vias": 567,
        "detailedroute__route__drc_errors__iter__0": 12,
        "detailedroute__route__drc_errors__iter__1": final_drt_violations,
    }
    make_log = f"""
Log                       Ext     Elapsed/s Peak Memory/MB sha1sum result [0:20)
4_1_cts                   .odb            3            100 11111111111111111111
5_1_grt                   .odb            5            100 22222222222222222222
5_2_route                 .odb           {route_seconds}            200 33333333333333333333
Total                                   {total}           200
"""
    cts_log = f"""
repair_timing -setup_margin 0 -hold_margin 0 -repair_tns 100 -verbose
   Iter   | Removed | Resized | Inserted | Cloned |  Pin  |   Area   |    WNS   |   StTNS    |   EnTNS    |  Viol  |  Worst
       0* |       0 |       0 |        0 |      0 |     0 |    +0.0% |   -0.050 |       -1.0 |       -0.4 |     12 | n
    final |       0 |     {cts_resized} |        2 |      0 |     3 |    +1.0% |   -0.020 |       -0.5 |       -0.2 |      4 | n
estimate_parasitics -placement
detailed_placement
check_placement -verbose
report_wns
report_tns
Elapsed time: 0:03.20[h:]min:sec. CPU time: user 3.50 sys 0.50 (125%). Peak memory: 1000KB.
"""
    grt_log = """
repair_timing -setup_margin 0 -hold_margin 0 -repair_tns 100 -verbose
   Iter   | Removed | Resized | Inserted | Cloned |  Pin  |   Area   |    WNS   |   StTNS    |   EnTNS    |  Viol  |  Worst
       0* |       0 |       0 |        0 |      0 |     0 |    +0.0% |   -0.060 |       -1.1 |       -0.4 |     10 | n
    final |       0 |       8 |        1 |      0 |     2 |    +1.0% |   -0.030 |       -0.6 |       -0.2 |      5 | n
Took 2 seconds: repair_timing -setup_margin 0 -hold_margin 0 -repair_tns 100 -verbose
Elapsed time: 0:05.00[h:]min:sec. CPU time: user 9.00 sys 1.00 (200%). Peak memory: 1000KB.
"""
    route_iters = "\n".join(
        f"[INFO DRT-0195] Start {idx}th optimization iteration.\n[INFO DRT-0199]   Number of violations = {final_drt_violations + drt_iterations - idx}."
        for idx in range(drt_iterations)
    )
    route_log = f"""
[INFO DRT-0157] Number of guides:     123
{route_iters}
[INFO ANT-0002] Found 0 net violations.
[INFO ANT-0001] Found 0 pin violations.
Took {route_seconds - 1} seconds: detailed_route -output_drc foo
Elapsed time: 0:{route_seconds}.25[h:]min:sec. CPU time: user 20.00 sys 1.00 (180%). Peak memory: 2000KB.
"""
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (run_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (run_dir / "make.log").write_text(make_log, encoding="utf-8")
    (run_dir / "4_1_cts.log").write_text(cts_log, encoding="utf-8")
    (run_dir / "5_1_grt.log").write_text(grt_log, encoding="utf-8")
    (run_dir / "5_2_route.log").write_text(route_log, encoding="utf-8")


def test_parse_stage_log_extracts_fractional_cpu_and_work_proxy(tmp_path: Path) -> None:
    log = tmp_path / "5_2_route.log"
    log.write_text(
        """
[INFO DRT-0157] Number of guides:     4192
[INFO DRT-0195] Start 0th optimization iteration.
[INFO DRT-0199]   Number of violations = 82.
[INFO DRT-0195] Start 1st optimization iteration.
[INFO DRT-0199]   Number of violations = 0.
[INFO ANT-0002] Found 3 net violations.
[INFO ANT-0001] Found 4 pin violations.
Took 17 seconds: detailed_route -output_drc foo
Elapsed time: 0:17.20[h:]min:sec. CPU time: user 30.25 sys 0.58 (179%). Peak memory: 942400KB.
""",
        encoding="utf-8",
    )

    parsed = parse_stage_log(log)

    assert parsed["elapsed_seconds"] == 17.2
    assert parsed["cpu_total_seconds"] == 30.83
    assert parsed["drt_guides"] == 4192
    assert parsed["raw_detailed_route_seconds"] == 17
    assert parsed["drt_violation_trajectory"] == [82, 0]
    assert parsed["antenna_net_violations"] == [3]


def test_parse_post_cts_hook_counts_recursive_static_epilogues(tmp_path: Path) -> None:
    insert_tcl = tmp_path / "insert.tcl"
    insert_tcl.write_text('puts "insert buffers"\n', encoding="utf-8")
    rsz_hook = tmp_path / "rsz.post_cts.tcl"
    rsz_hook.write_text(
        """
puts "rsz"
estimate_parasitics -placement
check_placement -verbose
report_wns
report_tns
""",
        encoding="utf-8",
    )
    skew_hook = tmp_path / "skew.post_cts.tcl"
    skew_hook.write_text(
        f"""
source {{{insert_tcl}}}
estimate_parasitics -placement
detailed_placement
check_placement -verbose
report_wns
report_wns -min
report_tns
report_tns -min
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

    parsed = parse_post_cts_hook(wrapper)

    assert parsed["errors"] == []
    assert parsed["counts"]["estimate_parasitics_placement"] == 2
    assert parsed["counts"]["detailed_placement"] == 1
    assert parsed["counts"]["check_placement_verbose"] == 2
    assert parsed["counts"]["report_wns"] == 2
    assert parsed["counts"]["report_wns_min"] == 1
    assert parsed["counts"]["report_tns"] == 2
    assert parsed["counts"]["report_tns_min"] == 1
    assert str(insert_tcl.resolve()) in parsed["sources"]


def test_summarize_run_uses_static_post_cts_hook_counts(tmp_path: Path) -> None:
    hook = tmp_path / "post_cts.tcl"
    hook.write_text(
        """
estimate_parasitics -placement
check_placement -verbose
report_wns
report_tns
""",
        encoding="utf-8",
    )
    _write_run(
        tmp_path,
        index=1,
        variant="base",
        repeat=1,
        total=100,
        route_seconds=30,
        drt_iterations=4,
        final_drt_violations=0,
        cts_resized=20,
    )
    run_dir = tmp_path / "run_1_base_r1"
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["design"]["make_vars"] = [f"POST_CTS_TCL={hook}"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    run = summarize_run(run_dir)

    assert run["runtime"]["post_cts_estimate_parasitics_count"] == 1
    assert run["runtime"]["post_cts_detailed_placement_count"] == 0
    assert run["runtime"]["post_cts_check_placement_count"] == 1
    assert run["runtime"]["post_cts_report_wns_count"] == 1
    assert run["work_proxies"]["post_cts_hook"]["path"] == str(hook.resolve())
    assert run["timing_trajectory"]["cts"]["setup_wns"] == -0.2
    assert run["timing_trajectory"]["globalroute"]["setup_tns"] == -0.6
    assert run["timing_trajectory"]["globalroute"]["setup_violations"] == 22.0
    assert run["qor"]["cts__timing__setup__ws"] == -0.2
    assert run["qor"]["globalroute__timing__clock__slack"] == -0.4


def test_summarize_archive_gates_runtime_and_compares_work_proxies(tmp_path: Path) -> None:
    _write_run(
        tmp_path,
        index=1,
        variant="base",
        repeat=1,
        total=100,
        route_seconds=30,
        drt_iterations=4,
        final_drt_violations=0,
        cts_resized=20,
    )
    _write_run(
        tmp_path,
        index=2,
        variant="base",
        repeat=2,
        total=104,
        route_seconds=32,
        drt_iterations=4,
        final_drt_violations=0,
        cts_resized=20,
    )
    _write_run(
        tmp_path,
        index=3,
        variant="mstack",
        repeat=1,
        total=90,
        route_seconds=25,
        drt_iterations=2,
        final_drt_violations=0,
        cts_resized=15,
    )
    _write_run(
        tmp_path,
        index=4,
        variant="mstack",
        repeat=2,
        total=92,
        route_seconds=25,
        drt_iterations=2,
        final_drt_violations=0,
        cts_resized=15,
    )

    summary = summarize_archive(
        tmp_path,
        floor_seconds=1.0,
        runtime_noise={"make_elapsed_floor_seconds": {"stdev": 2.0, "source": "unit"}},
    )

    comparison = summary["comparisons"][0]
    assert comparison["variant"] == "mstack"
    wall = comparison["runtime"]["make_elapsed_floor_seconds"]
    assert wall["delta"] == -11
    assert wall["gate"]["verdict"] == "speedup"
    assert comparison["runtime"]["drt_optimization_iterations"]["delta"] == -2
    assert comparison["runtime"]["cts_repair_timing_resized"]["delta"] == -5
    assert comparison["runtime"]["stage_cpu_seconds_total"]["variant"]["mean"] == 36.0
    assert comparison["runtime"]["post_raw_detailed_route_floor_seconds"]["delta"] == 0.0
    assert abs(comparison["qor"]["cts__timing__setup__ws"]["delta"] - 0.05) < 1e-12
    assert comparison["qor"]["globalroute__timing__drv__setup_violation_count"]["delta"] == -5.0
    assert comparison["qor"]["detailedroute__route__drc_errors"]["delta"] == 0

    noise = build_runtime_noise({"generated_at_utc": "now", "archives": [summary]})
    gcd_noise = noise["runtime_noise_by_design"]["nangate45/gcd"]
    assert gcd_noise["make_elapsed_floor_seconds"]["n"] == 4
    assert gcd_noise["make_elapsed_floor_seconds"]["stdev"] > 0
