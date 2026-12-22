#!/usr/bin/env python3
"""Vary only the setup report prefix, using June's model, HiGHS adapter and buffer planner."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import os

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here / "bridge"))
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
from solvers.lp import solve_lp
from solvers.skew_lp import build_useful_skew_lp
from orfs.apply_skew import build_skew_ecos


def path_set(case, kind, location):
    filename = f"{case}-{kind}.json"
    if location:
        value = (location / filename).read_bytes()
    else:
        value = (here / "paths" / filename).read_bytes()
    return json.loads(value), hashlib.sha256(value).hexdigest()


def evaluate(case, prefix, setup, hold):
    n = len(setup["checks"])
    if not 0 <= prefix <= n:
        raise ValueError(f"Choose between 0 and {n} setup checks")
    reduced = dict(setup, checks=setup["checks"][:prefix])
    lp, m = build_useful_skew_lp(
        reduced,
        hold,
        skew_bound_ps=50.0,
        setup_margin_ps=0.0,
        hold_margin_ps=0.0,
        path_group="core_clock",
        abs_penalty=0.1,
        problem_name=case,
    )
    result = solve_lp(lp, "scipy-highs", tol=1e-4)
    if not result.success:
        raise ValueError(result.message)
    edits, report = build_skew_ecos(
        lp,
        result.x,
        buffer_delay_ps=4,
        min_positive_skew_ps=0.5,
        max_buffers_per_register=1,
        max_total_buffers=1,
    )
    t = m["variable_layout"]["common_slack_index"]
    rows = m["row_metadata"][: m["counts"]["timing_constraint_count"]]
    setup_positions = [str(x["check_index"] + 1) for x in rows if x["kind"] == "setup_max_path"]
    b = min(float(x["rhs_common_slack_ps"]) for x in rows)
    # If a row achieving this bound has the same launch and capture register,
    # t cannot rise even at an alternate optimum. Zero skew achieves t=b.
    limiting = [
        i
        for i, r in enumerate(rows)
        if r["rhs_common_slack_ps"] == b and r["launch"] == r["capture"]
    ]
    if limiting:
        for i in limiting:
            row = lp.a_ub.getrow(i).toarray()[0]
            if (row != 0).sum() != 1 or row[t] != 1 or lp.b_ub[i] != b:
                raise ValueError("Unexpected common-slack constraint")
        if not math.isclose(float(result.objective), -b, abs_tol=1e-7) or edits:
            raise ValueError("Check for a different optimum or feasibility tolerance")
    return dict(
        snapshot=case,
        setup_limit=prefix,
        hold_limit=len(hold["checks"]),
        setup_used=len(setup_positions),
        setup_positions=" ".join(setup_positions),
        hold_used=m["counts"]["hold_constraint_count"],
        registers=m["counts"]["register_count"],
        no_skew_ps=f"{b:.6f}",
        lp_slack_ps=f"{result.x[t]:.6f}",
        penalized_score=f"{-result.objective:.6f}",
        self_path_cap=int(bool(limiting)),
        first_cap_path=rows[limiting[0]]["launch"] if limiting else "",
        buffers=report["planned_buffer_count"],
        target=edits[0].register if edits else "",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", type=Path, help="Directory with unpacked reports, such as work/cases")
    p.add_argument("--limits", type=int, nargs="+", default=[400, 450, 463, 464, 498, 499, 500])
    p.add_argument("--check", action="store_true", help="Compare with window.csv and path digests")
    a = p.parse_args()
    results = []
    digests = {}
    for case in ("gcd", "stack"):
        setup, digests[case + "-setup.json"] = path_set(case, "setup", a.cases)
        hold, digests[case + "-hold.json"] = path_set(case, "hold", a.cases)
        for prefix in a.limits:
            results.append(evaluate(case, prefix, setup, hold))
    fmt = csv.DictWriter(sys.stdout, fieldnames=list(results[0]), lineterminator="\n")
    fmt.writeheader()
    fmt.writerows(results)
    if a.check:
        with (here / "window.csv").open() as f:
            reference = list(csv.DictReader(f))
        if digests != json.loads((here / "paths/digests.json").read_text()):
            sys.exit("Different report inputs")
        if [{k: str(v) for k, v in r.items()} for r in results] != reference:
            sys.exit("Different skew results. Inspect limits, solver version and LP optima.")
        print("All skew cases match.", file=sys.stderr)


if __name__ == "__main__":
    main()
