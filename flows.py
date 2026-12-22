"""Compare repeated control and treatment runs on a declared input and clock."""

from collections import Counter, defaultdict
from decimal import Decimal
from statistics import mean
from modules import compare, number, table

TIMERS = ("wall_s", "cpu_s", "prefix_s", "eleven_s", "drt_s")
MEASURES = ("setup_ps", "hold_ps", "drc", "power", "area", "cap", "slew", "fanout")
IDENTITY = ("tech", "design", "threads")
KEY = ("section", "experiment")


def read_run(row):
    r = dict(row)
    if any(not r[k].strip() for k in KEY + IDENTITY + ("variant", "log_sha256")):
        raise ValueError("Missing block, arm, design, technology, threads or log identifier")
    if r["bridge_dirty"] not in {"True", "False"}:
        raise ValueError("bridge_dirty must be True or False")
    for k in TIMERS + MEASURES:
        r[k] = number(row[k])
    for k in ("ordinal", "threads"):
        r[k] = int(row[k])
        if r[k] <= 0:
            raise ValueError(k)
    for k in ("drc", "cap", "slew", "fanout"):
        if r[k] < 0 or r[k] != int(r[k]):
            raise ValueError(k)
    if any(r[k] <= 0 for k in TIMERS + ("area", "power")):
        raise ValueError("Durations, area and power must be positive")
    if any(r[k] > r["wall_s"] for k in ("prefix_s", "drt_s", "eleven_s")):
        raise ValueError("Partial elapsed time exceeds the complete interval")
    return r


def assess(a, b, tolerance=Decimal(0)):
    if not tolerance.is_finite() or tolerance < 0:
        raise ValueError("Use a nonnegative percent tolerance")
    if len({tuple(x[k] for k in IDENTITY) for x in a + b}) != 1:
        raise ValueError("Inconsistent platform, design or thread count")
    if min(len(a), len(b)) < 2:
        raise ValueError("At least two completed runs required on each arm")

    def avg(arm, k):
        return mean(r[k] for r in arm)

    def bounds(arm, k):
        return min(r[k] for r in arm), max(r[k] for r in arm)

    def clean(arm):
        return all(min(r["setup_ps"], r["hold_ps"]) >= 0 and r["drc"] == 0 for r in arm)

    def limits(arm):
        return all(r[k] == 0 for r in arm for k in ("slew", "cap", "fanout"))

    diff = {k: avg(b, k) - avg(a, k) for k in TIMERS + ("setup_ps", "hold_ps", "power", "area")}
    elapsed = diff["wall_s"]
    label, floor = compare(*bounds(a, "wall_s"), *bounds(b, "wall_s"))
    power, area = (100 * diff[k] / avg(a, k) for k in ("power", "area"))
    criteria = dict(elapsed=elapsed < 0, cpu=diff["cpu_s"] < 0, control_clean=clean(a),
                    treatment_clean=clean(b), setup=diff["setup_ps"] >= 0,
                    power=power <= tolerance, area=area <= tolerance)
    if not criteria["control_clean"]:
        verdict = "ineligible control"
    elif not criteria["treatment_clean"]:
        verdict = "treatment misses closure"
    elif not all(criteria[k] for k in ("setup", "power", "area")):
        verdict = "quality tradeoff"
    elif not criteria["elapsed"] or not criteria["cpu"]:
        verdict = "no joint time saving"
    else:
        verdict = "joint gain"
    return dict(**criteria, verdict=verdict, timing=label, floor_pct=floor,
                mean_saved_pct=-100 * elapsed / avg(a, "wall_s"), dt_s=elapsed,
                d_cpu_s=diff["cpu_s"], d_prefix_s=diff["prefix_s"], d_drt_s=diff["drt_s"],
                d_meta_s=diff["eleven_s"], d_setup_ps=diff["setup_ps"], d_hold_ps=diff["hold_ps"],
                d_power_pct=power, d_area_pct=area, control_limits=limits(a), treatment_limits=limits(b),
                bridge_clean=all(r["bridge_dirty"] == "False" for r in a + b),
                control_first=max(r["ordinal"] for r in a) < min(r["ordinal"] for r in b),
                reversal=elapsed * diff["eleven_s"] < 0,
                reversal_with_drt=elapsed * (diff["eleven_s"] + diff["drt_s"]) < 0)


def analyze(runs, pairs, tolerance=Decimal(0)):
    groups = defaultdict(list)
    ids, orders, seen = set(), set(), set()
    for row in runs:
        r = read_run(row)
        key = tuple(r[k] for k in KEY)
        if (key, r["ordinal"]) in orders or r["log_sha256"] in ids:
            raise ValueError("Duplicate run identity or ordinal")
        ids.add(r["log_sha256"])
        orders.add((key, r["ordinal"]))
        groups[key, r["variant"]].append(r)
    results = []
    for p in pairs:
        block = tuple(p[k] for k in KEY)
        x, y = p["control"], p["treatment"]
        if x == y or (block, x, y) in seen:
            raise ValueError("Invalid or duplicate contrast")
        seen.add((block, x, y))
        a, b = groups[block, x], groups[block, y]
        if not a or not b:
            raise ValueError("Missing arm: " + str(p))
        results.append(dict(**{k: p[k] for k in KEY + ("control", "treatment")},
                            **{k: a[0][k] for k in IDENTITY}, n_a=len(a), n_b=len(b),
                            **assess(a, b, tolerance)))
    if not results:
        raise ValueError("No contrasts")
    return results


def waterfall(rows):
    selected = rows
    counts = {"comparisons": len(selected)}
    for k in ("elapsed", "cpu", "control_clean", "treatment_clean", "setup", "power", "area"):
        selected = [r for r in selected if r[k]]
        counts[k] = len(selected)
    return counts


def census(rows):
    joint = [r for r in rows if r["verdict"] == "joint gain"]
    return dict(cumulative=waterfall(rows), outcomes=Counter(r["verdict"] for r in rows),
                elapsed_ranges=Counter(r["timing"] for r in rows),
                clock_reversals=sum(r["reversal"] for r in rows),
                after_route=sum(r["reversal_with_drt"] for r in rows),
                joint_blocks=len({tuple(r[k] for k in KEY) for r in joint}),
                joint_designs=Counter(r["design"] for r in joint),
                joint_control_first=sum(r["control_first"] for r in joint),
                eligible_with_limits=sum(r["control_clean"] and r["control_limits"] for r in rows))


def archive(tolerance=Decimal(0)):
    labels = {(r["experiment"], r["treatment"]): r["june_screen"] or "unclassified" for r in table("legacy")}
    rows = analyze(table("runs"), table("contrasts"), tolerance)
    for r in rows:
        r["initial_label"] = labels.pop((r["experiment"], r["treatment"]))
    if labels:
        raise ValueError("Unmatched legacy labels")
    return rows
