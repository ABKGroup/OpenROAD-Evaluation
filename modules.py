"""Compare bounded timing observations, keeping missing evidence distinct."""

from collections import Counter, defaultdict
from decimal import Decimal
from statistics import median
from project import ROOT, read_csv


def table(name):
    return read_csv(ROOT / "data" / (name + ".csv"))


def number(v):
    x = Decimal(v)
    if not x.is_finite():
        raise ValueError(v)
    return x


def compare(lo_a, hi_a, lo_b, hi_b):
    """Compare intervals on the same clock. Strict inequalities; smaller is better."""
    if not (0 < lo_a <= hi_a and 0 < lo_b <= hi_b):
        raise ValueError("Expected positive, ordered duration ranges")
    verdict = "faster" if hi_b < lo_a else ("slower" if lo_b > hi_a else "overlap")
    return verdict, 100 * (1 - hi_b / lo_a)


def initial():
    selected = defaultdict(list)
    names = defaultdict(lambda: defaultdict(list))
    for r in table("initial"):
        if r["included"] == "1":
            name = r["design"].rsplit("/", 1)[-1]
            value = number(r["removed_pct"])
            selected[r["id"]].append(value)
            if name != "21-sealed-scopes":
                names[r["id"]][name].append(value)
    return {k: dict(n=len(v), best=max(v), typical=median(v), names=len(names[k]),
                    by_name=median(median(group) for group in names[k].values()))
            for k, v in selected.items()}


def checks():
    reasons = defaultdict(set)
    for r in table("skip"):
        if r["would_skip"] == "1" and r["same_def"] == "0":
            reasons[r["id"]].add("changed DEF")
    for r in table("quality"):
        if max(number(r["power_mw_pct"]), number(r["area_um2_pct"])) > 2 or number(r["drc"]) > 0:
            reasons[r["id"]].add("power, area or DRC")
    batches = defaultdict(list)
    for r in table("actions"):
        batches[r["id"], r["case"]].append(int(r["applied"]))
    for (tag, _), counts in batches.items():
        if len(counts) == {"G-GP": 2, "G-SKEW": 1}[tag] and not any(counts):
            reasons[tag].add("no edit")
    return reasons


def transfer():
    blocks = defaultdict(list)
    for r in table("transfer"):
        blocks[r["id"]].append(r)
    issues = checks()
    summaries = {}
    for tag, values in initial().items():
        gaps = set()
        if tag.startswith("G-"):
            gaps.add("preparation not charged")
        if tag == "O-GRT":
            gaps.add("cost model")
        timing, floors = Counter(), []
        for r in blocks[tag]:
            if r["role"] == "censored":
                gaps.add("unfinished")
            if r["role"] not in {"test", "prepared", "model"}:
                continue
            if tag == "O-GRT" and r["variant"] != "retain full report":
                continue
            if tag.startswith("O-") and r["same"] != "1":
                issues[tag].add("output")
            if min(int(r["n_A"]), int(r["n_B"])) < 2:
                gaps.add("repeat missing")
                continue
            verdict, floor = compare(*(number(r[k]) for k in ("min_A", "max_A", "min_B", "max_B")))
            timing[verdict] += 1
            floors.append(floor)
        if not floors:
            gaps.add("no timed transfer")
        # The envelope is descriptive, not a lower confidence bound.
        credit = min(floors) if not (gaps or issues[tag]) and min(floors) > 0 else Decimal(0)
        summaries[tag] = dict(**values, counts=timing, gaps=sorted(gaps), issues=sorted(issues[tag]),
                              envelope=min(floors, default=None), credit=credit)
    return summaries


def coverage(year=2024, local=False, numeric=False, omit=()):
    rows = [r for r in table("papers") if int(r["year"]) == year and r["id"] not in omit]
    available = [r for r in rows if r["status"] == "scored" and
                 (not local or r["clock"] == "stage") and (not numeric or r["abstract"] == "number")]
    return dict(candidates=len(rows), unscored=sum(r["status"] == "full text not scored" for r in rows),
                n=len(available), local=sum(r["clock"] == "stage" for r in available),
                flow=sum(r["clock"] == "flow" for r in available),
                later=sum(r["downstream"] != "none" for r in available),
                **{k: sum(int(r[k]) for r in available) for k in ("route", "repeat", "spread", "prep", "link")})
