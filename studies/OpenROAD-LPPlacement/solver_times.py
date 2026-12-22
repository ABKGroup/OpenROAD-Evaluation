"""Compute medians for the five matrix comparison, independent of the flow clocks."""
import csv
from math import ceil
from pathlib import Path
from statistics import median

BASE=Path(__file__).resolve().parent/"data"/"solver-june"


def records(name):
    with (BASE/(name+".csv")).open(newline="") as stream:
        return list(csv.DictReader(stream))


def results():
    for spec in records("matrices"):
        design=spec["design"]
        rows=records(design)
        a,b="scipy-highs","cupdlpx"
        med={}
        for k in sorted({r["backend"] for r in rows}):
            block=[r for r in rows if r["backend"]==k]
            if block[0]["status"]=="timeout":
                assert len(block)==1 and k=="ortools-pdlp" and design in {"jpeg","black_parrot"}
                continue
            assert len(block)==6 and sorted(int(r["repeat"]) for r in block)==list(range(6))
            assert all(r["success"]=="True" and (r["warmup"]=="True")==bool(r["repeat"]=="0") for r in block)
            timed=[r for r in block if r["warmup"]=="False"]
            assert len(timed)==5
            med[k]={f:median(float(r[f]) for r in timed) for f in ("solve_seconds","total_seconds","objective")}
        assert a in med and b in med and "cuopt" in med
        e,c,g=float(spec["extract_s"]),med[a]["solve_seconds"],med[b]["solve_seconds"]
        # A sensitivity calculation, not a timing of a physical implementation.
        uses=ceil(e/(c-2*g)) if c>2*g else None
        if uses:
            assert (e+uses*c)/(e+uses*g)>=2 and (e+(uses-1)*c)/(e+(uses-1)*g)<2
        yield dict(design=design,median=med,extract=e,solver_ratio=c/g,combined=(e+c)/(e+g),
                   relative_objective_gap=abs(med[a]["objective"]-med[b]["objective"])/abs(med[a]["objective"]),
                   uses=uses)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    values=list(results())
    assert len(values)==5
    print("Design: seconds (HiGHS / cuPDLPx), ratio, ratio including common extraction, solves for 2x")
    for r in values:
        times=r["median"]
        print(r["design"], "%.3f / %.3f"%(times["scipy-highs"]["solve_seconds"],times["cupdlpx"]["solve_seconds"]),
              "%.3fx, %.3fx,"%(r["solver_ratio"],r["combined"]),r["uses"])
    last=values[-1]
    assert last["design"]=="black_parrot" and round(last["solver_ratio"],2)==15.04
    assert round(last["combined"],2)==1.23 and last["uses"]==5
