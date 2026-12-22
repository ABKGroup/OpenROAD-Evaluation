"""Reconstruct the per-task and overall acceptance counts from the trial projections."""
from collections import Counter, defaultdict
import csv
import hashlib
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def rows(rel):
    with (ROOT/rel).open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    for r in rows("provenance.csv"):
        assert hashlib.sha256((ROOT/r["file"]).read_bytes()).hexdigest()==r["sha256"]
    trials=rows("data/trials.csv")
    groups=defaultdict(set)
    passed=Counter()
    usage=Counter()
    for r in trials:
        domain,task,arm=r["domain"],r["task"],r["config"]
        idx=domain,arm,task
        assert int(r["trial"]) not in groups[idx]
        groups[idx].add(int(r["trial"]))
        assert r["ok"] in {"0","1"}
        assert 0<int(r["iters"])<=int(r["max_iters"])==(4 if domain=="py" else 8)
        assert int(r["max_tokens"])=={"rtl":800,"py":200,"smtbv":700}[domain]
        assert int(arm.split("-")[1])==int(r["ce_set_size"])
        expected_mode=("best_of_n" if arm.endswith("@best_of_n") else
                       "self_refine" if arm.endswith("@self_refine") else "ceg_repair")
        assert r["loop_mode"]==expected_mode
        passed[idx]+=int(r["ok"])
        usage[domain]+=int(r["prompt_tokens"])+int(r["completion_tokens"])
    assert len(trials)==4550 and len(groups)==91
    assert all(v==set(range(50)) for v in groups.values())
    assert sum(usage.values())==8085805
    record=rows("data/per_task.csv")
    assert {(r["domain"],r["config"],r["task"]) for r in record}==set(groups)
    totals=Counter()
    for r in record:
        idx=r["domain"],r["config"],r["task"]
        n=passed[idx]
        assert int(r["n"])==50 and n==int(r["n_ok"]) and n/50==float(r["success"])
        totals[idx[:2]]+=n
    print("Accepted, 50 trials/task: independent, self-revision, k=0, k=1")
    arms=["decoded-0-none"+suffix for suffix in ("@best_of_n","@self_refine","")]+["decoded-1-none"]
    for domain,expected in {"py":[71,153,152,184],"smtbv":[184,207,189,188],"rtl":[148,130,122,115]}.items():
        values=[totals[domain,a] for a in arms]
        assert values==expected
        print(domain,values,"of",150 if domain=="rtl" else 250)
    tasks=("alu8_flags","bcd_add8","crc8_16")
    changes=[passed["rtl",arms[-1],t]-passed["rtl",arms[-2],t] for t in tasks]
    assert changes==[10,-1,-16]
    print("RTL, k=1 minus k=0:",dict(zip(tasks,changes)))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    main()
