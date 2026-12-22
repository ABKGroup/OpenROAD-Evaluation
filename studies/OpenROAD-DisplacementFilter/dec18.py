"""Earlier, overlapping port study. Separate its denominators from the later replay."""
from collections import Counter, defaultdict
import csv
from pathlib import Path
from statistics import mean, median

ROOT=Path(__file__).resolve().parent/"data"


def read(name):
    with (ROOT/(name+".csv")).open(newline="",encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def repair(cases):
    outcomes={}
    for label,label_skip,n,proposed,changed in [("repair-check","guard_would_skip",11,11,7),("extra","skip",5,3,3)]:
        rows=read("dec18/"+label)
        assert len(rows)==n and all(r["exit"]=="0" for r in rows)
        accepted={r["case"]:r["before_def"]!=r["after_def"] for r in rows if r[label_skip]=="1"}
        assert len(accepted)==proposed and sum(accepted.values())==changed
        assert not set(outcomes)&set(accepted)
        outcomes.update(accepted)
        print(label,changed,"changes in",proposed,"proposed skips")
    assert {name:r["skip_changed"]=="1" for name,r in cases.items() if r["guard"]=="would skip"}==outcomes
    later=read("repair")
    assert len(later)==10 and all(r["case"] in cases for r in later)
    print("December 18 port: %d changes in %d recommended skips across %d inputs."%
          (sum(outcomes.values()),len(outcomes),len(cases)))
    print("All ten later transfer labels also occur here; do not pool by adding counts.")


def placement(cases):
    by_case=defaultdict(list)
    for r in read("dec18/placement-trials"):
        assert r["exit"]=="0" and not r["issues"]
        r["compute"]=sum(float(r[key]) for key in ("legal_s","improve_s","mirror_check_s"))
        by_case[r["case"]].append(r)
    assert by_case.keys()==cases.keys()
    for key,records in by_case.items():
        assert len(records)==8
        for k in ("def_hash","odb_hash","input_def","input_lefs","hpwl_um"):
            assert records[0][k] and len({r[k] for r in records})==1
        for batch,seq in [("ABBA","0110"),("BAAB","1001")]:
            run=sorted([r for r in records if r["batch"]==batch],key=lambda r:r["order"])
            assert len({r["cpu"] for r in run})==1 and "".join(r["on"] for r in run)==seq
        a,b=[[r["compute"] for r in records if r["on"]==flag] for flag in ("0","1")]
        assert max(b)<min(a)
        pct=100*(1-mean(b)/mean(a))
        assert abs(pct-float(cases[key]["compute_saving_pct"]))<1e-6
    primary=[r for r in cases.values() if r["group"]!="stress"]
    assert len(primary)==22 and len({r["family"] for r in primary})==16
    assert [r["case"] for r in cases.values() if not r["clock_s"]]==["ram2sky"]
    for subset in (primary,list(cases.values())):
        values=[float(r["compute_saving_pct"]) for r in subset]
        print(len(subset),"cases, matching output hashes, median local savings %.3f%%"%median(values))
    print("Timing omits library loading, parasitics, reports and downstream stages.")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    records={r["case"]:r for r in read("dec18/placement-cases")}
    assert len(records)==40 and Counter(r["group"] for r in records.values())=={
        "confirmation":15,"development":7,"stress":18}
    if (ROOT/"dec18/repair-check.csv").exists():
        repair(records)
    else:
        placement(records)
