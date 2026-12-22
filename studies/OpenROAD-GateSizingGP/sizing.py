"""Inspect the June Ibex action screen and a later GCD conic sizing problem."""
from dataclasses import replace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse import csr_matrix,csc_matrix

ROOT=Path(__file__).resolve().parent
HERE=ROOT/"data/selection"
sys.path.insert(0,str(ROOT/"bridge"))
from orfs import apply_rsz as rsz,emit_rsz_hook as hook
from solvers.canon import ConicProblem
from solvers.conic import solve_clarabel


def load(stem):
    return json.loads((HERE/(stem+".json")).read_bytes())


def check_gate(record):
    gate=rsz.TimingGate(**record["limits"])
    before=record["pre"]
    result=record["post_reload"]
    test=rsz.timing_gate_result(before,result["timing"],gate)
    assert test["checks"]==result["timing_gate"]["checks"]
    assert test["ok"]==result["timing_gate"]["ok"]
    for name,delta in record["deltas"].items():
        assert abs(test["deltas_ps"][name]-delta*1e12)<1e-8
    assert result["check_placement"]["ok"]
    return gate,test


def ibex():
    record=load("ibex")
    gate,result=check_gate(record)
    assert result["ok"] and result["post_ps"]["setup_wns"]<0
    strict=replace(gate,post_setup_wns_min_ps=0)
    assert not rsz.timing_gate_result(record["pre"],record["post_reload"]["timing"],strict)["ok"]
    counts=record["selection_counts"]
    assert counts["candidate_count"]==1710 and counts["context_ordered_count"]==10
    # Replay only the three retained candidates. The others are checked
    # numerically against the cap; no original full solution vector needed.
    initial=[rsz.SelectedCandidate(rsz.RecoverCandidate(**{k:v for k,v in row.items() if k!="fraction"}),
                                   row["fraction"]) for row in record["initial"]]
    charge={int(k):v for k,v in record["output_cost_dbu"].items()}
    assert len(charge)==10
    context={k:dict(output_net_hpwl_dbu_max=v) for k,v in charge.items()}
    kept,summary=rsz.limit_selected_by_context_budgets(initial,context,
                        max_output_net_hpwl_sum_dbu=record["budget"])
    used=summary["totals"]["output_net_hpwl_dbu_sum"]
    assert used==19700 and used<=record["budget"]==26000
    dropped=record["budget_exclusions"]
    assert set(dropped)==set(charge)-{x.candidate.index for x in kept}
    assert all(used+charge[k]>record["budget"] for k in dropped)
    assert len(kept)==3 and all(a["timing_gate_ok"] for a in record["audit"])
    passing,filter_info=rsz.filter_selected_by_sta_candidate_audit(kept,record["audit"])
    bad,=filter_info["rejected"]
    assert bad["reasons"]==["not_all_swaps_applied"] and bad["audit_row"]["skips"]==["swapMaster_failed"]
    ids=[s.candidate.index for s in passing]
    assert ids==[9,270]
    passes={r["count"]:r for r in record["prefix"]}
    def evaluate(n):
        obs=passes[n]
        assert rsz.timing_gate_result(record["pre"],obs["post"],gate)["ok"]==obs["ok"]
        return dict(count=n,ok=obs["ok"])
    count,evals=rsz.find_largest_clean_prefix(len(passing),record["prefix_mode"],evaluate)
    assert count==2 and [v["count"] for v in evals]==[1,2]
    source=HERE/"ibex.json"
    report,swaps=hook.load_validated_swaps(source,allow_unsafe=False,**record["limits"])
    assert [s["index"] for s in swaps]==ids
    def commands(path):
        return path.read_text().split("set gpu_boyd_rsz_swaps {",1)[1].split("\n}",1)[0]
    with TemporaryDirectory() as tmp:
        dest=Path(tmp)/"screen.tcl"
        hook.emit_hook(apply_report_path=source,apply_report=report,swaps=swaps,out=dest,label="ibex")
        saved,=(ROOT/"actions/june/ibex").glob("*.tcl")
        assert commands(saved)==commands(dest)
    print("June Sky130 HD Ibex: 10 screened, 3 budgeted, 2 applied. Setup WNS (ps):",
          result["post_ps"]["setup_wns"])


def gcd():
    data=load("conic")
    a=csr_matrix((data["a_data"],data["a_indices"],data["a_indptr"]),shape=data["a_shape"])
    model=ConicProblem("gcd",csc_matrix((312,312)),np.asarray(data["q"]),a,np.asarray(data["b"]),
                       json.loads(data["cone_json"]))
    assert a.shape==(754,312) and model.cone["exp"]==130
    _,candidates=rsz.load_candidates(HERE/"candidates.json")
    assert len(candidates)==182
    old=load("solution")
    replay=solve_clarabel(model,old["tol"])
    assert replay.success
    record=load("gcd")
    for label,x in [("stored",np.array(old["x"])),("local",replay.x)]:
        objective=float(np.sum(model.q*x))
        assert abs(objective-old["objective"])<1e-3
        selected=rsz.select_candidates(candidates,x[:len(candidates)],min_fraction=.999,max_swaps=None)
        answer=selected[0].candidate
        if label=="stored":
            assert len(selected)==34 and answer.index==record["apply"]["applied"][0]["index"]==17
        print("Rebuilt GCD:",label,round(objective,5),len(selected),"passed, first index",answer.index)
    _,test=check_gate(record)
    assert not test["ok"] and test["deltas_ps"]["setup_wns"] < -35
    try:
        hook.load_validated_swaps(HERE/"gcd.json",allow_unsafe=False,**record["limits"])
    except ValueError as e:
        assert "timing_gate_failed" in str(e)
    else:
        raise AssertionError("The recorded gate must reject the GCD replacement")
    print("GCD hook rejected. Setup WNS change (ps):",test["deltas_ps"]["setup_wns"])


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    ibex()
    gcd()
