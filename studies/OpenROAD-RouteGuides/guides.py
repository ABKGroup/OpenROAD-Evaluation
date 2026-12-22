"""Check regenerated guide selections, costs and GCD file hashes without a GPU."""
import csv
from hashlib import sha256
import json
from math import prod, isclose
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

BASE=Path(__file__).resolve().parent
ROOT=BASE/"data"/"choices"
sys.path.insert(0,str(BASE/"bridge"))
from orfs import apply_grt as apply
from orfs.extract_grt import CandidateTree,build_mcf_lp
from solvers.lp import solve_lp


def load(tag):
    return json.loads((ROOT/(tag+".json")).read_bytes())


def rebuild(m):
    n=len(m["net_names"])
    options=[[] for _ in range(n)]
    candidates=[]
    ptr=m["candidate_edge_indptr"]
    edges=m["candidate_edge_indices"]
    for k,i in enumerate(m["candidate_net"]):
        candidate=CandidateTree(int(i),int(m["candidate_local_index"][k]),m["candidate_name"][k],
                                tuple(map(int,edges[ptr[k]:ptr[k+1]])),float(m["candidate_cost"][k]))
        assert len(candidate.edge_ids)==len(set(candidate.edge_ids))
        assert abs(candidate.cost-2.85*len(candidate.edge_ids))<1e-9
        candidates.append(candidate)
        options[i].append(candidate)
    # GCD only: bound the worst load on each edge under every combination
    # of shortest candidates. This is not a detailed routing capacity test.
    loads=np.zeros_like(m["edge_capacity"])
    best=[]
    min_edges=0
    for choices in options:
        count=min(len(c.edge_ids) for c in choices)
        min_edges+=count
        eligible=[frozenset(c.edge_ids) for c in choices if len(c.edge_ids)==count]
        assert len(eligible)==len(set(eligible))
        best.append(len(eligible))
        for edge in set().union(*eligible):
            loads[edge]+=1
    residual=float(np.min(m["edge_capacity"]-loads))
    assert residual>0
    lp=build_mcf_lp("gcd",n,m["edge_capacity"],candidates,{},1e6)
    fit=solve_lp(lp,"scipy-highs",tol=1e-9)
    assert fit.success and abs(fit.objective-min_edges*2.85)<1e-6
    return lp,dict(optimal_integral_selections=prod(best),min_edge_headroom=residual)


def projection(which,n):
    if which.endswith("gcd"):
        return {k:np.asarray(v) for k,v in load(which+"-maps").items()}
    data=load(which+"-choices")
    names=np.full(len(data["net"]),"other",dtype="U10")
    names[data["guide"]]="guide-file"
    return dict(net_names=np.arange(n),candidate_net=np.asarray(data["net"]),
                candidate_cost=np.asarray(data["length"])*2.85,
                candidate_local_index=np.asarray(data["local"]),candidate_name=names)


def check(row):
    case=row["case"]
    method=row["method"]
    n=int(row["nets"])
    k=int(row["trees"])
    m=projection(case,n)
    index=m["candidate_net"]
    cost=m["candidate_cost"]
    assert len(index)==len(cost)==k and np.array_equal(np.unique(index),np.arange(n))
    saved=load(case+"-"+method)
    x=np.zeros(k)
    assert len(saved["indices"])==len(set(saved["indices"]))==len(saved["x"])
    x[saved["indices"]]=saved["x"]
    assert abs(float(x@cost)-float(row["objective"]))<1e-5
    # Separate the plan cost from deviations from the one-unit-per-net constraint.
    least=np.full(n,np.inf)
    np.minimum.at(least,index,cost)
    mass=np.bincount(index,weights=x)
    base=float(least.sum())
    residual=float(least@(mass-1))
    extra=float(x@(cost-least[index]))
    assert abs(base+residual+extra-float(row["objective"]))<1e-5
    ties=np.bincount(index,weights=(cost==least[index]))
    selected,summary=apply.choose_candidates(m,x,min_confidence=0.999)
    assert summary["nets_skipped"]==int(row["skipped"])
    assert summary["fractional_route_variables"]==int(row["fractional"])
    gcd=case.endswith("gcd")
    selected,flt=apply.filter_selected_candidates_by_name(m,selected,() if gcd else ("guide-file",))
    assert flt["nets_after_filter"]==int(row["after_filter"])
    assert int(row["fallback"])==(0 if gcd else n-int(row["after_filter"]))
    answer=dict(case=case,backend=method,nets=n,
                tied_minimum=int(sum(ties>1)),independent_minima=round(base,4),
                max_unit_residual=float(np.max(abs(mass-1))),mass_term=residual,
                cost_above_minima=extra,skipped=summary["nets_skipped"],
                retained=flt["nets_after_filter"],fallback=int(row["fallback"]))
    if gcd:
        lp,stats=rebuild(m)
        answer.update(stats)
        assert apply.rounded_usage_report(lp,m,selected)["overflow_row_count"]==0
        with TemporaryDirectory() as tmp:
            guide=Path(tmp)/"output.guide"
            emitted=apply.write_guide_file(guide,m,selected,layer_names=dict(H="metal3",V="metal4",local="metal1"),
                                           include_endpoint_boxes=True,merge_boxes=True)
            assert emitted["guide_boxes"]==int(row["boxes"])
            assert sha256(guide.read_bytes()).hexdigest()==row["guide_sha256"]
            if case=="rebuilt-gcd":
                assert guide.read_bytes()==(BASE/"actions/rebuilt/gcd"/(method+".guide")).read_bytes()
    return answer


def main():
    if not __debug__:
        raise SystemExit("Enable assertions")
    with (ROOT/"index.csv").open(newline="") as f:
        obs=[check(row) for row in csv.DictReader(f)]
    assert len(obs)==8
    expected=load("verified")
    assert len(expected)==len(obs)
    for a,b in zip(obs,expected):
        assert set(a)==set(b)
        for k,v in b.items():
            if isinstance(v,float):
                assert isclose(a[k],v,rel_tol=1e-8,abs_tol=1e-7)
            else:
                assert a[k]==v
    print(json.dumps(obs,sort_keys=True,indent=2))


if __name__=="__main__":
    main()
