"""Count optimal integral pin assignments in the six included square problems.

This is an analysis of the recorded surrogate costs, not a place-and-route run.
All proof checks use integer database units. Pin i currently occupies slot i.
"""
import csv
from hashlib import sha256
from itertools import permutations
import json
from math import prod
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/"bridge"))
from orfs.apply_ppl import build_ppl_placements, write_place_pin_tcl
from solvers.lp import solve_lp
from solvers.ppl_lp import build_ppl_assignment_lp


def certificate(cost):
    # Relabel columns with a candidate optimum. Edge i->j replaces i's slot
    # by the one held by j. Nonnegative reduced costs certify optimality.
    n=len(cost)
    rows,order=linear_sum_assignment(cost)
    assert np.array_equal(rows,np.arange(n))
    paired=cost[:,order]
    delta=paired-paired.diagonal()[:,None]
    v=np.zeros(n,dtype=np.int64)
    for _ in range(n):
        lower=np.minimum(v,(delta+v[:,None]).min(axis=0))
        if np.array_equal(lower,v):
            break
        v=lower
    reduced=delta+v[:,None]-v[None,:]
    assert (reduced>=0).all() and (reduced.diagonal()==0).all()
    return int(paired.trace()),reduced==0,order


def count_block(block):
    n=len(block)
    # Nested neighborhoods: previous choices consume exactly i of these slots.
    supports=sorted([set(np.flatnonzero(row)) for row in block],key=len)
    if all(a<=b for a,b in zip(supports,supports[1:])):
        return prod(len(s)-i for i,s in enumerate(supports))
    if n>9:
        raise ValueError("Outside the structure of the six test cases")
    return sum(all(block[i,j] for i,j in enumerate(m)) for m in permutations(range(n)))


def number(tight):
    # Every complete matching is a permutation of the relabeled columns,
    # hence all its edges lie on cycles. Components therefore factor.
    count,labels=connected_components(tight,directed=True,connection="strong")
    groups=[np.flatnonzero(labels==k) for k in range(count)]
    factors=[count_block(tight[np.ix_(g,g)]) for g in groups]
    assert all(f>0 for f in factors)
    return prod(factors),[g.tolist() for g in groups if len(g)>1]


def plans(case,keys,cost,unit,slots,best,order,tight,checks):
    where=BASE/"data"/"pins"
    path=where/(case+"-plan.json")
    if not path.exists():
        assert case=="june-jpeg" and not checks["changed"]
        return None
    plan=json.loads(path.read_bytes())
    names=[r["name"] for r in slots]
    assert set(keys)==plan.keys() and set(names)==set(plan.values())
    cols=np.array([names.index(plan[k]) for k in keys])
    idx=np.arange(len(keys))
    assert int(cost[idx,cols].sum())==best==int(checks["plan_dbu"])
    assert tight[idx,np.argsort(order)[cols]].all()
    assert int((cols!=idx).sum())==int(checks["changed"])
    return cols


def bridge(case,keys,cost,unit,slots,cols,best):
    stock={r["source_pin"]:r["name"] for r in slots}
    payload=dict(pins=[dict(name=k) for k in keys],slots=slots,label="verification",
                 design=dict(platform="nangate45",design_name=case,dbu_per_micron=unit),
                 cost_matrix=(cost/unit).tolist(),
                 stock_assignment=dict(slot_by_pin=stock,objective=int(cost.trace())/unit))
    lp,_=build_ppl_assignment_lp(payload)
    assert lp.n_vars==len(keys)**2
    sol=solve_lp(lp,"scipy-highs",tol=1e-9)
    assert sol.success and abs(sol.objective*unit-best)<1e-4
    found,_=build_ppl_placements(payload=payload,problem=lp,x=sol.x,tol=1e-6)
    assert len(found)==len({r.slot for r in found})==len(keys)
    assert sum(round(r.cost*unit) for r in found)==best
    if cols is None or case not in {"june-gcd","rebuilt-gcd"}:
        return
    # Restore the recorded optimum, not an arbitrary solution of the LP.
    recorded={k:slots[j]["name"] for k,j in zip(keys,cols)}
    x=np.zeros(lp.n_vars)
    for v in lp.metadata["variables"]:
        if v["slot"]==recorded[v["pin"]]:
            x[v["index"]]=1
    restored,_=build_ppl_placements(payload=payload,problem=lp,x=x,tol=1e-6)
    def commands(path):
        return re.findall(r"place_pin -pin_name .*?-placed_status",path.read_text())
    src=BASE/"actions"/case.split("-")[0]/"gcd"
    saved=[line for p in src.glob("*.tcl") for line in commands(p)]
    with TemporaryDirectory() as tmp:
        tcl=Path(tmp)/"pins.tcl"
        write_place_pin_tcl(tcl,restored,placed_status=True)
        lines=commands(tcl)
        assert len(lines)==len(keys)==len(saved) and sorted(lines)==sorted(saved)


def check(row):
    case=row["case"]
    raw=(BASE/"data"/"pins"/(case+".json")).read_bytes()
    assert sha256(raw).hexdigest()==row["projection_sha256"]
    data=json.loads(raw)
    slots=data["slots"]
    keys=[s["source_pin"] for s in slots]
    n=len(keys)
    assert len(set(keys))==n==len({(s["x_dbu"],s["y_dbu"]) for s in slots})==int(row["pins"])
    unit=data["dbu_per_micron"]
    cost=np.array(data["cost_dbu"])
    assert cost.dtype==np.int64 and cost.shape==(n,n) and unit==2000
    assert 0<=cost.min()<=cost.max()<10**7 and n<=264
    assert int(cost.trace())==int(row["stock_dbu"])
    best,tight,order=certificate(cost)
    optima,groups=number(tight)
    # Multiply by n+1: no tie-break benefit can outweigh one database unit.
    moved=1-np.eye(n,dtype=np.int64)
    bounds=[]
    for sign in (1,-1):
        _,_,witness=certificate(cost*(n+1)+sign*moved)
        assert cost[np.arange(n),witness].sum()==best
        bounds.append(int(np.sum(witness!=np.arange(n))))
    cols=plans(case,keys,cost,unit,slots,best,order,tight,row)
    bridge(case,keys,cost,unit,slots,cols,best)
    if case in {"june-gcd","rebuilt-gcd"}:
        pairs=sorted(sorted(keys[i] for i in g) for g in groups)
        assert pairs==[[f"req_msg[{k}]" for k in p] for p in [(11,12),(27,30),(28,29)]]
    return dict(assignment_count=optima,stock_dbu=int(cost.trace()),optimum_dbu=best,
                change_range=bounds,recorded=int(row["changed"]) if row["changed"] else None,
                nontrivial_components=sorted(map(len,groups)))


def main():
    if not __debug__:
        raise SystemExit("Enable assertions")
    with (BASE/"data/pins/index.csv").open(newline="") as f:
        cases=list(csv.DictReader(f))
    assert len(cases)==6 and cases[0]["projection_sha256"]==cases[2]["projection_sha256"]
    report={r["case"]:check(r) for r in cases}
    expected=json.loads((BASE/"data/pins/expected.json").read_bytes())
    assert report==expected
    print(json.dumps(report,sort_keys=True,indent=2))


if __name__=="__main__":
    main()
