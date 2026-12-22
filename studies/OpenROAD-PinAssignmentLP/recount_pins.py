"""Independent count, based on saved permutations and paths back to each edge."""
from collections import Counter
from functools import lru_cache
import itertools
import json
from pathlib import Path
import numpy as np


@lru_cache(maxsize=4096)
def matchings(cols):
    # Count permutations recursively, merging exchangeable columns after each row.
    if not cols:
        return 1
    ways=0
    for mask,weight in Counter(cols).items():
        if mask & 1:
            sub=list(cols)
            sub.remove(mask)
            reduced=tuple(sorted(x>>1 for x in sub))
            if not reduced or reduced[0]:
                ways+=weight*matchings(reduced)
    return ways


def recount(a,perm):
    cols=a[:,perm]
    diff=cols-cols.diagonal()[:,None]
    shortest=diff.copy()
    for i in range(len(perm)):
        shortest=np.minimum(shortest,shortest[:,i,None]+shortest[i,None,:])
    assert not shortest.diagonal().any()
    # An edge can occur in an optimum iff it closes a zero-weight cycle.
    ok=(diff+shortest.T)==0
    unseen=set(range(len(perm)))
    count=1
    sizes=[]
    while unseen:
        k=min(unseen)
        comp={k}
        while True:
            grow=comp|set(np.flatnonzero(ok[list(comp),:].any(axis=0)))
            if grow==comp:
                break
            comp=grow
        assert comp<=unseen
        unseen-=comp
        if len(comp)==1:
            continue
        sizes.append(len(comp))
        block=ok[np.ix_(sorted(comp),sorted(comp))]
        order=block.sum(axis=1).argsort()
        masks=[sum(1<<int(i) for i in np.flatnonzero(row)) for row in block[order].T]
        count*=matchings(tuple(sorted(masks)))
    return count,sorted(sizes)


def main():
    if not __debug__:
        raise SystemExit("Enable assertions")
    base=Path(__file__).resolve().parent
    from assignments import certificate,number
    rng=np.random.default_rng(72971)
    for size in range(1,8):
        for _ in range(12):
            a=rng.integers(0,4,size=(size,size),dtype=np.int64)
            ordered=sorted((sum(a[i,j] for i,j in enumerate(p)),p)
                           for p in itertools.permutations(range(size)))
            value,first=ordered[0]
            exact=sum(cost==value for cost,_ in ordered)
            v,tight,_=certificate(a)
            assert value==v
            assert exact==number(tight)[0]==recount(a,first)[0]
    results={}
    for name in ("june-gcd","june-jpeg","rebuilt-gcd","transfer-gcd","transfer-jpeg","transfer-ibex"):
        d=base/"data/pins"
        src=json.loads((d/(name+".json")).read_bytes())
        a=np.asarray(src["cost_dbu"],dtype=np.int64)
        old={s["source_pin"]:s["name"] for s in src["slots"]}
        slots=list(old.values())
        pins=list(old.keys())
        test=d/(name+"-plan.json")
        plan=json.loads(test.read_bytes()) if test.exists() else old
        perm=np.asarray([slots.index(plan[p]) for p in pins])
        assert sorted(perm)==list(range(len(pins)))
        count,sizes=recount(a,perm)
        minimum,tight,order=certificate(a)
        n=len(pins)
        assert int(a[np.arange(n),perm].sum())==minimum and count==number(tight)[0]
        from scipy.optimize import linear_sum_assignment
        bounds=[]
        for sign in (1,-1):
            x,y=linear_sum_assignment(np.where(tight,sign*(np.arange(n)[:,None]!=order[None,:]),n+1))
            assert a[x,order[y]].sum()==minimum
            bounds.append(int((x!=order[y]).sum()))
        results[name]=dict(assignment_count=count,stock_dbu=int(a.trace()),optimum_dbu=minimum,
                           recorded=int((perm!=np.arange(n)).sum()) if test.exists() else None,
                           change_range=bounds,nontrivial_components=sizes)
        print(name,count,bounds,sizes)
    assert results==json.loads((d/"expected.json").read_bytes())
    print("84 exhaustive small cases and six complete pin matrices passed.")


if __name__=="__main__":
    main()
