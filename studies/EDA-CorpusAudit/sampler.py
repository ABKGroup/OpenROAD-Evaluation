"""Paired permutation sampler. Each cohort is a list of integer group IDs."""
import numpy as np

N=12

SEED=12062026

BUDGET=2000000

def plans(a, cohorts, budget=BUDGET, repeats=N):
    # For each replicate, generate a single shuffled permutation of all
    # nonempty rows. Restrictions to any group are uniform permutations too.
    rng=np.random.default_rng(SEED)
    out=[]
    sizes=(a["n"]>0).nonzero()[0].astype("uint32")
    picked=np.zeros(len(a),dtype=bool)
    for rep in range(repeats):
        order=rng.permutation(sizes)
        group=a["group"][order]
        for name in cohorts:
            flags=np.zeros(int(group.max())+1,dtype=bool)
            flags[cohorts[name]]=True
            # Find the prefix once. The final document is truncated exactly.
            cand=order[flags[group]]
            total=np.cumsum(a["n"][cand],dtype="int64")
            stop=int(np.searchsorted(total,budget))
            assert stop<len(cand)
            end=int(a["n"][cand[stop]])-int(total[stop]-budget)
            chosen=cand[:stop+1].copy()
            assert 0<end<=a["n"][chosen[-1]]
            picked[chosen]=True
            out.append((rep,name,chosen,end))
    return a,out,picked

def summarize(data):
    result={}
    for name,values in data.items():
        result[name]={}
        for k in values[0]:
            numbers=np.array([r[k]for r in values],dtype=float)
            result[name][k]=dict(mean=float(numbers.mean()),low=float(numbers.min()),high=float(numbers.max()),
                                 sd=float(numbers.std(ddof=1)))
    return result
