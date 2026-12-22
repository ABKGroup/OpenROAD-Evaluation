"""Original predictor wrapper and cross-check; temporary build, synthetic IDs."""
from collections import Counter, defaultdict
import ctypes as ct
import math
from pathlib import Path
import subprocess
import numpy as np

HERE=Path(__file__).resolve().parent

def load(work):
    lib=work/"language.so"
    subprocess.run(["c++","-O3","-std=c++17","-fPIC","-shared",str(HERE/"language.cpp"),"-o",str(lib)],check=True)
    fn=ct.CDLL(str(lib)).evaluate
    w,p=ct.c_uint32,ct.c_void_p
    fn.argtypes=(p,w,p,w,p,p,w,p)
    fn.restype=None
    def evaluate(text,train,query,test):
        assert len(text)==train.sum() and len(query)==test.sum()
        assert all(a.dtype=="uint32" and a.flags.c_contiguous for a in (text,train,query,test))
        assert len(text)<2**29 and len(query)<2**29
        assert np.all(text<200019) and np.all(query<200019)
        out=np.empty((len(query),2),dtype="float32")
        fn(text.ctypes.data,len(text),train.ctypes.data,len(train),query.ctypes.data,test.ctypes.data,len(test),out.ctypes.data)
        assert np.isfinite(out).all() and out.min()>=0
        return out
    return evaluate

def verify(fn):
    """Independent Python reference verifies resets, smoothing and counts."""
    docs=[[0,3,0,3,1,8,9,8,0],[2,0,3,1,8,9,2,3],[4],[3,3,3,3,3,3,3]]
    query=[[0,3,1,8,9,8,2,0,6,7,0],[3,1,8,9,2,3,8],[3]*8,[1,0]]
    counts=defaultdict(Counter)
    for s in docs:
        for j,token in enumerate(s):
            for l in range(min(4,j)+1):
                counts[tuple(s[j-l:j])][token]+=1
    result=[]
    for s in query:
        for j,token in enumerate(s):
            u=p=(counts[()][token]+.1)/(sum(map(len,docs))+200019*.1)
            for l in range(1,min(4,j)+1):
                c=counts[tuple(s[j-l:j])]
                p=(c[token]+16*p)/(sum(c.values())+16)
            result.append([-math.log2(u),-math.log2(p)])
    vv=lambda x:np.array(x,dtype="uint32")
    scores=fn(vv(sum(docs,[])),vv(list(map(len,docs))),vv(sum(query,[])),vv(list(map(len,query))))
    assert np.allclose(scores,result,rtol=1e-6)
    return float(abs(scores-result).max())
