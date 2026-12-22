"""Small token-ID tests for the original overlap matcher and predictor."""
import ctypes as ct
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import predictor


def compile_index(work):
    path=work/"passage.so"
    src=Path(__file__).resolve().with_name("passage.cpp")
    subprocess.run(["c++","-std=c++17","-O2","-shared","-fPIC",str(src),"-o",str(path)],check=True)
    index=ct.CDLL(str(path))
    p,u=ct.c_void_p,ct.c_uint32
    index.build.argtypes=(p,u,u,p,u)
    index.build.restype=p
    index.lookup.argtypes=(p,p,u,ct.c_ubyte)
    index.lookup.restype=None
    index.finish.argtypes=(p,p,u,p,p)
    index.finish.restype=None
    return index


def covered(index,queries,reference,k):
    """Test positions (not windows) covered by at least one reference passage."""
    if not 1<=k<=512 or not queries:
        raise ValueError("Supply queries and a window of 1 through 512 tokens")
    if sum(map(len,queries))>5_000_000:
        raise ValueError("This example limits index memory to five million query positions")
    def tokens(seq):
        z=np.asarray(seq,dtype=np.uint32,order="C")
        assert z.ndim==1 and len(z)<2**30 and np.all(z<200019)
        return z
    q=tokens([t for doc in queries for t in doc])
    sizes=np.array(list(map(len,queries)),dtype=np.uint32)
    seg=index.build(q.ctypes.data,len(q),k,sizes.ctypes.data,len(sizes))
    marks=np.zeros(len(q),dtype=np.uint8)
    counts=np.zeros(256,dtype=np.uint64)
    try:
        for doc in reference:
            z=tokens(doc)
            index.lookup(seg,z.ctypes.data,len(z),1)
    finally:
        index.finish(seg,sizes.ctypes.data,len(sizes),marks.ctypes.data,counts.ctypes.data)
    start=np.flatnonzero(marks)
    delta=np.zeros(len(q)+1,dtype=np.int32)
    delta[start]+=1
    delta[start+k]-=1
    return np.cumsum(delta)[:-1]>0


def reference_mask(queries,reference,k):
    spans={tuple(r[i:i+k]) for r in reference for i in range(len(r)-k+1)}
    mask=[]
    for q in queries:
        flags=[False]*len(q)
        for i in range(len(q)-k+1):
            if tuple(q[i:i+k]) in spans:
                flags[i:i+k]=[True]*k
        mask.extend(flags)
    return mask


def exercise(work):
    fn=predictor.load(work)
    error=predictor.verify(fn)
    print("Five-token predictor: max error relative to Python, bits:",error)
    index=compile_index(work)
    seq=list(range(200))
    refs=[seq[:60],seq[60:75],seq[110:170],seq[120:179],[],[9]*77]
    queries=[seq,seq[:48],[],seq[15:70],[9]*112,seq[:80]]
    for k in (1,4,16,50,128):
        mask=covered(index,queries,refs,k)
        assert mask.tolist()==reference_mask(queries,refs,k)
        if k==50:
            assert mask[:200].sum()==60+69
            assert not mask[200:248].any()
            assert not mask[60:110].any()
    print("Exact token windows: five widths, repeated passages and boundaries verified.")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    with tempfile.TemporaryDirectory() as folder:
        exercise(Path(folder))
