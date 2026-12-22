"""Run the policy, geometry, benchmark loader and scoring stages without model calls."""
import contextlib
import io
import math
import os
from pathlib import Path
import sys
import tempfile
from place import load_code, search

if not __debug__:
    raise SystemExit("Enable assertions")
root=Path(__file__).resolve().parent
if sys.argv[1:] not in ([],["--early"]):
    raise SystemExit("usage: python exercise.py [--early]")
load_code(bool(sys.argv[1:]))
os.environ.pop("BENCHMARK_DIR",None)
os.environ["PPA_AWARE_PDN_STRIPE_PITCH_UM"]="10"

import torch
import public_score
from track_c import llm_assisted_placer as policy
from track_downstream import ppa_aware_portfolio_adapter as pdn
from submission import engine
from macro_place.loader import load_benchmark_from_dir
from macro_place.utils import validate_placement

torch.set_num_threads(1)
assert not policy._llm_enabled()
assert public_score._try_load_exact_context(None)[:2]==(None,None)
assert ("june11" in Path(pdn.__file__).parts)==bool(sys.argv[1:])
valid=sorted(policy._sequence_allowed_policies())
raw={"policies":["unsupported",valid[0],valid[0],valid[1]],"seed":policy.ALLOWED_SEEDS[0]}
decision=policy._sanitize_sequence(raw,{},"invalid",2)
assert decision["policies"]==valid[:2] and not decision["fallback"]
assert pdn._merge_intervals([(6,7),(1,5),(15,15),(20,21)],1)==[(1,7,5,2),(20,21,1,1)]
assert pdn._stripe_count(11,40)==3
pos=torch.tensor([[20.,30.],[33.,30.]])
size=torch.tensor([[10.,10.],[10.,10.]])
assert not engine._has_hard_overlaps(pos.numpy(),size.numpy())
assert engine._has_hard_overlaps(pos.numpy(),size.numpy(),gap=12.)
out,stats=pdn._simulate_orfs_gap_push(pos,size,100.,100.)
assert stats["orfs_gap_moved_fraction"]>0 and torch.isfinite(out).all()
assert not engine._has_hard_overlaps((out+0.5*size).numpy(),size.numpy())
print("Policy and geometry checks passed:",Path(pdn.__file__).relative_to(root))
print("Lower-left coordinates after gap push:",out.tolist())


with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
    for name in ("initial.plc","netlist.pb.txt"):
        (Path(tmp)/name).write_bytes((root/"demo"/name).read_bytes())
    os.environ["BENCHMARK_DIR"]=tmp
    os.environ["TRACK_B_PORTFOLIO_LOG_DIR"]=str(Path(tmp)/"diagnostics")
    benchmark,_=load_benchmark_from_dir(tmp)
    assert (benchmark.num_nets,benchmark.num_hard_macros)==(1,2)
    alternate,_=load_benchmark_from_dir(tmp)
    alternate.net_nodes[0][0]=1
    assert public_score._try_load_exact_context(alternate)[0] is None
    rows=[]
    for label,x,y in [("far",75,85),("near",55,45),("overlap",15,25)]:
        placement=benchmark.macro_positions.clone()
        placement[1]=torch.tensor([x,y])
        proxy,msg=policy._score_exact_or_inf(placement,benchmark)
        assert math.isfinite(proxy)==(label!="overlap"),(label,proxy,msg)
        rows.append(dict(label=label,placement=placement,exact_proxy=proxy))
    assert rows[0]["exact_proxy"]>rows[1]["exact_proxy"]
    for candidate,expected in zip(rows,[0.6707,0.3707]):
        assert math.isclose(candidate["exact_proxy"],expected,abs_tol=1e-6)
    scored=pdn.DownstreamAwarePortfolioAdapter()._score_candidates(benchmark,rows)
    assert {r["label"] for r in scored}=={"far","near"} and len(scored)==2
    assert all(math.isfinite(r["ppa_downstream_prior"]) for r in scored)
    assert {r["label"]:r["proxy_rank"] for r in scored}=={"far":2,"near":1}
    for x in [float("nan"),float("inf"),-5,101]:
        pos=benchmark.macro_positions.clone()
        pos[1,0]=x
        assert not validate_placement(pos,benchmark)[0]
        assert not math.isfinite(policy._score_exact_or_inf(pos,benchmark)[0])
    os.environ.pop("PPA_AWARE_PDN_STRIPE_PITCH_UM")
    generated=search(benchmark,[7,19])
    assert generated["selected_seed"] in (7,19)
    assert all(q["validation"]=="ok" for q in generated["trials"])
    assert generated["trials"][0]["centers_um"]==search(benchmark,[7])["trials"][0]["centers_um"]
    fixed,_=load_benchmark_from_dir(tmp)
    fixed.macro_fixed[0]=True
    assert public_score._try_load_exact_context(fixed)[0] is None
    pos=engine.AnalyticalSAPlacer(seed=7,num_threads=1,device="cpu").place(fixed)
    assert validate_placement(pos,fixed)[0] and torch.equal(pos[0],fixed.macro_positions[0])
    pos[0,0]+=1
    assert not validate_placement(pos,fixed)[0]
print("Reduced CPU placement: selected seed",generated["selected_seed"])
print("Two-macro proxy and downstream scoring:",[(r["label"],r["exact_proxy"]) for r in scored])
