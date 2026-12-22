"""Small CPU experiment with the included engine, challenge scorer and selector.

Not the historical portfolio. Only use trusted benchmark inputs.
"""
import argparse
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


def load_code(early):
    root=Path(__file__).resolve().parent
    for key in list(os.environ):
        if key.startswith(("PPA_AWARE_","TRACK_C_","HIER_GRAPH_","TRACK_B_")) or key=="ORFS_CORE_AREA_OVERRIDE":
            del os.environ[key]
    os.environ.update(MACRO_PLACE_ROOT=str(root/"challenge"),OMP_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1",MPLBACKEND="Agg")
    sys.path.insert(0,str(root/"challenge"))
    sys.path.insert(0,str(root/"submission"))
    if early:
        for group in ["track_b","track_c","track_downstream"]:
            mod=__import__(group)
            mod.__path__=[str(root/"june11"/group),str(root/group)]


def search(benchmark, seeds):
    from submission import engine
    from track_c import llm_assisted_placer as policy
    from track_downstream import ppa_aware_portfolio_adapter as pdn
    # Deliberately reduce the original optimization budgets for an offline test.
    engine.STEP3_ITERS=engine.STEP6_ITERS=10
    engine.EXACT_DENSITY_ITERS=engine.GLOBAL_PLACE_ITERS=10
    engine.ALL_MACRO_SA_MAX_ITERS=60
    candidates=[]
    trials=[]
    for seed in seeds:
        placer=engine.AnalyticalSAPlacer(seed=seed,num_threads=1,device="cpu")
        result=placer.place(benchmark)
        proxy,status=policy._score_exact_or_inf(result,benchmark)
        item={"seed":seed,"validation":status,"eligible":False}
        if math.isfinite(proxy):
            item.update(proxy=proxy,centers_um=result.tolist())
            candidates.append(dict(label=str(seed),placement=result,exact_proxy=proxy))
        trials.append(item)
    ranked=pdn.DownstreamAwarePortfolioAdapter()._score_candidates(benchmark,candidates)
    for row in ranked:
        seed=int(row["label"])
        obs=next(q for q in trials if q["seed"]==seed)
        prior=float(row["ppa_downstream_prior"])
        if math.isfinite(prior):
            obs.update(eligible=bool(row["ppa_eligible"]),prior=prior,proxy_rank=int(row["proxy_rank"]))
            obs["screen"]={k:row[k] for k in (
                "proxy_best","proxy_relax_max","proxy_relax_source","ppa_proxy_eligible",
                "ppa_pdn_geometry_reject","ppa_geometry_relief_eligible",
                "ppa_hold_risk_margin_eligible","ppa_route_risk_eligible") if k in row}
    accepted={str(q["seed"]) for q in trials if q["eligible"]}
    chosen=next((int(q["label"]) for q in ranked if q["label"] in accepted),None)
    return dict(trials=trials,selected_seed=chosen,macro_names=benchmark.macro_names)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def main():
    if not __debug__:
        raise SystemExit("Enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark",type=Path,help="Directory with netlist.pb.txt and initial.plc")
    parser.add_argument("output",type=Path,help="New JSON file; existing files are not replaced")
    parser.add_argument("--early",action="store_true",help="Use the earlier downstream selector")
    parser.add_argument("--seeds",type=int,nargs="+",default=[7,19])
    args=parser.parse_args()
    if len(set(args.seeds))!=len(args.seeds) or not 1<=len(args.seeds)<=8 or any(
            not 0<=s<2**31 for s in args.seeds):
        parser.error("Specify one to eight distinct nonnegative 31-bit seeds")
    if args.output.exists():
        parser.error("Output path exists")
    folder=args.benchmark.resolve(strict=True)
    inputs={s:digest(folder/s) for s in ["netlist.pb.txt","initial.plc"]}
    load_code(args.early)
    from macro_place.loader import load_benchmark_from_dir
    with TemporaryDirectory() as tmp,contextlib.redirect_stdout(sys.stderr):
        os.environ.update(BENCHMARK_DIR=str(folder),TRACK_B_PORTFOLIO_LOG_DIR=tmp)
        benchmark,_=load_benchmark_from_dir(str(folder))
        if not benchmark.num_nets or not benchmark.num_hard_macros:
            parser.error("The benchmark needs hard macros and connectivity")
        result=search(benchmark,args.seeds)
    if any(inputs[s]!=digest(folder/s) for s in inputs):
        raise RuntimeError("Input files changed")
    result.update(input_sha256=inputs,early=args.early,mode="reduced CPU search")
    raw=json.dumps(result,allow_nan=False,sort_keys=True,indent=2)
    with args.output.open("x",encoding="utf-8") as f:
        f.write(raw+"\n")
    if result["selected_seed"] is None:
        raise SystemExit("No eligible placement; see trial records")
    print("Selected seed:",result["selected_seed"])


if __name__=="__main__":
    main()
