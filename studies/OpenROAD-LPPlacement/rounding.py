"""Rebuild the GCD placement LP and recover commands from its stored solution."""
import argparse
import csv
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse import csr_matrix,csc_matrix

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"bridge"))
from orfs import apply_dpl as apply, measure_dpl as dpl
from solvers.canon import LPProblem
from solvers.lp import solve_lp


def read(name):
    return json.loads((ROOT/"data/rounding"/(name+".json")).read_bytes())


def build(m):
    indices=m.var_cell
    widths=m.cell_effective_width_sites
    limits=m.capacity_capacity_sites
    n=len(indices)
    supply=csr_matrix((np.ones(n),(indices,np.arange(n))),shape=(len(widths),n))
    cap=csc_matrix((m.var_capacity_data,m.var_capacity_indices,m.var_capacity_indptr),shape=(len(limits),n))
    return LPProblem(name="gcd",c=m.var_cost/widths[indices],
                     a_ub=cap,b_ub=limits,a_eq=supply,b_eq=widths,lb=np.zeros(n),ub=widths[indices])


def displacements(x,m,info,lp):
    a=dpl.round_largest_fraction_with_capacity(x,m,round_order="wide_first")
    a=dpl.fill_unassigned_by_segment_capacity(x,m,a,candidate_limit=60)
    common=dict(clump_order="target_center",clump_objective="mean")
    a=dpl.repair_max_displacement_with_augmenting_moves(
        x,m,info,a,**common,threshold_microns=2.7,max_steps=8,scan_cells=50,depth=1,candidate_limit=60,
        blocker_limit=16,move_limit=64,node_limit=5000,min_improvement_microns=1e-9)
    before=dpl.realize_clumped_placement(a,m,info,**common)
    placement=dpl.realize_clumped_placement(a,m,info,**common,repair_clump_order=True,
                                         repair_clump_threshold_microns=2.7,repair_clump_objective="midrange")
    stats=dpl.summarize_measurement(placement,a,m,info,"wide_first","target_center","mean")
    assert stats["counts"]["unassigned_cells"]==stats["counts"]["clump_failed_segments"]==0
    extra=dict(
        split_cells=int(np.sum(np.bincount(m.var_cell[x>1e-6])>1)),
        max_supply_residual=float(abs(lp.a_eq @ x-lp.b_eq).max()),
        max_capacity_excess=max(0.,float((lp.a_ub @ x-lp.b_ub).max())),
        fallback=a.fallback_count,
        before_total_um=float(before.displacement_microns.sum()),
        before_max_um=float(before.displacement_microns.max()),
        target_um=stats["target_displacement"]["total_microns"],
        final_um=stats["displacement"]["total_microns"],
        final_max_um=stats["displacement"]["max_microns"],
        swaps=stats["repair"]["clump_order_repair"]["accepted_swaps"])
    return a,placement,extra


def command_set(m,place,info):
    # This fixture has a single segment per row, alternating orientation and no padding.
    records=[]
    limits=dict(zip(m.segment_row,zip(m.segment_x0_site,m.segment_x1_site)))
    occupied=set()
    for k,name in enumerate(m.cell_names):
        row=int(place.cell_row[k])
        left=int(place.cell_left_site[k])
        width=int(m.cell_width_sites[k])
        assert left==place.cell_left_site[k] and row==place.cell_row[k]
        assert limits[row][0]<=left and left+width<=limits[row][1]
        pos={(row,x) for x in range(left,left+width)}
        assert occupied.isdisjoint(pos)
        occupied.update(pos)
        y=info["core"]["y0"]+row*info["row_height_dbu"]
        x,y=apply.location_dbu(info,left_site=left,row_y_dbu=y)
        records.append(apply.PlacementRecord(str(name),left,row,width,x,y,"MX" if row%2 else "R0"))
    return records


def lines(path):
    return {line for line in path.read_text().splitlines() if line.startswith("place_inst -name ")}


def solve(lp,order):
    permuted=replace(lp,c=lp.c[order],a_eq=lp.a_eq[:,order],a_ub=lp.a_ub[:,order],
                     lb=lp.lb[order],ub=lp.ub[order])
    fit=solve_lp(permuted,"scipy-highs",tol=1e-9)
    assert fit.success
    x=np.empty_like(fit.x)
    x[order]=fit.x
    a,b=fit.a_eq_marginals,fit.a_ub_marginals
    lo,hi=fit.lower_marginals,fit.upper_marginals
    dual=float(a @ lp.b_eq + b @ lp.b_ub + hi @ permuted.ub + lo @ permuted.lb)
    cost=float(lp.c @ x)
    err=permuted.c - permuted.a_eq.T @ a - permuted.a_ub.T @ b - lo - hi
    assert max(abs(lp.a_eq @ x-lp.b_eq).max(),(lp.a_ub @ x-lp.b_ub).max(),
               (lp.lb-x).max(),(x-lp.ub).max())<1e-8
    assert max(b.max(),hi.max(),-lo.min(),abs(err).max())<1e-8
    assert abs(cost-dual)<1e-7 and abs(cost-1282.111645689)<1e-7
    return x


def perturb(m,model,lp,commands):
    rng=np.random.default_rng(20261221)
    ident=np.arange(lp.n_vars)
    orders={"original":ident,"repeat":ident,"reverse":ident[::-1],
            "row":np.argsort(m.var_segment,kind="stable"),
            "site":np.argsort(m.var_nearest_x_site,kind="stable")}
    orders.update({f"perm{k+1}":rng.permutation(ident) for k in range(20)})
    results=[]
    groups={}
    for label,order in orders.items():
        x=solve(lp,order)
        _,pos,stats=displacements(x,m,model,lp)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"trial.tcl"
            apply.write_placement_tcl(path,command_set(m,pos,model),model,set_orient=True,set_status=True)
            emitted=lines(path)
        assert len(emitted)==len(commands)
        groups[label]=emitted
        results.append(dict(case=label,order_sha256=sha256(order.astype("<i8").tobytes()).hexdigest(),
                            objective=f"{float(lp.c @ x):.8f}",split=stats["split_cells"],
                            max_um=f'{stats["final_max_um"]:.4f}',total_um=f'{stats["final_um"]:.4f}',
                            changed_vs_saved=len(emitted-commands),changed_vs_first=len(emitted-groups["original"]),
                            commands_sha256=sha256("\n".join(sorted(emitted)).encode()).hexdigest()))
    assert groups["original"]==groups["repeat"]
    return results


def main():
    if not __debug__:
        raise SystemExit("Enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orders",action="store_true",help="Repeat the 25 solves and compare the study CSV")
    args=parser.parse_args()
    m=dpl.DPLMaps(**{k:np.asarray(v) for k,v in read("maps").items()})
    model=read("model")
    original=read("solution")
    reference=read("placed")
    lp=build(m)
    assert (lp.n_vars,lp.n_rows,lp.nnz)==(34200,858,75836)
    saved=np.asarray(original["x"])
    assert abs(float((saved*lp.c).sum())-original["objective"])<1e-6
    earlier,=(ROOT/"actions/june/gcd").glob("*.tcl")
    commands=lines(earlier)
    assert len(commands)==570 and commands==lines(ROOT/"actions/rebuilt/gcd/hook.tcl")
    for label,x in (("stored",saved),("fresh",solve(lp,np.arange(lp.n_vars)))):
        a,layout,report=displacements(x,m,model,lp)
        if label=="stored":
            for attr,data in (("cell_to_var",a),("cell_row",layout),("cell_left_site",layout)):
                assert np.array_equal(getattr(data,attr),reference[attr])
            assert report["fallback"]==65 and report["swaps"]==2
            assert abs(report["final_um"]-453.8515)<1e-6
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"commands.tcl"
            apply.write_placement_tcl(path,command_set(m,layout,model),model,set_orient=True,set_status=True)
            emitted=lines(path)
            assert len(emitted)==570
            if label=="stored":
                assert emitted==commands
            report.update(input=label,matching_commands=len(emitted & commands),
                          fractional_objective=float((x*lp.c).sum()))
            print(json.dumps(report,sort_keys=True,indent=2))
    if args.orders:
        results=perturb(m,model,lp,commands)
        with (ROOT/"data/rounding/orders.csv").open(newline="") as stream:
            expected=list(csv.DictReader(stream))
        assert len(results)==len(expected)==25
        changed=[]
        for row,record in zip(results,expected):
            for k in ("order_sha256","case","objective"):
                assert str(row[k])==record[k]
            if row["commands_sha256"]!=record["commands_sha256"]:
                changed.append(row["case"])
        print("Distinct layouts among 20 permutations:",len({r["commands_sha256"] for r in results[5:]}))
        print("Different from the recorded layouts:",changed)
        print("Change counts versus original:",[r["changed_vs_first"] for r in results[5:]])


if __name__=="__main__":
    main()
