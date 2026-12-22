"""Check source and recorded comparisons locally. Does not execute the flow or time this host."""
import ast
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from shutil import copytree
from statistics import median
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent


def rows(path):
    with (ROOT/path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def data(label):
    return rows("data/" + label + ".csv")


def near(a, b):
    if not math.isclose(float(a),float(b),rel_tol=1e-8,abs_tol=1e-5):
        raise AssertionError((a,b))


def saving(a, b):
    return 100 * (1 - b/a)


def tree(directory):
    return {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()}


def source(info):
    for entry in rows("provenance.csv"):
        assert hashlib.sha256((ROOT / entry["file"]).read_bytes()).hexdigest() == entry["sha256"], entry["file"]
    for file in ROOT.rglob("*.py"):
        if file.relative_to(ROOT).parts[0] in ("bridge", "source"):
            ast.parse(file.read_text(encoding="utf-8"), filename=str(file))
    src = ROOT / "source"
    if info["kind"] == "patch":
        # Check every output byte without changing the user's checkout.
        with TemporaryDirectory() as tmp:
            dest = copytree(src/"before", Path(tmp)/"work")
            env = {k:v for k,v in os.environ.items() if not k.startswith("GIT_")}
            env["GIT_CEILING_DIRECTORIES"] = tmp
            subprocess.run(["git","apply","--whitespace=nowarn",str(src/"change.patch")],
                           check=True, cwd=dest, env=env)
            assert tree(dest) == tree(src/"after"), "source reconstruction mismatch"
        print("Source: applying change.patch reconstructed every included after-file.")
    elif info["kind"] == "setting":
        tokens = {"O-EQY": ["EQUIVALENCE_CHECK_ASYNC"], "O-ORK": ["OR_K","OR_SEED"]}
        text = b"\n".join(tree(src).values())
        for token in tokens[info["claim"]["id"]]:
            assert token.encode() in text
        print("Source: checked existing settings, no new patch claimed.")
    else:
        assert (ROOT/"bridge/orfs").is_dir() and (ROOT/"bridge/solvers").is_dir()
        print("Source: parsed the Python bridge. No hardware or solver required for this check.")


def compare(obs, field, arm1, arm2, target):
    a,b = [[float(r[field]) for r in obs if r["arm"] == k] for k in (arm1,arm2)]
    assert (len(a),len(b)) == (int(target["n_A"]),int(target["n_B"]))
    med = saving(median(a),median(b))
    floor = saving(min(a),max(b))
    if "A_s" in target:
        near(median(a),target["A_s"])
        near(median(b),target["B_s"])
        near(med,target["saved_pct"])
        near(floor,target["range_floor_pct"])
    return median(a),median(b),med,floor


def common(obs, fields):
    return all(len({r[key] for r in obs})==1 and obs[0][key] for key in fields.split())


def transfer(tag):
    # Keep process, in-process and proof-complete observations on their original clocks.
    count=0
    for row in data("transfer"):
        case,variant=row["case"],row["variant"]
        if tag in ("O-EQY","O-REPORT"):
            proof=tag=="O-EQY"
            records=data("eqy-trials" if proof else "report-trials")
            obs=[r for r in records if r["case"]==case and r["width"]==variant.split("c")[0]]
            if row["role"]=="censored":
                assert proof and len(obs)==1 and obs[0]["formal_pass"]=="False" and obs[0]["rc"]!="0"
                near(obs[0]["wall"],row["stop_s"])
                assert row["A_s"]==row["B_s"]==""
                continue
            assert all(r["rc"]=="0" for r in obs)
            if proof:
                assert all(r["formal_pass"]=="True" for r in obs)
                assert common(obs,"binary gold gate report")
                near(median(int(r["wait_us"]) for r in obs if r["mode"]=="async")/1e6,row["tail_s"])
            else:
                assert common(obs,"binary input 6_finish.rpt metrics.json")
                assert common(obs,"6_final.spef")==bool(int(row["same_spef"]))
            obs=[dict(r,arm=r["mode"],seconds=r["wall" if proof else "time_s"]) for r in obs]
            arms=("serial","forced" if "forced" in variant else "async")
        elif tag=="O-GRT":
            if variant=="metrics only":
                obs=[dict(r,seconds=float(r["elapsed"]) if r["arm"]=="reload" else float(r["us"])/1e6)
                     for r in data("grt-trials") if r["case"]==case]
                assert common(obs,"binary odb timing__setup__ws timing__setup__tns timing__hold__ws timing__hold__tns")
                arms=("reload","hot")
            else:
                obs=[dict(r,seconds=float(r["full_s"])+float(r["extra_us"])/1e6)
                     for r in data("metrics-trials") if r["case"]==case]
                assert all(r["rc"]=="0" and r["done"]=="True" for r in obs)
                assert common(obs,"binary odb 5_global_route.rpt route.guide metrics.json")
                near(median(int(r["extra_us"]) for r in obs if r["arm"]=="both")/1e6,row["extra_s"])
                arms=("full","both")
        elif tag=="O-ORK":
            arms=("0",variant)
            obs=[dict(r,seconds=r["wall"]) for r in data("routes")
                 if r["case"]==case and r["arm"] in arms]
            assert common(obs,"wire_um vias drc antenna metrics_sha256")
        else:
            raise AssertionError(tag)
        assert row["same"]=="1"
        compare(obs,"seconds",*arms,dict(row,range_floor_pct=row["floor_pct"]))
        count+=1
    assert count==(4 if tag=="O-EQY" else 9)
    print(f"Recomputed {count} transfer comparisons from individual trials.")
    if tag=="O-ORK":
        gates=data("gates")
        assert len(gates)==6
        for g in gates:
            r,=[r for r in data("june") if r["design"]==g["design"] and r["threads"]==g["cores"]]
            near(r["original"][:-1],g["ratio"])
            assert float(g["ratio"])>float(g["threshold"])
            assert r["variant"].endswith("OR_SEED="+g["seed"]+"_OR_K="+g["k"])
        print("Six June route medians above the recorded design-specific thresholds.")
    if tag=="O-REPORT":
        for check in data("checks"):
            r,=[r for r in data("june") if r["design"]=="swerv_wrapper" and r["threads"]==check["cores"]]
            assert check["n"]=="10"
            near(r["original"][:-1],check["ratio"])
        print("Two June report summaries with n=10. Original trials are not present.")


def actions(tag,arm):
    if tag in {"G-DPL","G-PPL"}:
        key,total,matched=("place_inst -name",570,570) if tag=="G-DPL" else ("place_pin -pin_name",54,52)
        def commands(which):
            files=(ROOT/"actions"/which/"gcd").glob("*.tcl")
            return [line for f in files for line in f.read_text().splitlines() if key in line]
        a,b=commands("june"),commands("rebuilt")
        assert len(a)==len(b)==len(set(a))==len(set(b))==total
        assert len(set(a)&set(b))==matched
        print(f"GCD: {matched}/{total} saved and regenerated commands match.")
    if tag=="G-GRT":
        traces=[r for r in data("traces") if r["case"]=="jpeg45" and "top1" in r["arm"]]
        change=json.loads((ROOT/"data/guide-change.json").read_bytes())
        assert len(traces)==6 and change["before"]!=change["after"]
        for r in traces:
            base=r["arm"]=="stock-top1"
            assert int(r["iterations"])==(6 if base else 7) and int(r["end_violations"])==0
            assert r["guide_sha256"]==change["stock_sha256" if base else "both_backends_sha256"]
        print("JPEG top-one: identical CPU/GPU guide digests, one additional routing iteration.")
    if tag=="G-GP":
        file,=(ROOT/"actions/june/ibex").glob("*.tcl")
        swaps=file.read_text().split("set gpu_boyd_rsz_swaps {",1)[1].split("\n}",1)[0]
        assert len(swaps.strip().splitlines())==2
        for key,delta in [("first_pass_s",-181),("later_passes_s",22)]:
            values=[float(x["swaps"])-float(x["base"]) for x in data("intervals") if x["source"]=="June" and x["metric"]==key]
            assert len(values)==2 and median(values)==delta
        print("Ibex June routing intervals: -181 s in pass one, +22 s in later passes.")
    if tag=="G-SKEW":
        realized={r["case"]:(int(r["registers"]),int(r["buffers"])) for r in data("actions")}
        assert realized["gcd"]==(35,1) and realized["stack"]==(35,0)
        print("A 35-register solve produced one implementable buffer; the edited path set produced none.")
    # Recompute the effects at the transfer boundary, distinct from the rebuilt GCD clock.
    for row in data("deltas"):
        cases=[x for x in data("flows") if (row["case"],row["branch"])==(x["case"],x["branch"])]
        for k in ("wall","grt_s","drt_s","setup_ps","hold_ps","wire_um","vias","power_mw","area_um2"):
            a,b=[median(float(x[k]) for x in cases if x["arm"]==kind) for kind in ("base",arm)]
            if k in row:
                near(b-a,row[k])
            if k+"_pct" in row:
                near(100*(b/a-1),row[k+"_pct"])
        print(row["case"],row["branch"],"transfer delta (s):",row["wall"])


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so verification is enabled")
    info = json.loads((ROOT/"experiment.json").read_bytes())
    result = info["claim"]
    tag = result["id"]
    source(info)
    if info["kind"]=="sidecar":
        actions(tag,info["arm"])
    elif tag in ("O-ORK","O-EQY","O-REPORT","O-GRT"):
        transfer(tag)
    chosen = []
    for r in data("june"):
        if r["included"] != "1":
            continue
        if r["original"].endswith("%"):
            pct = float(r["original"][:-1])
        elif r["original"].endswith("x"):
            pct = saving(float(r["original"][:-1]),1)
        else:
            pct = saving(float(r["base_s"]),float(r["changed_s"]))
        near(pct,r["removed_pct"])
        chosen.append(pct)
    assert len(chosen) == int(result["eligible"])
    near(max(chosen),result["June_best_pct"])
    near(median(chosen),result["June_eligible_median_pct"])
    print(f"{tag} | June: {len(chosen)} eligible. Median {median(chosen):.2f}%, best {max(chosen):.2f}% time removed.")
    print("June interval:",result["June_clock"])
    timings = []
    for pair in data("repeats"):
        if info["kind"] == "sidecar":
            obs = [r for r in data("gcd") if r["batch"] == pair["batch"]]
            timings.append(compare(obs,"wall_s","base",info["arm"],pair))
        else:
            obs = [r for r in data("trials") if r["series"] == pair["series"]]
            if tag=="O-EQY":
                assert all(r["formal"]==r["lec"]=="True" and float(r["joined_s"])>=float(r["wall"]) for r in obs)
            assert all(x["rc"] == "0" for x in obs)
            assert len({x["input_sha256"] for x in obs}) == 1
            equal = len({x["output_set_sha256"] for x in obs}) == 1
            assert equal == bool(int(pair["output_hashes_match"]))
            timings.append(compare(obs,"joined_s" if tag == "O-EQY" else "wall","A","B",pair))
    if tag == "G-GP":
        obs = [r for r in data("ibex") if r["threads"] == "6"]
        timings.append(compare(obs,"wall_s","base","swaps",result))
        assert len(data("quality")) == 66 and all(r["match_both"] == "1" for r in data("quality"))
    hits = [r for r in timings if abs(r[0]-float(result["control_s"])) < 1e-5 and
            abs(r[1]-float(result["candidate_s"])) < 1e-5]
    assert len(hits) == 1
    a,b,pct,floor = hits[0]
    near(pct,result["fresh_saved_pct"])
    near(floor,result["fresh_range_floor_pct"])
    print(f"Later: {result['fresh_design']}, {result['fresh_clock']}, {result['fresh_threads']} threads.")
    print(f"Medians {a:.3f} -> {b:.3f} s ({pct:.2f}% removed); observed range floor {floor:.2f}%.")
    print(result["replay_notes"])
    if tag == "O-DPL":
        floors = []
        for row in data("transfer"):
            obs = [dict(r,arm=r["on"]) for r in data("placement") if r["case"] == row["case"]]
            assert common(obs,"def_sha256 odb_sha256")
            for r in obs:
                assert r["rc"]=="0" and not r["check"]
                near(sum(int(r[k]) for k in ("legal_us","improve_us","mirror_us"))/1e6,r["compute"])
            if row["clock"]=="improve_us":
                for r in obs:
                    r["improve_us"]=float(r["improve_us"])/1e6
            values=compare(obs,row["clock"],"0","1",dict(row,range_floor_pct=row["floor_pct"]))
            if row["role"] == "test":
                z,=[r for r in data("projection") if r["case"]==row["case"]]
                near(values[-2]*float(z["public_stage_share_pct"])/100,z["illustrative_total_saving_pct"])
                floors.append(values[-1])
        assert len(floors) == 12
        near(min(floors), result["portability_credit_pct"])
        print(f"Transfer: {len(floors)} test cases; minimum local compute floor {min(floors):.2f}%.")
    if tag == "O-RSZ":
        bad = [r for r in data("repair") if r["would_skip"]=="1" and r["same_def"]=="0"]
        assert [(r["case"],r["instance_delta"]) for r in bad] == [("pico130","9")]
        for r in data("margins"):
            assert r["would_skip"]=="1"
            changed=r["case"]=="pico130" and r["cap_margin_pct"]=="20"
            assert (r["pre_sha256"]!=r["post_sha256"])==changed
            assert int(r["after"])-int(r["before"])==(9 if changed else 0)
        different=[r for r in data("native_margins") if r["same_output_across_arms"]=="0"]
        assert len(different)==4 and common(different,"input_sha256 series")
        assert all(r["cap_pct"]=="40" and r["slew_pct"]=="15" and
                   int(r["instance_delta"])==(3 if r["arm"]=="A" else 0) for r in different)
        print("Counterexample confirmed in records: repair added 9 instances on pico130.")
    print("Portability assessment:",result["credit_reason"])


if __name__ == "__main__":
    main()
