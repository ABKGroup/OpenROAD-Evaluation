"""Recompute the observed differences from the exported metrics, without EDA software."""
from collections import Counter
from decimal import Decimal
from itertools import combinations
from pathlib import Path
from statistics import mean,median
import csv
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT/(name+".csv")).open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check(x,y):
    assert math.isclose(float(x),float(y),rel_tol=1e-8,abs_tol=1e-8), (x,y)


def nm(x):
    n=1000*Decimal(x)
    assert int(n)==n
    return int(n)


def gaps():
    """Certify a lower bound on the number of memories that must move, not routability."""
    mapped,=[r for r in read("data/ariane136_inputs")if r["input"]=="orfs"]
    w,h=nm(mapped["width_um"]),nm(mapped["height_um"])
    xl,yl,xh,yh=map(nm,mapped["core"].split())
    assert (w,h)==(57570,133000)
    layouts={}
    def clearance(a,b):
        # Same axis test as submission.engine._has_hard_overlaps. Not Euclidean.
        return max(abs(a[0]-b[0])-w,abs(a[1]-b[1])-h)
    def edge(a):
        return min(a[0]-xl,a[1]-yl,xh-w-a[0],yh-h-a[1])
    cases={"hier":(9940,404,5000),"hier-gap16":(17310,0,16020),
           "smoke-finish":(16105,0,16020),"archive":(4660,118,2000)}
    runs={r["run"]:r for r in read("data/physical")}
    assert len({runs["ariane136-"+k]["settings_sha256"] for k in cases})==1
    for tag,expected in cases.items():
        rows=read("layouts/ariane136-"+tag)
        coords={r["macro"]:(nm(r["x_um"]),nm(r["y_um"]),r["orient"])for r in rows}
        assert len(coords)==len(rows)==136 and all(m[2] in {"R0","MX","MY","R180"}for m in coords.values())
        assert sum("/i_nbdcache/"in name for name in coords)==92
        layouts[tag]=coords
        margins=[clearance(a,b) for a,b in combinations(coords.values(),2)]
        assert len(margins)==9180
        stats=(min(margins),sum(x<16000 for x in margins),min(map(edge,coords.values())))
        assert stats==expected,(tag,stats)
        print(f"Ariane136 {tag}: minimum axis gap {stats[0]} nm; {stats[1]} pairs below 16 um; nearest edge {stats[2]} nm")
    src=layouts["hier"]
    ref=layouts["hier-gap16"]
    assert all(set(m)==set(src)for m in layouts.values())
    assert all(src[k][2]==ref[k][2] for k in src)
    moves=[abs(src[k][0]-ref[k][0])+abs(src[k][1]-ref[k][1])for k in src]
    assert (min(moves),median(moves),max(moves))==(9650,132517.5,993080)
    def certify(gap,edge_min):
        points=[k for k in sorted(src,key=lambda k:(src[k][1],src[k][0],k)) if edge(src[k])>=edge_min]
        parts,keep=[],[]
        def clash(a,b):
            return clearance(src[a],src[b])<gap
        # Independent greedy constructions. An exact count only if the certificates meet.
        for k in points:
            if not any(clash(k,j)for j in keep):
                keep.append(k)
            for group in parts:
                if all(clash(k,j)for j in group):
                    group.append(k)
                    break
            else:
                parts.append([k])
        assert sorted(k for group in parts for k in group)==sorted(points)
        assert all(clash(i,j)for group in parts for i,j in combinations(group,2))
        assert all(not clash(i,j)for i,j in combinations(keep,2))
        assert len(keep)==len(parts)
        return len(keep),Counter(map(len,parts))
    assert certify(9940,0)[0]==136
    assert certify(10000,0)[0]==79
    assert certify(16000,0)==(35,Counter({4:33,2:2}))
    assert certify(16000,16000)[0]==33
    print("Hier-RTLMP: at most 35 original positions compatible at 16 um; 33 with equal edge clearance.")
    print(f"Spaced control: {len(moves)} moved, median Manhattan displacement {median(moves)/1000:.4f} um.")


def physical():
    runs = {r["run"]:r for r in read("data/physical")}
    complete = {k:r for k,r in runs.items() if r["status"]=="extracted"}
    assert (len(runs),len(complete)) == (29,9)
    area = "finish__design__instance__area"
    keys = dict(occupied_um2=area, fmax_Hz="finish__timing__fmax",
                power_W="finish__power__total",core_area_um2="finish__design__core__area",
                cell_area_um2=area+"__stdcell",macro_area_um2=area+"__macros",
                wire="detailedroute__route__wirelength",drc="detailedroute__route__drc_errors",
                vias_from_text="detailedroute__route__vias")
    for test in ("setup","hold"):
        keys[test+"_wns_ns"]="finish__timing__"+test+"__ws"
        keys[test+"_tns_ns"]="finish__timing__"+test+"__tns"
    for limit in ("max_slew","max_cap","max_fanout"):
        keys[limit]="finish__timing__drv__"+limit
    for k,r in runs.items():
        if int(r["placed_macros"] or 0):
            layout=read("layouts/"+k)
            assert len(layout)==len({m["macro"] for m in layout})==int(r["placed_macros"])
            assert all(math.isfinite(float(m[x])) for m in layout for x in ("x_um","y_um"))
        if k not in complete:
            continue
        # JSON parsers generally discard the first occurrence (area including fill).
        path=ROOT/"metrics"/k
        pairs=json.loads((path/"6_report.json").read_bytes(),object_pairs_hook=list)
        first,last=[v for field,v in pairs if field==area]
        check(first,r["instance_area_first_um2"])
        check(last,r["occupied_um2"])
        raw=dict(pairs)
        raw.update(json.loads((path/"5_2_route.json").read_bytes()))
        for field,key in keys.items():
            check(raw[key],r[field])
        check(1e9/float(r["fmax_Hz"]),r["ecp_ns"])
        assert str(all(float(r[x+"_wns_ns"])>=0 for x in ("setup","hold")))==r["timing_clean"]
        assert str(not any(int(r[x]) for x in ("max_cap","max_slew","max_fanout")))==r["electrical_clean"]
        assert float(r["drc"])==0
    assert [k for k,r in complete.items() if r["timing_clean"]=="True"]==["ariane136-archive"]
    assert all(r["electrical_clean"]=="False" for r in complete.values())
    print("Physical endpoints: 9/29 extracted; 9 zero final routing errors; 1 timing clean; 0 electrical clean.")
    return complete


def compare(complete):
    for table in ("pairs","whole_flow"):
        for pair in read("data/"+table):
            a,b=(pair["control"],pair["candidate"]) if table=="pairs" else (pair["stock"],pair["mapped"])
            if a not in complete or b not in complete:
                assert pair["completed_pair"]=="False" and not any(v for k,v in pair.items() if k.endswith(("_delta","_pct")))
                continue
            x,y=complete[a],complete[b]
            if table=="pairs":
                assert pair["completed_pair"]=="True"
                for key,label in [("settings_sha256","same_settings"),("threads","same_threads")]:
                    assert str(x[key]==y[key])==pair[label]
            else:
                assert pair["matched_placement_effect"]=="False" and x["settings_sha256"]!=y["settings_sha256"]
            for k,v in pair.items():
                if not k.endswith(("_pct","_delta")):
                    continue
                if not v and k=="flow_s_pct" and (x["resumed_at"] or y["resumed_at"]):
                    continue
                name=k.rsplit("_",1)[0]
                base,changed=float(x[name]),float(y[name])
                check(changed-base if k.endswith("_delta") else 100*(changed/base-1),v)
            print(f'{b} vs {a}: ECP {float(pair["ecp_ns_pct"]):+.2f}%, wire {float(pair["wire_pct"]):+.2f}% ({pair["scope"]})')


def readback(complete):
    layers=read("data/def_wire")
    for k,r in complete.items():
        matching=[x for x in layers if x["run"]==k]
        total,=[x for x in matching if x["layer"]=="total"]
        assert len(matching)==11
        assert sum(int(x["def_dbu"]) for x in matching if x["layer"]!="total")==int(total["def_dbu"])
        check(int(total["def_dbu"])/int(total["units_per_um"]),total["def_um"])
        # The detailed router reports integer micrometers by truncation.
        assert all(int(x["def_dbu"])//int(x["units_per_um"])==int(x["drt_um"]) for x in matching)
        assert int(total["drt_um"])==int(r["wire"])
        assert int(total["def_vias"])==int(r["vias_from_text"])
    checks=read("data/sta")
    assert Counter(x["run"] for x in checks)=={k:6 for k in complete}
    assert all(x["within_tolerance"]=="True" for x in checks)
    assert all(x["agrees_at_recorded_precision"]=="True" for x in read("data/dashboard_reproduction"))
    print("Checked recorded DEF totals and 54 timing/power readbacks. Not a rerun of extraction.")


def policies():
    attempts=read("data/policy_matrix")
    candidates=read("data/scored_candidates")
    assert len(attempts)==8 and len(candidates)==42
    assert Counter(r["status"] for r in attempts)=={"timeout":2,"fallback":5,"eligible":1}
    for a in attempts:
        g=[r for r in candidates if (r["policy"],r["case"])==(a["policy"],a["case"])]
        assert len(g)==int(a["scored"] or 0)
        assert sum(r["eligible"]=="True" for r in g)==int(a["eligible"] or 0)
        if g:
            selected,=[r for r in g if r["selected"]=="True"]
            assert selected["label"]==a["selected_label"]
            check(selected["exact_proxy"],a["reloaded"])
    cases=read("data/ibm_cases")
    proxy={r["observation"]:float(r["mean_proxy"]) for r in read("data/ibm_aggregates")}
    assert len(cases)==17
    for k,v in [("portfolio","A_v524"),("repeat","repeat")]:
        check(mean(float(r[v]) for r in cases),proxy[k])
    inferred={r["quantity"]:float(r["value"]) for r in read("data/ibm_inferred")}
    assert {r["case"] for r in cases if not r["B_accepted"]}=={"ibm14","ibm15"}
    assert [r["case"]for r in cases if r["B_record"]=="aggregate difference"]==["ibm18"]
    check(cases[-1]["B_accepted"],inferred["ibm18"])
    total=sum(float(r["B_accepted"]or 0)for r in cases)+inferred["ibm14+ibm15"]
    check(total/17,proxy["accepted"])
    assert all(int(r["repeat_overlaps"])==0 for r in cases)
    for k in ["assisted","repeat"]:
        print(f'IBM {k} vs historical fixed-policy mean: {100*(proxy[k]/proxy["accepted"]-1):+.3f}% (lower is better).')


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable Python assertions.")
    for record in read("provenance"):
        assert hashlib.sha256((ROOT/record["file"]).read_bytes()).hexdigest()==record["sha256"],record["file"]
    runs=physical()
    gaps()
    compare(runs)
    readback(runs)
    policies()
