"""Rebuild the comparison population, the quality gates and marginal timings."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median, stdev

ROOT=Path(__file__).resolve().parent
SETUP = "finish__timing__setup__ws"
HOLD = "finish__timing__hold__ws"
POWER = "finish__power__total"
AREA = "finish__design__instance__area"
DRC = "detailedroute__route__drc_errors"


def read(path):
    with (ROOT/path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def data(name):
    return read("data/"+name+".csv")


def check(x,y):
    assert abs(float(x)-float(y)) < 1e-6, (x,y)


def check_timers(runs):
    timers = data("timers")
    complete = [(i,x) for i,x in enumerate(runs,1) if x["status"]=="complete"]
    sources=data("clock_sources")
    assert len(complete)==len(sources)==439
    assert Counter(r["slack_unit"] for r in sources)=={"1ns":426,"1ps":8,"":5}
    assert len({x["log_sha256"] for x in runs})==451
    # Zero-based indexes in the 19 Make timers; metadata omits detailed routing (14).
    indexes=(1,3,7,8,9,10,11,12,13,17,18)
    columns=[k for k in sources[0] if k.endswith("__elapsed_seconds")]
    floor_keys=[k for k in sources[0] if k.endswith("_floor")]
    assert len(columns)==len(indexes) and len(floor_keys)==19
    assert len(timers)==19*len(complete)
    for n,(i,r) in enumerate(complete):
        src=sources[n]
        assert int(src["row"])==i
        for key in ("log_sha256","metadata_sha256"):
            assert src[key]==r[key]
        r.update(src)
        block = timers[19*n:19*(n+1)]
        assert all((int(t["row"]),int(t["stage"]))==(n+1,i+1) for i,t in enumerate(block))
        values=[]
        for t in block:
            elapsed=0
            for x in t["elapsed"].split(":"):
                elapsed=elapsed*60+float(x)
            values.append(elapsed)
        check(sum(values),r["wall_s"])
        check(sum(values[:14]),r["prefix_s"])
        check(values[14],r["5_2_route"])
        check(sum(float(t["system"])+float(t["user"]) for t in block),r["cpu_s"])
        assert [int(v) for v in values]==[int(src[k]) for k in floor_keys]
        check(sum(int(v) for v in values),src["floor_s"])
        if src["metadata_fields"]=="11":
            assert src["slack_unit"] and r[SETUP] and r[HOLD]
            for t,key in zip(indexes,columns):
                check(values[t],src[key])
            check(sum(values[t] for t in indexes),src["meta_s"])
        else:
            assert not src["meta_s"] and not any(src[k] for k in columns)
    print(f"{len(timers)} stage observations, {len(complete)}/{len(runs)} complete runs.")


def clocks(runs,groups,wins):
    def identity(r):
        return tuple(r[k] for k in ("tech","design","target","openroad_sha256",
                  "yosys_sha256","orfs_rev","openroad_rev","threads"))
    controls=defaultdict(list)
    for r in runs:
        if r["section"]=="variance-baseline":
            controls[identity(r)].append(r)
    assert len(controls)==2
    for block in controls.values():
        assert Counter(x["variant"] for x in block)=={"base":10,"base_nohook":10}
    ref={(x["experiment"],x["treatment"]):x for x in read("results/clock_effects.csv")}
    gates=Counter()
    signals=Counter()
    checks=defaultdict(Counter)
    cross=defaultdict(Counter)
    saved=[]
    seen=set()
    for row in wins:
        result=ref.pop((row["experiment"],row["treatment"]))
        a,b=[groups[row["section"],row["experiment"],row[arm]] for arm in ("control","treatment")]
        assert len(a)==len(b)==2 and all(r["metadata_fields"]=="11" for r in a+b)
        seen.update(r["log_sha256"] for r in a+b)
        def diff(field):
            return round(mean(float(x[field]) for x in b)-mean(float(x[field]) for x in a),6)
        m,d,w,f,c=map(diff,("meta_s","5_2_route","wall_s","floor_s","cpu_s"))
        for k,value in {"meta_s":m,"added_route_s":d,"meta_plus_route_s":m+d,
                        "make_s":w,"residual_s":w-m-d,"floored_s":f}.items():
            check(value,result[k])
        assert (m+d)*w>0 and abs(w-m-d)<0.281
        flags={x["bridge_dirty"] for x in a+b}
        dirty="True" in flags
        check(dirty,result["dirty"])
        check(len(flags)>1,result["mixed_dirty"])
        check(m*w<0,result["sign_change"])
        selected=bool(int(row["qualified_subset"]))
        # Apply cumulative criteria to the same observations, grouped by the
        # elapsed-time label in the June 16 snapshot (if available).
        verdict=result["june_screen"] or "other"
        conditions=[bool(int(row[k])) for k in ("faster","wall_and_cpu","clean_base","both_clean")]
        conditions.extend([float(row["delta_setup"])>=0,float(row["delta_power"])<=0,
                           float(row["delta_area"])<=0])
        assert all(conditions)==selected
        for group in (verdict,"all"):
            for i in range(len(conditions)+1):
                cross[group][i]+=int(all(conditions[:i]))
        if selected:
            assert result["june_fields"]=="11" and row["design"]=="ibex"
            if verdict=="within_noise":
                saved.append(-d)
        signals.update(dict(shift=int(w*m<0),floor_shift=int(w*f<0),tied=int(f==0),
                       dirty=dirty,clean_qualified=selected and not dirty))
        if result["june_fields"]:
            old=m if result["june_fields"]=="11" else m+d
            check(old,result["june_delta"])
            gate=result["june_screen"]
            if result["june_threshold"]:
                threshold=float(result["june_threshold"])
                assert gate==("within_noise" if abs(old)<=threshold else "speedup" if old<0 else "regression")
            else:
                assert gate=="insufficient_noise_baseline"
            gates[gate,old*w<0]+=1
        if identity(a[0]) in controls:
            obs=controls[identity(a[0])]
            nt=3*stdev(float(r["meta_s"]) for r in obs)
            dt=3*stdev(float(r["meta_s"])+float(r["5_2_route"]) for r in obs)
            wt,ct=[3*stdev(float(r[k]) for r in obs) for k in ("wall_s","cpu_s")]
            if result["june_threshold"]:
                check(dt,result["june_threshold"])
            for subset in ([row["design"],"joint"] if selected else [row["design"]]):
                checks[subset].update(dict(n=1,eleven=-m>nt,twelve=-m-d>dt,nineteen=-w>wt,
                                           unchanged_gate=-m>dt))
            check(wt,result["threshold_wall_s"])
            check(ct,result["threshold_cpu_s"])
            check(-w>wt,result["pass_wall"])
            check(-c>ct,result["pass_cpu"])
            signals.update(dict(calibrated=1,both=-w>wt and -c>ct,qualified=selected and -w>wt and -c>ct))
        else:
            assert not result["threshold_wall_s"]
    assert not ref and len(seen)==328 and sum(gates.values())==48
    assert gates["within_noise",True]==6 and gates["insufficient_noise_baseline",True]==4
    assert gates["speedup",False]==19 and not gates["speedup",True]
    assert signals==dict(shift=23,floor_shift=4,tied=4,dirty=11,clean_qualified=7,calibrated=68,both=39,qualified=9)
    assert len(saved)==8 and (min(saved),max(saved))==(3.18,10.545)
    for verdict,counts in [("speedup",[19,19,17,6,2,2,2,1]),
                           ("within_noise",[21,19,17,12,11,9,8,8]),
                           ("regression",[1,0,0,0,0,0,0,0]),
                           ("insufficient_noise_baseline",[7,4,3,0,0,0,0,0]),
                           ("other",[36,25,23,12,7,0,0,0]),
                           ("all",[84,67,60,30,20,11,10,9])]:
        assert [cross[verdict][i] for i in range(8)]==counts
    for key,counts in [("gcd",(36,23,21,21)),("ibex",(32,7,27,27)),("joint",(9,2,9,9))]:
        assert tuple(checks[key][k] for k in ("n","eleven","twelve","nineteen"))==counts
    assert checks["joint"]["unchanged_gate"]==1
    print("Cumulative criteria: 84 -> 67 elapsed -> 60 CPU -> 30 base -> 20 both -> 11 setup -> 10 power -> 9 area.")
    print("June elapsed gains: 1/19 passes all criteria. Inside June threshold: 8/21 pass.")
    print("Joint subset: 1/9 above historical threshold; 2, 9, 9 with matching 11-, 12- and 19-stage thresholds.")
    print("Metadata versus Make: 23/84 sign changes, zero after adding detailed routing.")
    print("June snapshot: 10/48 sign changes, none passed its speed threshold.")
    print("Nine joint successes exceed both re-estimated thresholds; seven also have clean bridge trees.")


def clean(rows):
    return all(min(float(r[SETUP]),float(r[HOLD]))>=0 and float(r[DRC])==0 for r in rows)


def physical(groups,wins):
    def limits(arm):
        return tuple(max(int(r["finish__timing__drv__max_"+k]) for r in arm)
                     for k in ("cap","slew","fanout"))
    def runset(p,arm):
        return groups[p["section"],p["experiment"],p[arm]]
    zero=(0,0,0)
    cap=(1,0,0)
    ready=[p for p in wins if clean(runset(p,"control"))]
    both=[p for p in ready if clean(runset(p,"treatment"))]
    assert len(both)==22 and len(ready)==35
    assert Counter(limits(runset(p,"control")) for p in ready)=={cap:34,(0,11,0):1}
    assert Counter(limits(runset(p,"treatment")) for p in both)=={zero:12,cap:9,(0,17,0):1}
    assert sum(limits(runset(p,"control")+runset(p,"treatment"))==zero for p in wins)==48
    keep=[p for p in both if int(p["qualified_subset"])]
    assert len(keep)==9
    assert all(limits(runset(p,"control"))==cap and limits(runset(p,"treatment"))==zero for p in keep)
    blocks=defaultdict(dict)
    for p in keep:
        for arm in ("control","treatment"):
            for r in runset(p,arm):
                blocks[p["experiment"]][int(r["ordinal"])]=r
    obs=Counter()
    for rows in blocks.values():
        records=[rows[i+1] for i in range(len(rows))]
        dates=[r["created_at_utc"] for r in records]
        assert dates==sorted(set(dates)) and all(t.startswith("2026-06-15T") for t in dates)
        for i,r in enumerate(records):
            assert r["openroad_rev"]=="ffd1fb8e3044d424c4287cc121adc3be70ba2520"
            assert (i<2)==(r["variant"]=="base")
            assert (i>=4)==bool(r["guide_report_sha256"])
            if i>=2:
                assert r["place_commands"]=="14552" and r["size_changes"]=="BUF_X1>CLKBUF_X1|AOI211_X2>AOI211_X1"
                for key,prefix in (("place_script","811830efd946"),("size_script","45a30ca51a8e"),
                                   ("place_report","3eac90882fa7"),("size_report","d0ced3f2f0a8")):
                    assert r[key+"_sha256"].startswith(prefix)
            obs[tuple(r[k] for k in ("route_errors","route_wirelength","route_vias","overlay_nets",
                                      "guide_lines","finish__timing__drv__max_cap_limit"))]+=1
    assert len(blocks)==5 and obs=={
        ("4077|1332|1194|82|9|1|1|0","260724","120698","","","-0.155353"):10,
        ("4294|1449|1230|5|0","259511","120439","","","-0.00272708"):10,
        ("4294|1449|1230|5|0","259511","120439","0","182776","-0.00272708"):2,
        ("4307|1430|1235|16|0","259447","120443","1","182811","-0.00314447"):2,
        ("4285|1383|1207|35|0","259468","120463","1","183014","-0.00443452"):2,
        ("4281|1437|1256|50|0","259488","120519","5","182932","-0.00295988"):2}
    print("Timing and route pass: 35 controls, 22 both. Also zero reported cap/slew/fanout: 0 both, 12 of those 22 treatments.")
    print("Five Ibex blocks: 10 controls, 10 placement/size, 8 also with guides. Last DRC iteration 7 -> 4.")


def matched(runs):
    groups=defaultdict(list)
    for r in runs:
        groups[r["section"],r["experiment"],r["variant"]].append(r)
    ref={(r["experiment"],r["treatment"]):r for r in read("results/contrasts.csv")}
    base=[p for p in data("pairs") if p["kind"]=="vs_base"]
    wins = []
    for p in base:
        a,b = [groups[p["section"],p["experiment"],p[k]] for k in ("control","treatment")]
        obs = a+b
        keys = ("tech","design","threads","target","openroad_sha256","yosys_sha256")
        ok = (min(len(a),len(b))>=2 and all(r["status"]=="complete" and r["manifest_sha256"]
              and r["metadata_sha256"] and r[SETUP] for r in obs)
              and all(obs[0][k] and len({r[k] for r in obs})==1 for k in keys))
        assert int(ok)==int(p["screen"])
        if not ok:
            continue
        assert all(obs[0][k] and len({r[k] for r in obs})==1 for k in ("orfs_rev","openroad_rev","bridge_rev"))
        row=ref.pop((p["experiment"],p["treatment"]))
        assert {r["slack_unit"] for r in obs}=={row["slack_unit"]}
        ps={"1ps":1,"1ns":1000}[row["slack_unit"]]
        for name,arm in [("control",a),("treatment",b)]:
            for key,label in ((HOLD,"hold"),(SETUP,"setup")):
                check(min(float(r[key]) for r in arm)*ps,row[name+"_worst_"+label+"_ps"])
        def diff(field):
            return round(mean(float(r[field]) for r in b)-mean(float(r[field]) for r in a),10)
        for field,label in [("wall_s","wall_s"), ("cpu_s","cpu_s"), ("prefix_s","prefix_s"),("5_2_route","drt_s"),
                            (SETUP,"setup"), (HOLD,"hold"), (POWER,"power"), (AREA,"area")]:
            check(diff(field),row["delta_"+label])
        faster = diff("wall_s")<0
        cpu = faster and diff("cpu_s")<0
        quality = clean(obs) and diff(SETUP)>=0 and diff(POWER)<=0 and diff(AREA)<=0
        lead = diff("prefix_s")<0
        decisions = dict(stack=p["section"]=="mstack-l2",first_lead=lead,faster=faster,
                         inverted=lead and diff("wall_s")>0,late_rescue=diff("prefix_s")>0 and faster,
                         wall_and_cpu=cpu,clean_base=clean(a),clean_test=clean(b),both_clean=clean(obs),
                         quality_screen=quality,qualified_subset=cpu and quality)
        for k,v in decisions.items():
            check(v,row[k])
        wins.append(row)
    assert not ref
    for summary in read("results/by_design.csv"):
        group=[x for x in wins if x["design"]==summary["design"] and x["pdk"]==summary["pdk"]]
        check(len(group),summary["n"])
        for k in decisions:
            check(sum(int(r[k]) for r in group),summary[k])
    for x in read("results/incremental.csv"):
        left,right=[next(r for r in wins if r["experiment"]==x["experiment"] and r["treatment"]==x[k])
                    for k in ("pair","triple")]
        for k in x:
            if k.startswith("delta_"):
                check(float(right[k])-float(left[k]),x[k])
        print(f"Guide increment: {float(x['delta_wall_s']):+.3f} s, of which DRT {float(x['delta_drt_s']):+.3f} s.")
    qualified = [x for x in wins if int(x["qualified_subset"])]
    print(f"{len(base)} base comparisons, {len(wins)} screened, "
          f"{sum(int(r['faster']) for r in wins)} faster, {len(qualified)} qualified.")
    print("Qualified with nondecreasing hold margin:",sum(float(r["delta_hold"])>=0 for r in qualified))
    clocks(runs,groups,wins)
    physical(groups,wins)


def effects():
    for table,arms in [("aes",["base","dpl","rsz","both"]), ("gcd",["base","gp","skew","joint"])]:
        rows=data(table)
        if table=="aes":
            assert all(len({r[k] for r in rows})==1 for k in rows[0] if k.endswith(".odb"))
        a,b,c,d=[median(float(r["wall_s"]) for r in rows if r["arm"]==arm) for arm in arms]
        print(f"{table}: base {a:.3f}, joint {d:.3f}, joint minus additive {d-b-c+a:+.3f} s.")
    for x in data("break-even"):
        if x["prep_acceleration"]=="1":
            parts=next(r for r in data("preparation") if r["design"]==x["case"])
            prep=sum(float(v) for k,v in parts.items() if k not in ("design","serial_partial_s"))
            check(prep,x["preparation_s"])
            saved=float(x["base_s"])-float(x["replay_s"])-prep
            check(saved,x["net_s_saved"])
            print(f"{x['case']}: partial serial cost model: {saved:+.3f} s saved.")
    rows=data("hook")
    gates=json.loads((ROOT/"data/gates.json").read_bytes())
    for field in ["cts_user","make_wall",*gates]:
        a,b=[mean(float(x[field]) for x in rows if x["arm"].endswith(arm)) for arm in ("unmerged","singlepass")]
        if field in gates:
            assert abs(a-b)<gates[field]
        print(f"Hook {field}: {a:.3f} -> {b:.3f} s.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    for entry in read("provenance.csv"):
        assert hashlib.sha256((ROOT/entry["file"]).read_bytes()).hexdigest()==entry["sha256"]
    runs=data("runs")
    check_timers(runs)
    matched(runs)
    effects()
