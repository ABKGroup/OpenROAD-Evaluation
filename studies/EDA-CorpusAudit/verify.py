"""Check totals and paired draws. No underlying training text is distributed."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

ROOT=Path(__file__).resolve().parent


def table(name):
    with (ROOT/"data"/(name+".csv")).open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))


def obj(name):
    return json.loads((ROOT/"data"/(name+".json")).read_bytes())


def inventory():
    g={(r["branch"],r["snapshot"]):r for r in table("grade")}
    history=obj("storage")
    arch,tail,size=[history[k] for k in ["archives","tail","size"]]
    assert arch["paths"]==arch["nothing"]+arch["marked_only"]+arch["source"]==52149
    assert arch["bytes"]==int(g["store","archives"]["stored_bytes"])
    assert arch["bytes"]-size["duplicate_bytes_upper"]==size["min_after_exact_dedup"]
    classes=obj("containers")
    for key,value in arch.items():
        assert sum(r[key] for r in classes.values())==value,key
    assert len(tail["new_counts_sorted_desc"])==tail["sampled"]
    assert tail["total_members"]-sum(tail["new_counts_sorted_desc"])==579
    print(f'Whole-archive duplicate byte upper bound: {100*size["duplicate_bytes_upper"]/arch["bytes"]:.3f}%')
    print(f'Selected tail test: 579/{tail["total_members"]} seen (not a store-wide estimate)')
    cleaned=obj("rendering")
    assert sum(x["render"] for x in cleaned.values())==3596212317
    assert cleaned["blob"]["render"]==2229446238
    for phase in ("early","input","input_dedup","v1","delivery"):
        r=g["stage/all",phase]
        if phase=="early":
            assert (int(r["rows"]),int(r["anchor_rows"]))==(110411,82391)
        else:
            for field in ["rows","tokens","anchor_rows","timing_drc_or_failcode_rows"]:
                assert int(r[field])==sum(int(g["stage/"+key,phase][field]) for key in ("eqy","loose","other"))
        print(f'{phase}: {int(r["anchor_rows"]):,}/{int(r["rows"]):,} stage anchors ({100*int(r["anchor_rows"])/int(r["rows"]):.2f}%)')
    for r in table("retention"):
        n=int(r["original"])
        assert sum(int(r[k]) for k in ("key_missing","key_without_feature","same_feature"))==n
        if n:
            assert abs(100*int(r["same_feature"])/n-float(r["retained_pct"]))<0.000006
        if r["start"]=="input" and (r["identity"],r["test"]) in (("hash","observed"),("site","failure")):
            print(r["identity"],r["test"],r["same_feature"],"/",n,r["retained_pct"],"%")
    for r in table("decomposition"):
        assert abs(float(r["change_pp"])-float(r["mix_pp"])-float(r["within_pp"]))<0.000001
    groups=table("composition")
    stack="v1+v1.1+growth"
    releases={(r["scope"],r["stack"]):r for r in table("releases")}
    final=releases["delivered",stack]
    for r in releases.values():
        assert int(r["tokens"])==sum(int(r[k+"_tokens"]) for k in ("flow","ci","repository"))
    for key,delta in (("rows",4580),("tokens",6793824)):
        assert sum(int(r[key]) for r in groups)==int(final[key])==int(releases["before",stack][key])-delta
    total=int(final["tokens"])
    dominant=sum(int(r["tokens"]) for r in groups[:2])
    assert dominant==int(final["eqy_plus_adjacent_tokens"])
    assert total-dominant==967186821
    print(f'Main inventory including holdouts: {total:,}; EQY + adjacent CI: {100*dominant/total:.2f}%')


def consoles():
    raw=obj("console")
    v=raw["v1"]
    assert raw["june"]["raw_tokens"]==v["raw_tokens"]==777407454 and v["logs"]==74
    assert v["raw_chunks"]>v["produced_chunks"]>v["selected_slices"]
    for metric in ("code","warning_code","error_code","metric_literals"):
        assert v[metric+"/output/from_selection"]<=v[metric+"/eligible"]<=v[metric+"/raw"]
        assert v[metric+"/output/hits"]+v[metric+"/output/off_log"]==v[metric+"/output/distinct"]
    assert v["code/output/from_selection"]==8200 and v["code/output/hits"]==8202
    assert v["code/eligible"]==8226 and v["code/raw"]==21205
    assert raw["vocabulary"]["v1/chunk_output"]["code"]["also_raw"]==395
    assert raw["vocabulary"]["raw"]["code"]["total"]==431
    headers=obj("column_check")
    mismatches=v["metric_pairs/emitted"]-v["metric_pairs/hit"]
    assert headers["all"]["cell"]==mismatches==sum(r["cases"] for k,r in headers.items() if k!="all")
    line=obj("lines")["timestamp"]
    print("Console log/code pairs retained, %:",100*v["code/output/hits"]/v["code/raw"])
    print("Excess timestamp-stripped lines, %:",100*(1-line["distinct_lines"]/line["lines"]))


def passages():
    for kind in ("held_render","held_narrative"):
        r=obj(kind)["50"]
        assert r["rows"]==38414 and r["hits"]<=r["covered"]<=r["tokens"]
        print(kind,"test positions covered, %:",100*r["covered"]/r["tokens"])
    q=obj("source_windows")
    for origin,ref in (("v1.1","v1"),("growth","v1+v1.1")):
        a,b,c=[q[f"{origin}/{k}/vs_{ref}"] for k in (16,50,128)]
        assert a["tokens"]==b["tokens"]==c["tokens"]
        assert a["covered"]>=b["covered"]>=c["covered"]
        print(origin,"covered by 50-token matches with",ref,"%:",100*b["covered"]/b["tokens"])
    scores=table("lexical")
    assert len(scores)==28*12
    by_case={(r["view"],int(r["rep"])):r for r in scores}
    for field in ("bench","pc","tcl","rtl_umi","patch_plus"):
        delta=[float(by_case["no_eqy_adjacent",i][field])-float(by_case["delivered",i][field]) for i in range(12)]
        assert max(delta)<0
        print(field,"paired change in bits per scored token:",round(mean(delta),4))


def sampling():
    probes=obj("probes")
    reps=table("draws")
    views=table("exposure")
    assert len(reps)==12*len(views)==396
    paired={}
    for row in views:
        v=row["view"]
        series=[r for r in reps if r["view"]==v]
        assert [int(s["rep"]) for s in series]==list(range(12))
        assert int(row["per_draw_tokens"])==2_000_000
        for field in ("bench_code","bench_phrase","bench_warnphrase","pc_phrase","pc_warnphrase","tcl"):
            values=[int(s[field]) for s in series]
            assert max(values)<=int(row[field+"_full"])<=probes[field]["unique"]
            for label,fn in [("mean",mean),("low",min),("high",max)]:
                assert abs(fn(values)-float(row[field+"_"+label]))<0.000006
        paired[v]=[int(s["bench_phrase"]) for s in series]
    d=[x-y for x,y in zip(paired["no_eqy_adjacent"],paired["delivered"])]
    assert min(d)==32 and max(d)==112
    print(f'2M-token draws without EQY and adjacent CI: +{mean(d):.2f} diagnostic beginnings out of {probes["bench_phrase"]["unique"]}, range +{min(d)} to +{max(d)}')


def supervised():
    groups={r["group"]:r for r in table("sft")}
    for branch in ("input","hardware","review"):
        target=groups[branch+"/all"]
        families=[r for k,r in groups.items() if k.startswith(branch+"/") and k.count("/")==1 and k!=branch+"/all"]
        assert len(families)==6
        for col in ["rows","parents","test","train","messages","chars","assistant_tokens","message_tokens"]:
            assert sum(int(x[col] or 0) for x in families)==int(target[col] or 0)
    for col in ["rows","message_tokens","assistant_tokens"]:
        for key in ("split","status","domain"):
            assert sum(int(x[col]) for k,x in groups.items() if k.startswith("review/"+key+"/"))==int(groups["review/all"][col])
    review=groups["review/all"]
    assert int(review["parents"])==obj("sft_multiplicity")["review/parent"]["rows"]
    print(f'Review subset: {review["rows"]} of {groups["input/all"]["rows"]}; {groups["review/split/train"]["assistant_tokens"]} train assistant tokens')
    test,=[x for x in table("rtl") if x["split"]=="test"]
    assert test["rows"]==groups["review/rtl_analysis"]["test"]
    matches=obj("test_overlap")
    multi=obj("sft_multiplicity")
    assert matches["rows"]==int(review["test"])
    for field in ("answer","question"):
        assert matches["same_"+field]==multi["review/"+field+"s"]["test_in_train"]
    assert matches["both_in_train"]==int(test["both_in_train"])
    assert matches["same_le10"]<=matches["same_answer"]
    print(f'Supervised RTL test input also available in pretraining train: {test["both_in_train"]}/{test["rows"]}')


def parents():
    raw=obj("parents")
    totals=raw["totals"]
    multi=obj("sft_multiplicity")
    masks=raw["masks"]
    evidence=obj("withhold-ci")
    m=evidence["measures"]
    for level in ("all","review"):
        t=totals[level+"/total"]
        original=multi[level+"/parent"]
        assert original["crossing"]==0
        assert t["keys"]==original["keys"] and t["rows"]==original["rows"]
        for field in ["keys","rows","raw","present","in_train","in_train_uri","in_train_strict"]:
            assert sum(totals[level+"/"+s][field]for s in ("train","validation","test"))==t[field]
            assert sum(v.get(field,0)for k,v in totals.items()if k.startswith(level+"/source/"))==t[field]
        for split in ("train","validation","test"):
            tag=level+"/"+split
            g=totals[tag]
            assert g["rows"]==sum(g[k] for k in ("socratic_dialogues","synthetic_tasks","tool_cards"))
            assert g["in_train_strict"]<=g["in_train_uri"]==g["in_train"]<=g["present"]<=g["raw"]<=g["rows"]
            assert g["in_train"]==totals[tag+"/by_cpt/train"]["rows"]
            assert g["keys"]==sum(v["keys"] for k,v in totals.items() if k.startswith(tag+"/by_cpt/"))
            assert g["rows"]==sum(v["rows"] for k,v in totals.items() if k.startswith(tag+"/by_cpt/"))
    test=totals["review/test"]
    assert test["rows"]==multi["review/parent"]["test_rows"]==2460
    assert test["in_train_uri_keys"]==m["parent_docs"]==m["parent_count"]==184
    assert test["in_train_uri"]==m["parent_test"]==2439
    assert test["in_train_strict"]==2343 and test["multiple_raw"]==96
    assert m["rtl_test"]==obj("test_overlap")["both_in_train"]==630
    assert m["parent_tokens"]<=m["uri_tokens"] and m["uri_test"]==m["parent_test"]+1
    for k,v in evidence["training"].items():
        assert raw["source"][k+"/selected"]==raw["retained"][k]
        assert v==raw["retained"][k+"/train"]
    for k in range(8):
        assert masks["test/all"].get(str(k),0)==sum(masks["test/"+label].get(str(k),0)
                                              for label in ("linked","unlinked"))
    for flag,key in (("cpt_train_parent","parent_test"),("sft_train_question","same_question"),
                     ("sft_train_answer","same_answer")):
        n=sum(v for k,v in masks["test/all"].items() if int(k)&raw["indicators"][flag])
        assert n==(m[key] if key=="parent_test" else obj("test_overlap")[key])
    assert sum(masks["test/all"].values())==obj("test_overlap")["rows"]
    print("Explicit CI parent also in pretraining train:",m["parent_test"],"/",test["rows"],
          "test chats;",m["parent_docs"],"distinct parent documents vs",m["uri_docs"],"by URI")
    inp=obj("withhold-code")
    before=inp["training"]
    ordered=[inp["windows"][str(k)]for k in (16,50,128)]
    for field in ("withheld_tokens","withheld_docs","positions","eligible","any_match","test_covered","ge90"):
        assert ordered[0][field]>=ordered[1][field]>=ordered[2][field]
    for item in ordered:
        assert item["complete"]<=item["ge90"]<=item["any_match"]<=item["eligible"]<=item["test"]
        assert item["test_covered"]<=item["test_tokens"] and item["withheld_docs"]<=before["rows"]
        assert item["positions"]<=item["withheld_tokens"]<=before["tokens"]
    check=ordered[1]
    assert check["test"]==int(next(r["test"] for r in table("sft") if r["group"]=="review/code_explanation"))
    assert (check["any_match"],check["ge90"],check["test_covered"])==(1019,848,869708)
    print("Source train tokens withheld with whole-document, 50-token rule:",
          check["withheld_tokens"],"/",before["tokens"])


def pilots():
    probe=obj("runtime")
    for key,total in (("records",1177),("assistant_o200k_base_tokens",1269674)):
        counts={k:r[key] for k,r in probe["raw"].items()}
        assert sum(counts.values())==total
        for move in probe["transitions"]:
            counts[move["raw_outcome"]]-=move[key]
            counts[move["candidate_repair_outcome"]]+=move[key]
        assert counts=={k:r[key] for k,r in probe["overlay"].items()}
    print("Unverified zero exits:",probe["overlay"]["process_exit_zero_unverified"]["records"])
    pilot=obj("sft_pilot")
    assert len(pilot["contrasts"])==12
    assert len(pilot["retention"])==22
    for r in pilot["contrasts"]:
        for field in ("matched_nll_delta_a_minus_b","association_gap_delta_a_minus_b"):
            d=r[field]
            assert len(d["by_seed"])==2
            assert abs(mean(d["by_seed"].values())-d["point_estimate"])<1e-10
            assert d["records_across_seeds"]==2*r["records"]
    for s in pilot["retention"]:
        assert min(s["nll_delta_arm_minus_base"]["by_seed"].values())>0
    tests=obj("source_pilot")["differences"]
    for t in tests.values():
        assert len(t["observed_by_seed"])==2
        assert abs(t["observed_seed_mean"]-mean(t["observed_by_seed"].values()))<1e-10
    low,high=tests["source_heldout"]["ci95_cluster_bootstrap"]
    assert low<0<high
    print("Source and SFT pilots: two-seed means checked; retention loss increased for all 22 arm/set pairs.")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    with (ROOT/"provenance.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            assert hashlib.sha256((ROOT/row["file"]).read_bytes()).hexdigest()==row["sha256"],row["file"]
    inventory()
    consoles()
    sampling()
    passages()
    supervised()
    parents()
    pilots()
