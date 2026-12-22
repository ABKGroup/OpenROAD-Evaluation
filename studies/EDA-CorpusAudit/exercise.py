"""Small, synthetic exercises for the historical methods and a proposed split rule."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import diagnostics
import family_split
import features
import parent_link
import render
import sampler
import select_sft


def fake(build,slack):
    return dict(record_type="design_stage",record_id=build,source_build=build,
                design="example",platform="generic",stage="route",license="bsd-3",
                content_hash=render.sha256_text(build),
                cleaned=dict(outcome="success",qor=dict(wns_ns=slack),
                    diagnostics=dict(key_lines=[f"setup slack {slack} ns"]),
                    training_text="Illustrative metric, not a verified label."))


def selection():
    records=[fake(f"trial{i}",-i) for i in range(1,6)]
    records.insert(1,dict(fake("other",1),content_hash=records[0]["content_hash"]))
    records.append(dict(fake("no_terms",4),license=""))
    records.append(dict(fake("same_render",-1)))
    with TemporaryDirectory() as folder:
        p=Path(folder)/"fixtures.jsonl"
        p.write_text("".join(json.dumps(x)+"\n" for x in records),encoding="utf-8")
        selected=[]
        stats=render.select_june([p],lambda split,row:selected.append((split,row)))
    assert len(selected)==3 and stats["june_upstream_content_duplicates"]==1
    assert stats["june_unlicensed_excluded"]==stats["june_exact_duplicates"]==1
    assert stats["june_near_duplicates"]==2
    assert all(v["content_hash"]==render.sha256_text(v["text"]) for _,v in selected)
    flags=features.features(records[0])
    assert "anchor" in flags and "quoted_metric" in flags and "timing" in flags
    assert "anchor" not in features.features(fake("unparsed","-1 ns"))
    assert "fail_code" in features.features({"cleaned":{"outcome":"failure","diagnostics":{"error_codes":["SYN-123"]}}})
    group="design:example"
    turns=[dict(role="user",content="What is the sign of a setup slack of -1 ns?"),
           dict(role="assistant",content="Negative.")]
    split,row=render.sft_record("test",turns,{"uri":"fixture"},"read_slack","eda",group,
                                "illustration",{"status":"unverified"})
    assert split==render.stable_split(group,9500,250)
    assert row["content_hash"]==render.sha256_text(render.compact_json(turns))
    print("Synthetic selection:",dict(stats))


def budget():
    targets={"bench_code":{"SYN-123"},"pc_code":set(),"pc_phrase":set(),
             "bench_phrase":{("SYN-123","the route has failed")}}
    probe=diagnostics.detector(targets)
    assert probe("[ERROR SYN-123] The route has failed on a new design.")[1]==targets["bench_phrase"]
    assert not probe("The route has failed. SYN-123 is unrelated here.")[1]
    a=np.array([(20,0),(42,1),(41,0),(33,1),(2,0)],dtype=[("n","i4"),("group","i4")])
    _,draws,_=sampler.plans(a,{"all":[0,1],"first":[0]},budget=45)
    for rep,key,indices,last in draws:
        assert sum(a["n"][indices[:-1]])+last==45
        if key=="first":
            assert not any(a["group"][indices])
    print("Matched draws checked:",len(draws))


def conversations():
    if not shutil.which("zstd"):
        print("SFT shard check skipped: zstd command not found.")
        return
    with TemporaryDirectory() as tmp:
        source=Path(tmp)/"synthetic"
        output=Path(tmp)/"review"
        expected={}
        for split in ("train","validation","test"):
            for tier in ("candidate","example"):
                shard=source/"tool_cards"/tier/split/"example.jsonl.zst"
                shard.parent.mkdir(parents=True)
                lines=[]
                for kind in ("eda","general_ci","formal"):
                    obj=dict(id=f"{tier}-{split}-{kind}",domain=kind,quality=dict(tier=tier),
                             messages=[dict(role="user",content="Test input"),
                                       dict(role="assistant",content="Test target")])
                    lines.append((json.dumps(obj)+"\n").encode())
                subprocess.run(["zstd","-q","-o",str(shard)],input=b"".join(lines),check=True)
                if tier=="example":
                    expected[split]=lines[0]+lines[2]
        select_sft.project(source,output,expected_rows=6)
        info=json.loads((output/"selection.json").read_bytes())
        for split,contents in expected.items():
            actual=subprocess.check_output(["zstd","-qdc",str(output/(split+".jsonl.zst"))])
            assert actual==contents
            assert info["splits"][split]["text_sha256"]==hashlib.sha256(contents).hexdigest()
        print("SFT selection: six included, nine candidate and three non-domain example rows held.")


def shared_parent():
    key=next(render.sha256_text(str(i))for i in range(1000)
             if render.stable_split(render.sha256_text(str(i)),9500,250)=="test")
    uri=next("build:"+str(i)for i in range(100) if render.stable_split("build:"+str(i))=="train")
    raw=dict(record_id=key,classification={"domain":"eda"},cleaned={"stage_summary":"example run"},
             source={"source_url":uri})
    cpt,row=render.cpt_record(raw,render.render_modern_record(raw),"port_crawl","",None,"test","test")
    messages=[{"role":"user","content":"Which run?"},{"role":"assistant","content":"Example."}]
    sft,chat=render.sft_record("sft-test",messages,dict(uri=uri,parent_record_id=key),
                               "test","eda",key,"test",{})
    assert (cpt,sft)==("train","test")
    alt=dict(chat,source=dict(uri=uri,parent_record_id=render.sha256_text("different")))
    stats=parent_link.join([chat,chat,alt],[row])
    assert stats==dict(uri_docs=1,parent_docs=1,test_uris=1,train_uris=1,parent_count=1,uri_test=3,parent_test=2)
    assert parent_link.join([alt],[row])["parent_test"]==0
    assert parent_link.join([chat],[dict(row,source=dict(row["source"],collection="july_campaign"))])["parent_test"]==0
    try:
        parent_link.join([chat],[dict(row,text="not the same")])
        raise AssertionError("Undetected change in pretraining text")
    except ValueError:
        pass
    rows=[dict(id=row["id"],lineage=["build:"+uri,"parent:"+key]),
          dict(id=chat["id"],lineage=["parent:"+key])]
    assert len(set(family_split.partition(rows).values()))==1
    print("Original split: pretraining train, SFT test. Parent join, negative controls and regrouping passed.")


def split():
    data=[dict(id="source",lineage=["design:alu"]),
          dict(id="run",lineage=["design:alu","build:b1"]),
          dict(id="prompt",lineage=["build:b1","parent:test"]),
          dict(id="answer",lineage=["parent:test"]),dict(id="missing",lineage=[])]
    groups=family_split.partition(data)
    assert groups==family_split.partition(reversed(data))
    assert len({groups[x] for x in ("source","run","prompt","answer")})==1
    assert groups["missing"]==(None,"quarantine")
    print("Cross-view family check passed.")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    selection()
    conversations()
    budget()
    split()
    shared_parent()
