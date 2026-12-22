"""Flags used to score the stage observations, not a check of their truth."""
import re
import math

CODE = re.compile(r"\b[A-Z]{2,6}-[0-9]{3,5}\b")

WORD = re.compile(r"\b[a-zA-Z]{3,}\b")

NUM = re.compile(r"(?<![a-zA-Z0-9_.])[-+]?(?:[0-9]*\.)?[0-9]+(?:[eE][-+]?[0-9]+)?(?![a-zA-Z0-9_.])")

UNKNOWN = {"","?","unknown","none","n/a","null","na","<missing>"}

KEYS = ("wns_ns","tns_ns","drc_violations","area","utilization","power","clock_period","wirelength")

TIMING = KEYS[:2]

RELEVANT = re.compile(r"\b(?:setup|hold|slack|wns|tns|timing|drc|antenna|wirelength|wire length|area|power|capacitance|utilization|violations?|density|critical path|clock|slew|congestion)\b",re.I)

TAGS = ("parse","narrative","qor_numeric","runtime_numeric","runtime_only","timing","drc","code",
        "fail","fail_code","anchor","quoted","line","numeric_line","header","input_hash","key_code_match",
        "has_nonnumeric_metric","anchor_known","anchor_known_hashed","anchor_number_echo","string_only",
        "timing_drc_or_failcode","timing_nonzero","drc_nonzero","varied","metric_line","quoted_metric",
        "nonzero_impl","quote_or_line_code","success","partial","has_digit","data_word","long_body","same_line")

def present(v):
    return v is not None and str(v).strip().casefold() not in UNKNOWN

def anchors(c):
    if not isinstance(c,dict):
        c={}
    story = c.get("training_text")
    story = story.strip() if type(story)==str else ""
    q = c.get("qor")
    q = q if isinstance(q,dict) else {}
    d = c.get("diagnostics")
    d = d if isinstance(d,dict) else {}
    code = set(CODE.findall(str(d.get("error_codes") or "")))
    raw = d.get("key_lines") or []
    if not isinstance(raw,list):
        raw = [raw]
    lines = "\n".join(s.strip() for s in raw if type(s)==str and present(s))
    outcome = str(c.get("outcome") or "").strip().casefold()
    numeric = {k:v for k,v in q.items() if type(v) in (int,float) and math.isfinite(v)}
    impl = {k:numeric[k] for k in KEYS if k in numeric}
    timing = bool(impl.keys() & set(TIMING))
    drc = "drc_violations" in impl
    fail_code = outcome=="failure" and bool(code)
    anchor = bool(impl) or fail_code
    return c,story,q,d,code,lines,outcome,numeric,impl,timing,drc,fail_code,anchor

def features(r):
    c,story,q,d,code,lines,outcome,numeric,impl,timing,drc,fail_code,anchor = anchors(r.get("cleaned"))
    known = present(r.get("design")) and present(r.get("platform"))
    hashed = bool(r.get("content_hash"))
    wordy = len(story)>=120
    quoted = bool(story and lines and anchor)
    metric_line = bool(lines and NUM.search(lines) and RELEVANT.search(lines))
    match = bool(code & set(CODE.findall(lines)))
    string = any(type(q.get(k))==str and NUM.search(q[k]) for k in KEYS)
    echoed = False
    if impl and lines:
        literals = {float(f) for f in NUM.findall(lines)}
        echoed = any(v != 0 and v in literals for v in impl.values())
    checks = (bool(c),bool(story),bool(numeric),"runtime" in numeric,
              set(numeric)=={"runtime"},timing,drc,bool(code),outcome=="failure",fail_code,
              anchor,quoted,bool(lines),bool(lines and NUM.search(lines)),known,hashed,match,
              string,known and anchor,known and anchor and hashed,echoed,string and not impl,
              timing or drc or fail_code,any(impl.get(k,0)!=0 for k in TIMING),
              bool(impl.get("drc_violations",0)),len(impl)>=2,metric_line,quoted and metric_line,
              any(v != 0 for v in impl.values()),quoted or (match and bool(story)),
              outcome=="success",outcome=="partial",bool(NUM.search(story)),bool(RELEVANT.search(story)),wordy,
              bool(lines and any(len(t)>=24 and t in story for t in lines.splitlines())))
    assert len(checks)==len(TAGS)
    return [k for k,yes in zip(TAGS,checks) if yes]
