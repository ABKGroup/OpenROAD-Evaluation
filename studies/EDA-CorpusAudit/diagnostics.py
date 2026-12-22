"""Identifier with four following words, not merely a bag of tokens."""
import re
from collections import defaultdict

BRACKET=re.compile(r"\[(INFO|WARNING|ERROR|FATAL|WARN) ([A-Z]{2,6}-[0-9]{3,5})\][ \t]*([^\n]*)")

CODE=re.compile(r"\b[A-Z]{2,6}-[0-9]{3,5}\b")

CALL=re.compile(r"(?m)^[ \t]*([a-z][a-z0-9_]*(?:::[a-zA-Z0-9_]+)?)\s")

TCL=set("place_pin report_wns report_tns check_placement estimate_parasitics write_guides read_guides write_db detailed_placement read_sdc read_db detailed_route report_wire_length insert_buffer place_inst write_pin_placement orfs_write_db write_global_route_edge_capacities".split())

SYMBOL=re.compile(r"(?<![a-zA-Z0-9_])(?:"+"|".join(sorted(TCL))+r")(?![a-zA-Z0-9_])")

TOK=re.compile(r"[A-Za-z]+")

def phrase(text):
    tokens=TOK.findall(text.lower())
    if len(tokens)<4:return None
    return " ".join(tokens[:4])

def detector(sets):
    codes=sets["bench_code"] | sets["pc_code"]
    phrases=defaultdict(set)
    for k,v in sets["bench_phrase"]|sets["pc_phrase"]:phrases[k].add(v)
    tag=re.compile(r"\b[A-Z]{2,6}-[0-9]{3,5}\b")
    def probe(text):
        c=set()
        p=set()
        # The four words have to follow the very same ID, not occur
        # somewhere unrelated in the same document. Allow JSON escapes.
        if "-" in text:
            for m in tag.finditer(text):
                k=m.group()
                if k not in codes:continue
                c.add(k)
                body=text[m.end():m.end()+240]
                v=phrase(body.replace("\\n"," ").replace("\\t"," "))
                if v in phrases[k]:p.add((k,v))
        t=set(SYMBOL.findall(text)) if "_" in text else set()
        return c,p,t
    return probe
