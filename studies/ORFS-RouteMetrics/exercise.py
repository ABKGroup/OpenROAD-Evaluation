"""Instrument the inserted Tcl on a mock tool. Tests call order, not timing accuracy."""
from pathlib import Path
import subprocess

script = (Path(__file__).resolve().parent/"source/after/flow/scripts/global_route_export.tcl").read_text()
start = script.index("# Emit core timing metrics")
block = script[start:script.index("orfs_write_db ",start)]
prefix = """
proc all_clocks {} {return all}
proc set_propagated_clock {x} {puts "propagate $x"}
proc report_worst_slack_metric {args} {puts [list ws {*}$args]}
proc report_tns_metric {args} {puts [list tns {*}$args]}
"""
result = subprocess.run(["tclsh"],input=prefix+block,check=True,text=True,capture_output=True)
if result.stderr or result.stdout.splitlines()!=["propagate all","ws","ws -hold","tns","tns -hold"]:
    raise RuntimeError((result.stderr,result.stdout))
print(result.stdout,end="")
