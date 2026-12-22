"""Run the patch's Tcl argument handling with mocked repair, no OpenROAD installation."""
from pathlib import Path
import subprocess

t=(Path(__file__).resolve().parent/"source/after/flow/scripts/floorplan.tcl").read_text()
start=t.index("proc append_floorplan_repair_int_arg")
end=t.index("\n}\n",start)
snippet=t[start:end]
prefix="""
proc env_var_exists_and_non_empty {name} {
  return [expr {[info exists ::env($name)] && $::env($name) ne ""}]
}
proc repair_timing_helper {args} {puts "called: $args"}
"""
for mode,cap in [(-1,None),(-1,""),(-1,20),(0,20),(45,20),(-1,0),(-1,"oops"),(-1,1000001)]:
    env={"FLOORPLAN_TNS_END_PERCENT":str(mode)}
    if cap is not None:
        env["FLOORPLAN_REPAIR_MAX_ITERATIONS"]=str(cap)
    r=subprocess.run(["tclsh"],env=env,text=True,capture_output=True,
        input=prefix+"\nif {[catch {\n"+snippet+"\n} reason]} {puts stderr $reason; exit 2}\n")
    ok=cap in (None,"",20)
    if (ok and r.returncode) or (not ok and (r.returncode!=2 or "integer in range" not in r.stderr)):
        raise RuntimeError((mode,cap,r.stdout,r.stderr))
    if ok and (("called:" in r.stdout)!=(mode!=0) or
               ("-max_iterations 20" in r.stdout)!=(mode!=0 and cap==20) or
               ("-repair_tns 45" in r.stdout)!=(mode==45)):
        raise RuntimeError((mode,cap,r.stdout))
    print(mode,repr(cap),r.stdout.strip() if ok else "rejected")
