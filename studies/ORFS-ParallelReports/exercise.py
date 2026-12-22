"""Exercise archived Python and Tcl scheduling code without starting OpenROAD."""
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
import tempfile

flow = Path(__file__).resolve().parent/"source/after/flow"
functions = runpy.run_path(str(flow/"util/report_checks_parallel.py"))
select = functions["_select_threads"]
override = functions["_override_threads"]
for requested,available,want in ((-1,2,2),(-1,48,16),(6,12,6)):
    chosen = select(requested,available)
    if chosen != want:
        raise RuntimeError("unexpected thread count")
    for args in (["-quiet"],["-quiet","-threads"],["-quiet","-threads","12"]):
        changed = override(args,chosen)
        if changed != ["-quiet","-threads",str(want)]:
            raise RuntimeError(changed)
    print(f"requested {requested}, available {available}: worker gets {chosen}")
try:
    select(0,4)
except RuntimeError:
    print("Zero rejected")
else:
    raise RuntimeError("zero accepted")


def between(source, first, last):
    start = source.index(first)
    return source[start:source.index(last,start)]


def read(name):
    return (flow/"scripts"/(name+".tcl")).read_text()


parent, child, util, metrics = map(read, ("final_report","report_checks_parallel","util","report_metrics"))
# Simulate one admissible interleaving. Child reads as soon as the Tcl wait returns.
# Parent publishes either when the child polls, or after the child completes.
timing = between(parent, "proc orfs_report_parallel_auto_under_max", "# Ensure all OR created")
launch = between(parent, "  set use_parallel_power 0\n  set power_parallel_timeout_s", "  log_cmd extract_parasitics")
publish = between(parent, "  log_cmd write_spef $power_spef_tmp_path", "  file delete $::env(DESIGN_NAME)")
checks = child[child.index("foreach required_var"):]
collect = between(metrics, "proc report_cat", "proc report_metrics")
join = between(parent,'if { $checks_async_chan ne "" } {\n  set wait_rc', 'if { $power_async_chan ne "" } {\n  set wait_rc')
calls = re.findall(r"report_checks_external_or_run \$use_external_checks .*?-format full_clock_expanded",metrics,re.S)
if len(calls)!=5 or 'while { ![file exists $path] }' not in checks:
    raise RuntimeError("Reinspect check publication and collection protocol")
helpers = (between(util,"proc env_var_exists_and_non_empty","proc append_env_var")
           + between(util,"proc normalized_num_cores","proc orfs_host_has_a100"))
test = r"""
namespace eval utl {
  proc info {args} {}
  proc warn {args} {error $args}
  proc error {args} {::error $args}
}
proc load_design {args} {}
proc set_propagated_clock {args} {}
proc global_connect {} {}
proc define_process_corner {args} {}
proc all_clocks {} {return C}
proc all_registers {} {return {a b}}
proc content {path} {
  set f [open $path r]
  set x [read $f]
  close $f
  return $x
}
proc emit {path data} {
  set f [open $path w]
  puts -nonewline $f $data
  close $f
}
proc log_cmd {what path} {
  if {$what eq "write_spef"} {emit $path CURRENT; return}
  if {$what ne "read_spef"} {error $what}
  set ::seen [content $path]
}
proc report_checks {args} {
  set f [open [lindex $args end] a]
  puts $f "$::seen [lrange $args 0 end-2]"
  close $f
}
rename open tcl_open
proc open {name args} {
  if {[string index $name 0] eq "|"} {
    if {[string first "report_power_parallel.py" $name]>=0} {
      if {$::env(REPORT_POWER_WAIT_FOR_SPEF)!=1} {error "missing power wait"}
    } elseif {[string first "REPORT_CHECKS_WAIT_FOR_SPEF=1" $name]<0} {
      error "missing timing wait"
    }
    return simulated
  }
  return [tcl_open $name {*}$args]
}
HELPERS
TIMING
COLLECT
proc publish {} {
  global power_spef_path power_spef_tmp_path
  PUBLISH
}
rename after tcl_after
proc after {ms} {
  if {$ms!=200 || [incr ::polls]>1} {error "unexpected wait"}
  publish
}
rename close tcl_close
proc close {channel} {
  if {$channel eq "simulated"} {
    if {$::failure} {error "test worker failure"}
    return
  }
  tcl_close $channel
}
set polls 0
set seen NONE
set high_core_host [orfs_high_core_host]
set gpu_accel_host 0
set checks_async_chan ""
set checks_async_dir ""
set checks_async_log ""
set checks_async_start_sec 0
LAUNCH
if {$checks_async_chan ne ""} {
  set ::env(REPORT_CHECKS_ODB) 6_1_fill.odb
  set ::env(REPORT_CHECKS_SDC) 6_1_fill.sdc
  set ::env(REPORT_CHECKS_SPEF) $power_spef_path
  set ::env(REPORT_CHECKS_OUT_DIR) $checks_async_dir
  set ::env(REPORT_CHECKS_WAIT_FOR_SPEF) 1
  CHECKS
  if {!$polls} {publish}
  set external_checks_dir $checks_async_dir
  set external_checks_timeout_s 0
  set observed $seen
  foreach mode {0 1 2} {
    set filename "report.$mode"
    set use_external_checks [expr {$mode==1}]
    if {$mode==2} {log_cmd read_spef $power_spef_path}
    CALLS
  }
  set seen $observed
  if {[content report.0] ne [content report.1]} {error "fragment content or order"}
  if {([content report.1] eq [content report.2]) != ($seen eq "CURRENT")} {
    error "unexpected agreement with serial report on current input"
  }
  if {[llength [glob -directory $checks_async_dir *.rpt]] != 5} {error "missing fragments"}
  if {[glob -nocomplain -directory $checks_async_dir *.tmp] ne ""} {error "unfinished fragment"}
  if {![catch {wait_for_report_artifacts test [list absent] 0} why]
      || ![string match "Timed out*" $why]} {error "missing fragment accepted"}
  if {[content $power_spef_path] ne "CURRENT"} {error "parent did not publish"}
  foreach failure {0 1} {
    set status [catch {
      JOIN
    } why]
    if {$status!=$failure || ($status && [string first "test worker failure" $why]<0)} {
      error "unexpected parent status: $why"
    }
  }
}
puts "RESULT $use_parallel_power $seen $polls"
"""
for key, part in (("HELPERS",helpers),("TIMING",timing),("COLLECT",collect),("PUBLISH",publish),
                  ("LAUNCH",launch),("CHECKS",checks),("CALLS","\n".join(calls)),("JOIN",join)):
    test,n = re.subn(r"(?m)^ *"+key+r"$",lambda _:part,test)
    if n!=1:
        raise RuntimeError(key)


def schedule(tech, cores, size, reused, expected):
    with tempfile.TemporaryDirectory() as work:
        here = Path(work)
        # Only file size enters automatic selection; no circuit files are read.
        with (here/"6_1_fill.odb").open("wb") as f:
            f.truncate(size)
        if reused:
            (here/"6_final.spef").write_text("PREVIOUS")
        env = dict(PATH=os.environ["PATH"],HOME=work,PLATFORM=tech,NUM_CORES=str(cores),
                   PYTHON_EXE=sys.executable,OPENROAD_EXE=sys.executable,UTILS_DIR=str(flow/"util"),
                   LOG_DIR=work,OBJECTS_DIR=work,RESULTS_DIR=work)
        result = subprocess.run(["tclsh"],env=env,cwd=work,timeout=10,text=True,capture_output=True,
                                input="if {[catch {\n"+test+"\n} problem]} {puts stderr $::errorInfo; exit 1}\n")
        if result.returncode or result.stderr or result.stdout.splitlines()[-1] != "RESULT "+expected:
            raise RuntimeError((tech,cores,size,reused,result.stderr,result.stdout.splitlines()[-1:]))
        print(tech,cores,size,"reused" if reused else "clean","power, timing read, polls:",expected)


for tech, minimum in (("nangate45",10000000),("asap7",20000000)):
    schedule(tech,47,minimum,True,"0 NONE 0")
    schedule(tech,48,minimum-1,True,"0 NONE 0")
    schedule(tech,48,minimum,False,"0 CURRENT 1")
    schedule(tech,48,minimum,True,"0 PREVIOUS 0")
    schedule(tech,48,59999999,True,"0 PREVIOUS 0")
    schedule(tech,48,60000000,True,"1 CURRENT 1")
print("Synthetic schedule: stale read possible in reused directory; clean run and power cleanup read current.")
