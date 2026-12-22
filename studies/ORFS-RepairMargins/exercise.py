"""Execute the retained Tcl predicate with mock STA calls. Does not perform electrical repair."""
from pathlib import Path
import subprocess

text = (Path(__file__).resolve().parent/"source/after/flow/scripts/resize.tcl").read_text()
block = text[text.index("proc orfs_resize_negative_check_slack"):text.index("# hold violations are not repaired")]
prefix = """
namespace eval sta {
  proc max_slew_check_slack {} {return 0.1}
  proc max_capacitance_check_slack {} {return $::env(MOCK_SLACK)}
  proc max_fanout_check_slack {} {return 0.2}
}
set repaired 0
proc repair_design_helper {} {set ::repaired 1}
"""
for flag,slack,expected in (("off","0.1",1), ("no_actionable_drv_skip","0.1",0),
                            ("no_actionable_drv_skip","-0.1",1), ("no_actionable_drv_skip","unknown",1),
                            ("no_actionable_drv_skip",None,1)):
    params = {"ORFS_RESIZE_FAST_PATH":flag}
    if slack is not None:
        params["MOCK_SLACK"] = slack
    result = subprocess.run(["tclsh"],input=prefix+block+"\nputs $repaired\n",env=params,
                            check=True,text=True,capture_output=True)
    if result.stderr or result.stdout.strip().splitlines()[-1] != str(expected):
        raise RuntimeError((flag,slack,result.stderr,result.stdout))
    print(f"{flag}, slack={slack}: invoked repair={bool(expected)}")
print("The predicate does not receive the target margin. See data/margins.csv for the physical counterexample.")
