"""Evaluate the real Tcl scheduling branch with synthetic core counts. Does not run EQY."""
from pathlib import Path
import subprocess

source = (Path(__file__).resolve().parent/"source/flow/scripts/load.tcl").read_text()
start = source.index("  set eqy_async_mode 0")
block = source[start:source.index("  set eqy_workdir ",start)]
helper = """
proc env_var_exists_and_non_empty {v} {
  return [expr {[info exists ::env($v)] && $::env($v) ne ""}]
}
"""
for cores in (1,47,48,96):
    for flag in (None,"0","1","-1"):
        env = {"NUM_CORES":str(cores)}
        if flag is not None:
            env["EQUIVALENCE_CHECK_ASYNC"] = flag
        expected = int(cores>=48) if flag in (None,"-1") else int(flag)
        output = subprocess.run(["tclsh"],check=True,env=env,input=helper+block+"\nputs $eqy_async_mode\n",
                                text=True,capture_output=True)
        if output.stderr or output.stdout.strip()!=str(expected):
            raise RuntimeError((env,output.stderr,output.stdout))
        print(f"cores={cores} switch={flag} async={expected}")
