"""Check the patch and local time conversion. No raw runs or ORFS installation needed."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import hashlib
import json
import subprocess
import shutil

if not __debug__:
    raise SystemExit("Do not disable assertions")
base=Path(__file__).resolve().parent
with (base/"provenance.csv").open(newline="") as f:
    for record in csv.DictReader(f):
        assert hashlib.sha256((base/record["file"]).read_bytes()).hexdigest()==record["sha256"]
src=base/"source"
with TemporaryDirectory() as tmp:
    dest=shutil.copytree(src/"before",Path(tmp)/"test")
    subprocess.run(["git","apply",str(src/"change.patch")],cwd=dest,check=True)
    def contents(path):
        return {f.relative_to(path):f.read_bytes() for f in path.rglob("*") if f.is_file()}
    assert contents(dest)==contents(src/"after")
print("Both patched sources match.")
with (base/"data/june.csv").open(newline="") as f:
    rows=list(csv.DictReader(f))
    assert len(rows)==2
    for row in rows:
        pct=100*(1-1/float(row["magnitude"]))
        assert abs(float(row["removed_pct"])-pct)<1e-7
        print(f'{row["design"]}: {pct:.2f}% less floorplan repair time, {row["num_cores"]} cores')
context=json.loads((base/"data/context.json").read_bytes())
print("Longer intervals:",context["m4_abba"],context["c4_route"],context["status"])
