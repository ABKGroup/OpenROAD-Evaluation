"""Check the included measurements and rebuild the evaluation inputs offline."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def run(folder, *args):
    command = [sys.executable, "-B", *args]
    result = subprocess.run(command, cwd=folder, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=180)
    if result.returncode:
        raise SystemExit(f"{folder.name} {args}:\n{result.stdout}")
    return result.stdout.strip()


def main():
    if not __debug__:
        raise SystemExit("Assertions must be enabled.")
    registry = json.loads((ROOT / "studies.json").read_text(encoding="utf-8"))
    by_topic = sorted(registry.values(), key=lambda s: (s["topic"], s["directory"]))
    if len(set(r["directory"] for r in by_topic)) != 16:
        raise SystemExit("Expected 16 distinct study directories.")
    for rec in by_topic:
        folder = ROOT / "studies" / rec["directory"]
        if folder.resolve().parent != ROOT / "studies":
            raise SystemExit("Invalid directory in registry.")
        run(folder, "verify.py")
        print(f'{rec["topic"]}  {folder.name}: calculations passed', flush=True)
    print(run(ROOT, "-m", "unittest", "-q"))
    with tempfile.TemporaryDirectory() as tmp:
        print(run(ROOT, "project.py", str(Path(tmp) / "rebuilt")))


if __name__ == "__main__":
    main()
