"""Make an EDA-only *review* subset without changing source records or splits."""
import collections
import hashlib
import json
import subprocess
import sys
from pathlib import Path

DOMAINS = set("eda asic_flow fpga_flow hdl formal simulation pcb spice".split())


def project(source, out, expected_rows=None):
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    counts = {}
    for split in ("test", "validation", "train"):
        count = collections.Counter()
        checksum = hashlib.sha256()
        target = out / (split+".jsonl.zst")
        with subprocess.Popen(["zstd", "-q", "-4", "-T1", "-o", target], stdin=subprocess.PIPE) as writer:
            for part in sorted(source.rglob(split+"/*.jsonl.zst")):
                if "candidate" in part.relative_to(source).parts:
                    continue
                with subprocess.Popen(["zstd", "-dcq", part], stdout=subprocess.PIPE) as reader:
                    for line in reader.stdout:
                        row = json.loads(line)
                        if row["domain"] in DOMAINS:
                            if not row["messages"] or row["quality"]["tier"] == "candidate":
                                raise ValueError(row["id"])
                            count[part.relative_to(source).parts[0]] += 1
                            checksum.update(line)
                            writer.stdin.write(line)
                    if reader.wait():
                        raise ValueError(part)
            writer.stdin.close()
            if writer.wait():
                raise ValueError(target)
        counts[split] = dict(rows=sum(count.values()), by_type=count, text_sha256=checksum.hexdigest())
        print(split, counts[split], flush=True)
    if expected_rows is not None and sum(x["rows"] for x in counts.values()) != expected_rows:
        raise ValueError("EDA subset does not reconcile with v1")
    (out/"selection.json").write_text(json.dumps(dict(domains=sorted(DOMAINS), splits=counts), indent=2)+"\n")


if __name__ == "__main__":
    project(Path(sys.argv[1]), Path(sys.argv[2]))
