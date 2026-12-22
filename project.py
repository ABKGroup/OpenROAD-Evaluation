"""Rebuild the analysis tables from the pinned public OpenROAD study repositories."""

import argparse
import csv
import hashlib
import json
from decimal import Decimal
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def select(row, fields):
    return {k: row[k] for k in fields.split()}


def project(repos, dest):
    registry = json.loads((ROOT / "studies.json").read_text(encoding="utf-8"))
    paths = {k: repos / v["repository"] for k, v in registry.items()}
    dest.mkdir(exist_ok=True, parents=True)
    inputs = []

    def source(tag, filename):
        path = paths[tag] / filename
        inputs.append(dict(study=tag, revision=registry[tag]["revision"], file=filename,
                           sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        return read_csv(path)

    peaks, transfers, guards, margins, edits = [], [], [], [], []
    for tag in sorted(paths):
        if not tag.startswith(("O-", "G-")):
            continue
        for r in source(tag, "data/june.csv"):
            peaks.append(select(r, "id line design threads status included removed_pct"))
        if tag == "O-RSZ":
            for r in source(tag, "data/repair.csv"):
                margins.append(select(r, "id case would_skip same_def"))
            continue
        for r in source(tag, "data/transfer.csv"):
            transfers.append(select(r, "id case variant clock role n_A n_B min_A max_A min_B max_B same"))
        if tag.startswith("G-"):
            for r in source(tag, "data/deltas.csv"):
                guards.append(select(r, "id case branch drc power_mw_pct area_um2_pct"))
        if tag == "G-SKEW":
            for r in source(tag, "data/actions.csv"):
                edits.append(dict(id=tag, case=r["case"], policy="buffer", applied=r["buffers"]))
        if tag == "G-GP":
            for r in source(tag, "data/guarded.csv"):
                edits.append(select(r, "id case policy applied"))

    # Use one record per execution. Pairs sharing a control point to the same two repeats.
    pairs = [select(r, "section experiment control treatment") for r in source("stack", "data/pairs.csv")
             if r["kind"] == "vs_base" and r["screen"] == "1"]
    wanted = {(r["section"], r["experiment"], r[k]) for r in pairs for k in ("control", "treatment")}
    clocks = {r["log_sha256"]: r for r in source("stack", "data/clock_sources.csv")}
    runs = []
    for r in source("stack", "data/runs.csv"):
        key = r["section"], r["experiment"], r["variant"]
        if key not in wanted:
            continue
        c = clocks[r["log_sha256"]]
        if c["metadata_fields"] != "11" or r["status"] != "complete" or c["metadata_sha256"] != r["metadata_sha256"]:
            raise ValueError(key)
        scale = {"1ns": 1000, "1ps": 1}[c["slack_unit"]]
        runs.append(dict(
            **select(r, "section experiment variant ordinal tech design threads log_sha256 wall_s cpu_s prefix_s"),
            eleven_s=c["meta_s"], drt_s=r["5_2_route"], bridge_dirty=c["bridge_dirty"],
            setup_ps=scale * Decimal(r["finish__timing__setup__ws"]),
            hold_ps=scale * Decimal(r["finish__timing__hold__ws"]),
            drc=r["detailedroute__route__drc_errors"], area=r["finish__design__instance__area"],
            power=r["finish__power__total"],
            **{k: r["finish__timing__drv__max_" + k] for k in ("cap", "slew", "fanout")}))
    labels = [select(r, "experiment treatment june_screen") for r in source("stack", "results/clock_effects.csv")]
    for stem, rows in (("initial", peaks), ("transfer", transfers), ("quality", guards), ("skip", margins),
                       ("actions", edits), ("contrasts", pairs), ("runs", runs), ("legacy", labels),
                       ("inputs", inputs)):
        write_csv(dest / (stem + ".csv"), rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("repositories", type=Path, help="directory containing the 12 source repositories at their pins")
    cli.add_argument("destination", type=Path, help="new directory for the reconstructed tables")
    cli.add_argument("--clone", action="store_true", help="populate a new repository directory from GitHub")
    args = cli.parse_args()
    if args.destination.exists():
        cli.error("use a new output directory")
    if args.clone:
        args.repositories.mkdir(exist_ok=False, parents=True)
        studies = json.loads((ROOT / "studies.json").read_text(encoding="utf-8"))
        for tag, rec in studies.items():
            if tag.startswith(("G-", "O-")) or tag == "stack":
                repo = args.repositories / rec["repository"]
                subprocess.run(["git", "clone", "--no-checkout", rec["url"] + ".git", str(repo)], check=True)
                subprocess.run(["git", "-C", str(repo), "checkout", "--detach", rec["revision"]], check=True)
    project(args.repositories, args.destination)
    for f in (ROOT / "data").glob("*.csv"):
        if f.name != "papers.csv" and f.read_bytes() != (args.destination / f.name).read_bytes():
            raise SystemExit("Table differs: " + f.name)
    print("All software experiment tables reproduced from the source repositories.")


if __name__ == "__main__":
    main()
