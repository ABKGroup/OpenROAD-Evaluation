#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import datetime as dt
import json
from pathlib import Path
import sys
import time
from typing import Any

BRIDGE_DIR = Path(__file__).resolve().parents[1]
if str(BRIDGE_DIR) not in sys.path:
    sys.path.insert(0, str(BRIDGE_DIR))

from orfs.common import load_design_from_odb, openroad_shas, write_json
from orfs.extract_ppl import (
    IGNORED_NET_TYPES,
    _bterm_layer,
    _bterm_point,
    _safe_call,
    _safe_iter,
    infer_edge,
    rect_from_odb,
)


SCHEMA = "gpu-boyd.m5.ppl-scale-summary.v1"


@dataclass(frozen=True)
class PinSketch:
    name: str
    layer: str
    edge: str
    mirrored_pin: str | None = None


def estimate_assignment_counts(pins: list[PinSketch]) -> dict[str, Any]:
    pin_count = len(pins)
    by_edge = Counter(pin.edge for pin in pins)
    by_layer = Counter(pin.layer for pin in pins)
    by_edge_layer = Counter((pin.edge, pin.layer) for pin in pins)
    mirror_pairs = _mirror_pair_count(pins)
    return {
        "pin_count": pin_count,
        "slot_count": pin_count,
        "full_all_slots": {
            "variables": pin_count * pin_count,
            "rows_without_mirror": pin_count * 2,
            "mirror_pair_count": mirror_pairs,
            "estimated_mirror_rows_upper_bound": mirror_pairs * pin_count,
        },
        "same_edge_only": {
            "variables": sum(count * count for count in by_edge.values()),
            "buckets": dict(sorted(by_edge.items())),
        },
        "same_layer_only": {
            "variables": sum(count * count for count in by_layer.values()),
            "buckets": dict(sorted(by_layer.items())),
        },
        "same_edge_and_layer": {
            "variables": sum(count * count for count in by_edge_layer.values()),
            "buckets": {
                f"{edge}/{layer}": count
                for (edge, layer), count in sorted(by_edge_layer.items())
            },
        },
        "risk": classify_full_extract_risk(pin_count * pin_count),
    }


def classify_full_extract_risk(variable_count: int) -> str:
    if variable_count <= 100_000:
        return "small_full_extract_ok"
    if variable_count <= 1_000_000:
        return "medium_full_extract_ok"
    if variable_count <= 5_000_000:
        return "large_use_timeout_or_pruning"
    return "prune_before_full_extract"


def analyze_odb(odb_path: Path, *, label: str) -> dict[str, Any]:
    start = time.perf_counter()
    design = load_design_from_odb(odb_path)
    block = design.getBlock()
    if block is None:
        raise RuntimeError(f"No block in ODB {odb_path}")
    die = rect_from_odb(block.getDieArea())
    pins: list[PinSketch] = []
    skipped = Counter()
    for bterm in sorted(_safe_iter(block.getBTerms()), key=lambda item: str(item.getName())):
        sig_type = str(_safe_call(bterm, "getSigType") or "")
        if sig_type.upper() in IGNORED_NET_TYPES:
            skipped["power_ground"] += 1
            continue
        point = _bterm_point(bterm)
        if point is None:
            skipped["missing_point"] += 1
            continue
        layer = _bterm_layer(bterm) or "unknown"
        mirrored = None
        if bool(_safe_call(bterm, "hasMirroredBTerm")):
            mirrored_bterm = _safe_call(bterm, "getMirroredBTerm")
            mirrored_name = _safe_call(mirrored_bterm, "getName")
            mirrored = str(mirrored_name) if mirrored_name is not None else None
        pins.append(
            PinSketch(
                name=str(bterm.getName()),
                layer=layer,
                edge=infer_edge(point, die),
                mirrored_pin=mirrored,
            )
        )
    estimate = estimate_assignment_counts(pins)
    return {
        "label": label,
        "odb": str(odb_path),
        "pin_sketch_schema": "placed signal BTerms with point/layer/edge only; no net-cost extraction",
        "elapsed_seconds": time.perf_counter() - start,
        "skipped_bterms": dict(sorted(skipped.items())),
        "estimate": estimate,
        "sample_pins": [pin.__dict__ for pin in pins[:20]],
    }


def build_summary(cases: list[tuple[str, Path]]) -> dict[str, Any]:
    rows = [analyze_odb(path, label=label) for label, path in cases]
    return {
        "schema": SCHEMA,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace(
            "+00:00", "Z"
        ),
        "shas": openroad_shas(),
        "rows": rows,
        "notes": [
            "This preflight estimates M5 PPL current-slot assignment size before building the full cost matrix.",
            "It intentionally avoids net fixed-point traversal and does not claim a speedup.",
        ],
    }


def write_markdown(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# M5 PPL Scale Preflight",
        "",
        f"- Schema: `{summary['schema']}`",
        "",
        "| Case | Pins | All-slots vars | Same-edge vars | Same edge/layer vars | Risk | Scan time |",
        "|---|---:|---:|---:|---:|---|---:|",
    ]
    for row in summary["rows"]:
        estimate = row["estimate"]
        lines.append(
            f"| `{row['label']}` | {estimate['pin_count']} | "
            f"{estimate['full_all_slots']['variables']} | "
            f"{estimate['same_edge_only']['variables']} | "
            f"{estimate['same_edge_and_layer']['variables']} | "
            f"`{estimate['risk']}` | {_fmt(row.get('elapsed_seconds'), suffix='s')} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "The current M5 PPL extractor uses every placed IO pin as every candidate slot unless a "
            "policy such as same-edge filtering is requested. Large IO-count designs should run this "
            "preflight before constructing the full cost payload.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def _mirror_pair_count(pins: list[PinSketch]) -> int:
    names = {pin.name for pin in pins}
    seen: set[tuple[str, str]] = set()
    for pin in pins:
        if pin.mirrored_pin is None or pin.mirrored_pin not in names:
            continue
        seen.add(tuple(sorted((pin.name, pin.mirrored_pin))))
    return len(seen)


def _fmt(value: Any, *, suffix: str = "") -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.6g}{suffix}"
    return f"{value}{suffix}"


def parse_case(text: str) -> tuple[str, Path]:
    if "=" not in text:
        path = Path(text)
        return path.stem, path
    label, raw_path = text.split("=", 1)
    return label, Path(raw_path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Estimate M5 PPL assignment LP scale from placed IO ODBs.")
    parser.add_argument("--case", action="append", required=True, help="LABEL=ODB path. May be repeated.")
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--md-out", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = build_summary([parse_case(value) for value in args.case])
    write_json(args.json_out, summary)
    write_markdown(args.md_out, summary)
    print(
        json.dumps(
            {
                "rows": len(summary["rows"]),
                "max_all_slots_variables": max(
                    row["estimate"]["full_all_slots"]["variables"] for row in summary["rows"]
                ),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
