#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import time
from pathlib import Path
from typing import Any

from orfs.apply_rsz import _load_design, candidate_source_context, load_candidates


SCHEMA = "gpu-boyd.rsz.source-context.v1"


def _env_path(name: str) -> Path | None:
    value = os.environ.get(name)
    return None if value in (None, "") else Path(value)


def _flow_path(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    results_dir = os.environ.get("RESULTS_DIR")
    if results_dir:
        return Path(results_dir) / candidate
    return candidate


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract source-ODB route context for RSZ recover-power candidates without applying swaps."
    )
    parser.add_argument("--candidates", type=Path, default=_env_path("GPU_BOYD_RSZ_CANDIDATES"))
    parser.add_argument("--odb", type=Path, default=Path(os.environ.get("GPU_BOYD_RSZ_SOURCE_ODB", "4_cts.odb")))
    parser.add_argument("--sdc", type=Path, default=Path(os.environ.get("GPU_BOYD_RSZ_SOURCE_SDC", "4_cts.sdc")))
    parser.add_argument("--out", type=Path, default=_env_path("GPU_BOYD_RSZ_CONTEXT_OUT"))
    parser.add_argument(
        "--parasitics",
        choices=["none", "placement", "global_routing"],
        default=os.environ.get("GPU_BOYD_RSZ_PARASITICS", "none"),
    )
    parser.add_argument(
        "--propagated-clocks",
        action=argparse.BooleanOptionalAction,
        default=os.environ.get("GPU_BOYD_RSZ_PROPAGATED_CLOCKS", "1") not in {"0", "false", "False"},
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.candidates is None:
        raise SystemExit("--candidates or GPU_BOYD_RSZ_CANDIDATES is required")
    if args.out is None:
        raise SystemExit("--out or GPU_BOYD_RSZ_CONTEXT_OUT is required")

    import openroad

    start = time.perf_counter()
    source_odb = _flow_path(args.odb)
    source_sdc = _flow_path(args.sdc)
    candidate_payload, candidates = load_candidates(args.candidates)
    design = _load_design(
        openroad,
        odb=source_odb,
        sdc=source_sdc,
        parasitics=args.parasitics,
        propagated_clocks=args.propagated_clocks,
    )
    block = design.getBlock()
    if block is None:
        raise RuntimeError(f"No block found after reading {source_odb}")

    rows: list[dict[str, Any]] = []
    for candidate in candidates:
        rows.append(
            {
                "index": candidate.index,
                "instance": candidate.instance,
                "current_cell": candidate.current_cell,
                "candidate_cell": candidate.candidate_cell,
                "source_context": candidate_source_context(block, candidate),
            }
        )

    found_count = sum(1 for row in rows if row["source_context"].get("found") is True)
    boundary_free_count = sum(
        1 for row in rows if row["source_context"].get("output_net_bterm_count_max") == 0
    )
    payload = {
        "schema": SCHEMA,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "elapsed_seconds": time.perf_counter() - start,
        "candidate_summary": str(args.candidates.resolve()),
        "source_odb": str(source_odb.resolve()),
        "source_sdc": str(source_sdc.resolve()),
        "parasitics": args.parasitics,
        "propagated_clocks": args.propagated_clocks,
        "candidate_source": candidate_payload.get("source_operating_points", {}),
        "candidate_count": len(candidates),
        "context_count": len(rows),
        "context_found_count": found_count,
        "boundary_free_output_net_count": boundary_free_count,
        "rows": rows,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
