#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
from pathlib import Path
from typing import Any


SCHEMA = "gpu-boyd.grt.dual-certificate-summary.v1"
DUAL_EPS = 1.0e-12
OVERFLOW_EPS = 1.0e-9
CSV_FIELDS = (
    "label",
    "summary_path",
    "edge_csv_path",
    "gcell_csv_path",
    "n_vars",
    "n_rows",
    "nnz",
    "route_cost",
    "total_usage",
    "total_overflow",
    "max_overflow",
    "max_utilization",
    "fractional_route_variables",
    "dual_prices_available",
    "positive_dual_price_edges",
    "max_dual_price",
    "certificate_type",
    "status",
)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _as_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_int(value: Any) -> int | None:
    if value in (None, ""):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        as_float = _as_float(value)
        return None if as_float is None else int(as_float)


def _fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    numeric = _as_float(value)
    if numeric is None:
        return str(value)
    if digits == 0:
        return str(int(round(numeric)))
    return f"{numeric:.{digits}g}"


def _summary_label(path: Path) -> str:
    suffix = ".summary.json"
    name = path.name
    if name.endswith(suffix):
        return name[: -len(suffix)]
    return path.stem


def _sidecar_path(summary_path: Path, kind: str) -> Path:
    suffix = ".summary.json"
    if summary_path.name.endswith(suffix):
        return summary_path.with_name(summary_path.name[: -len(suffix)] + f".{kind}.csv")
    return summary_path.with_suffix(f".{kind}.csv")


def _load_top_csv_rows(path: Path, price_field: str, limit: int) -> list[dict[str, Any]]:
    if limit <= 0 or not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            price = _as_float(row.get(price_field))
            if price is None or price <= DUAL_EPS:
                continue
            rows.append(row)
    rows.sort(
        key=lambda row: (
            -float(_as_float(row.get(price_field)) or 0.0),
            _as_int(row.get("edge_id")) or 0,
            _as_int(row.get("x")) or 0,
            _as_int(row.get("y")) or 0,
        )
    )
    return rows[:limit]


def _edge_record(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "edge_id": _as_int(row.get("edge_id")),
        "direction": row.get("direction"),
        "x": _as_int(row.get("x")),
        "y": _as_int(row.get("y")),
        "capacity": _as_float(row.get("capacity")),
        "usage": _as_float(row.get("usage")),
        "overflow": _as_float(row.get("overflow")),
        "utilization": _as_float(row.get("utilization")),
        "dual_price": _as_float(row.get("dual_price")),
    }


def _gcell_record(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "x": _as_int(row.get("x")),
        "y": _as_int(row.get("y")),
        "incident_edges": _as_int(row.get("incident_edges")),
        "usage_sum": _as_float(row.get("usage_sum")),
        "overflow_sum": _as_float(row.get("overflow_sum")),
        "dual_price_sum": _as_float(row.get("dual_price_sum")),
        "dual_price_max": _as_float(row.get("dual_price_max")),
    }


def _certificate_status(
    *,
    dual_prices_available: bool,
    positive_dual_price_edges: int,
    total_overflow: float,
    label: str,
) -> tuple[str, str]:
    if not dual_prices_available:
        return "none", "dual_prices_unavailable"
    if positive_dual_price_edges <= 0:
        return "none", "no_positive_dual_prices"
    if total_overflow > OVERFLOW_EPS or "tight" in label:
        return "diagnostic_overflow", "positive_dual_diagnostic"
    return "real_zero_overflow", "positive_dual_certificate"


def summarize_row(label: str, summary_path: Path, *, top_count: int) -> dict[str, Any]:
    summary = _load_json(summary_path)
    problem = summary.get("problem") or {}
    edge_csv = _sidecar_path(summary_path, "edges")
    gcell_csv = _sidecar_path(summary_path, "gcells")
    total_overflow = float(summary.get("total_overflow") or 0.0)
    positive_edges = int(summary.get("positive_dual_price_edges") or 0)
    dual_available = bool(summary.get("dual_prices_available"))
    certificate_type, status = _certificate_status(
        dual_prices_available=dual_available,
        positive_dual_price_edges=positive_edges,
        total_overflow=total_overflow,
        label=label,
    )
    top_edges = [_edge_record(row) for row in _load_top_csv_rows(edge_csv, "dual_price", top_count)]
    top_gcells = [_gcell_record(row) for row in _load_top_csv_rows(gcell_csv, "dual_price_max", top_count)]
    return {
        "label": label,
        "summary_path": str(summary_path),
        "edge_csv_path": str(edge_csv) if edge_csv.exists() else None,
        "gcell_csv_path": str(gcell_csv) if gcell_csv.exists() else None,
        "n_vars": problem.get("n_vars"),
        "n_rows": problem.get("n_rows"),
        "nnz": problem.get("nnz"),
        "route_cost": summary.get("route_cost"),
        "total_usage": summary.get("total_usage"),
        "total_overflow": summary.get("total_overflow"),
        "max_overflow": summary.get("max_overflow"),
        "max_utilization": summary.get("max_utilization"),
        "fractional_route_variables": summary.get("fractional_route_variables"),
        "dual_prices_available": dual_available,
        "positive_dual_price_edges": positive_edges,
        "max_dual_price": summary.get("max_dual_price"),
        "certificate_type": certificate_type,
        "status": status,
        "top_positive_dual_edges": top_edges,
        "top_positive_dual_gcells": top_gcells,
    }


def _rollup(rows: list[dict[str, Any]]) -> dict[str, Any]:
    positive = [row for row in rows if int(row.get("positive_dual_price_edges") or 0) > 0]
    real = [row for row in rows if row.get("certificate_type") == "real_zero_overflow"]
    diagnostic = [row for row in rows if row.get("certificate_type") == "diagnostic_overflow"]
    max_row = max(rows, key=lambda row: float(row.get("max_dual_price") or 0.0), default=None)
    real_max_row = max(real, key=lambda row: float(row.get("max_dual_price") or 0.0), default=None)
    return {
        "row_count": len(rows),
        "dual_prices_available_rows": sum(1 for row in rows if row.get("dual_prices_available")),
        "positive_dual_rows": len(positive),
        "real_zero_overflow_positive_dual_rows": len(real),
        "diagnostic_positive_dual_rows": len(diagnostic),
        "total_positive_dual_price_edges": sum(int(row.get("positive_dual_price_edges") or 0) for row in rows),
        "max_dual_price": None if max_row is None else max_row.get("max_dual_price"),
        "max_dual_price_label": None if max_row is None else max_row.get("label"),
        "max_real_zero_overflow_dual_price": None if real_max_row is None else real_max_row.get("max_dual_price"),
        "max_real_zero_overflow_dual_price_label": None if real_max_row is None else real_max_row.get("label"),
        "real_zero_overflow_positive_dual_labels": [row["label"] for row in real],
        "diagnostic_positive_dual_labels": [row["label"] for row in diagnostic],
    }


def build_summary(
    rows: list[tuple[str, Path]],
    *,
    generated_at: str | None = None,
    top_count: int = 5,
) -> dict[str, Any]:
    row_summaries = [summarize_row(label, path, top_count=top_count) for label, path in rows]
    return {
        "schema": SCHEMA,
        "generated_at": generated_at or dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        "inputs": {
            "top_count": top_count,
            "dual_eps": DUAL_EPS,
            "overflow_eps": OVERFLOW_EPS,
        },
        "rollup": _rollup(row_summaries),
        "rows": row_summaries,
    }


def write_csv(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in payload.get("rows", []):
            writer.writerow({field: row.get(field) for field in CSV_FIELDS})


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    rollup = payload.get("rollup") or {}
    lines = [
        "# M2 GRT Dual Certificate Summary",
        "",
        f"Generated: `{payload.get('generated_at')}`",
        "",
        "## Rollup",
        "",
        "| Rows | Duals Available | Positive Rows | Real Zero-Overflow Positive Rows | Diagnostic Positive Rows | Max Real Dual |",
        "|---:|---:|---:|---:|---:|---|",
        "| "
        + " | ".join(
            [
                str(rollup.get("row_count")),
                str(rollup.get("dual_prices_available_rows")),
                str(rollup.get("positive_dual_rows")),
                str(rollup.get("real_zero_overflow_positive_dual_rows")),
                str(rollup.get("diagnostic_positive_dual_rows")),
                f"`{rollup.get('max_real_zero_overflow_dual_price_label')}` / {_fmt(rollup.get('max_real_zero_overflow_dual_price'))}",
            ]
        )
        + " |",
        "",
        "## Rows",
        "",
        "| Label | Vars / Rows / NNZ | Overflow | Max Util | Positive Dual Edges | Max Dual | Certificate |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in payload.get("rows", []):
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{row.get('label')}`",
                    f"{_fmt(row.get('n_vars'), 0)} / {_fmt(row.get('n_rows'), 0)} / {_fmt(row.get('nnz'), 0)}",
                    _fmt(row.get("total_overflow")),
                    _fmt(row.get("max_utilization")),
                    str(row.get("positive_dual_price_edges")),
                    _fmt(row.get("max_dual_price")),
                    str(row.get("status")),
                ]
            )
            + " |"
        )
    lines.extend(["", "## Hot Edges"])
    for row in payload.get("rows", []):
        hot_edges = row.get("top_positive_dual_edges") or []
        if not hot_edges:
            continue
        lines.extend(
            [
                "",
                f"### `{row.get('label')}`",
                "",
                "| Edge | Dir | X | Y | Util | Overflow | Dual Price |",
                "|---:|---|---:|---:|---:|---:|---:|",
            ]
        )
        for edge in hot_edges:
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(edge.get("edge_id")),
                        str(edge.get("direction")),
                        str(edge.get("x")),
                        str(edge.get("y")),
                        _fmt(edge.get("utilization")),
                        _fmt(edge.get("overflow")),
                        _fmt(edge.get("dual_price")),
                    ]
                )
                + " |"
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_row(value: str) -> tuple[str, Path]:
    if "=" not in value:
        path = Path(value)
        return _summary_label(path), path
    label, path = value.split("=", 1)
    return label.strip(), Path(path)


def _resolve_rows(root: Path, row_values: list[str] | None, glob_values: list[str] | None) -> list[tuple[str, Path]]:
    seen: set[Path] = set()
    rows: list[tuple[str, Path]] = []
    for pattern in glob_values or []:
        for path in sorted(root.glob(pattern)):
            if not path.is_file():
                continue
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            rows.append((_summary_label(path), path))
    for raw in row_values or []:
        label, path = _parse_row(raw)
        resolved_path = path if path.is_absolute() else root / path
        resolved = resolved_path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        rows.append((label, resolved_path))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Aggregate M2 GRT dual/heatmap analyzer summaries.")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--summary-glob",
        action="append",
        default=["benchmarks/m2-grt-analysis/*.summary.json"],
        help="Glob, relative to --root, for analyzer summary JSON files.",
    )
    parser.add_argument("--row", action="append", help="Optional LABEL=path analyzer summary row.")
    parser.add_argument("--top-count", type=int, default=5)
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--csv-out", type=Path)
    parser.add_argument("--md-out", type=Path)
    args = parser.parse_args(argv)

    rows = _resolve_rows(args.root, args.row, args.summary_glob)
    if not rows:
        raise SystemExit("no GRT analyzer summary rows found")
    payload = build_summary(rows, top_count=args.top_count)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.csv_out is not None:
        write_csv(args.csv_out, payload)
    if args.md_out is not None:
        write_markdown(args.md_out, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
