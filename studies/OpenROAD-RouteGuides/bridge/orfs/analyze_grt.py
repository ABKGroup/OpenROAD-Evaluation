#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

BRIDGE_DIR = Path(__file__).resolve().parents[1]
if str(BRIDGE_DIR) not in sys.path:
    sys.path.insert(0, str(BRIDGE_DIR))

import numpy as np

from orfs.common import write_json
from solvers.canon import load_lp


def load_npz(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def finite_or_blank(value: float) -> float | str:
    return "" if not np.isfinite(value) else float(value)


def edge_incident_gcells(direction: str, x: int, y: int, nx: int, ny: int) -> list[tuple[int, int]]:
    if direction == "H":
        cells = [(x, y), (x + 1, y)]
    elif direction == "V":
        cells = [(x, y), (x, y + 1)]
    else:
        cells = [(x, y)]
    return [(gx, gy) for gx, gy in cells if 0 <= gx < nx and 0 <= gy < ny]


def solution_dual_prices(solution: dict[str, Any], n_capacity_rows: int) -> tuple[np.ndarray, np.ndarray]:
    marginals = np.asarray(solution.get("a_ub_marginals", []), dtype=float)
    if marginals.shape[0] != n_capacity_rows:
        return (
            np.full(n_capacity_rows, np.nan, dtype=float),
            np.full(n_capacity_rows, np.nan, dtype=float),
        )
    # scipy.optimize.linprog reports <= constraint marginals as objective sensitivity to b_ub.
    # For a minimization capacity row, the congestion price is the positive value of -marginal.
    return marginals, np.maximum(0.0, -marginals)


def analyze_solution(problem_path: Path, maps_path: Path, solution_path: Path) -> dict[str, Any]:
    problem = load_lp(problem_path)
    maps = load_npz(maps_path)
    solution = load_npz(solution_path)
    x = np.asarray(solution["x"], dtype=float)
    if x.shape[0] != problem.n_vars:
        raise ValueError(f"Solution length {x.shape[0]} does not match LP variable count {problem.n_vars}")

    route_vars = int(problem.metadata["route_variables"])
    slack_vars = int(problem.metadata.get("overflow_slack_variables", 0))
    capacity_edge_ids = np.asarray(maps["capacity_edge_ids"], dtype=np.int64)
    if problem.a_ub is None or problem.b_ub is None:
        raise ValueError("GRT LP must have capacity rows")
    if capacity_edge_ids.shape[0] != problem.a_ub.shape[0]:
        raise ValueError("Map capacity_edge_ids length does not match LP capacity row count")

    route_x = x[:route_vars]
    slacks = x[route_vars : route_vars + slack_vars] if slack_vars else np.asarray([], dtype=float)
    route_matrix = problem.a_ub[:, :route_vars]
    usage_by_row = np.asarray(route_matrix @ route_x, dtype=float).reshape(-1)
    overflow_by_row = np.maximum(0.0, usage_by_row - problem.b_ub)
    raw_duals, prices = solution_dual_prices(solution, problem.a_ub.shape[0])

    edge_capacity = np.asarray(maps["edge_capacity"], dtype=float)
    edge_direction = np.asarray(maps["edge_direction"]).astype(str)
    edge_x = np.asarray(maps["edge_x"], dtype=np.int64)
    edge_y = np.asarray(maps["edge_y"], dtype=np.int64)
    edge_length = np.asarray(maps["edge_length_microns"], dtype=float)
    nx = int(np.asarray(maps["x_grid"]).shape[0])
    ny = int(np.asarray(maps["y_grid"]).shape[0])

    used_edge_to_row = {int(edge_id): idx for idx, edge_id in enumerate(capacity_edge_ids)}
    records: list[dict[str, Any]] = []
    gcell_acc: dict[tuple[int, int], dict[str, float]] = {
        (gx, gy): {
            "incident_edges": 0.0,
            "usage_sum": 0.0,
            "overflow_sum": 0.0,
            "dual_price_sum": 0.0,
            "dual_price_max": 0.0,
        }
        for gy in range(ny)
        for gx in range(nx)
    }

    for edge_id in range(edge_capacity.shape[0]):
        row_idx = used_edge_to_row.get(edge_id)
        if row_idx is None:
            usage = 0.0
            overflow = 0.0
            slack = 0.0
            raw_dual = np.nan
            dual_price = np.nan
        else:
            usage = float(usage_by_row[row_idx])
            overflow = float(overflow_by_row[row_idx])
            slack = float(slacks[row_idx]) if slack_vars else 0.0
            raw_dual = float(raw_duals[row_idx])
            dual_price = float(prices[row_idx])
        capacity = float(edge_capacity[edge_id])
        utilization = 0.0 if capacity == 0.0 else usage / capacity
        direction = str(edge_direction[edge_id])
        gx = int(edge_x[edge_id])
        gy = int(edge_y[edge_id])
        records.append(
            {
                "edge_id": edge_id,
                "direction": direction,
                "x": gx,
                "y": gy,
                "capacity": capacity,
                "usage": usage,
                "overflow": overflow,
                "slack": slack,
                "utilization": utilization,
                "length_microns": float(edge_length[edge_id]),
                "dual_raw_marginal": finite_or_blank(raw_dual),
                "dual_price": finite_or_blank(dual_price),
                "used_by_lp": row_idx is not None,
            }
        )
        for cell in edge_incident_gcells(direction, gx, gy, nx, ny):
            acc = gcell_acc[cell]
            acc["incident_edges"] += 1.0
            acc["usage_sum"] += usage
            acc["overflow_sum"] += overflow
            if np.isfinite(dual_price):
                acc["dual_price_sum"] += dual_price
                acc["dual_price_max"] = max(acc["dual_price_max"], dual_price)

    gcell_records = [
        {
            "x": gx,
            "y": gy,
            "incident_edges": int(acc["incident_edges"]),
            "usage_sum": acc["usage_sum"],
            "overflow_sum": acc["overflow_sum"],
            "dual_price_sum": acc["dual_price_sum"],
            "dual_price_max": acc["dual_price_max"],
        }
        for (gx, gy), acc in sorted(gcell_acc.items(), key=lambda item: (item[0][1], item[0][0]))
    ]

    route_cost = float(problem.c[:route_vars] @ route_x)
    slack_cost = float(problem.c[route_vars : route_vars + slack_vars] @ slacks) if slack_vars else 0.0
    finite_prices = prices[np.isfinite(prices)]
    summary = {
        "problem": problem.summary(),
        "solution": {
            "path": str(solution_path),
            "backend": str(solution["backend"]),
            "status": str(solution["status"]),
            "success": bool(solution["success"]),
            "objective": float(solution["objective"]),
        },
        "route_cost": route_cost,
        "slack_cost": slack_cost,
        "capacity_rows": int(problem.a_ub.shape[0]),
        "used_edges": int(capacity_edge_ids.shape[0]),
        "total_usage": float(usage_by_row.sum()),
        "total_overflow": float(overflow_by_row.sum()),
        "max_overflow": float(overflow_by_row.max()) if overflow_by_row.size else 0.0,
        "max_utilization": float(max(record["utilization"] for record in records)) if records else 0.0,
        "fractional_route_variables": int(((route_x > 1e-6) & (route_x < 1.0 - 1e-6)).sum()),
        "dual_prices_available": bool(finite_prices.size),
        "positive_dual_price_edges": int((finite_prices > 1e-12).sum()) if finite_prices.size else 0,
        "max_dual_price": float(finite_prices.max()) if finite_prices.size else None,
    }
    return {"summary": summary, "edges": records, "gcells": gcell_records}


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze an M2 GRT LP solution into edge/gcell heatmaps.")
    parser.add_argument("--problem", required=True, type=Path, help="Input GRT LP .npz artifact")
    parser.add_argument("--maps", required=True, type=Path, help="Input GRT maps .npz artifact")
    parser.add_argument("--solution", required=True, type=Path, help="Input LP solution .npz artifact")
    parser.add_argument("--edge-csv", required=True, type=Path, help="Output per-edge CSV")
    parser.add_argument("--gcell-csv", required=True, type=Path, help="Output per-gcell CSV")
    parser.add_argument("--summary", required=True, type=Path, help="Output summary JSON")
    args = parser.parse_args()

    result = analyze_solution(args.problem, args.maps, args.solution)
    write_csv(args.edge_csv, result["edges"])
    write_csv(args.gcell_csv, result["gcells"])
    write_json(args.summary, result["summary"])
    print(json.dumps(result["summary"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
