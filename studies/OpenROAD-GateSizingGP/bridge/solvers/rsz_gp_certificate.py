from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from solvers.canon import load_conic
from solvers.conic import solve_conic, write_solution_npz
from solvers.lp import environment_manifest
from solvers.rsz_gp import summarize_dual_certificate


def _load_solution(path: Path) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata_json"])) if "metadata_json" in data else {}
        success = bool(np.asarray(data["success"]).item())
        if not success:
            raise ValueError(f"Solution {path} is not successful")
        x = np.asarray(data["x"], dtype=float)
        dual = np.asarray(data["dual"], dtype=float) if "dual" in data and data["dual"].size else None
        return x, dual, metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Summarize RSZ local-GP timing dual certificates.")
    parser.add_argument("--problem", required=True, type=Path, help="Input RSZ local-GP conic .npz artifact")
    parser.add_argument("--out", required=True, type=Path, help="Output JSON certificate report")
    parser.add_argument("--solution", type=Path, help="Optional conic solution .npz containing x and dual")
    parser.add_argument(
        "--backend",
        default="clarabel",
        help="Backend used when --solution is not provided; currently Clarabel is expected to expose duals.",
    )
    parser.add_argument("--tol", type=float, default=1.0e-8)
    parser.add_argument("--top-count", type=int, default=25)
    parser.add_argument("--solution-out", type=Path, help="Optional solution artifact to write when solving")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    problem = load_conic(args.problem)
    solve_record: dict[str, Any] | None = None
    solution_metadata: dict[str, Any] | None = None
    if args.solution is not None:
        x, dual, solution_metadata = _load_solution(args.solution)
    else:
        result = solve_conic(problem, args.backend, args.tol)
        solve_record = result.to_jsonable(include_solution=False)
        if not result.success or result.x is None:
            raise SystemExit(f"{args.backend} solve failed: {result.status} {result.message}")
        if result.dual is None:
            raise SystemExit(f"{args.backend} did not return a conic dual vector")
        if args.solution_out is not None:
            write_solution_npz(args.solution_out, problem, result, args.tol)
        x = result.x
        dual = result.dual

    if dual is None:
        raise SystemExit("solution does not contain a conic dual vector")

    payload = {
        "problem": problem.summary(),
        "environment": environment_manifest(),
        "source_problem": str(args.problem),
        "source_solution": None if args.solution is None else str(args.solution),
        "written_solution": None if args.solution_out is None else str(args.solution_out),
        "tol": args.tol,
        "solve": solve_record,
        "solution_metadata": solution_metadata,
        "certificate": summarize_dual_certificate(problem, x, dual, top_count=args.top_count),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(str(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
