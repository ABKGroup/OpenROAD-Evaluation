from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib
import json
import math
import os
from pathlib import Path
import platform
import site
import subprocess
import sys
import time
from typing import Any, Callable
import warnings

import numpy as np
from scipy.optimize import linprog
from scipy import sparse

from solvers.canon import LPProblem, load_lp, make_transport_lp


SCHEMA_LP_SOLUTION_V1 = "gpu-boyd.lp.solution.v1"


@dataclass
class LPSolveResult:
    backend: str
    status: str
    success: bool
    objective: float | None
    x: np.ndarray | None
    setup_seconds: float
    solve_seconds: float
    total_seconds: float
    iterations: int | None = None
    message: str = ""
    metadata: dict[str, Any] | None = None
    a_ub_marginals: np.ndarray | None = None
    a_eq_marginals: np.ndarray | None = None
    lower_marginals: np.ndarray | None = None
    upper_marginals: np.ndarray | None = None

    def to_jsonable(self, include_solution: bool = False) -> dict[str, Any]:
        data = {
            "backend": self.backend,
            "status": self.status,
            "success": self.success,
            "objective": self.objective,
            "setup_seconds": self.setup_seconds,
            "solve_seconds": self.solve_seconds,
            "total_seconds": self.total_seconds,
            "iterations": self.iterations,
            "message": self.message,
            "metadata": self.metadata or {},
            "dual_available": {
                "a_ub_marginals": self.a_ub_marginals is not None,
                "a_eq_marginals": self.a_eq_marginals is not None,
                "lower_marginals": self.lower_marginals is not None,
                "upper_marginals": self.upper_marginals is not None,
            },
        }
        if include_solution and self.x is not None:
            data["x"] = self.x.tolist()
        return data


def available_version(module: str) -> str | None:
    try:
        if module == "cuopt":
            ensure_gpu_library_path()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mod = importlib.import_module(module)
    except Exception:
        return None
    return str(getattr(mod, "__version__", "unknown"))


def ensure_gpu_library_path() -> None:
    """Prepend pip-installed CUDA/cuOpt libraries before system CUDA libraries."""

    paths: list[str] = []
    for root in site.getsitepackages():
        base = Path(root)
        paths.extend(
            str(path)
            for path in [
                base / "nvidia" / "cublas" / "lib",
                base / "nvidia" / "cusolver" / "lib",
                base / "nvidia" / "cusparse" / "lib",
                base / "nvidia" / "cuda_runtime" / "lib",
                base / "nvidia" / "cudss" / "lib",
                base / "nvidia" / "cu12" / "lib",
                base / "nvidia" / "nvjitlink" / "lib",
                base / "nvidia" / "nccl" / "lib",
                base / "libcuopt" / "lib64",
                base / "libcuopt_cu12.libs",
            ]
            if path.is_dir()
        )
    paths.append("/usr/local/cuda/lib64")
    current = [p for p in os.environ.get("LD_LIBRARY_PATH", "").split(":") if p]
    merged = []
    for path in paths + current:
        if path and path not in merged:
            merged.append(path)
    os.environ["LD_LIBRARY_PATH"] = ":".join(merged)


def _bounds(problem: LPProblem) -> list[tuple[float | None, float | None]]:
    bounds = []
    for lo, hi in zip(problem.lb, problem.ub, strict=True):
        bounds.append((None if np.isneginf(lo) else float(lo), None if np.isposinf(hi) else float(hi)))
    return bounds


def _combined_constraints(problem: LPProblem) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    matrices = []
    lower = []
    upper = []
    if problem.a_eq is not None:
        matrices.append(problem.a_eq)
        assert problem.b_eq is not None
        lower.append(problem.b_eq)
        upper.append(problem.b_eq)
    if problem.a_ub is not None:
        matrices.append(problem.a_ub)
        assert problem.b_ub is not None
        lower.append(np.full(problem.a_ub.shape[0], -np.inf, dtype=float))
        upper.append(problem.b_ub)
    if not matrices:
        return sparse.csr_matrix((0, problem.n_vars), dtype=float), np.asarray([], dtype=float), np.asarray([], dtype=float)
    return sparse.vstack(matrices, format="csr"), np.concatenate(lower), np.concatenate(upper)


def solve_scipy_highs(problem: LPProblem, tol: float) -> LPSolveResult:
    start = time.perf_counter()
    options = {
        "primal_feasibility_tolerance": tol,
        "dual_feasibility_tolerance": tol,
        "ipm_optimality_tolerance": tol,
        "disp": False,
    }
    setup_done = time.perf_counter()
    res = linprog(
        problem.c,
        A_ub=problem.a_ub,
        b_ub=problem.b_ub,
        A_eq=problem.a_eq,
        b_eq=problem.b_eq,
        bounds=_bounds(problem),
        method="highs",
        options=options,
    )
    end = time.perf_counter()
    return LPSolveResult(
        backend="scipy-highs",
        status=str(res.status),
        success=bool(res.success),
        objective=None if res.fun is None else float(res.fun),
        x=None if res.x is None else np.asarray(res.x, dtype=float),
        setup_seconds=setup_done - start,
        solve_seconds=end - setup_done,
        total_seconds=end - start,
        iterations=None if getattr(res, "nit", None) is None else int(res.nit),
        message=str(res.message),
        metadata={"scipy": available_version("scipy"), "numpy": available_version("numpy")},
        a_ub_marginals=(
            None
            if problem.a_ub is None or not hasattr(res, "ineqlin")
            else np.asarray(res.ineqlin.marginals, dtype=float)
        ),
        a_eq_marginals=(
            None
            if problem.a_eq is None or not hasattr(res, "eqlin")
            else np.asarray(res.eqlin.marginals, dtype=float)
        ),
        lower_marginals=None if not hasattr(res, "lower") else np.asarray(res.lower.marginals, dtype=float),
        upper_marginals=None if not hasattr(res, "upper") else np.asarray(res.upper.marginals, dtype=float),
    )


def solve_ortools_pdlp(problem: LPProblem, tol: float) -> LPSolveResult:
    start = time.perf_counter()
    try:
        from ortools.linear_solver import pywraplp
    except Exception as exc:
        return unavailable_result("ortools-pdlp", start, exc)

    solver = pywraplp.Solver.CreateSolver("PDLP")
    if solver is None:
        return unavailable_result("ortools-pdlp", start, "pywraplp PDLP backend is not available")

    inf = solver.infinity()
    x = [
        solver.NumVar(
            -inf if np.isneginf(lo) else float(lo),
            inf if np.isposinf(hi) else float(hi),
            f"x_{idx}",
        )
        for idx, (lo, hi) in enumerate(zip(problem.lb, problem.ub, strict=True))
    ]

    def add_sparse_constraints(matrix: sparse.csr_matrix | None, rhs: np.ndarray | None, sense: str) -> None:
        if matrix is None:
            return
        csr = matrix.tocsr()
        assert rhs is not None
        for row_idx in range(csr.shape[0]):
            if sense == "eq":
                con = solver.Constraint(float(rhs[row_idx]), float(rhs[row_idx]))
            elif sense == "ub":
                con = solver.Constraint(-inf, float(rhs[row_idx]))
            else:
                raise ValueError(sense)
            for ptr in range(csr.indptr[row_idx], csr.indptr[row_idx + 1]):
                con.SetCoefficient(x[int(csr.indices[ptr])], float(csr.data[ptr]))

    add_sparse_constraints(problem.a_eq, problem.b_eq, "eq")
    add_sparse_constraints(problem.a_ub, problem.b_ub, "ub")
    objective = solver.Objective()
    for var, coef in zip(x, problem.c, strict=True):
        objective.SetCoefficient(var, float(coef))
    objective.SetMinimization()
    setup_done = time.perf_counter()
    status_code = solver.Solve()
    end = time.perf_counter()
    status_name = {
        pywraplp.Solver.OPTIMAL: "OPTIMAL",
        pywraplp.Solver.FEASIBLE: "FEASIBLE",
        pywraplp.Solver.INFEASIBLE: "INFEASIBLE",
        pywraplp.Solver.UNBOUNDED: "UNBOUNDED",
        pywraplp.Solver.ABNORMAL: "ABNORMAL",
        pywraplp.Solver.NOT_SOLVED: "NOT_SOLVED",
    }.get(status_code, str(status_code))
    success = status_code in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE)
    return LPSolveResult(
        backend="ortools-pdlp",
        status=status_name,
        success=success,
        objective=float(objective.Value()) if success else None,
        x=np.asarray([var.solution_value() for var in x], dtype=float) if success else None,
        setup_seconds=setup_done - start,
        solve_seconds=end - setup_done,
        total_seconds=end - start,
        iterations=None,
        message=f"status={status_name}; requested_tol={tol}",
        metadata={"ortools": available_version("ortools")},
    )


def solve_cuopt(problem: LPProblem, tol: float) -> LPSolveResult:
    start = time.perf_counter()
    try:
        ensure_gpu_library_path()
        from cuopt import linear_programming as cu_lp
    except Exception as exc:
        return unavailable_result("cuopt", start, exc)

    try:
        matrix, row_lower, row_upper = _combined_constraints(problem)
        csr = matrix.tocsr().astype(np.float64)
        csr.indices = csr.indices.astype(np.int32, copy=False)
        csr.indptr = csr.indptr.astype(np.int32, copy=False)
        data_model = cu_lp.DataModel()
        data_model.set_problem_name(problem.name)
        data_model.set_objective_coefficients(problem.c.astype(np.float64))
        data_model.set_csr_constraint_matrix(csr.data, csr.indices, csr.indptr)
        data_model.set_constraint_lower_bounds(row_lower.astype(np.float64))
        data_model.set_constraint_upper_bounds(row_upper.astype(np.float64))
        data_model.set_variable_lower_bounds(problem.lb.astype(np.float64))
        data_model.set_variable_upper_bounds(problem.ub.astype(np.float64))
        settings = cu_lp.SolverSettings()
        settings.set_optimality_tolerance(tol)
        settings.set_parameter("method", cu_lp.SolverMethod.PDLP)
        settings.set_parameter("log_to_console", False)
        setup_done = time.perf_counter()
        solution = cu_lp.Solve(data_model, settings)
        end = time.perf_counter()
        status = str(solution.get_termination_reason())
        error_status = str(solution.get_error_status())
        success = "Optimal" in status and "Success" in error_status
        stats = solution.get_lp_stats() if hasattr(solution, "get_lp_stats") else {}
        return LPSolveResult(
            backend="cuopt",
            status=status,
            success=success,
            objective=float(solution.get_primal_objective()) if success else None,
            x=np.asarray(solution.get_primal_solution(), dtype=float) if success else None,
            setup_seconds=setup_done - start,
            solve_seconds=end - setup_done,
            total_seconds=end - start,
            iterations=int(stats.get("nb_iterations")) if stats.get("nb_iterations") is not None else None,
            message=f"termination={status}; error={error_status}",
            metadata={
                "cuopt": available_version("cuopt"),
                "stats": stats,
                "solved_by_pdlp": str(solution.get_solved_by_pdlp()),
            },
        )
    except Exception as exc:
        return unavailable_result("cuopt", start, exc)


def solve_cupdlpx(problem: LPProblem, tol: float) -> LPSolveResult:
    start = time.perf_counter()
    try:
        ensure_gpu_library_path()
        from cupdlpx import Model, PDLP
    except Exception as exc:
        return unavailable_result("cupdlpx", start, exc)

    try:
        matrix, row_lower, row_upper = _combined_constraints(problem)
        model = Model(problem.c, matrix, row_lower, row_upper, problem.lb, problem.ub)
        model.setParam("OutputFlag", False)
        model.setParam("OptimalityTol", tol)
        model.setParam("FeasibilityTol", tol)
        setup_done = time.perf_counter()
        model.optimize()
        end = time.perf_counter()
        success = model.StatusCode == PDLP.OPTIMAL
        return LPSolveResult(
            backend="cupdlpx",
            status=str(model.Status),
            success=success,
            objective=float(model.ObjVal) if model.ObjVal is not None else None,
            x=np.asarray(model.X, dtype=float) if model.X is not None else None,
            setup_seconds=setup_done - start,
            solve_seconds=end - setup_done,
            total_seconds=end - start,
            iterations=model.IterCount,
            message=f"status_code={model.StatusCode}",
            metadata={
                "cupdlpx": available_version("cupdlpx"),
                "runtime_reported": model.Runtime,
                "rescaling_time": model.RescalingTime,
                "relative_primal_residual": model.RelPrimalResidual,
                "relative_dual_residual": model.RelDualResidual,
                "relative_gap": model.RelGap,
                "primal_infeasibility": model.PrimalInfeas,
                "dual_infeasibility": model.DualInfeas,
            },
        )
    except Exception as exc:
        return unavailable_result("cupdlpx", start, exc)


def unavailable_result(backend: str, start: float, reason: object) -> LPSolveResult:
    end = time.perf_counter()
    return LPSolveResult(
        backend=backend,
        status="unavailable",
        success=False,
        objective=None,
        x=None,
        setup_seconds=0.0,
        solve_seconds=0.0,
        total_seconds=end - start,
        iterations=None,
        message=str(reason),
        metadata={},
    )


BACKENDS: dict[str, Callable[[LPProblem, float], LPSolveResult]] = {
    "scipy-highs": solve_scipy_highs,
    "ortools-pdlp": solve_ortools_pdlp,
    "cuopt": solve_cuopt,
    "cupdlpx": solve_cupdlpx,
}


def solve_lp(problem: LPProblem, backend: str, tol: float = 1e-4) -> LPSolveResult:
    if backend not in BACKENDS:
        raise ValueError(f"Unknown backend {backend!r}; choices: {', '.join(sorted(BACKENDS))}")
    return BACKENDS[backend](problem, tol)


def write_solution_npz(path: Path, problem: LPProblem, result: LPSolveResult, tol: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = result.to_jsonable(include_solution=False)
    metadata["tol"] = tol
    metadata["problem"] = problem.summary()
    dual_arrays = {
        "a_ub_marginals": result.a_ub_marginals,
        "a_eq_marginals": result.a_eq_marginals,
        "lower_marginals": result.lower_marginals,
        "upper_marginals": result.upper_marginals,
    }
    np.savez_compressed(
        path,
        schema=np.asarray(SCHEMA_LP_SOLUTION_V1),
        problem_name=np.asarray(problem.name),
        backend=np.asarray(result.backend),
        status=np.asarray(result.status),
        success=np.asarray(bool(result.success)),
        objective=np.asarray(np.nan if result.objective is None else result.objective, dtype=float),
        tol=np.asarray(tol, dtype=float),
        x=np.asarray([] if result.x is None else result.x, dtype=float),
        a_ub_marginals=np.asarray([] if dual_arrays["a_ub_marginals"] is None else dual_arrays["a_ub_marginals"], dtype=float),
        a_eq_marginals=np.asarray([] if dual_arrays["a_eq_marginals"] is None else dual_arrays["a_eq_marginals"], dtype=float),
        lower_marginals=np.asarray([] if dual_arrays["lower_marginals"] is None else dual_arrays["lower_marginals"], dtype=float),
        upper_marginals=np.asarray([] if dual_arrays["upper_marginals"] is None else dual_arrays["upper_marginals"], dtype=float),
        metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
    )


def environment_manifest() -> dict[str, Any]:
    def git_sha(path: str) -> str | None:
        try:
            return subprocess.check_output(
                ["git", "-C", path, "rev-parse", "HEAD"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except Exception:
            return None

    root = Path(__file__).resolve().parents[2]
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "versions": {
            "numpy": available_version("numpy"),
            "scipy": available_version("scipy"),
            "ortools": available_version("ortools"),
            "osqp": available_version("osqp"),
            "clarabel": available_version("clarabel"),
            "scs": available_version("scs"),
            "cupdlpx": available_version("cupdlpx"),
            "cuopt": available_version("cuopt"),
        },
        "git": {
            "orfs": git_sha(str(root / "OpenROAD-flow-scripts")),
            "openroad": git_sha(str(root / "OpenROAD-flow-scripts" / "tools" / "OpenROAD")),
            "bridge": git_sha(str(root / "bridge")),
        },
    }


def run_smoke(backends: list[str], out: Path) -> int:
    problem = make_transport_lp(10, 10)
    results = [solve_lp(problem, backend) for backend in backends]
    payload = {
        "problem": problem.summary(),
        "environment": environment_manifest(),
        "results": [result.to_jsonable() for result in results],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    for result in results:
        marker = "ok" if result.success else result.status
        print(f"{result.backend}: {marker} {result.objective if result.objective is not None else ''}")
    return 0 if any(result.success for result in results) else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run a 100-variable transportation LP smoke test")
    parser.add_argument("--problem", type=Path, help="LP artifact to solve")
    parser.add_argument("--backend", default="scipy-highs", choices=sorted(BACKENDS))
    parser.add_argument("--backends", default="scipy-highs", help="Comma-separated backends for --smoke")
    parser.add_argument("--tol", type=float, default=1e-4)
    parser.add_argument("--out", type=Path, help="Write JSON result/report to this path")
    parser.add_argument("--solution-out", type=Path, help="Write compact solution vector .npz")
    args = parser.parse_args(argv)

    if args.smoke:
        out = args.out or Path("solver-smoke.json")
        return run_smoke([item.strip() for item in args.backends.split(",") if item.strip()], out)

    problem = load_lp(args.problem) if args.problem else make_transport_lp(10, 10)
    result = solve_lp(problem, args.backend, args.tol)
    payload = {
        "problem": problem.summary(),
        "environment": environment_manifest(),
        "result": result.to_jsonable(include_solution=args.solution_out is None),
    }
    if args.solution_out:
        write_solution_npz(args.solution_out, problem, result, args.tol)
        payload["solution_artifact"] = str(args.solution_out.resolve())
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    else:
        print(text)
    if not result.success or (result.objective is not None and not math.isfinite(result.objective)):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
