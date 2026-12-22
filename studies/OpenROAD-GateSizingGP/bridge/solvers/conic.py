from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib.metadata as importlib_metadata
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any, Callable

import numpy as np
from scipy import sparse

from solvers.canon import ConicProblem, load_conic, make_socp
from solvers.lp import available_version, ensure_gpu_library_path, environment_manifest


SCHEMA_CONIC_SOLUTION_V1 = "gpu-boyd.conic.solution.v1"


@dataclass
class ConicSolveResult:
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
    dual: np.ndarray | None = None
    slack: np.ndarray | None = None

    def to_jsonable(self, include_solution: bool = False, include_dual: bool = False) -> dict[str, Any]:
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
            "dual_available": self.dual is not None,
            "slack_available": self.slack is not None,
        }
        if include_solution and self.x is not None:
            data["x"] = self.x.tolist()
        if include_dual and self.dual is not None:
            data["dual"] = self.dual.tolist()
        if include_dual and self.slack is not None:
            data["slack"] = self.slack.tolist()
        return data


@dataclass(frozen=True)
class ConicEquilibration:
    mode: str
    iterations: int
    row_scale: np.ndarray
    col_scale: np.ndarray
    min_scale: float
    max_scale: float

    def metadata(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "iterations": self.iterations,
            "min_scale": self.min_scale,
            "max_scale": self.max_scale,
            "row_scale_min": float(np.min(self.row_scale)) if self.row_scale.size else 1.0,
            "row_scale_max": float(np.max(self.row_scale)) if self.row_scale.size else 1.0,
            "col_scale_min": float(np.min(self.col_scale)) if self.col_scale.size else 1.0,
            "col_scale_max": float(np.max(self.col_scale)) if self.col_scale.size else 1.0,
        }


def unavailable_result(
    backend: str,
    start: float,
    reason: object,
    metadata: dict[str, Any] | None = None,
) -> ConicSolveResult:
    end = time.perf_counter()
    return ConicSolveResult(
        backend=backend,
        status="unavailable",
        success=False,
        objective=None,
        x=None,
        setup_seconds=0.0,
        solve_seconds=0.0,
        total_seconds=end - start,
        message=str(reason),
        metadata=metadata or {},
    )


def _objective_value(problem: ConicProblem, x: np.ndarray | None) -> float | None:
    if x is None:
        return None
    value = float(problem.q @ x)
    if problem.p.nnz:
        value += 0.5 * float(x @ (problem.p @ x))
    return value


def cone_row_groups(problem: ConicProblem) -> list[list[int]]:
    """Return row groups that may be scaled by a common positive factor.

    Individual nonnegative/zero rows can be scaled independently. SOC and
    exponential-cone blocks must be scaled as whole blocks to preserve the
    represented cone exactly.
    """

    groups: list[list[int]] = []
    row = 0
    zero = int(problem.cone.get("zero", 0) or 0)
    for _ in range(zero):
        groups.append([row])
        row += 1
    nonnegative = int(problem.cone.get("nonnegative", 0) or 0)
    for _ in range(nonnegative):
        groups.append([row])
        row += 1
    for dim in problem.cone.get("soc", []) or []:
        dim = int(dim)
        groups.append(list(range(row, row + dim)))
        row += dim
    exp_count = int(problem.cone.get("exp", 0) or 0)
    for _ in range(exp_count):
        groups.append([row, row + 1, row + 2])
        row += 3
    if row != problem.n_rows:
        raise ValueError(f"cone row groups cover {row} rows, expected {problem.n_rows}")
    return groups


def ruiz_equilibrate_conic(
    problem: ConicProblem,
    *,
    iterations: int = 10,
    min_scale: float = 1.0e-3,
    max_scale: float = 1.0e3,
) -> tuple[ConicProblem, ConicEquilibration]:
    """Cone-preserving diagonal equilibration for first-order conic solvers.

    The returned problem is mathematically equivalent to the input under
    ``x_original = col_scale * x_scaled``. Row scaling is only applied in
    cone-preserving groups, so each scaled slack block remains in the same cone.
    """

    if iterations <= 0:
        raise ValueError("iterations must be positive")
    if min_scale <= 0.0 or max_scale < min_scale:
        raise ValueError("expected 0 < min_scale <= max_scale")

    a = problem.a.tocsc(copy=True)
    b = problem.b.copy()
    q = problem.q.copy()
    p = problem.p.tocsc(copy=True)
    row_scale_total = np.ones(problem.n_rows, dtype=float)
    col_scale_total = np.ones(problem.n_vars, dtype=float)
    groups = cone_row_groups(problem)

    for _ in range(iterations):
        a_csr = a.tocsr()
        row_scale = np.ones(problem.n_rows, dtype=float)
        for group in groups:
            norm = 1.0
            for row in group:
                start, end = a_csr.indptr[row], a_csr.indptr[row + 1]
                if end > start:
                    norm = max(norm, float(np.max(np.abs(a_csr.data[start:end]))))
                norm = max(norm, abs(float(b[row])))
            scale = float(np.clip(1.0 / np.sqrt(norm), min_scale, max_scale))
            row_scale[group] = scale
        row_diag = sparse.diags(row_scale, format="csc")
        a = row_diag @ a
        b = row_scale * b
        row_scale_total *= row_scale

        col_norm = np.asarray(abs(a).max(axis=0).toarray()).ravel()
        col_norm = np.maximum.reduce([col_norm, np.abs(q), np.ones_like(q)])
        col_scale = np.clip(1.0 / np.sqrt(col_norm), min_scale, max_scale)
        col_diag = sparse.diags(col_scale, format="csc")
        a = a @ col_diag
        p = col_diag @ p @ col_diag
        q = col_scale * q
        col_scale_total *= col_scale

    scaling = ConicEquilibration(
        mode="cone_ruiz_inf",
        iterations=iterations,
        row_scale=row_scale_total,
        col_scale=col_scale_total,
        min_scale=min_scale,
        max_scale=max_scale,
    )
    scaled = ConicProblem(
        name=f"{problem.name}_cone_ruiz_inf",
        p=p,
        q=q,
        a=a,
        b=b,
        cone=problem.cone,
        metadata={**problem.metadata, "equilibrated_from": problem.name, "equilibration": scaling.metadata()},
    )
    return scaled, scaling


def conic_primal_feasibility(problem: ConicProblem, x: np.ndarray | None) -> dict[str, Any]:
    if x is None:
        return {"available": False}

    slack = np.asarray(problem.b - problem.a @ x, dtype=float).reshape(problem.n_rows)
    row = 0
    zero = int(problem.cone.get("zero", 0) or 0)
    zero_abs_max = float(np.max(np.abs(slack[row : row + zero]))) if zero else 0.0
    row += zero

    nonnegative = int(problem.cone.get("nonnegative", 0) or 0)
    nonnegative_slack = slack[row : row + nonnegative]
    nonnegative_violation = float(max(0.0, -np.min(nonnegative_slack))) if nonnegative else 0.0
    nonnegative_counts = {
        "gt_1e_minus_8": int(np.sum((-nonnegative_slack) > 1.0e-8)) if nonnegative else 0,
        "gt_1e_minus_6": int(np.sum((-nonnegative_slack) > 1.0e-6)) if nonnegative else 0,
        "gt_1e_minus_4": int(np.sum((-nonnegative_slack) > 1.0e-4)) if nonnegative else 0,
    }
    row += nonnegative

    soc_violation = 0.0
    for dim in problem.cone.get("soc", []) or []:
        dim = int(dim)
        block = slack[row : row + dim]
        if dim:
            soc_violation = max(soc_violation, float(max(0.0, np.linalg.norm(block[1:]) - block[0])))
        row += dim

    exp_violation = 0.0
    exp_count = int(problem.cone.get("exp", 0) or 0)
    for _ in range(exp_count):
        x_exp, y_exp, z_exp = (float(v) for v in slack[row : row + 3])
        if y_exp > 0.0:
            ratio = x_exp / y_exp
            lhs = np.inf if ratio > 700.0 else y_exp * float(np.exp(ratio))
            violation = max(0.0, lhs - z_exp)
        elif abs(y_exp) <= 1.0e-12 and x_exp <= 0.0 and z_exp >= 0.0:
            violation = 0.0
        else:
            violation = max(0.0, -y_exp, -z_exp, x_exp)
        exp_violation = max(exp_violation, float(violation))
        row += 3

    max_violation = max(zero_abs_max, nonnegative_violation, soc_violation, exp_violation)
    return {
        "available": True,
        "zero_abs_max": zero_abs_max,
        "nonnegative_violation_max": nonnegative_violation,
        "nonnegative_violation_counts": nonnegative_counts,
        "soc_violation_max": soc_violation,
        "exp_violation_max": exp_violation,
        "max_primal_cone_violation": max_violation,
    }


def _clarabel_cones(problem: ConicProblem):
    import clarabel

    cones = []
    zero = int(problem.cone.get("zero", 0) or 0)
    nonnegative = int(problem.cone.get("nonnegative", 0) or 0)
    if zero:
        cones.append(clarabel.ZeroConeT(zero))
    if nonnegative:
        cones.append(clarabel.NonnegativeConeT(nonnegative))
    for dim in problem.cone.get("soc", []):
        cones.append(clarabel.SecondOrderConeT(int(dim)))
    for _ in range(int(problem.cone.get("exp", 0) or 0)):
        cones.append(clarabel.ExponentialConeT())
    return cones


def solve_clarabel(problem: ConicProblem, tol: float) -> ConicSolveResult:
    start = time.perf_counter()
    try:
        import clarabel
    except Exception as exc:
        return unavailable_result("clarabel", start, exc)

    try:
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        settings.tol_gap_abs = tol
        settings.tol_gap_rel = tol
        settings.tol_feas = tol
        cones = _clarabel_cones(problem)
        solver = clarabel.DefaultSolver(problem.p, problem.q, problem.a, problem.b, cones, settings)
        setup_done = time.perf_counter()
        solution = solver.solve()
        end = time.perf_counter()
        success = str(solution.status) == "Solved"
        return ConicSolveResult(
            backend="clarabel",
            status=str(solution.status),
            success=success,
            objective=float(solution.obj_val) if success else None,
            x=np.asarray(solution.x, dtype=float) if solution.x is not None else None,
            setup_seconds=setup_done - start,
            solve_seconds=end - setup_done,
            total_seconds=end - start,
            iterations=int(solution.iterations) if solution.iterations is not None else None,
            message=f"status={solution.status}",
            metadata={
                "clarabel": available_version("clarabel"),
                "solve_time_reported": solution.solve_time,
                "primal_feasibility": conic_primal_feasibility(
                    problem, np.asarray(solution.x, dtype=float) if solution.x is not None else None
                ),
            },
            dual=np.asarray(solution.z, dtype=float) if solution.z is not None else None,
            slack=np.asarray(solution.s, dtype=float) if solution.s is not None else None,
        )
    except Exception as exc:
        return unavailable_result("clarabel", start, exc)


def _scs_cone(problem: ConicProblem) -> dict[str, Any]:
    cone: dict[str, Any] = {}
    zero = int(problem.cone.get("zero", 0) or 0)
    nonnegative = int(problem.cone.get("nonnegative", 0) or 0)
    if zero:
        cone["z"] = zero
    if nonnegative:
        cone["l"] = nonnegative
    if problem.cone.get("soc"):
        cone["q"] = [int(dim) for dim in problem.cone["soc"]]
    exp_count = int(problem.cone.get("exp", 0) or 0)
    if exp_count:
        cone["ep"] = exp_count
    return cone


def solve_scs(problem: ConicProblem, tol: float) -> ConicSolveResult:
    start = time.perf_counter()
    try:
        import scs
    except Exception as exc:
        return unavailable_result("scs", start, exc)

    try:
        data = {"P": problem.p, "A": problem.a, "b": problem.b, "c": problem.q}
        cone = _scs_cone(problem)
        setup_done = time.perf_counter()
        solution = scs.solve(data, cone, verbose=False, eps_abs=tol, eps_rel=tol, max_iters=100000)
        end = time.perf_counter()
        info = solution["info"]
        success = int(info.get("status_val", 0)) == 1
        return ConicSolveResult(
            backend="scs",
            status=str(info.get("status")),
            success=success,
            objective=float(info.get("pobj")) if success else None,
            x=np.asarray(solution.get("x"), dtype=float) if solution.get("x") is not None else None,
            setup_seconds=setup_done - start,
            solve_seconds=end - setup_done,
            total_seconds=end - start,
            iterations=int(info.get("iter")) if info.get("iter") is not None else None,
            message=f"status_val={info.get('status_val')}",
            metadata={
                "scs": available_version("scs"),
                "solve_time_reported": info.get("solve_time"),
                "setup_time_reported": info.get("setup_time"),
                "primal_residual": info.get("res_pri"),
                "dual_residual": info.get("res_dual"),
                "gap": info.get("gap"),
                "primal_feasibility": conic_primal_feasibility(
                    problem, np.asarray(solution.get("x"), dtype=float) if solution.get("x") is not None else None
                ),
            },
            dual=np.asarray(solution.get("y"), dtype=float) if solution.get("y") is not None else None,
            slack=np.asarray(solution.get("s"), dtype=float) if solution.get("s") is not None else None,
        )
    except Exception as exc:
        return unavailable_result("scs", start, exc)


def _package_version(distribution: str) -> str | None:
    try:
        return importlib_metadata.version(distribution)
    except importlib_metadata.PackageNotFoundError:
        return None


def _module_available(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def _missing_prerequisite(kind: str, name: str, message: str, **extra: Any) -> dict[str, Any]:
    return {
        "kind": kind,
        "name": name,
        "message": message,
        **extra,
    }


def _cuclarabel_setup_actions(
    *,
    julia_project: str,
    missing_prerequisites: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    missing_keys = {
        (str(item.get("kind")), str(item.get("name"))) for item in missing_prerequisites
    }
    actions: list[dict[str, Any]] = []
    if ("executable", "julia") in missing_keys:
        actions.append(
            {
                "id": "install_julia_executable",
                "description": "Install a Julia executable and put it on PATH.",
                "requires_external_access": True,
                "requires_user_approval": True,
                "executed": False,
            }
        )
    for package in ("juliacall", "cupy"):
        if ("python_package", package) in missing_keys:
            actions.append(
                {
                    "id": f"install_python_{package}",
                    "description": f"Install the Python package {package} in the bridge venv.",
                    "requires_external_access": True,
                    "requires_user_approval": True,
                    "executed": False,
                }
            )
    if (
        any(kind == "julia_package" for kind, _ in missing_keys)
        or ("executable", "julia") in missing_keys
    ):
        actions.append(
            {
                "id": "instantiate_cuclarabel_julia_project",
                "description": (
                    "Instantiate the CuClarabel Julia project with Clarabel, CUDA, CUDSS, "
                    "JSON, and PythonCall."
                ),
                "julia_project": julia_project,
                "packages": ["Clarabel", "CUDA", "CUDSS", "JSON", "PythonCall"],
                "requires_external_access": True,
                "requires_user_approval": True,
                "executed": False,
            }
        )
    return actions


def _cuclarabel_validation_commands(julia_project: str) -> list[dict[str, Any]]:
    return [
        {
            "id": "python_probe_test",
            "description": "Re-run the local no-network CuClarabel probe test.",
            "command": (
                "PYTHONPATH=./bridge "
                "./venv/bin/python -m pytest "
                "bridge/tests/test_toy_qp_conic.py::"
                "test_cuclarabel_probe_is_no_network_and_reported_in_result"
            ),
        },
        {
            "id": "julia_package_probe",
            "description": "Verify the Julia project imports the required local packages.",
            "command": (
                f"julia --project={julia_project} --startup-file=no -e "
                "'import Clarabel; import CUDA; import CUDSS; import JSON; import PythonCall; "
                "println(\"cuclarabel_ready\")'"
            ),
        },
        {
            "id": "l1_cuclarabel_local_probe",
            "description": "Record the CuClarabel local L1 probe artifact.",
            "command": (
                "PYTHONPATH=./bridge "
                "./venv/bin/python bridge/bench/run_l1.py "
                "--toy --problem-kind conic --backends cuclarabel "
                "--tol 1e-8 --repeats 5 --warmups 1 --timeout-seconds 120 "
                "--allow-failed-backends --out benchmarks/m3-rsz-l1/cuclarabel-local-probe"
            ),
        },
    ]


def probe_cuclarabel_environment() -> dict[str, Any]:
    """Probe local CuClarabel prerequisites without installing or contacting package servers."""

    julia_path = shutil.which("julia")
    julia_project = str(
        Path(
            os.environ.get(
                "GPU_BOYD_CUCLARABEL_JULIA_PROJECT",
                "./bridge/julia/cuclarabel",
            )
        )
    )
    julia_version = None
    julia_error = None
    julia_packages: dict[str, dict[str, Any]] = {}
    if julia_path is not None:
        try:
            completed = subprocess.run(
                [julia_path, "--version"],
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
            )
            julia_version = (completed.stdout or completed.stderr).strip() or None
            if completed.returncode != 0:
                julia_error = f"julia --version exited {completed.returncode}"
        except Exception as exc:
            julia_error = repr(exc)
        try:
            package_probe = subprocess.run(
                [
                    julia_path,
                    f"--project={julia_project}",
                    "--startup-file=no",
                    "-e",
                    "\n".join(
                        [
                            'mods = ["Clarabel", "CUDA", "CUDSS", "JSON", "PythonCall"]',
                            "for mod in mods",
                            "    try",
                            '        Base.eval(Main, Meta.parse("import " * mod))',
                            '        println(mod * "\\tavailable\\t")',
                            "    catch err",
                            '        println(mod * "\\tmissing\\t" * sprint(showerror, err))',
                            "    end",
                            "end",
                        ]
                    ),
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
            for line in package_probe.stdout.splitlines():
                parts = line.split("\t", 2)
                if len(parts) < 2:
                    continue
                name = parts[0]
                status = parts[1]
                message = parts[2] if len(parts) > 2 else ""
                julia_packages[name] = {
                    "module_available": status == "available",
                    "message": message or None,
                }
            if package_probe.returncode != 0:
                stderr = package_probe.stderr.strip()
                julia_error = (
                    f"julia package probe exited {package_probe.returncode}"
                    + (f": {stderr}" if stderr else "")
                )
        except Exception as exc:
            julia_error = repr(exc)

    python_packages = {
        "juliacall": {
            "module_available": _module_available("juliacall"),
            "version": _package_version("juliacall"),
        },
        "julia": {
            "module_available": _module_available("julia"),
            "version": _package_version("julia"),
        },
        "cupy": {
            "module_available": _module_available("cupy"),
            "version": _package_version("cupy") or _package_version("cupy-cuda12x"),
        },
    }

    missing_prerequisites: list[dict[str, Any]] = []
    if julia_path is None:
        missing_prerequisites.append(
            _missing_prerequisite(
                "executable",
                "julia",
                "julia executable not found on PATH",
                path=None,
            )
        )
    if not python_packages["juliacall"]["module_available"]:
        missing_prerequisites.append(
            _missing_prerequisite(
                "python_package",
                "juliacall",
                "Python package juliacall is not installed",
                version=python_packages["juliacall"]["version"],
            )
        )
    if not python_packages["cupy"]["module_available"]:
        missing_prerequisites.append(
            _missing_prerequisite(
                "python_package",
                "cupy",
                "Python package cupy is not installed",
                version=python_packages["cupy"]["version"],
            )
        )
    for package in ("Clarabel", "CUDA", "CUDSS", "JSON", "PythonCall"):
        package_state = julia_packages.get(package)
        if julia_path is not None and not (package_state and package_state["module_available"]):
            missing_prerequisites.append(
                _missing_prerequisite(
                    "julia_package",
                    package,
                    f"Julia package {package} is not available in {julia_project}",
                    julia_project=julia_project,
                    probe_message=(package_state or {}).get("message"),
                )
            )
    missing_messages = [str(item["message"]) for item in missing_prerequisites]
    setup_actions = _cuclarabel_setup_actions(
        julia_project=julia_project,
        missing_prerequisites=missing_prerequisites,
    )

    return {
        "backend": "cuclarabel",
        "status": "unavailable" if missing_prerequisites else "ready",
        "message": "; ".join(missing_messages)
        if missing_messages
        else "CuClarabel prerequisites are present locally",
        "no_network_probe": True,
        "external_setup_required": bool(missing_prerequisites),
        "approval_required": any(action["requires_user_approval"] for action in setup_actions),
        "missing_prerequisites": missing_prerequisites,
        "setup_actions_not_executed": setup_actions,
        "validation_commands": _cuclarabel_validation_commands(julia_project),
        "julia_executable": julia_path,
        "julia_version": julia_version,
        "julia_error": julia_error,
        "julia_project": julia_project,
        "julia_packages": julia_packages,
        "python_packages": python_packages,
    }


def _define_julia_cuclarabel_adapter(jl: Any) -> None:
    jl.seval(
        r"""
        begin
            using SparseArrays
            using Clarabel
            using CUDA
            using CUDSS

            function gpu_boyd_sparse_csc(m, n, colptr, rowval, nzval)
                return SparseMatrixCSC{Float64, Int64}(
                    Int64(m),
                    Int64(n),
                    collect(Int64, colptr),
                    collect(Int64, rowval),
                    collect(Float64, nzval),
                )
            end

            function gpu_boyd_clarabel_cones(zero_count, nonnegative_count, soc_dims, exp_count)
                cones = Clarabel.SupportedCone[]
                if Int64(zero_count) > 0
                    push!(cones, Clarabel.ZeroConeT(Int64(zero_count)))
                end
                if Int64(nonnegative_count) > 0
                    push!(cones, Clarabel.NonnegativeConeT(Int64(nonnegative_count)))
                end
                for dim in soc_dims
                    push!(cones, Clarabel.SecondOrderConeT(Int64(dim)))
                end
                for _ in 1:Int64(exp_count)
                    push!(cones, Clarabel.ExponentialConeT())
                end
                return cones
            end

            function gpu_boyd_set_if_present!(settings, name::Symbol, value)
                if hasproperty(settings, name)
                    try
                        setproperty!(settings, name, value)
                    catch
                    end
                end
                return settings
            end

            function gpu_boyd_make_clarabel_settings(tol)
                settings = if isdefined(Clarabel, :DefaultSettings)
                    Clarabel.DefaultSettings()
                else
                    Clarabel.Settings{Float64}()
                end
                gpu_boyd_set_if_present!(settings, :verbose, false)
                gpu_boyd_set_if_present!(settings, :tol_gap_abs, Float64(tol))
                gpu_boyd_set_if_present!(settings, :tol_gap_rel, Float64(tol))
                gpu_boyd_set_if_present!(settings, :tol_feas, Float64(tol))
                gpu_boyd_set_if_present!(settings, :direct_solve_method, :cudss)
                gpu_boyd_set_if_present!(settings, :direct_kkt_solver, :cudss)
                return settings
            end

            function gpu_boyd_cu_sparse(M)
                if isdefined(CUDA, :CUSPARSE) && isdefined(CUDA.CUSPARSE, :CuSparseMatrixCSC)
                    return CUDA.CUSPARSE.CuSparseMatrixCSC(M)
                end
                return M
            end

            function gpu_boyd_result_field(obj, name::Symbol, default=nothing)
                if hasproperty(obj, name)
                    return getproperty(obj, name)
                end
                return default
            end

            function gpu_boyd_vector_to_host(value)
                if value === nothing
                    return Float64[]
                end
                return collect(Array(value))
            end

            function gpu_boyd_cuclarabel_solve(
                p_rows, p_cols, p_colptr, p_rowval, p_nzval,
                a_rows, a_cols, a_colptr, a_rowval, a_nzval,
                q, b, zero_count, nonnegative_count, soc_dims, exp_count, tol,
            )
                setup_start = time()
                P_cpu = gpu_boyd_sparse_csc(p_rows, p_cols, p_colptr, p_rowval, p_nzval)
                A_cpu = gpu_boyd_sparse_csc(a_rows, a_cols, a_colptr, a_rowval, a_nzval)
                P = gpu_boyd_cu_sparse(P_cpu)
                A = gpu_boyd_cu_sparse(A_cpu)
                q_gpu = CUDA.CuArray(collect(Float64, q))
                b_gpu = CUDA.CuArray(collect(Float64, b))
                cones = gpu_boyd_clarabel_cones(
                    zero_count,
                    nonnegative_count,
                    collect(Int64, soc_dims),
                    exp_count,
                )
                settings = gpu_boyd_make_clarabel_settings(tol)
                solver = Clarabel.Solver{Float64}()
                Clarabel.setup!(solver, P, q_gpu, A, b_gpu, cones, settings)
                setup_done = time()
                solve_start = time()
                returned = Clarabel.solve!(solver)
                solve_done = time()
                solution = if returned === nothing
                    gpu_boyd_result_field(solver, :solution, solver)
                else
                    returned
                end
                status = string(gpu_boyd_result_field(solution, :status, "unknown"))
                obj_val = gpu_boyd_result_field(solution, :obj_val, nothing)
                iterations = gpu_boyd_result_field(solution, :iterations, nothing)
                x = gpu_boyd_vector_to_host(gpu_boyd_result_field(solution, :x, nothing))
                z = gpu_boyd_vector_to_host(gpu_boyd_result_field(solution, :z, nothing))
                s = gpu_boyd_vector_to_host(gpu_boyd_result_field(solution, :s, nothing))
                return Dict(
                    "status" => status,
                    "objective" => obj_val === nothing ? nothing : Float64(obj_val),
                    "iterations" => iterations === nothing ? nothing : Int64(iterations),
                    "x" => x,
                    "dual" => z,
                    "slack" => s,
                    "julia_setup_seconds" => Float64(setup_done - setup_start),
                    "julia_solve_seconds" => Float64(solve_done - solve_start),
                )
            end
        end
        """
    )


def _julia_sparse_payload(matrix: sparse.spmatrix) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray]:
    csc = sparse.csc_matrix(matrix, dtype=float)
    return (
        int(csc.shape[0]),
        int(csc.shape[1]),
        np.asarray(csc.indptr + 1, dtype=np.int64),
        np.asarray(csc.indices + 1, dtype=np.int64),
        np.asarray(csc.data, dtype=float),
    )


def _cuclarabel_cone_args(problem: ConicProblem) -> tuple[int, int, np.ndarray, int]:
    return (
        int(problem.cone.get("zero", 0) or 0),
        int(problem.cone.get("nonnegative", 0) or 0),
        np.asarray([int(dim) for dim in problem.cone.get("soc", []) or []], dtype=np.int64),
        int(problem.cone.get("exp", 0) or 0),
    )


def _cuclarabel_payload_to_result(
    problem: ConicProblem,
    payload: dict[str, Any],
    *,
    start: float,
    setup_done: float,
    end: float,
    probe: dict[str, Any],
) -> ConicSolveResult:
    status = str(payload.get("status") or "unknown")
    x_values = payload.get("x")
    dual_values = payload.get("dual")
    slack_values = payload.get("slack")
    x = np.asarray(x_values, dtype=float) if x_values is not None and len(x_values) else None
    dual = np.asarray(dual_values, dtype=float) if dual_values is not None and len(dual_values) else None
    slack = np.asarray(slack_values, dtype=float) if slack_values is not None and len(slack_values) else None
    success = status.lower() == "solved"
    objective = payload.get("objective")
    iterations = payload.get("iterations")
    return ConicSolveResult(
        backend="cuclarabel",
        status=status,
        success=success,
        objective=float(objective) if objective is not None and success else None,
        x=x,
        setup_seconds=setup_done - start,
        solve_seconds=end - setup_done,
        total_seconds=end - start,
        iterations=int(iterations) if iterations is not None else None,
        message=f"status={status}",
        metadata={
            "cuclarabel_probe": probe,
            "julia_setup_seconds_reported": payload.get("julia_setup_seconds"),
            "julia_solve_seconds_reported": payload.get("julia_solve_seconds"),
            "primal_feasibility": conic_primal_feasibility(problem, x),
        },
        dual=dual,
        slack=slack,
    )


def _solve_cuclarabel_with_juliacall(
    problem: ConicProblem,
    tol: float,
    start: float,
    probe: dict[str, Any],
) -> ConicSolveResult:
    julia_executable = probe.get("julia_executable")
    julia_project = probe.get("julia_project")
    if julia_executable and julia_project:
        os.environ.setdefault("PYTHON_JULIACALL_EXE", str(julia_executable))
        os.environ.setdefault("PYTHON_JULIACALL_PROJECT", str(julia_project))
    import juliacall

    jl = juliacall.Main
    _define_julia_cuclarabel_adapter(jl)
    p_rows, p_cols, p_colptr, p_rowval, p_nzval = _julia_sparse_payload(problem.p)
    a_rows, a_cols, a_colptr, a_rowval, a_nzval = _julia_sparse_payload(problem.a)
    zero_count, nonnegative_count, soc_dims, exp_count = _cuclarabel_cone_args(problem)
    setup_done = time.perf_counter()
    payload = jl.gpu_boyd_cuclarabel_solve(
        p_rows,
        p_cols,
        p_colptr,
        p_rowval,
        p_nzval,
        a_rows,
        a_cols,
        a_colptr,
        a_rowval,
        a_nzval,
        np.asarray(problem.q, dtype=float),
        np.asarray(problem.b, dtype=float),
        zero_count,
        nonnegative_count,
        soc_dims,
        exp_count,
        float(tol),
    )
    end = time.perf_counter()
    return _cuclarabel_payload_to_result(
        problem,
        dict(payload),
        start=start,
        setup_done=setup_done,
        end=end,
        probe=probe,
    )


def _solve_cuclarabel_with_subprocess(
    problem: ConicProblem,
    tol: float,
    start: float,
    probe: dict[str, Any],
) -> ConicSolveResult:
    julia_executable = probe.get("julia_executable")
    julia_project = probe.get("julia_project")
    if not julia_executable or not julia_project:
        return unavailable_result(
            "cuclarabel",
            start,
            "CuClarabel Julia executable/project missing from readiness probe",
            metadata={"cuclarabel_probe": probe},
        )
    p_rows, p_cols, p_colptr, p_rowval, p_nzval = _julia_sparse_payload(problem.p)
    a_rows, a_cols, a_colptr, a_rowval, a_nzval = _julia_sparse_payload(problem.a)
    zero_count, nonnegative_count, soc_dims, exp_count = _cuclarabel_cone_args(problem)
    input_payload = {
        "p_rows": p_rows,
        "p_cols": p_cols,
        "p_colptr": p_colptr.tolist(),
        "p_rowval": p_rowval.tolist(),
        "p_nzval": p_nzval.tolist(),
        "a_rows": a_rows,
        "a_cols": a_cols,
        "a_colptr": a_colptr.tolist(),
        "a_rowval": a_rowval.tolist(),
        "a_nzval": a_nzval.tolist(),
        "q": np.asarray(problem.q, dtype=float).tolist(),
        "b": np.asarray(problem.b, dtype=float).tolist(),
        "zero_count": zero_count,
        "nonnegative_count": nonnegative_count,
        "soc_dims": soc_dims.tolist(),
        "exp_count": exp_count,
        "tol": float(tol),
    }
    script = r"""
using SparseArrays
using Clarabel
using CUDA
using CUDSS
using JSON

function gpu_boyd_sparse_csc(m, n, colptr, rowval, nzval)
    return SparseMatrixCSC{Float64, Int64}(
        Int64(m),
        Int64(n),
        collect(Int64, colptr),
        collect(Int64, rowval),
        collect(Float64, nzval),
    )
end

function gpu_boyd_clarabel_cones(zero_count, nonnegative_count, soc_dims, exp_count)
    cones = Clarabel.SupportedCone[]
    if Int64(zero_count) > 0
        push!(cones, Clarabel.ZeroConeT(Int64(zero_count)))
    end
    if Int64(nonnegative_count) > 0
        push!(cones, Clarabel.NonnegativeConeT(Int64(nonnegative_count)))
    end
    for dim in soc_dims
        push!(cones, Clarabel.SecondOrderConeT(Int64(dim)))
    end
    for _ in 1:Int64(exp_count)
        push!(cones, Clarabel.ExponentialConeT())
    end
    return cones
end

function gpu_boyd_set_if_present!(settings, name::Symbol, value)
    if hasproperty(settings, name)
        try
            setproperty!(settings, name, value)
        catch
        end
    end
    return settings
end

function gpu_boyd_make_clarabel_settings(tol)
    settings = if isdefined(Clarabel, :DefaultSettings)
        Clarabel.DefaultSettings()
    else
        Clarabel.Settings{Float64}()
    end
    gpu_boyd_set_if_present!(settings, :verbose, false)
    gpu_boyd_set_if_present!(settings, :tol_gap_abs, Float64(tol))
    gpu_boyd_set_if_present!(settings, :tol_gap_rel, Float64(tol))
    gpu_boyd_set_if_present!(settings, :tol_feas, Float64(tol))
    gpu_boyd_set_if_present!(settings, :direct_solve_method, :cudss)
    gpu_boyd_set_if_present!(settings, :direct_kkt_solver, :cudss)
    return settings
end

function gpu_boyd_cu_sparse(M)
    if isdefined(CUDA, :CUSPARSE) && isdefined(CUDA.CUSPARSE, :CuSparseMatrixCSC)
        return CUDA.CUSPARSE.CuSparseMatrixCSC(M)
    end
    return M
end

function gpu_boyd_result_field(obj, name::Symbol, default=nothing)
    if hasproperty(obj, name)
        return getproperty(obj, name)
    end
    return default
end

function gpu_boyd_vector_to_host(value)
    if value === nothing
        return Float64[]
    end
    return collect(Array(value))
end

input = JSON.parsefile(ARGS[1])
setup_start = time()
P_cpu = gpu_boyd_sparse_csc(
    input["p_rows"],
    input["p_cols"],
    input["p_colptr"],
    input["p_rowval"],
    input["p_nzval"],
)
A_cpu = gpu_boyd_sparse_csc(
    input["a_rows"],
    input["a_cols"],
    input["a_colptr"],
    input["a_rowval"],
    input["a_nzval"],
)
P = gpu_boyd_cu_sparse(P_cpu)
A = gpu_boyd_cu_sparse(A_cpu)
q_gpu = CUDA.CuArray(collect(Float64, input["q"]))
b_gpu = CUDA.CuArray(collect(Float64, input["b"]))
cones = gpu_boyd_clarabel_cones(
    input["zero_count"],
    input["nonnegative_count"],
    collect(Int64, input["soc_dims"]),
    input["exp_count"],
)
settings = gpu_boyd_make_clarabel_settings(input["tol"])
solver = Clarabel.Solver{Float64}()
Clarabel.setup!(solver, P, q_gpu, A, b_gpu, cones, settings)
setup_done = time()
solve_start = time()
returned = Clarabel.solve!(solver)
solve_done = time()
solution = if returned === nothing
    gpu_boyd_result_field(solver, :solution, solver)
else
    returned
end
payload = Dict(
    "status" => string(gpu_boyd_result_field(solution, :status, "unknown")),
    "objective" => gpu_boyd_result_field(solution, :obj_val, nothing),
    "iterations" => gpu_boyd_result_field(solution, :iterations, nothing),
    "x" => gpu_boyd_vector_to_host(gpu_boyd_result_field(solution, :x, nothing)),
    "dual" => gpu_boyd_vector_to_host(gpu_boyd_result_field(solution, :z, nothing)),
    "slack" => gpu_boyd_vector_to_host(gpu_boyd_result_field(solution, :s, nothing)),
    "julia_setup_seconds" => Float64(setup_done - setup_start),
    "julia_solve_seconds" => Float64(solve_done - solve_start),
)
open(ARGS[2], "w") do io
    JSON.print(io, payload)
end
"""
    with tempfile.TemporaryDirectory(prefix="gpu_boyd_cuclarabel_") as tmp:
        tmp_path = Path(tmp)
        input_path = tmp_path / "input.json"
        output_path = tmp_path / "output.json"
        script_path = tmp_path / "solve.jl"
        input_path.write_text(json.dumps(input_payload))
        script_path.write_text(script)
        setup_done = time.perf_counter()
        completed = subprocess.run(
            [
                str(julia_executable),
                f"--project={julia_project}",
                "--startup-file=no",
                str(script_path),
                str(input_path),
                str(output_path),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        end = time.perf_counter()
        if completed.returncode != 0:
            return unavailable_result(
                "cuclarabel",
                start,
                "CuClarabel Julia subprocess failed: "
                + (completed.stderr.strip() or completed.stdout.strip()),
                metadata={
                    "cuclarabel_probe": probe,
                    "julia_subprocess_returncode": completed.returncode,
                    "julia_subprocess_stdout": completed.stdout,
                    "julia_subprocess_stderr": completed.stderr,
                },
            )
        payload = json.loads(output_path.read_text())
    return _cuclarabel_payload_to_result(
        problem,
        payload,
        start=start,
        setup_done=setup_done,
        end=end,
        probe=probe,
    )


def solve_cuclarabel(problem: ConicProblem, tol: float) -> ConicSolveResult:
    start = time.perf_counter()
    probe = probe_cuclarabel_environment()
    if probe["status"] != "ready":
        return unavailable_result("cuclarabel", start, probe["message"], metadata={"cuclarabel_probe": probe})
    try:
        return _solve_cuclarabel_with_subprocess(problem, tol, start, probe)
    except Exception as exc:
        return unavailable_result(
            "cuclarabel",
            start,
            f"CuClarabel Julia solve failed: {exc}",
            metadata={"cuclarabel_probe": probe, "adapter_error": repr(exc)},
        )


def solve_scs_cudss(problem: ConicProblem, tol: float) -> ConicSolveResult:
    start = time.perf_counter()
    ensure_gpu_library_path()
    try:
        import scs
    except Exception as exc:
        return unavailable_result("scs-cudss", start, exc)

    try:
        data = {"P": problem.p, "A": problem.a, "b": problem.b, "c": problem.q}
        cone = _scs_cone(problem)
        settings: dict[str, Any] = {
            "verbose": False,
            "eps_abs": tol,
            "eps_rel": tol,
            "max_iters": 100000,
        }
        linear_solver = None
        if hasattr(scs, "LinearSolver") and hasattr(scs.LinearSolver, "CUDSS"):
            linear_solver = scs.LinearSolver.CUDSS
            settings["linear_solver"] = linear_solver
        else:
            # Older SCS GPU builds used these Python flags.
            settings["gpu"] = True
            settings["use_indirect"] = False
            linear_solver = "gpu_direct"
        setup_done = time.perf_counter()
        solution = scs.solve(data, cone, **settings)
        end = time.perf_counter()
        info = solution["info"]
        success = int(info.get("status_val", 0)) == 1
        return ConicSolveResult(
            backend="scs-cudss",
            status=str(info.get("status")),
            success=success,
            objective=float(info.get("pobj")) if success else None,
            x=np.asarray(solution.get("x"), dtype=float) if solution.get("x") is not None else None,
            setup_seconds=setup_done - start,
            solve_seconds=end - setup_done,
            total_seconds=end - start,
            iterations=int(info.get("iter")) if info.get("iter") is not None else None,
            message=f"status_val={info.get('status_val')}",
            metadata={
                "scs": available_version("scs"),
                "linear_solver": str(linear_solver),
                "solve_time_reported": info.get("solve_time"),
                "setup_time_reported": info.get("setup_time"),
                "lin_sys_time_reported": info.get("lin_sys_time"),
                "primal_residual": info.get("res_pri"),
                "dual_residual": info.get("res_dual"),
                "gap": info.get("gap"),
                "primal_feasibility": conic_primal_feasibility(
                    problem, np.asarray(solution.get("x"), dtype=float) if solution.get("x") is not None else None
                ),
            },
            dual=np.asarray(solution.get("y"), dtype=float) if solution.get("y") is not None else None,
            slack=np.asarray(solution.get("s"), dtype=float) if solution.get("s") is not None else None,
        )
    except Exception as exc:
        return unavailable_result("scs-cudss", start, exc)


def _solve_scs_ruiz(problem: ConicProblem, tol: float, *, cudss: bool) -> ConicSolveResult:
    backend = "scs-cudss-ruiz" if cudss else "scs-ruiz"
    start = time.perf_counter()
    if cudss:
        ensure_gpu_library_path()
    try:
        import scs
    except Exception as exc:
        return unavailable_result(backend, start, exc)

    try:
        scaled_problem, scaling = ruiz_equilibrate_conic(problem)
        data = {"P": scaled_problem.p, "A": scaled_problem.a, "b": scaled_problem.b, "c": scaled_problem.q}
        cone = _scs_cone(scaled_problem)
        settings: dict[str, Any] = {
            "verbose": False,
            "eps_abs": tol,
            "eps_rel": tol,
            "max_iters": 1000000,
            "normalize": True,
            "scale": 1.0,
        }
        linear_solver = None
        if cudss:
            if hasattr(scs, "LinearSolver") and hasattr(scs.LinearSolver, "CUDSS"):
                linear_solver = scs.LinearSolver.CUDSS
                settings["linear_solver"] = linear_solver
            else:
                settings["gpu"] = True
                settings["use_indirect"] = False
                linear_solver = "gpu_direct"
        setup_done = time.perf_counter()
        solution = scs.solve(data, cone, **settings)
        end = time.perf_counter()
        info = solution["info"]
        success = int(info.get("status_val", 0)) == 1
        y = np.asarray(solution.get("x"), dtype=float) if solution.get("x") is not None else None
        x = scaling.col_scale * y if y is not None else None
        scaled_dual = np.asarray(solution.get("y"), dtype=float) if solution.get("y") is not None else None
        dual = scaling.row_scale * scaled_dual if scaled_dual is not None else None
        scaled_slack = np.asarray(solution.get("s"), dtype=float) if solution.get("s") is not None else None
        slack = scaled_slack / scaling.row_scale if scaled_slack is not None else None
        return ConicSolveResult(
            backend=backend,
            status=str(info.get("status")),
            success=success,
            objective=_objective_value(problem, x) if success else None,
            x=x,
            setup_seconds=setup_done - start,
            solve_seconds=end - setup_done,
            total_seconds=end - start,
            iterations=int(info.get("iter")) if info.get("iter") is not None else None,
            message=f"status_val={info.get('status_val')}",
            metadata={
                "scs": available_version("scs"),
                "linear_solver": str(linear_solver),
                "equilibration": scaling.metadata(),
                "scaled_problem": {
                    key: value
                    for key, value in scaled_problem.summary().items()
                    if key != "metadata"
                },
                "solve_time_reported": info.get("solve_time"),
                "setup_time_reported": info.get("setup_time"),
                "lin_sys_time_reported": info.get("lin_sys_time"),
                "primal_residual": info.get("res_pri"),
                "dual_residual": info.get("res_dual"),
                "gap": info.get("gap"),
                "scaled_primal_feasibility": conic_primal_feasibility(scaled_problem, y),
                "original_primal_feasibility": conic_primal_feasibility(problem, x),
            },
            dual=dual,
            slack=slack,
        )
    except Exception as exc:
        return unavailable_result(backend, start, exc)


def solve_scs_ruiz(problem: ConicProblem, tol: float) -> ConicSolveResult:
    return _solve_scs_ruiz(problem, tol, cudss=False)


def solve_scs_cudss_ruiz(problem: ConicProblem, tol: float) -> ConicSolveResult:
    return _solve_scs_ruiz(problem, tol, cudss=True)


BACKENDS: dict[str, Callable[[ConicProblem, float], ConicSolveResult]] = {
    "clarabel": solve_clarabel,
    "scs": solve_scs,
    "scs-ruiz": solve_scs_ruiz,
    "cuclarabel": solve_cuclarabel,
    "scs-cudss": solve_scs_cudss,
    "scs-cudss-ruiz": solve_scs_cudss_ruiz,
}


def solve_conic(problem: ConicProblem, backend: str, tol: float = 1e-8) -> ConicSolveResult:
    if backend not in BACKENDS:
        raise ValueError(f"Unknown backend {backend!r}; choices: {', '.join(sorted(BACKENDS))}")
    return BACKENDS[backend](problem, tol)


def write_solution_npz(path: Path, problem: ConicProblem, result: ConicSolveResult, tol: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = result.to_jsonable(include_solution=False)
    metadata["tol"] = tol
    metadata["problem"] = problem.summary()
    np.savez_compressed(
        path,
        schema=np.asarray(SCHEMA_CONIC_SOLUTION_V1),
        problem_name=np.asarray(problem.name),
        backend=np.asarray(result.backend),
        status=np.asarray(result.status),
        success=np.asarray(bool(result.success)),
        objective=np.asarray(np.nan if result.objective is None else result.objective, dtype=float),
        tol=np.asarray(tol, dtype=float),
        x=np.asarray([] if result.x is None else result.x, dtype=float),
        dual=np.asarray([] if result.dual is None else result.dual, dtype=float),
        slack=np.asarray([] if result.slack is None else result.slack, dtype=float),
        metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
    )


def run_smoke(backends: list[str], out: Path, tol: float) -> int:
    problem = make_socp(20, 4)
    results = [solve_conic(problem, backend, tol) for backend in backends]
    payload = {
        "problem": problem.summary(),
        "environment": environment_manifest(),
        "tol": tol,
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
    parser.add_argument("--smoke", action="store_true", help="Run a 100-variable SOCP smoke test")
    parser.add_argument("--problem", type=Path, help="Conic artifact to solve")
    parser.add_argument("--backend", default="clarabel", choices=sorted(BACKENDS))
    parser.add_argument("--backends", default="clarabel,scs,cuclarabel,scs-cudss")
    parser.add_argument("--tol", type=float, default=1e-8)
    parser.add_argument("--out", type=Path, help="Write JSON result/report to this path")
    parser.add_argument("--solution-out", type=Path, help="Write compact solution vector .npz")
    args = parser.parse_args(argv)

    if args.smoke:
        return run_smoke([item.strip() for item in args.backends.split(",") if item.strip()], args.out or Path("conic-smoke.json"), args.tol)

    problem = load_conic(args.problem) if args.problem else make_socp(20, 4)
    result = solve_conic(problem, args.backend, args.tol)
    payload = {
        "problem": problem.summary(),
        "environment": environment_manifest(),
        "tol": args.tol,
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
    return 0 if result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
