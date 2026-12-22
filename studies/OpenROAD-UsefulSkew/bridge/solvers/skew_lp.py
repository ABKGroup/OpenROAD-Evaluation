from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import statistics
from typing import Any, Iterable

import numpy as np
from scipy import sparse

from solvers.canon import LPProblem, save_lp


SCHEMA = "gpu-boyd.m4.skew-lp.v0"
TIME_UNIT_SECONDS = 1.0e-12
DEFAULT_COMMON_SLACK_BOUND_PS = 1.0e6


@dataclass(frozen=True)
class TimingConstraint:
    kind: str
    check_index: int
    launch: str
    capture: str
    slack_ps: float
    margin_ps: float
    path_group: str | None
    source_clock: str | None
    target_clock: str | None
    startpoint: str
    endpoint: str


def load_report_checks(path: str | Path) -> dict[str, Any]:
    text = Path(path).read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"{path} is empty")
    first_json = text.find("{")
    if first_json > 0:
        text = text[first_json:]
    return json.loads(text)


def build_useful_skew_lp(
    setup_report: dict[str, Any],
    hold_report: dict[str, Any],
    *,
    skew_bound_ps: float,
    setup_margin_ps: float = 0.0,
    hold_margin_ps: float = 0.0,
    path_group: str | None = "core_clock",
    require_same_clock: bool = True,
    abs_penalty: float = 0.0,
    common_slack_bound_ps: float = DEFAULT_COMMON_SLACK_BOUND_PS,
    problem_name: str = "useful-skew-lp",
    source_metadata: dict[str, Any] | None = None,
) -> tuple[LPProblem, dict[str, Any]]:
    """Build a sampled useful-skew LP from OpenSTA setup/hold path reports.

    Variables are latency adjustments in picoseconds for sampled sequential instances plus a
    common slack variable `t`.  For setup paths, slack changes by capture-launch skew.  For hold
    paths, slack changes by launch-capture skew.  The LP maximizes the minimum sampled slack after
    requested margins, subject to bounded per-register skew adjustments.
    """

    if skew_bound_ps <= 0.0:
        raise ValueError("skew_bound_ps must be positive")
    if abs_penalty < 0.0:
        raise ValueError("abs_penalty must be nonnegative")
    if common_slack_bound_ps <= 0.0:
        raise ValueError("common_slack_bound_ps must be positive")

    setup_constraints, setup_dropped = _extract_constraints(
        setup_report,
        path_type="max",
        kind="setup_max_path",
        margin_ps=setup_margin_ps,
        path_group=path_group,
        require_same_clock=require_same_clock,
    )
    hold_constraints, hold_dropped = _extract_constraints(
        hold_report,
        path_type="min",
        kind="hold_min_path",
        margin_ps=hold_margin_ps,
        path_group=path_group,
        require_same_clock=require_same_clock,
    )
    timing_constraints = setup_constraints + hold_constraints
    if not timing_constraints:
        raise ValueError("no usable sequential setup/hold timing constraints found")

    registers = sorted({c.launch for c in timing_constraints} | {c.capture for c in timing_constraints})
    reg_index = {reg: idx for idx, reg in enumerate(registers)}
    delta_count = len(registers)
    z_offset = delta_count if abs_penalty > 0.0 else None
    t_index = delta_count * (2 if abs_penalty > 0.0 else 1)
    n_vars = t_index + 1

    c = np.zeros(n_vars, dtype=float)
    c[t_index] = -1.0
    if z_offset is not None:
        c[z_offset:t_index] = abs_penalty

    lb = np.full(n_vars, -float(skew_bound_ps), dtype=float)
    ub = np.full(n_vars, float(skew_bound_ps), dtype=float)
    if z_offset is not None:
        lb[z_offset:t_index] = 0.0
        ub[z_offset:t_index] = float(skew_bound_ps)
    lb[t_index] = -float(common_slack_bound_ps)
    ub[t_index] = float(common_slack_bound_ps)

    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    rhs: list[float] = []
    row_metadata: list[dict[str, Any]] = []
    row = 0

    for constraint in timing_constraints:
        launch_col = reg_index[constraint.launch]
        capture_col = reg_index[constraint.capture]
        if constraint.kind == "setup_max_path":
            entries = [(launch_col, 1.0), (capture_col, -1.0), (t_index, 1.0)]
        elif constraint.kind == "hold_min_path":
            entries = [(launch_col, -1.0), (capture_col, 1.0), (t_index, 1.0)]
        else:
            raise ValueError(f"unknown timing constraint kind {constraint.kind}")
        for col, value in entries:
            rows.append(row)
            cols.append(col)
            data.append(value)
        row_rhs = constraint.slack_ps - constraint.margin_ps
        rhs.append(row_rhs)
        row_metadata.append(
            {
                "kind": constraint.kind,
                "check_index": constraint.check_index,
                "launch": constraint.launch,
                "capture": constraint.capture,
                "startpoint": constraint.startpoint,
                "endpoint": constraint.endpoint,
                "path_group": constraint.path_group,
                "source_clock": constraint.source_clock,
                "target_clock": constraint.target_clock,
                "slack_ps": constraint.slack_ps,
                "margin_ps": constraint.margin_ps,
                "rhs_common_slack_ps": row_rhs,
            }
        )
        row += 1

    abs_row_count = 0
    if z_offset is not None:
        for reg, idx in reg_index.items():
            for sign, label in ((1.0, "delta_le_abs"), (-1.0, "neg_delta_le_abs")):
                rows.extend([row, row])
                cols.extend([idx, z_offset + idx])
                data.extend([sign, -1.0])
                rhs.append(0.0)
                row_metadata.append({"kind": label, "register": reg})
                row += 1
                abs_row_count += 1

    a_ub = sparse.csr_matrix((data, (rows, cols)), shape=(row, n_vars))
    b_ub = np.asarray(rhs, dtype=float)
    timing_rhs = [item.slack_ps - item.margin_ps for item in timing_constraints]
    metadata = {
        "schema": SCHEMA,
        "type": "sampled_useful_skew_lp",
        "units": {"time": "ps"},
        "parameters": {
            "skew_bound_ps": skew_bound_ps,
            "setup_margin_ps": setup_margin_ps,
            "hold_margin_ps": hold_margin_ps,
            "path_group": path_group,
            "require_same_clock": require_same_clock,
            "abs_penalty": abs_penalty,
            "common_slack_bound_ps": common_slack_bound_ps,
        },
        "sources": source_metadata or {},
        "counts": {
            "register_count": delta_count,
            "setup_constraint_count": len(setup_constraints),
            "hold_constraint_count": len(hold_constraints),
            "timing_constraint_count": len(timing_constraints),
            "absolute_value_constraint_count": abs_row_count,
            "dropped_setup_check_count": sum(setup_dropped.values()),
            "dropped_hold_check_count": sum(hold_dropped.values()),
            "dropped_setup_check_reasons": dict(sorted(setup_dropped.items())),
            "dropped_hold_check_reasons": dict(sorted(hold_dropped.items())),
        },
        "slack_ps": {
            "setup_paths": _numeric_summary(c.slack_ps for c in setup_constraints),
            "hold_paths": _numeric_summary(c.slack_ps for c in hold_constraints),
            "current_common_slack_after_margin": _numeric_summary(timing_rhs),
        },
        "variable_layout": {
            "delta_start": 0,
            "delta_count": delta_count,
            "abs_start": z_offset,
            "abs_count": delta_count if z_offset is not None else 0,
            "common_slack_index": t_index,
        },
        "registers": [{"index": idx, "name": reg} for reg, idx in reg_index.items()],
        "row_metadata": row_metadata,
    }
    problem = LPProblem(
        name=problem_name,
        c=c,
        a_ub=a_ub,
        b_ub=b_ub,
        lb=lb,
        ub=ub,
        metadata=metadata,
    )
    return problem, metadata


def summarize_solution(problem: LPProblem, x: np.ndarray, *, binding_tolerance_ps: float = 1.0e-6) -> dict[str, Any]:
    x = np.asarray(x, dtype=float).reshape(problem.n_vars)
    layout = problem.metadata.get("variable_layout", {})
    t_index = int(layout["common_slack_index"])
    delta_count = int(layout["delta_count"])
    common_slack = float(x[t_index])
    registers = problem.metadata.get("registers", [])
    deltas = [
        {
            "index": int(item["index"]),
            "name": item["name"],
            "delta_ps": float(x[int(item["index"])]),
        }
        for item in registers
    ]
    changed = [item for item in deltas if abs(item["delta_ps"]) > 1.0e-6]
    row_metadata = problem.metadata.get("row_metadata", [])
    activity = np.asarray(problem.a_ub @ x, dtype=float) if problem.a_ub is not None else np.asarray([])
    residuals = activity - problem.b_ub if problem.b_ub is not None else np.asarray([])
    timing_residuals = []
    binding = []
    for row_index, (row, residual) in enumerate(zip(row_metadata, residuals, strict=True)):
        if row.get("kind") not in {"setup_max_path", "hold_min_path"}:
            continue
        launch_delta = float(x[_register_index(problem, row["launch"])])
        capture_delta = float(x[_register_index(problem, row["capture"])])
        if row["kind"] == "setup_max_path":
            adjusted_slack = float(row["slack_ps"]) + capture_delta - launch_delta
        else:
            adjusted_slack = float(row["slack_ps"]) + launch_delta - capture_delta
        margin_after = adjusted_slack - float(row["margin_ps"])
        timing_residuals.append(float(residual))
        if margin_after - common_slack <= binding_tolerance_ps:
            binding.append(
                {
                    "row_index": row_index,
                    "kind": row["kind"],
                    "launch": row["launch"],
                    "capture": row["capture"],
                    "startpoint": row["startpoint"],
                    "endpoint": row["endpoint"],
                    "slack_ps": row["slack_ps"],
                    "adjusted_slack_ps": adjusted_slack,
                    "margin_after_ps": margin_after,
                    "lhs_minus_rhs_ps": float(residual),
                }
            )
    binding.sort(key=lambda item: (item["margin_after_ps"], item["kind"], item["launch"], item["capture"]))
    return {
        "objective": float(problem.c @ x),
        "achieved_common_slack_ps": common_slack,
        "current_common_slack_after_margin_ps": problem.metadata.get("slack_ps", {})
        .get("current_common_slack_after_margin", {})
        .get("min"),
        "common_slack_improvement_ps": common_slack
        - float(
            problem.metadata.get("slack_ps", {})
            .get("current_common_slack_after_margin", {})
            .get("min", common_slack)
        ),
        "changed_register_count": len(changed),
        "delta_ps": _numeric_summary(item["delta_ps"] for item in deltas[:delta_count]),
        "changed_delta_abs_ps": _numeric_summary(abs(item["delta_ps"]) for item in changed),
        "timing_row_lhs_minus_rhs": _numeric_summary(timing_residuals),
        "binding_constraints": binding[:50],
    }


def _register_index(problem: LPProblem, register_name: str) -> int:
    for item in problem.metadata.get("registers", []):
        if item.get("name") == register_name:
            return int(item["index"])
    raise KeyError(register_name)


def _extract_constraints(
    report: dict[str, Any],
    *,
    path_type: str,
    kind: str,
    margin_ps: float,
    path_group: str | None,
    require_same_clock: bool,
) -> tuple[list[TimingConstraint], dict[str, int]]:
    checks = report.get("checks", [])
    constraints: list[TimingConstraint] = []
    dropped: dict[str, int] = {}
    if not isinstance(checks, list):
        return constraints, {"malformed_checks": 1}
    for check_index, check in enumerate(checks):
        if not isinstance(check, dict):
            _count_drop(dropped, "malformed_check")
            continue
        if check.get("path_type") != path_type:
            _count_drop(dropped, "wrong_path_type")
            continue
        if path_group is not None and check.get("path_group") != path_group:
            _count_drop(dropped, "wrong_path_group")
            continue
        if require_same_clock and check.get("source_clock") != check.get("target_clock"):
            _count_drop(dropped, "different_clock")
            continue
        startpoint = check.get("startpoint")
        endpoint = check.get("endpoint")
        launch = _pin_instance(startpoint)
        capture = _pin_instance(endpoint)
        if launch is None or capture is None:
            _count_drop(dropped, "nonsequential_endpoint")
            continue
        slack = _first_number([check.get("slack")])
        if slack is None:
            _count_drop(dropped, "missing_slack")
            continue
        constraints.append(
            TimingConstraint(
                kind=kind,
                check_index=check_index,
                launch=launch,
                capture=capture,
                slack_ps=slack / TIME_UNIT_SECONDS,
                margin_ps=margin_ps,
                path_group=_first_string([check.get("path_group")]),
                source_clock=_first_string([check.get("source_clock")]),
                target_clock=_first_string([check.get("target_clock")]),
                startpoint=str(startpoint),
                endpoint=str(endpoint),
            )
        )
    return constraints, dropped


def _pin_instance(pin: Any) -> str | None:
    if not isinstance(pin, str) or "/" not in pin:
        return None
    instance, _, leaf = pin.rpartition("/")
    if not instance or not leaf:
        return None
    return instance


def _count_drop(dropped: dict[str, int], reason: str) -> None:
    dropped[reason] = dropped.get(reason, 0) + 1


def _first_number(values: Iterable[Any]) -> float | None:
    for value in values:
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None


def _first_string(values: Iterable[Any]) -> str | None:
    for value in values:
        if value is not None:
            return str(value)
    return None


def _numeric_summary(values: Iterable[Any]) -> dict[str, Any]:
    nums = [float(value) for value in values if value is not None]
    if not nums:
        return {"count": 0}
    nums.sort()
    return {
        "count": len(nums),
        "min": nums[0],
        "median": statistics.median(nums),
        "p95": _percentile(nums, 95.0),
        "max": nums[-1],
    }


def _percentile(sorted_values: list[float], percentile: float) -> float:
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (len(sorted_values) - 1) * percentile / 100.0
    lo = int(rank)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = rank - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build an M4 useful-skew sampled LP artifact.")
    parser.add_argument("--setup-report-checks", required=True, type=Path)
    parser.add_argument("--hold-report-checks", required=True, type=Path)
    parser.add_argument("--lp-out", required=True, type=Path)
    parser.add_argument("--json-out", required=True, type=Path)
    parser.add_argument("--problem-name", default="useful-skew-lp")
    parser.add_argument("--platform")
    parser.add_argument("--design-name")
    parser.add_argument("--flow-variant")
    parser.add_argument("--skew-bound-ps", required=True, type=float)
    parser.add_argument("--setup-margin-ps", type=float, default=0.0)
    parser.add_argument("--hold-margin-ps", type=float, default=0.0)
    parser.add_argument("--path-group", default="core_clock")
    parser.add_argument("--allow-cross-clock", action="store_true")
    parser.add_argument("--abs-penalty", type=float, default=0.0)
    parser.add_argument("--common-slack-bound-ps", type=float, default=DEFAULT_COMMON_SLACK_BOUND_PS)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    setup_report = load_report_checks(args.setup_report_checks)
    hold_report = load_report_checks(args.hold_report_checks)
    source_metadata = {
        "setup_report_checks": str(args.setup_report_checks),
        "hold_report_checks": str(args.hold_report_checks),
        "platform": args.platform,
        "design_name": args.design_name,
        "flow_variant": args.flow_variant,
    }
    problem, summary = build_useful_skew_lp(
        setup_report,
        hold_report,
        skew_bound_ps=args.skew_bound_ps,
        setup_margin_ps=args.setup_margin_ps,
        hold_margin_ps=args.hold_margin_ps,
        path_group=None if args.path_group == "" else args.path_group,
        require_same_clock=not args.allow_cross_clock,
        abs_penalty=args.abs_penalty,
        common_slack_bound_ps=args.common_slack_bound_ps,
        problem_name=args.problem_name,
        source_metadata=source_metadata,
    )
    save_lp(problem, args.lp_out)
    payload = {
        **summary,
        "lp_artifact": str(args.lp_out),
        "problem": problem.summary(),
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"json_out": str(args.json_out), "lp_out": str(args.lp_out), **summary["counts"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
