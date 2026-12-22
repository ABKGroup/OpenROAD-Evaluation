from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch


REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "submission", REPO / "track_b"):
    raw = str(path)
    if raw not in sys.path:
        sys.path.insert(0, raw)

from track_b.public_vmallela_v7_quick_adapter import PublicVmallelaV7QuickAdapter
from track_c.llm_assisted_placer import (
    _apply_orientation_sidecar_to_plc,
    _clamp_to_canvas,
    _find_evaluator_plc,
    _restore_benchmark_mutable_fields,
    _restore_plc_orientations,
    _run_public_kwisatz_v2,
    _score_exact_or_inf,
    _structural_seed_sweep_failure_key,
    _snapshot_benchmark_mutable_fields,
    _snapshot_plc_orientations,
    _temporary_env,
)

import lawnmower  # noqa: E402


_FIXED_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "PYTHONHASHSEED": "42",
    "TRACK_C_KWISATZ_SEEDS": "4",
    "TRACK_C_KWISATZ_MAX_RUNTIME_S": "300",
    "TRACK_C_KWISATZ_PATIENCE_S": "45",
    "TRACK_C_KWISATZ_DISABLE_NUDGE": "0",
    "TRACK_C_KWISATZ_NUDGE_BUDGET_S": "300",
    "TRACK_C_KWISATZ_NUDGE_WORKERS": "4",
    "TRACK_C_KWISATZ_NUDGE_TRIALS": "1",
    "TRACK_C_KWISATZ_ENABLE_FLIPS": "1",
    "TRACK_C_KWISATZ_MOVE_SIGMA": "1.0",
    "TRACK_C_KWISATZ_CUDA_MEM_PCT": "90.0",
    "TRACK_C_KWISATZ_NONCUDA_GB": "0.2",
}

_DEFAULT_KWISATZ_SEEDS = (43, 7, 19, 101, 509, 313, 997)


def _set_fixed_env() -> None:
    for key, value in _FIXED_ENV.items():
        os.environ.setdefault(key, value)
    os.environ.setdefault(
        "TRACK_C_RUN_DIR",
        str(REPO / "output/track_b/runtime_public_portfolio_runtime"),
    )


def _dedup_ints(values: list[int]) -> list[int]:
    seen: set[int] = set()
    result: list[int] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def _kwisatz_seed_list() -> list[int]:
    raw = os.environ.get("TRACK_B_PORTFOLIO_SEEDS", "").strip()
    if not raw:
        legacy = os.environ.get("TRACK_B_PORTFOLIO_SEED", "").strip()
        raw = legacy or ",".join(str(seed) for seed in _DEFAULT_KWISATZ_SEEDS)
    seeds: list[int] = []
    for item in raw.replace(";", ",").split(","):
        token = item.strip()
        if not token:
            continue
        seeds.append(int(token))
    return _dedup_ints(seeds) or list(_DEFAULT_KWISATZ_SEEDS)


def _float_env(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    return float(raw)


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    return int(raw)


def _flag_env(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in {"1", "true", "yes", "on"}


def _float_list_env(name: str, default: tuple[float, ...]) -> list[float]:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return [float(value) for value in default]
    values: list[float] = []
    for item in raw.replace(";", ",").split(","):
        token = item.strip()
        if token:
            values.append(float(token))
    return values or [float(value) for value in default]


def _dynq_env(suffix: str, default: str) -> str:
    return os.environ.get(
        f"TRACK_B_PORTFOLIO_DYNQ_{suffix}",
        os.environ.get(f"TRACK_B_DYNQ_{suffix}", default),
    )


def _dynq_float_env(suffix: str, default: float) -> float:
    raw = _dynq_env(suffix, "")
    return float(raw) if str(raw).strip() else float(default)


def _dynq_int_env(suffix: str, default: int) -> int:
    raw = _dynq_env(suffix, "")
    return int(float(raw)) if str(raw).strip() else int(default)


def _load_dynamic_payload(path: Path) -> torch.Tensor:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(payload, dict) and "placement" in payload:
        payload = payload["placement"]
    if not isinstance(payload, torch.Tensor):
        raise TypeError(f"dynamic queue payload does not contain a placement tensor: {path}")
    return payload.detach().cpu().to(torch.float32)


def _terminate_process_group(pid: int, *, kill: bool = False) -> None:
    sig = signal.SIGKILL if kill else signal.SIGTERM
    try:
        os.killpg(pid, sig)
    except ProcessLookupError:
        pass
    except PermissionError:
        pass


def _screened_move_directions(include_diag: bool) -> tuple[tuple[int, int], ...]:
    directions: list[tuple[int, int]] = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    if include_diag:
        directions.extend([(1, 1), (1, -1), (-1, 1), (-1, -1)])
    return tuple(directions)


def _screened_move_default_max_macros(benchmark: Any) -> int:
    total = max(1, int(getattr(benchmark, "num_macros", 1)))
    hard = max(0, int(getattr(benchmark, "num_hard_macros", 0)))
    feature_budget = max(32, int(math.sqrt(total) * 8.0), hard * 2)
    return max(1, min(total, min(192, feature_budget)))


def _screened_move_default_shortlist(benchmark: Any) -> int:
    total = max(1, int(getattr(benchmark, "num_macros", 1)))
    return max(8, min(48, int(math.sqrt(total) * 2.0)))


def _screened_move_rank_indices(
    ctx: Any,
    *,
    include_hard: bool,
    limit: int,
) -> list[int]:
    ranked = lawnmower._ranked_indices(ctx, include_hard=include_hard)
    out: list[int] = []
    seen: set[int] = set()
    for raw_idx in ranked:
        idx = int(raw_idx)
        if idx in seen or idx < 0 or idx >= int(ctx.n_total) or bool(ctx.fixed[idx]):
            continue
        seen.add(idx)
        out.append(idx)
        if len(out) >= max(1, int(limit)):
            break
    return out


def _screened_move_candidate_key(pos: np.ndarray, idx: int) -> tuple[int, ...]:
    return tuple(np.round(pos[int(idx)] * 1000.0).astype(np.int64).tolist())


def _screened_move_candidates(
    placement: torch.Tensor,
    benchmark: Any,
    *,
    include_hard: bool,
    max_macros: int,
    steps: list[float],
    include_diag: bool,
    shortlist: int,
    per_macro: int,
    deadline: float | None = None,
) -> list[dict[str, Any]]:
    """Generate generic one-macro move candidates from a runtime placement.

    This is deliberately placement-local: it uses only the current runtime
    candidate and benchmark features, never saved placements or benchmark names.
    """

    pos = placement.detach().cpu().to(torch.float32).numpy().astype(np.float64)
    ctx = lawnmower._Context(benchmark, pos)
    proxy = lawnmower._IncrementalProxy(ctx, pos)
    base_fast = float(proxy.current_proxy)
    directions = _screened_move_directions(include_diag)
    indices = _screened_move_rank_indices(
        ctx,
        include_hard=include_hard,
        limit=max_macros,
    )
    rows: list[dict[str, Any]] = []
    seen: set[tuple[int, tuple[int, ...]]] = set()

    for idx in indices:
        if deadline is not None and time.time() >= deadline:
            break
        macro_rows: list[dict[str, Any]] = []
        for step in steps:
            if deadline is not None and time.time() >= deadline:
                break
            step_f = float(step)
            if step_f <= 0.0:
                continue
            for dx, dy in directions:
                if deadline is not None and time.time() >= deadline:
                    break
                new_xy = proxy.pos[int(idx)].copy()
                new_xy[0] += int(dx) * step_f * float(ctx.grid_w)
                new_xy[1] += int(dy) * step_f * float(ctx.grid_h)
                fast_proxy = proxy.evaluate_move([int(idx)], new_xy)
                if not math.isfinite(float(fast_proxy)):
                    continue
                trial = proxy.pos.copy()
                trial[int(idx)] = np.asarray(new_xy, dtype=np.float64).reshape(2)
                trial = ctx.clamp(trial)
                key = (int(idx), _screened_move_candidate_key(trial, int(idx)))
                if key in seen:
                    continue
                seen.add(key)
                macro_rows.append(
                    {
                        "idx": int(idx),
                        "step": step_f,
                        "dx": int(dx),
                        "dy": int(dy),
                        "fast_proxy": float(fast_proxy),
                        "fast_delta": float(fast_proxy - base_fast),
                        "base_fast_proxy": base_fast,
                        "placement_np": trial,
                    }
                )
        macro_rows.sort(key=lambda row: float(row["fast_proxy"]))
        rows.extend(macro_rows[: max(1, int(per_macro))])

    rows.sort(key=lambda row: float(row["fast_proxy"]))
    return rows[: max(1, int(shortlist))]


def _screened_move_stage_names() -> set[str]:
    raw = os.environ.get("TRACK_B_PORTFOLIO_SCREENED_MOVE_STAGE", "after_polish")
    tokens = {
        item.strip().lower().replace("-", "_")
        for item in raw.replace(";", ",").split(",")
        if item.strip()
    }
    if not tokens:
        return {"after_polish"}
    if tokens & {"both", "all"}:
        return {"before_polish", "after_polish"}
    if "before" in tokens:
        tokens.add("before_polish")
    if "after" in tokens:
        tokens.add("after_polish")
    return {token for token in tokens if token in {"before_polish", "after_polish"}}


def _dynamic_queue_stage_names() -> set[str]:
    raw = os.environ.get("TRACK_B_PORTFOLIO_DYNQ_STAGE", "after_polish")
    tokens = {
        item.strip().lower().replace("-", "_")
        for item in raw.replace(";", ",").split(",")
        if item.strip()
    }
    if not tokens:
        return {"after_polish"}
    if tokens & {"both", "all"}:
        return {"before_polish", "after_polish"}
    if "before" in tokens:
        tokens.add("before_polish")
    if "after" in tokens:
        tokens.add("after_polish")
    return {token for token in tokens if token in {"before_polish", "after_polish"}}


def _run_screened_move_stage(
    *,
    stage_name: str,
    benchmark: Any,
    rows: list[dict[str, Any]],
    overall_started: float,
    runtime_limit_s: float,
    min_remaining_s: float,
    evaluator_plc: Any | None,
    orientation_snapshot: dict[int, str],
    benchmark_snapshot: dict[str, Any],
    append_row: Any,
) -> None:
    if not _flag_env("TRACK_B_PORTFOLIO_ENABLE_SCREENED_MOVE", "0"):
        return
    stage = str(stage_name).strip().lower().replace("-", "_")
    if stage not in _screened_move_stage_names():
        return

    screened_top_k = max(1, _int_env("TRACK_B_PORTFOLIO_SCREENED_MOVE_TOP_K", 1))
    screened_min_remaining_s = _float_env(
        "TRACK_B_PORTFOLIO_SCREENED_MOVE_MIN_REMAINING_S",
        min_remaining_s,
    )
    screened_budget_s = _float_env("TRACK_B_PORTFOLIO_SCREENED_MOVE_BUDGET_S", 240.0)
    screened_exact_start_reserve_s = _float_env(
        "TRACK_B_PORTFOLIO_SCREENED_MOVE_EXACT_START_RESERVE_S",
        45.0,
    )
    screened_rounds = max(1, _int_env("TRACK_B_PORTFOLIO_SCREENED_MOVE_ROUNDS", 1))
    screened_max_exact = max(
        1,
        _int_env(
            "TRACK_B_PORTFOLIO_SCREENED_MOVE_MAX_EXACT_EVALS",
            _screened_move_default_shortlist(benchmark),
        ),
    )
    screened_include_hard = _flag_env(
        "TRACK_B_PORTFOLIO_SCREENED_MOVE_INCLUDE_HARD",
        "1",
    )
    screened_include_diag = _flag_env(
        "TRACK_B_PORTFOLIO_SCREENED_MOVE_INCLUDE_DIAG",
        "1",
    )
    screened_steps = _float_list_env(
        "TRACK_B_PORTFOLIO_SCREENED_MOVE_STEPS",
        (8.0, 4.0, 2.0, 1.0, 0.5, 0.25),
    )
    screened_max_macros = max(
        1,
        _int_env(
            "TRACK_B_PORTFOLIO_SCREENED_MOVE_MAX_MACROS",
            _screened_move_default_max_macros(benchmark),
        ),
    )
    screened_shortlist = max(
        1,
        _int_env(
            "TRACK_B_PORTFOLIO_SCREENED_MOVE_SHORTLIST",
            _screened_move_default_shortlist(benchmark),
        ),
    )
    screened_per_macro = max(
        1,
        _int_env("TRACK_B_PORTFOLIO_SCREENED_MOVE_PER_MACRO", 2),
    )
    screened_weight_env = (
        {
            "LAWNMOWER_PROXY_WL_SCALE": "1.0",
            "LAWNMOWER_PROXY_DENSITY_WEIGHT": "0.5",
            "LAWNMOWER_PROXY_CONGESTION_WEIGHT": "0.5",
        }
        if _flag_env("TRACK_B_PORTFOLIO_SCREENED_MOVE_EXACT_WEIGHTS", "1")
        else {}
    )
    finite_rows = [
        row
        for row in rows
        if row.get("placement") is not None
        and math.isfinite(float(row.get("exact_proxy", math.inf)))
    ]
    finite_rows.sort(key=lambda row: float(row["exact_proxy"]))
    stage_suffix = "" if stage == "after_polish" else f"_{stage}"
    for parent_rank, row in enumerate(finite_rows[:screened_top_k]):
        elapsed = time.time() - overall_started
        remaining = runtime_limit_s - elapsed
        parent_label = str(row.get("label") or f"parent{parent_rank}")
        label_prefix = f"{parent_label}_screened_move{stage_suffix}"
        if remaining < screened_min_remaining_s:
            _log_row(
                str(getattr(benchmark, "name", "unknown")),
                {
                    "event": "track_b_runtime_public_portfolio_skip",
                    "benchmark": str(getattr(benchmark, "name", "unknown")),
                    "label": label_prefix,
                    "stage": stage,
                    "elapsed_s": elapsed,
                    "remaining_s": remaining,
                    "runtime_limit_s": runtime_limit_s,
                    "min_remaining_s": screened_min_remaining_s,
                },
            )
            continue

        started = time.time()
        actual_budget_s = max(
            1.0,
            min(float(screened_budget_s), remaining - float(screened_min_remaining_s)),
        )
        deadline = time.time() + actual_budget_s
        orientation_path_raw = str(row.get("orientation_path") or "")
        orientation_path = Path(orientation_path_raw) if orientation_path_raw else None
        current = row["placement"].detach().cpu().to(torch.float32)
        current_exact = float(row["exact_proxy"])
        exact_evals = 0
        accepted = 0
        _log_row(
            str(getattr(benchmark, "name", "unknown")),
            {
                "event": "track_b_runtime_public_portfolio_screened_move_start",
                "benchmark": str(getattr(benchmark, "name", "unknown")),
                "stage": stage,
                "parent_label": parent_label,
                "parent_exact_proxy": current_exact,
                "parent_rank": parent_rank,
                "budget_s": actual_budget_s,
                "rounds": screened_rounds,
                "max_macros": screened_max_macros,
                "shortlist": screened_shortlist,
                "per_macro": screened_per_macro,
                "max_exact_evals": screened_max_exact,
                "exact_start_reserve_s": screened_exact_start_reserve_s,
                "steps": screened_steps,
                "include_hard": screened_include_hard,
                "include_diag": screened_include_diag,
                "exact_weight_screen": bool(screened_weight_env),
            },
        )

        try:
            with _temporary_env(screened_weight_env):
                for round_i in range(screened_rounds):
                    if time.time() >= deadline or exact_evals >= screened_max_exact:
                        break
                    screened = _screened_move_candidates(
                        current,
                        benchmark,
                        include_hard=screened_include_hard,
                        max_macros=screened_max_macros,
                        steps=screened_steps,
                        include_diag=screened_include_diag,
                        shortlist=screened_shortlist,
                        per_macro=screened_per_macro,
                        deadline=deadline,
                    )
                    if not screened:
                        _log_row(
                            str(getattr(benchmark, "name", "unknown")),
                            {
                                "event": "track_b_runtime_public_portfolio_screened_move_empty",
                                "benchmark": str(getattr(benchmark, "name", "unknown")),
                                "stage": stage,
                                "parent_label": parent_label,
                                "round": round_i,
                                "exact_evals": exact_evals,
                            },
                        )
                        break
                    round_best: tuple[float, torch.Tensor, dict[str, Any]] | None = None
                    for rank, screen_row in enumerate(screened):
                        if time.time() >= deadline or exact_evals >= screened_max_exact:
                            break
                        elapsed = time.time() - overall_started
                        remaining = runtime_limit_s - elapsed
                        required_remaining = (
                            screened_min_remaining_s
                            + screened_exact_start_reserve_s
                        )
                        if remaining < required_remaining:
                            _log_row(
                                str(getattr(benchmark, "name", "unknown")),
                                {
                                    "event": "track_b_runtime_public_portfolio_screened_move_exact_skip",
                                    "benchmark": str(getattr(benchmark, "name", "unknown")),
                                    "stage": stage,
                                    "parent_label": parent_label,
                                    "round": round_i,
                                    "rank": rank,
                                    "elapsed_s": elapsed,
                                    "remaining_s": remaining,
                                    "runtime_limit_s": runtime_limit_s,
                                    "min_remaining_s": screened_min_remaining_s,
                                    "exact_start_reserve_s": screened_exact_start_reserve_s,
                                },
                            )
                            break
                        candidate = torch.tensor(
                            np.asarray(screen_row["placement_np"], dtype=np.float32),
                            dtype=torch.float32,
                        )
                        _restore_plc_orientations(evaluator_plc, orientation_snapshot)
                        _restore_benchmark_mutable_fields(benchmark, benchmark_snapshot)
                        score, note = _score_exact_or_inf(
                            candidate,
                            benchmark,
                            orientation_path,
                        )
                        exact_evals += 1
                        label = (
                            f"{label_prefix}_p{parent_rank}_r{round_i}_"
                            f"rank{rank}_m{int(screen_row['idx'])}_"
                            f"s{float(screen_row['step']):g}_"
                            f"d{int(screen_row['dx'])}_{int(screen_row['dy'])}"
                        )
                        append_row(
                            label,
                            candidate,
                            orientation_path,
                            score,
                            (
                                f"{note}; screened_stage={stage}; "
                                f"screened_parent={parent_label}; "
                                f"screened_base_exact={current_exact}; "
                                f"screened_fast_proxy={float(screen_row['fast_proxy'])}; "
                                f"screened_fast_delta={float(screen_row['fast_delta'])}"
                            ),
                            started,
                            clamp_strategy=f"screened_move_{stage}",
                        )
                        if math.isfinite(float(score)) and float(score) < current_exact - 1.0e-9:
                            if round_best is None or float(score) < round_best[0]:
                                round_best = (float(score), candidate, screen_row)
                    if round_best is None:
                        break
                    current_exact, current, _accepted_row = round_best
                    accepted += 1
        except Exception as exc:
            append_row(
                label_prefix,
                current,
                orientation_path,
                math.inf,
                f"{type(exc).__name__}: {exc}",
                started,
                error=f"{type(exc).__name__}: {exc}",
                clamp_strategy=f"screened_move_{stage}_error",
            )
        finally:
            _log_row(
                str(getattr(benchmark, "name", "unknown")),
                {
                    "event": "track_b_runtime_public_portfolio_screened_move_done",
                    "benchmark": str(getattr(benchmark, "name", "unknown")),
                    "stage": stage,
                    "parent_label": parent_label,
                    "parent_rank": parent_rank,
                    "exact_evals": exact_evals,
                    "accepted_rounds": accepted,
                    "best_exact_proxy": current_exact,
                    "runtime_s": time.time() - started,
                },
            )
            _restore_plc_orientations(evaluator_plc, orientation_snapshot)
            _restore_benchmark_mutable_fields(benchmark, benchmark_snapshot)


def _recover_dynamic_queue_event(out_dir: Path, label: str) -> tuple[torch.Tensor | None, dict[str, Any]]:
    best: tuple[float, Path, dict[str, Any], Path] | None = None
    event_root = out_dir / label
    for event_path in event_root.glob("*_events.csv"):
        try:
            with event_path.open(newline="") as fh:
                for row in csv.DictReader(fh):
                    placement_raw = str(row.get("placement_path") or "").strip()
                    if not placement_raw:
                        continue
                    placement_path = Path(placement_raw)
                    if not placement_path.exists():
                        continue
                    try:
                        proxy = float(row.get("proxy") or row.get("best_proxy") or "inf")
                    except ValueError:
                        continue
                    if not math.isfinite(proxy):
                        continue
                    if best is None or proxy < best[0]:
                        best = (proxy, placement_path, dict(row), event_path)
        except OSError:
            continue
    if best is None:
        return None, {"event_recovery": "no finite placement event"}
    proxy, placement_path, row, event_path = best
    return _load_dynamic_payload(placement_path), {
        "event_recovery": "finite placement event",
        "event_recovery_proxy": proxy,
        "event_recovery_path": str(placement_path),
        "event_recovery_event_path": str(event_path),
        "event_recovery_label": row.get("label", ""),
    }


def _run_dynamic_queue_subprocess(
    *,
    benchmark_name: str,
    start_path: Path,
    orientation_path: Path | None,
    run_dir: Path,
    budget_s: float,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    min_queue_budget_s = _dynq_float_env("MIN_QUEUE_BUDGET_S", 300.0)
    if budget_s < min_queue_budget_s:
        return None, {
            "skipped": True,
            "reason": "insufficient dynamic queue budget",
            "budget_s": budget_s,
            "min_queue_budget_s": min_queue_budget_s,
        }

    label = f"{run_dir.name}_dynq"
    out_dir = run_dir / "dynamic_queue"
    cmd = [
        sys.executable,
        str(REPO / "scripts/dynamic_gpu_cpu_queue.py"),
        "--benchmark",
        benchmark_name,
        "--start-pt",
        str(start_path),
        "--start-dir",
        str(run_dir),
        "--run-label",
        label,
        "--out-dir",
        str(out_dir),
        "--device",
        _dynq_env("DEVICE", "cuda"),
        "--time-limit-s",
        str(max(1.0, float(budget_s))),
        "--cpu-workers",
        str(_dynq_int_env("CPU_WORKERS", 1)),
        "--producer-batches",
        str(_dynq_int_env("PRODUCER_BATCHES", 6)),
        "--producer-limit",
        str(_dynq_int_env("PRODUCER_LIMIT", 40)),
        "--producer-min-deadline-s",
        str(_dynq_float_env("PRODUCER_MIN_DEADLINE_S", 160.0)),
        "--producer-time-budget-s",
        str(_dynq_float_env("PRODUCER_TIME_BUDGET_S", 170.0)),
        "--initial-dp-iters",
        _dynq_env("INITIAL_DP_ITERS", "0"),
        "--initial-fast-score",
        _dynq_env("INITIAL_FAST_SCORE", "0"),
        "--initial-primer-only",
        _dynq_env("INITIAL_PRIMER_ONLY", "1"),
        "--dp-iters",
        _dynq_env("DP_ITERS", "0"),
        "--dp-blends",
        _dynq_env("DP_BLENDS", "0.08,0.16,0.32,0.55"),
        "--dp-specs",
        _dynq_env(
            "DP_SPECS",
            "adam:0.010:4.0:1.00:0.35:0.00,adam:0.014:6.0:0.80:0.20:0.00,"
            "nesterov:0.035:3.0:1.35:0.12:0.00,nesterov:0.026:5.0:0.85:0.25:0.00",
        ),
        "--dp-specs-per-batch",
        _dynq_env("DP_SPECS_PER_BATCH", "0"),
        "--route-limit",
        str(_dynq_int_env("ROUTE_LIMIT", 48)),
        "--route-macro-top-k",
        str(_dynq_int_env("ROUTE_MACRO_TOP_K", 160)),
        "--route-variant-count",
        str(_dynq_int_env("ROUTE_VARIANT_COUNT", 4)),
        "--route-variant-step",
        str(_dynq_int_env("ROUTE_VARIANT_STEP", 19)),
        "--route-variant-pool-factor",
        str(_dynq_int_env("ROUTE_VARIANT_POOL_FACTOR", 4)),
        "--exact-probe-top-k",
        str(_dynq_int_env("EXACT_PROBE_TOP_K", 8)),
        "--queue-capacity",
        str(_dynq_int_env("QUEUE_CAPACITY", 72)),
        "--chunk-iters",
        str(_dynq_int_env("CHUNK_ITERS", 3500)),
        "--max-chunks",
        str(_dynq_int_env("MAX_CHUNKS", 2)),
        "--worker-exact-every-chunks",
        str(_dynq_int_env("WORKER_EXACT_EVERY_CHUNKS", 2)),
        "--worker-exact-mode",
        _dynq_env("WORKER_EXACT_MODE", "periodic"),
        "--worker-start-exact-mode",
        _dynq_env("WORKER_START_EXACT_MODE", "first_chunk"),
        "--refine-seeds",
        _dynq_env("REFINE_SEEDS", "97117,97159"),
        "--hard-move-probs",
        _dynq_env("HARD_MOVE_PROBS", "0.04,0.08"),
        "--hard-sigma-starts",
        _dynq_env("HARD_SIGMA_STARTS", "0.00002,0.00006,0.00012"),
        "--soft-sigma-starts",
        _dynq_env("SOFT_SIGMA_STARTS", "0.00025,0.0008,0.0018"),
        "--congestion-weights",
        _dynq_env("CONGESTION_WEIGHTS", "0.55,0.75"),
        "--density-weights",
        _dynq_env("DENSITY_WEIGHTS", "0.45,0.60"),
        "--graph-tether-prob",
        _dynq_env("GRAPH_TETHER_PROB", "0.04"),
        "--graph-tether-strength",
        _dynq_env("GRAPH_TETHER_STRENGTH", "0.08"),
        "--graph-tether-max-pins",
        _dynq_env("GRAPH_TETHER_MAX_PINS", "192"),
        "--retire-margin",
        _dynq_env("RETIRE_MARGIN", "0.0015"),
        "--worker-start-retire-margin",
        _dynq_env("WORKER_START_RETIRE_MARGIN", "0.0015"),
    ]
    if orientation_path is not None:
        cmd.extend(["--orientation-path", str(orientation_path)])

    log_path = run_dir / "dynamic_queue_subprocess.log"
    request_path = run_dir / "dynamic_queue_request.json"
    request_path.write_text(
        json.dumps(
            {
                "benchmark": benchmark_name,
                "start_path": str(start_path),
                "orientation_path": "" if orientation_path is None else str(orientation_path),
                "budget_s": budget_s,
                "cmd": cmd,
            },
            indent=2,
            sort_keys=True,
        )
    )

    run_env = {
        **os.environ,
        "MACRO_PLACE_ROOT": os.environ.get("MACRO_PLACE_ROOT", "./challenge"),
        "MPLCONFIGDIR": os.environ.get("MPLCONFIGDIR", "/tmp/mplconfig"),
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "TORCH_NUM_THREADS": "1",
        "TORCH_NUM_INTEROP_THREADS": "1",
        "PYTHONHASHSEED": "42",
    }
    timeout_s = max(1, int(float(budget_s) + _dynq_float_env("SUBPROCESS_GRACE_S", 30.0)))
    started = time.time()
    returncode: int | None = None
    timed_out = False
    proc: subprocess.Popen[str] | None = None
    try:
        with log_path.open("w") as log:
            proc = subprocess.Popen(
                cmd,
                cwd=str(REPO),
                env=run_env,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
            try:
                returncode = int(proc.wait(timeout=timeout_s))
            except subprocess.TimeoutExpired:
                timed_out = True
                _terminate_process_group(proc.pid)
                try:
                    returncode = int(proc.wait(timeout=5.0))
                except subprocess.TimeoutExpired:
                    _terminate_process_group(proc.pid, kill=True)
                    returncode = 124
    except subprocess.TimeoutExpired:
        timed_out = True
        returncode = 124
    finally:
        if proc is not None and _flag_env("TRACK_B_PORTFOLIO_DYNQ_CLEANUP_PROCESS_GROUP", "1"):
            _terminate_process_group(proc.pid)

    summary_path = out_dir / label / f"{label}_summary.json"
    summary: dict[str, Any] = {
        "returncode": returncode,
        "runtime_s": time.time() - started,
        "summary_path": str(summary_path),
        "log_path": str(log_path),
        "request_path": str(request_path),
        "timed_out": timed_out,
        "timeout_s": timeout_s,
    }
    if not summary_path.exists():
        recovered, recovery = _recover_dynamic_queue_event(out_dir, label)
        return recovered, {
            **summary,
            **recovery,
            "error": "dynamic queue summary missing",
        }
    data = json.loads(summary_path.read_text())
    summary.update(data)
    best_path = Path(str(data.get("best_path", "")))
    if not best_path.exists():
        recovered, recovery = _recover_dynamic_queue_event(out_dir, label)
        return recovered, {
            **summary,
            **recovery,
            "error": "dynamic queue best path missing",
        }
    return _load_dynamic_payload(best_path), summary


def _run_dynamic_queue_stage(
    *,
    stage_name: str,
    benchmark: Any,
    rows: list[dict[str, Any]],
    overall_started: float,
    runtime_limit_s: float,
    min_remaining_s: float,
    evaluator_plc: Any | None,
    orientation_snapshot: dict[int, str],
    benchmark_snapshot: dict[str, Any],
    append_row: Any,
) -> None:
    if not _flag_env("TRACK_B_PORTFOLIO_ENABLE_DYNAMIC_QUEUE", "0"):
        return
    stage = str(stage_name).strip().lower().replace("-", "_")
    if stage not in _dynamic_queue_stage_names():
        return

    benchmark_name = str(getattr(benchmark, "name", "unknown"))
    dynq_top_k = max(1, _int_env("TRACK_B_PORTFOLIO_DYNQ_TOP_K", 1))
    dynq_min_remaining_s = _float_env(
        "TRACK_B_PORTFOLIO_DYNQ_MIN_REMAINING_S",
        min(120.0, max(30.0, float(min_remaining_s))),
    )
    dynq_budget_s = _float_env("TRACK_B_PORTFOLIO_DYNQ_BUDGET_S", 600.0)
    root = Path(
        os.environ.get(
            "TRACK_B_PORTFOLIO_DYNQ_RUN_ROOT",
            str(REPO / "output/track_b/runtime_public_portfolio_dynamic_queue"),
        )
    )
    label_root = os.environ.get("TRACK_B_PORTFOLIO_DYNQ_LABEL", "runtime_public_portfolio_dynq")

    finite_rows = [
        row
        for row in rows
        if row.get("placement") is not None
        and math.isfinite(float(row.get("exact_proxy", math.inf)))
    ]
    finite_rows.sort(key=lambda row: float(row["exact_proxy"]))
    if not finite_rows:
        _log_row(
            benchmark_name,
            {
                "event": "track_b_runtime_public_portfolio_dynamic_queue_skip",
                "benchmark": benchmark_name,
                "reason": "no finite parent rows",
            },
        )
        return

    for parent_rank, row in enumerate(finite_rows[:dynq_top_k]):
        elapsed = time.time() - overall_started
        remaining = runtime_limit_s - elapsed
        parent_label = str(row.get("label") or f"parent{parent_rank}")
        stage_suffix = "" if stage == "after_polish" else f"_{stage}"
        label = f"{parent_label}_dynamic_queue{stage_suffix}"
        if remaining < dynq_min_remaining_s:
            _log_row(
                benchmark_name,
                {
                    "event": "track_b_runtime_public_portfolio_skip",
                    "benchmark": benchmark_name,
                    "label": label,
                    "elapsed_s": elapsed,
                    "remaining_s": remaining,
                    "runtime_limit_s": runtime_limit_s,
                    "min_remaining_s": dynq_min_remaining_s,
                },
            )
            continue

        actual_budget_s = max(1.0, min(float(dynq_budget_s), remaining - dynq_min_remaining_s))
        run_dir = root / f"{label_root}_{benchmark_name}_{os.getpid()}_{time.time_ns()}_p{parent_rank}"
        run_dir.mkdir(parents=True, exist_ok=True)
        orientation_path_raw = str(row.get("orientation_path") or "")
        orientation_path = Path(orientation_path_raw) if orientation_path_raw else None
        start_path = run_dir / "start.pt"
        parent_placement = row["placement"].detach().cpu().to(torch.float32)
        torch.save(parent_placement, start_path)
        started = time.time()
        _log_row(
            benchmark_name,
            {
                "event": "track_b_runtime_public_portfolio_dynamic_queue_start",
                "benchmark": benchmark_name,
                "stage": stage,
                "parent_label": parent_label,
                "parent_rank": parent_rank,
                "parent_exact_proxy": float(row["exact_proxy"]),
                "budget_s": actual_budget_s,
                "run_dir": str(run_dir),
                "start_path": str(start_path),
                "orientation_path": "" if orientation_path is None else str(orientation_path),
            },
        )

        try:
            dynq_placement, dynq_summary = _run_dynamic_queue_subprocess(
                benchmark_name=benchmark_name,
                start_path=start_path,
                orientation_path=orientation_path,
                run_dir=run_dir,
                budget_s=actual_budget_s,
            )
            (run_dir / "dynamic_queue_stage_summary.json").write_text(
                json.dumps(dynq_summary, indent=2, sort_keys=True)
            )
            if dynq_placement is None:
                append_row(
                    label,
                    parent_placement,
                    orientation_path,
                    math.inf,
                    f"dynamic_queue_no_result; summary={json.dumps(dynq_summary, sort_keys=True)[:1200]}",
                    started,
                    error=str(dynq_summary.get("error") or dynq_summary.get("reason") or "dynamic queue produced no placement"),
                    clamp_strategy="dynamic_queue_error",
                )
                continue

            variants: list[tuple[str, torch.Tensor]]
            if orientation_path is None:
                variants = [("normal_bounds", _clamp_to_canvas(dynq_placement, benchmark))]
            else:
                variants = [
                    ("normal_bounds", _clamp_to_canvas(dynq_placement, benchmark)),
                    ("maxside_bounds", _clamp_orientation_safe_to_canvas(dynq_placement, benchmark)),
                ]
            for suffix, prepared in variants:
                _restore_plc_orientations(evaluator_plc, orientation_snapshot)
                _restore_benchmark_mutable_fields(benchmark, benchmark_snapshot)
                score, note = _score_exact_or_inf(prepared, benchmark, orientation_path)
                append_row(
                    f"{label}_{suffix}",
                    prepared,
                    orientation_path,
                    score,
                    (
                        f"{note}; dynamic_queue_parent={parent_label}; "
                        f"dynamic_queue_stage={stage}; "
                        f"dynamic_queue_parent_exact={float(row['exact_proxy'])}; "
                        f"dynamic_queue_summary={json.dumps(dynq_summary, sort_keys=True)[:1200]}"
                    ),
                    started,
                    clamp_strategy=f"dynamic_queue_{suffix}",
                )
        except Exception as exc:
            append_row(
                label,
                parent_placement,
                orientation_path,
                math.inf,
                f"{type(exc).__name__}: {exc}",
                started,
                error=f"{type(exc).__name__}: {exc}",
                clamp_strategy="dynamic_queue_error",
            )
        finally:
            _log_row(
                benchmark_name,
                {
                    "event": "track_b_runtime_public_portfolio_dynamic_queue_done",
                    "benchmark": benchmark_name,
                    "stage": stage,
                    "parent_label": parent_label,
                    "parent_rank": parent_rank,
                    "runtime_s": time.time() - started,
                    "run_dir": str(run_dir),
                },
            )
            _restore_plc_orientations(evaluator_plc, orientation_snapshot)
            _restore_benchmark_mutable_fields(benchmark, benchmark_snapshot)


def _log_row(benchmark: str, row: dict[str, Any]) -> None:
    raw = os.environ.get("TRACK_B_PORTFOLIO_LOG_DIR", "").strip()
    log_dir = Path(raw) if raw else REPO / "output/track_b/runtime_public_portfolio_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"{benchmark}.{os.getpid()}.jsonl"
    with path.open("a") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")


def _debug_live_score(
    placement: torch.Tensor,
    benchmark: Any,
    plc: Any | None,
) -> dict[str, Any]:
    if plc is None:
        return {"live_plc_found": False}
    try:
        from macro_place.objective import compute_proxy_cost
        from macro_place.utils import validate_placement

        prepared = placement.detach().cpu().to(torch.float32)
        is_valid, violations = validate_placement(prepared, benchmark)
        costs = compute_proxy_cost(prepared, benchmark, plc)
        return {
            "live_plc_found": True,
            "live_proxy": float(costs["proxy_cost"]),
            "live_wirelength": float(costs["wirelength_cost"]),
            "live_density": float(costs["density_cost"]),
            "live_congestion": float(costs["congestion_cost"]),
            "live_overlaps": int(costs["overlap_count"]),
            "live_valid": bool(is_valid and int(costs["overlap_count"]) == 0),
            "live_violations": "; ".join(violations[:5]),
        }
    except Exception as exc:
        return {
            "live_plc_found": True,
            "live_score_error": f"{type(exc).__name__}: {exc}",
        }


def _clamp_orientation_safe_to_canvas(placement: torch.Tensor, benchmark: Any) -> torch.Tensor:
    """Clamp centers so either width/height orientation stays inside the canvas."""

    result = _clamp_to_canvas(placement, benchmark)
    sizes = benchmark.macro_sizes.detach().cpu().to(torch.float32)
    max_side = torch.maximum(sizes[:, 0], sizes[:, 1]).to(result.device)
    eps = float(os.environ.get("TRACK_C_CANVAS_CLAMP_EPS", "1e-4"))
    x_low = max_side / 2 + eps
    x_high = result.new_full((result.shape[0],), float(benchmark.canvas_width)) - max_side / 2 - eps
    y_low = max_side / 2 + eps
    y_high = result.new_full((result.shape[0],), float(benchmark.canvas_height)) - max_side / 2 - eps
    x_mid = result.new_full((result.shape[0],), float(benchmark.canvas_width) / 2.0)
    y_mid = result.new_full((result.shape[0],), float(benchmark.canvas_height) / 2.0)
    result[:, 0] = torch.minimum(
        torch.maximum(result[:, 0], torch.minimum(x_low, x_mid)),
        torch.maximum(x_high, x_mid),
    )
    result[:, 1] = torch.minimum(
        torch.maximum(result[:, 1], torch.minimum(y_low, y_mid)),
        torch.maximum(y_high, y_mid),
    )

    fixed_mask = benchmark.macro_fixed.detach().cpu().to(torch.bool)
    if fixed_mask.any():
        result[fixed_mask] = benchmark.macro_positions.detach().cpu().to(torch.float32)[fixed_mask]
    return result


class RuntimePublicPortfolioAdapter:
    """Fixed from-scratch public-method portfolio for Track B.

    This is a coherent method: every benchmark runs the same candidate list,
    exact-scores the candidates at runtime, and returns the best valid result.
    It does not read saved placements or branch on benchmark names.
    """

    def __init__(self) -> None:
        _set_fixed_env()
        self._v7 = PublicVmallelaV7QuickAdapter()
        self.last_decision: dict[str, Any] = {}

    def _candidate_rows(self, benchmark: Any) -> list[dict[str, Any]]:
        overall_started = time.time()
        runtime_limit_s = _float_env("TRACK_B_PORTFOLIO_WALL_S", 3300.0)
        min_remaining_s = _float_env("TRACK_B_PORTFOLIO_MIN_REMAINING_S", 650.0)
        evaluator_plc = _find_evaluator_plc()
        orientation_snapshot = _snapshot_plc_orientations(evaluator_plc, benchmark)
        benchmark_snapshot = _snapshot_benchmark_mutable_fields(benchmark)
        rows: list[dict[str, Any]] = []

        def append_row(
            label: str,
            placement: torch.Tensor | None,
            orientation_path: Path | None,
            score: float,
            note: str,
            started: float,
            error: str = "",
            clamp_strategy: str = "",
        ) -> None:
            row = {
                "event": "track_b_runtime_public_portfolio_candidate",
                "benchmark": str(getattr(benchmark, "name", "unknown")),
                "label": label,
                "exact_proxy": score,
                "note": note,
                "runtime_s": time.time() - started,
                "orientation_path": "" if orientation_path is None else str(orientation_path),
                "clamp_strategy": clamp_strategy,
                "error": error,
                "placement": placement,
            }
            rows.append(row)
            _log_row(
                str(getattr(benchmark, "name", "unknown")),
                {key: value for key, value in row.items() if key != "placement"},
            )

        def run_candidate(label: str, fn: Any) -> None:
            _restore_plc_orientations(evaluator_plc, orientation_snapshot)
            _restore_benchmark_mutable_fields(benchmark, benchmark_snapshot)
            started = time.time()
            placement: torch.Tensor | None = None
            orientation_path: Path | None = None
            error = ""
            try:
                placement, orientation_path = fn()
                if orientation_path is None:
                    placement = _clamp_to_canvas(placement, benchmark)
                    score, note = _score_exact_or_inf(placement, benchmark, orientation_path)
                    append_row(
                        label,
                        placement,
                        orientation_path,
                        score,
                        note,
                        started,
                        clamp_strategy="normal_bounds",
                    )
                else:
                    for suffix, prepared in (
                        ("normal_bounds", _clamp_to_canvas(placement, benchmark)),
                        ("maxside_bounds", _clamp_orientation_safe_to_canvas(placement, benchmark)),
                    ):
                        _restore_plc_orientations(evaluator_plc, orientation_snapshot)
                        _restore_benchmark_mutable_fields(benchmark, benchmark_snapshot)
                        score, note = _score_exact_or_inf(prepared, benchmark, orientation_path)
                        append_row(
                            f"{label}_{suffix}",
                            prepared,
                            orientation_path,
                            score,
                            note,
                            started,
                            clamp_strategy=suffix,
                        )
            except Exception as exc:
                score = math.inf
                note = f"{type(exc).__name__}: {exc}"
                error = note
                append_row(
                    label,
                    placement,
                    orientation_path,
                    score,
                    note,
                    started,
                    error=error,
                    clamp_strategy="error",
                )
            _restore_plc_orientations(evaluator_plc, orientation_snapshot)
            _restore_benchmark_mutable_fields(benchmark, benchmark_snapshot)

        def maybe_run_candidate(
            label: str,
            fn: Any,
            *,
            min_remaining_override_s: float | None = None,
        ) -> None:
            elapsed = time.time() - overall_started
            remaining = runtime_limit_s - elapsed
            required_remaining = (
                min_remaining_s
                if min_remaining_override_s is None
                else float(min_remaining_override_s)
            )
            if remaining < required_remaining:
                _log_row(
                    str(getattr(benchmark, "name", "unknown")),
                    {
                        "event": "track_b_runtime_public_portfolio_skip",
                        "benchmark": str(getattr(benchmark, "name", "unknown")),
                        "label": label,
                        "elapsed_s": elapsed,
                        "remaining_s": remaining,
                        "runtime_limit_s": runtime_limit_s,
                        "min_remaining_s": required_remaining,
                    },
                )
                return
            run_candidate(label, fn)

        def best_finite_proxy() -> float:
            best = math.inf
            for row in rows:
                score = row.get("exact_proxy", math.inf)
                if isinstance(score, (int, float)) and math.isfinite(float(score)):
                    best = min(best, float(score))
            return best

        early_stop_proxy = _float_env("TRACK_B_PORTFOLIO_EARLY_STOP_PROXY", math.inf)
        early_stop_hit = False
        seeds = _kwisatz_seed_list()
        abort_same_structural_invalids = max(
            0,
            _int_env("TRACK_B_PORTFOLIO_ABORT_SAME_STRUCTURAL_INVALID_SEEDS", 2),
        )
        repeated_failure_key = ""
        repeated_failure_count = 0
        for seed_index, seed in enumerate(seeds):
            rows_before_seed = len(rows)
            maybe_run_candidate(
                f"public_kwisatz_v2_light_seed{seed}_clamped",
                lambda seed=seed: _run_public_kwisatz_v2(benchmark, seed),
            )
            current_best = best_finite_proxy()
            if math.isfinite(early_stop_proxy) and current_best <= early_stop_proxy:
                early_stop_hit = True
                _log_row(
                    str(getattr(benchmark, "name", "unknown")),
                    {
                        "event": "track_b_runtime_public_portfolio_early_stop",
                        "benchmark": str(getattr(benchmark, "name", "unknown")),
                        "after_seed": seed,
                        "best_exact_proxy": current_best,
                        "threshold": early_stop_proxy,
                        "remaining_seeds": seeds[seed_index + 1 :],
                    },
                )
                break
            seed_rows = rows[rows_before_seed:]
            seed_failure_keys = {
                _structural_seed_sweep_failure_key(str(row.get("note", "")))
                for row in seed_rows
                if row.get("placement") is not None
                and not math.isfinite(float(row.get("exact_proxy", math.inf)))
            }
            seed_failure_keys.discard("")
            if (
                not math.isfinite(current_best)
                and len(seed_failure_keys) == 1
                and seed_rows
            ):
                failure_key = next(iter(seed_failure_keys))
                if failure_key == repeated_failure_key:
                    repeated_failure_count += 1
                else:
                    repeated_failure_key = failure_key
                    repeated_failure_count = 1
                if abort_same_structural_invalids and repeated_failure_count >= abort_same_structural_invalids:
                    _log_row(
                        str(getattr(benchmark, "name", "unknown")),
                        {
                            "event": "track_b_runtime_public_portfolio_seed_abort",
                            "benchmark": str(getattr(benchmark, "name", "unknown")),
                            "reason": "repeated structural invalids",
                            "failure_key": failure_key,
                            "failure_count": repeated_failure_count,
                            "abort_after": abort_same_structural_invalids,
                            "after_seed": seed,
                            "remaining_seeds": seeds[seed_index + 1 :],
                        },
                    )
                    break
            elif math.isfinite(current_best):
                repeated_failure_key = ""
                repeated_failure_count = 0
        if not early_stop_hit:
            maybe_run_candidate(
                "public_vmallela_v7_quick_clamped",
                lambda: (self._v7.place(benchmark), None),
                min_remaining_override_s=_float_env(
                    "TRACK_B_PORTFOLIO_V7_MIN_REMAINING_S",
                    1100.0,
                ),
            )

        if not early_stop_hit:
            _run_screened_move_stage(
                stage_name="before_polish",
                benchmark=benchmark,
                rows=rows,
                overall_started=overall_started,
                runtime_limit_s=runtime_limit_s,
                min_remaining_s=min_remaining_s,
                evaluator_plc=evaluator_plc,
                orientation_snapshot=orientation_snapshot,
                benchmark_snapshot=benchmark_snapshot,
                append_row=append_row,
            )

        if not early_stop_hit:
            _run_dynamic_queue_stage(
                stage_name="before_polish",
                benchmark=benchmark,
                rows=rows,
                overall_started=overall_started,
                runtime_limit_s=runtime_limit_s,
                min_remaining_s=min_remaining_s,
                evaluator_plc=evaluator_plc,
                orientation_snapshot=orientation_snapshot,
                benchmark_snapshot=benchmark_snapshot,
                append_row=append_row,
            )

        if (
            not early_stop_hit
            and _flag_env("TRACK_B_PORTFOLIO_ENABLE_LAWNMOWER_POLISH", "0")
        ):
            polish_top_k = max(1, _int_env("TRACK_B_PORTFOLIO_POLISH_TOP_K", 1))
            polish_min_remaining_s = _float_env(
                "TRACK_B_PORTFOLIO_POLISH_MIN_REMAINING_S",
                min_remaining_s,
            )
            polish_budget_s = _float_env("TRACK_B_PORTFOLIO_POLISH_BUDGET_S", 180.0)
            finite_rows = [
                row
                for row in rows
                if row.get("placement") is not None
                and math.isfinite(float(row.get("exact_proxy", math.inf)))
            ]
            finite_rows.sort(key=lambda row: float(row["exact_proxy"]))
            for rank, row in enumerate(finite_rows[:polish_top_k]):
                elapsed = time.time() - overall_started
                remaining = runtime_limit_s - elapsed
                label = f"{row['label']}_lawnmower_polish"
                if remaining < polish_min_remaining_s:
                    _log_row(
                        str(getattr(benchmark, "name", "unknown")),
                        {
                            "event": "track_b_runtime_public_portfolio_skip",
                            "benchmark": str(getattr(benchmark, "name", "unknown")),
                            "label": label,
                            "elapsed_s": elapsed,
                            "remaining_s": remaining,
                            "runtime_limit_s": runtime_limit_s,
                            "min_remaining_s": polish_min_remaining_s,
                        },
                    )
                    continue
                started = time.time()
                orientation_path_raw = str(row.get("orientation_path") or "")
                orientation_path = Path(orientation_path_raw) if orientation_path_raw else None
                actual_budget_s = max(
                    1.0,
                    min(float(polish_budget_s), remaining - float(polish_min_remaining_s)),
                )
                try:
                    with _temporary_env(
                        {
                            "LAWNMOWER_MAX_SECONDS": str(actual_budget_s),
                            "LAWNMOWER_MAX_REFINED_STARTS": os.environ.get(
                                "TRACK_B_PORTFOLIO_POLISH_REFINED_STARTS",
                                "2",
                            ),
                            "LAWNMOWER_CD_MAX_SWEEPS_PER_STEP": os.environ.get(
                                "TRACK_B_PORTFOLIO_POLISH_CD_SWEEPS",
                                "2",
                            ),
                            "LAWNMOWER_CD_MAX_ACCEPTS": os.environ.get(
                                "TRACK_B_PORTFOLIO_POLISH_CD_ACCEPTS",
                                "256",
                            ),
                            "LAWNMOWER_FINAL_CD_MAX_ACCEPTS": os.environ.get(
                                "TRACK_B_PORTFOLIO_POLISH_FINAL_CD_ACCEPTS",
                                "256",
                            ),
                            "LAWNMOWER_PAIR_POLISH_MAX_ACCEPTS": os.environ.get(
                                "TRACK_B_PORTFOLIO_POLISH_PAIR_ACCEPTS",
                                "2",
                            ),
                            "LAWNMOWER_HESSIAN_MAX_ACCEPTS": os.environ.get(
                                "TRACK_B_PORTFOLIO_POLISH_HESSIAN_ACCEPTS",
                                "4",
                            ),
                            "LAWNMOWER_SA_ITERS": os.environ.get(
                                "TRACK_B_PORTFOLIO_POLISH_SA_ITERS",
                                "0",
                            ),
                        }
                    ):
                        polished, stats = lawnmower.refine_lawnmower(
                            row["placement"],
                            benchmark,
                            seed=_int_env("TRACK_B_PORTFOLIO_POLISH_SEED", 43) + rank,
                        )
                    _restore_plc_orientations(evaluator_plc, orientation_snapshot)
                    _restore_benchmark_mutable_fields(benchmark, benchmark_snapshot)
                    prepared = _clamp_to_canvas(polished, benchmark)
                    score, note = _score_exact_or_inf(prepared, benchmark, orientation_path)
                    append_row(
                        label,
                        prepared,
                        orientation_path,
                        score,
                        f"{note}; lawnmower={stats.reason}",
                        started,
                        clamp_strategy="lawnmower_polish",
                    )
                except Exception as exc:
                    append_row(
                        label,
                        row.get("placement"),
                        orientation_path,
                        math.inf,
                        f"{type(exc).__name__}: {exc}",
                        started,
                        error=f"{type(exc).__name__}: {exc}",
                        clamp_strategy="lawnmower_polish_error",
                    )
                _restore_plc_orientations(evaluator_plc, orientation_snapshot)
                _restore_benchmark_mutable_fields(benchmark, benchmark_snapshot)

        if (
            not early_stop_hit
            and _flag_env("TRACK_B_PORTFOLIO_ENABLE_SCREENED_MOVE", "0")
            and "after_polish" in _screened_move_stage_names()
        ):
            screened_top_k = max(1, _int_env("TRACK_B_PORTFOLIO_SCREENED_MOVE_TOP_K", 1))
            screened_min_remaining_s = _float_env(
                "TRACK_B_PORTFOLIO_SCREENED_MOVE_MIN_REMAINING_S",
                min_remaining_s,
            )
            screened_budget_s = _float_env("TRACK_B_PORTFOLIO_SCREENED_MOVE_BUDGET_S", 240.0)
            screened_exact_start_reserve_s = _float_env(
                "TRACK_B_PORTFOLIO_SCREENED_MOVE_EXACT_START_RESERVE_S",
                45.0,
            )
            screened_rounds = max(1, _int_env("TRACK_B_PORTFOLIO_SCREENED_MOVE_ROUNDS", 1))
            screened_max_exact = max(
                1,
                _int_env(
                    "TRACK_B_PORTFOLIO_SCREENED_MOVE_MAX_EXACT_EVALS",
                    _screened_move_default_shortlist(benchmark),
                ),
            )
            screened_include_hard = _flag_env(
                "TRACK_B_PORTFOLIO_SCREENED_MOVE_INCLUDE_HARD",
                "1",
            )
            screened_include_diag = _flag_env(
                "TRACK_B_PORTFOLIO_SCREENED_MOVE_INCLUDE_DIAG",
                "1",
            )
            screened_steps = _float_list_env(
                "TRACK_B_PORTFOLIO_SCREENED_MOVE_STEPS",
                (8.0, 4.0, 2.0, 1.0, 0.5, 0.25),
            )
            screened_max_macros = max(
                1,
                _int_env(
                    "TRACK_B_PORTFOLIO_SCREENED_MOVE_MAX_MACROS",
                    _screened_move_default_max_macros(benchmark),
                ),
            )
            screened_shortlist = max(
                1,
                _int_env(
                    "TRACK_B_PORTFOLIO_SCREENED_MOVE_SHORTLIST",
                    _screened_move_default_shortlist(benchmark),
                ),
            )
            screened_per_macro = max(
                1,
                _int_env("TRACK_B_PORTFOLIO_SCREENED_MOVE_PER_MACRO", 2),
            )
            screened_weight_env = (
                {
                    "LAWNMOWER_PROXY_WL_SCALE": "1.0",
                    "LAWNMOWER_PROXY_DENSITY_WEIGHT": "0.5",
                    "LAWNMOWER_PROXY_CONGESTION_WEIGHT": "0.5",
                }
                if _flag_env("TRACK_B_PORTFOLIO_SCREENED_MOVE_EXACT_WEIGHTS", "1")
                else {}
            )
            finite_rows = [
                row
                for row in rows
                if row.get("placement") is not None
                and math.isfinite(float(row.get("exact_proxy", math.inf)))
            ]
            finite_rows.sort(key=lambda row: float(row["exact_proxy"]))
            for parent_rank, row in enumerate(finite_rows[:screened_top_k]):
                elapsed = time.time() - overall_started
                remaining = runtime_limit_s - elapsed
                parent_label = str(row.get("label") or f"parent{parent_rank}")
                label_prefix = f"{parent_label}_screened_move"
                if remaining < screened_min_remaining_s:
                    _log_row(
                        str(getattr(benchmark, "name", "unknown")),
                        {
                            "event": "track_b_runtime_public_portfolio_skip",
                            "benchmark": str(getattr(benchmark, "name", "unknown")),
                            "label": label_prefix,
                            "elapsed_s": elapsed,
                            "remaining_s": remaining,
                            "runtime_limit_s": runtime_limit_s,
                            "min_remaining_s": screened_min_remaining_s,
                        },
                    )
                    continue

                started = time.time()
                actual_budget_s = max(
                    1.0,
                    min(float(screened_budget_s), remaining - float(screened_min_remaining_s)),
                )
                deadline = time.time() + actual_budget_s
                orientation_path_raw = str(row.get("orientation_path") or "")
                orientation_path = Path(orientation_path_raw) if orientation_path_raw else None
                current = row["placement"].detach().cpu().to(torch.float32)
                current_exact = float(row["exact_proxy"])
                exact_evals = 0
                accepted = 0
                _log_row(
                    str(getattr(benchmark, "name", "unknown")),
                    {
                        "event": "track_b_runtime_public_portfolio_screened_move_start",
                        "benchmark": str(getattr(benchmark, "name", "unknown")),
                        "parent_label": parent_label,
                        "parent_exact_proxy": current_exact,
                        "parent_rank": parent_rank,
                        "budget_s": actual_budget_s,
                        "rounds": screened_rounds,
                        "max_macros": screened_max_macros,
                        "shortlist": screened_shortlist,
                        "per_macro": screened_per_macro,
                        "max_exact_evals": screened_max_exact,
                        "exact_start_reserve_s": screened_exact_start_reserve_s,
                        "steps": screened_steps,
                        "include_hard": screened_include_hard,
                        "include_diag": screened_include_diag,
                        "exact_weight_screen": bool(screened_weight_env),
                    },
                )

                try:
                    with _temporary_env(screened_weight_env):
                        for round_i in range(screened_rounds):
                            if time.time() >= deadline or exact_evals >= screened_max_exact:
                                break
                            screened = _screened_move_candidates(
                                current,
                                benchmark,
                                include_hard=screened_include_hard,
                                max_macros=screened_max_macros,
                                steps=screened_steps,
                                include_diag=screened_include_diag,
                                shortlist=screened_shortlist,
                                per_macro=screened_per_macro,
                                deadline=deadline,
                            )
                            if not screened:
                                _log_row(
                                    str(getattr(benchmark, "name", "unknown")),
                                    {
                                        "event": "track_b_runtime_public_portfolio_screened_move_empty",
                                        "benchmark": str(getattr(benchmark, "name", "unknown")),
                                        "parent_label": parent_label,
                                        "round": round_i,
                                        "exact_evals": exact_evals,
                                    },
                                )
                                break
                            round_best: tuple[float, torch.Tensor, dict[str, Any]] | None = None
                            for rank, screen_row in enumerate(screened):
                                if time.time() >= deadline or exact_evals >= screened_max_exact:
                                    break
                                elapsed = time.time() - overall_started
                                remaining = runtime_limit_s - elapsed
                                required_remaining = (
                                    screened_min_remaining_s
                                    + screened_exact_start_reserve_s
                                )
                                if remaining < required_remaining:
                                    _log_row(
                                        str(getattr(benchmark, "name", "unknown")),
                                        {
                                            "event": "track_b_runtime_public_portfolio_screened_move_exact_skip",
                                            "benchmark": str(getattr(benchmark, "name", "unknown")),
                                            "parent_label": parent_label,
                                            "round": round_i,
                                            "rank": rank,
                                            "elapsed_s": elapsed,
                                            "remaining_s": remaining,
                                            "runtime_limit_s": runtime_limit_s,
                                            "min_remaining_s": screened_min_remaining_s,
                                            "exact_start_reserve_s": screened_exact_start_reserve_s,
                                        },
                                    )
                                    break
                                candidate = torch.tensor(
                                    np.asarray(screen_row["placement_np"], dtype=np.float32),
                                    dtype=torch.float32,
                                )
                                _restore_plc_orientations(evaluator_plc, orientation_snapshot)
                                _restore_benchmark_mutable_fields(benchmark, benchmark_snapshot)
                                score, note = _score_exact_or_inf(
                                    candidate,
                                    benchmark,
                                    orientation_path,
                                )
                                exact_evals += 1
                                label = (
                                    f"{label_prefix}_p{parent_rank}_r{round_i}_"
                                    f"rank{rank}_m{int(screen_row['idx'])}_"
                                    f"s{float(screen_row['step']):g}_"
                                    f"d{int(screen_row['dx'])}_{int(screen_row['dy'])}"
                                )
                                append_row(
                                    label,
                                    candidate,
                                    orientation_path,
                                    score,
                                    (
                                        f"{note}; screened_parent={parent_label}; "
                                        f"screened_base_exact={current_exact}; "
                                        f"screened_fast_proxy={float(screen_row['fast_proxy'])}; "
                                        f"screened_fast_delta={float(screen_row['fast_delta'])}"
                                    ),
                                    started,
                                    clamp_strategy="screened_move",
                                )
                                if math.isfinite(float(score)) and float(score) < current_exact - 1.0e-9:
                                    if round_best is None or float(score) < round_best[0]:
                                        round_best = (float(score), candidate, screen_row)
                            if round_best is None:
                                break
                            current_exact, current, _accepted_row = round_best
                            accepted += 1
                except Exception as exc:
                    append_row(
                        label_prefix,
                        current,
                        orientation_path,
                        math.inf,
                        f"{type(exc).__name__}: {exc}",
                        started,
                        error=f"{type(exc).__name__}: {exc}",
                        clamp_strategy="screened_move_error",
                    )
                finally:
                    _log_row(
                        str(getattr(benchmark, "name", "unknown")),
                        {
                            "event": "track_b_runtime_public_portfolio_screened_move_done",
                            "benchmark": str(getattr(benchmark, "name", "unknown")),
                            "parent_label": parent_label,
                            "parent_rank": parent_rank,
                            "exact_evals": exact_evals,
                            "accepted_rounds": accepted,
                            "best_exact_proxy": current_exact,
                            "runtime_s": time.time() - started,
                        },
                    )
                    _restore_plc_orientations(evaluator_plc, orientation_snapshot)
                    _restore_benchmark_mutable_fields(benchmark, benchmark_snapshot)

        if not early_stop_hit:
            _run_dynamic_queue_stage(
                stage_name="after_polish",
                benchmark=benchmark,
                rows=rows,
                overall_started=overall_started,
                runtime_limit_s=runtime_limit_s,
                min_remaining_s=min_remaining_s,
                evaluator_plc=evaluator_plc,
                orientation_snapshot=orientation_snapshot,
                benchmark_snapshot=benchmark_snapshot,
                append_row=append_row,
            )

        _restore_plc_orientations(evaluator_plc, orientation_snapshot)
        _restore_benchmark_mutable_fields(benchmark, benchmark_snapshot)
        return rows

    def place(self, benchmark: Any) -> torch.Tensor:
        _set_fixed_env()
        rows = self._candidate_rows(benchmark)
        finite_rows = [
            row
            for row in rows
            if row.get("placement") is not None and math.isfinite(float(row.get("exact_proxy", math.inf)))
        ]
        if finite_rows:
            best = min(finite_rows, key=lambda row: float(row["exact_proxy"]))
        else:
            best = next(row for row in rows if row.get("placement") is not None)

        evaluator_plc = _find_evaluator_plc()
        best_orientation = str(best.get("orientation_path") or "")
        _apply_orientation_sidecar_to_plc(evaluator_plc, Path(best_orientation) if best_orientation else None)
        placement = _clamp_to_canvas(best["placement"], benchmark)
        if _flag_env("TRACK_B_PORTFOLIO_DEBUG_LIVE_SCORE", "0"):
            _log_row(
                str(getattr(benchmark, "name", "unknown")),
                {
                    "event": "track_b_runtime_public_portfolio_live_score",
                    "benchmark": str(getattr(benchmark, "name", "unknown")),
                    "label": best["label"],
                    "selected_exact_proxy": best["exact_proxy"],
                    "orientation_path": best_orientation,
                    "orientation_path_exists": bool(
                        Path(best_orientation).exists() if best_orientation else False
                    ),
                    **_debug_live_score(placement, benchmark, evaluator_plc),
                },
            )
        _log_row(
            str(getattr(benchmark, "name", "unknown")),
            {
                "event": "track_b_runtime_public_portfolio_select",
                "benchmark": str(getattr(benchmark, "name", "unknown")),
                "label": best["label"],
                "exact_proxy": best["exact_proxy"],
                "orientation_path": best_orientation,
                "clamp_strategy": best.get("clamp_strategy", ""),
                "candidate_count": len(rows),
            },
        )
        self.last_decision = {
            "selected_label": str(best.get("label") or ""),
            "selected_orientation_path": best_orientation,
            "selected_clamp_strategy": str(best.get("clamp_strategy") or ""),
            "selected_exact_proxy": float(best.get("exact_proxy", math.inf)),
            "candidate_count": len(rows),
        }
        return placement.detach().cpu().to(torch.float32)
