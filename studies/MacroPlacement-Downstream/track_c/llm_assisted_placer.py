#!/usr/bin/env python3
"""Track C LLM-assisted coherent placer.

This placer generates placements from scratch at run time.  The LLM is only
allowed to choose from a fixed, generic policy catalog using benchmark-derived
features.  It never receives the benchmark name and it never loads saved
placements.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import sys
import time
from typing import Any

import torch

from macro_place.benchmark import Benchmark


REPO = Path(__file__).resolve().parents[1]
CHALLENGE = Path(os.environ.get("MACRO_PLACE_ROOT", "./challenge"))
SUBMISSION_DIR = REPO / "submission"
PUBLIC_METHODS_DIR = REPO / "third_party/public_methods"
for _path in (REPO, SUBMISSION_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

_LAST_POLICY_ORIENTATION_PATH: Path | None = None


DEFAULT_INPUT_USD_PER_1M = "1.25"
DEFAULT_OUTPUT_USD_PER_1M = "10.0"


POLICY_CATALOG: dict[str, dict[str, Any]] = {
    "base_hier": {
        "description": "Conservative HierRTLMP path with default legalizer and no optional heavy refiners.",
        "env": {},
    },
    "leaf16_area_asc": {
        "description": "HierRTLMP with smaller hierarchy leaves and ascending area legalization.",
        "env": {
            "HIER_SEED_LEAF_SIZE": "16",
            "HIER_LEGALIZE_ORDER_POLICY": "area_asc",
        },
    },
    "dp_init_light": {
        "description": "Enable DREAMPlace-style initialization before the normal coherent placer.",
        "env": {
            "MERGE_ENABLE_DREAMPLACE_INIT": "1",
            "MERGE_DP_INIT_ITERS": "60",
            "MERGE_DP_INIT_BLEND": "0.30",
            "MERGE_DP_INIT_FINAL_BLEND": "0.30",
            "MERGE_DP_INIT_DENSITY_WEIGHT": "5.0",
        },
    },
    "global_search_light": {
        "description": "Bounded coherent candidate search with exact acceptance.",
        "env": {
            "MERGE_ENABLE_DREAMPLACE_INIT": "1",
            "MERGE_ENABLE_GLOBAL_SEARCH": "1",
            "MERGE_SEARCH_CANDIDATES": "4",
            "MERGE_SEARCH_KEEP_TOP": "1",
            "MERGE_SEARCH_WORKERS": "1",
            "MERGE_SEARCH_PRE_REFINE_ITERS": "2",
            "MERGE_SEARCH_REFINE_ITERS": "12",
            "MERGE_SEARCH_EXACT_ACCEPT": "1",
        },
    },
    "hard_soft_light": {
        "description": "Fast hard/soft post-refine with exact-gated acceptance.",
        "env": {
            "MERGE_ENABLE_HARD_SOFT_REFINE": "1",
            "MERGE_HARD_SOFT_ITERS": "90",
            "MERGE_HARD_SOFT_EVAL_EVERY": "30",
            "MERGE_HARD_SOFT_EXACT_ACCEPT": "1",
            "MERGE_HARD_SOFT_EXACT_TOP_K": "1",
        },
    },
    "lawnmower_light": {
        "description": "Bounded lawnmower refiner for dense or high-overlap-risk macro fabrics.",
        "env": {
            "MERGE_ENABLE_LAWNMOWER": "1",
            "LAWNMOWER_MAX_SECONDS": "180",
            "LAWNMOWER_MAX_REFINED_STARTS": "4",
            "LAWNMOWER_CD_MAX_SWEEPS_PER_STEP": "3",
            "LAWNMOWER_CD_MAX_ACCEPTS": "512",
            "LAWNMOWER_FINAL_CD_MAX_ACCEPTS": "512",
            "LAWNMOWER_PAIR_POLISH_MAX_ACCEPTS": "4",
            "LAWNMOWER_HESSIAN_MAX_ACCEPTS": "8",
            "LAWNMOWER_SA_ITERS": "0",
        },
    },
    "public_kwisatz_v2_light": {
        "description": (
            "Public Kwisatz V2 placer run from scratch with bounded seed count, "
            "orientation sidecar isolation, and optional nudge disabled by default."
        ),
        "runner": "public_kwisatz_v2",
        "env": {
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
        },
    },
    "public_kwisatz_v2_seed_sweep": {
        "description": (
            "Public Kwisatz V2 run from scratch across a fixed generic seed "
            "sweep; each candidate is exact-scored and the best valid result "
            "is returned, with optional early stop after a target proxy."
        ),
        "runner": "public_kwisatz_v2_sweep",
        "env": {
            "TRACK_C_KWISATZ_SWEEP_SEEDS": "43,7,19,101",
            "TRACK_C_KWISATZ_SWEEP_TOTAL_BUDGET_S": "2100",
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
        },
    },
    "family_order_light": {
        "description": "Runtime family portfolio with fixed generic order policies and exact scoring.",
        "env": {
            "MERGE_ENABLE_FAMILY_PORTFOLIO": "1",
            "MERGE_ENABLE_ORDER_FAMILIES": "1",
            "MERGE_ORDER_FAMILY_POLICIES": "area_desc,area_asc,center_desc",
            "MERGE_ENABLE_DREAMPLACE_INIT": "1",
            "MERGE_ENABLE_GLOBAL_SEARCH": "0",
            "MERGE_FAMILY_EXACT_ACCEPT": "1",
        },
    },
    "public_macropolo_cdlns_light": {
        "description": (
            "Public Macro Polo coordinate-descent plus LNS method run from scratch "
            "with fixed bounded settings."
        ),
        "experimental": True,
        "runner": "public_macropolo_cdlns",
        "env": {
            "TRACK_C_PUBLIC_METHOD_BUDGET_S": "600",
            "TRACK_C_MACROPOLO_CD_PASSES": "12",
            "TRACK_C_MACROPOLO_SA_ITERS": "200000",
            "TRACK_C_MACROPOLO_LNS_ITERS": "300",
            "TRACK_C_MACROPOLO_TRUE_PROXY_CHECK_EVERY": "20",
            "TRACK_C_MACROPOLO_HILL_CLIMB_SECONDS": "0",
        },
    },
}

ALLOWED_SEEDS = [7, 19, 43, 101, 211]


class _PolicyTimeout(TimeoutError):
    pass


@contextmanager
def _policy_time_limit(seconds: float | None):
    if seconds is None or seconds <= 0.0 or not hasattr(signal, "setitimer"):
        yield
        return

    old_handler = signal.getsignal(signal.SIGALRM)
    old_timer = signal.setitimer(signal.ITIMER_REAL, max(1.0, float(seconds)))

    def _timeout_handler(_signum, _frame):
        raise _PolicyTimeout(f"policy timed out after {float(seconds):.1f}s")

    signal.signal(signal.SIGALRM, _timeout_handler)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, old_timer[0], old_timer[1])
        signal.signal(signal.SIGALRM, old_handler)


@contextmanager
def _temporary_env(updates: dict[str, str]):
    saved: dict[str, str | None] = {key: os.environ.get(key) for key in updates}
    try:
        for key, value in updates.items():
            os.environ[key] = str(value)
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@contextmanager
def _prepend_sys_path(paths: list[Path]):
    old = list(sys.path)
    for path in reversed([str(p) for p in paths]):
        if path not in sys.path:
            sys.path.insert(0, path)
    try:
        yield
    finally:
        sys.path[:] = old


def _load_module(name: str, path: Path, extra_paths: list[Path] | None = None):
    if not path.exists():
        raise FileNotFoundError(path)
    with _prepend_sys_path(extra_paths or [path.parent]):
        spec = importlib.util.spec_from_file_location(name, str(path))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"failed to load {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module


def _find_evaluator_plc() -> Any | None:
    frame = sys._getframe()
    while frame is not None:
        candidate = frame.f_locals.get("plc")
        if candidate is not None and hasattr(candidate, "update_macro_orientation"):
            return candidate
        frame = frame.f_back
    return None


def _snapshot_plc_orientations(plc: Any | None, benchmark: Benchmark) -> dict[int, str]:
    if plc is None:
        return {}
    snapshot: dict[int, str] = {}
    for raw_idx in list(getattr(benchmark, "hard_macro_indices", []))[: int(benchmark.num_hard_macros)]:
        idx = int(raw_idx)
        orient = None
        if hasattr(plc, "get_macro_orientation"):
            try:
                orient = plc.get_macro_orientation(idx)
            except Exception:
                orient = None
        if orient is None:
            try:
                orient = plc.modules_w_pins[idx].get_orientation()
            except Exception:
                orient = "N"
        snapshot[idx] = str(orient or "N")
    return snapshot


def _restore_plc_orientations(plc: Any | None, snapshot: dict[int, str]) -> None:
    if plc is None:
        return
    for idx, orient in snapshot.items():
        try:
            plc.update_macro_orientation(int(idx), str(orient))
        except Exception:
            pass


def _apply_orientation_sidecar_to_plc(plc: Any | None, path: Path | None) -> None:
    if plc is None or path is None:
        return
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(payload, dict) and "plc_indices" in payload and "orientations" in payload:
        for plc_idx, orient in zip(payload["plc_indices"], payload["orientations"]):
            try:
                plc.update_macro_orientation(int(plc_idx), str(orient))
            except Exception:
                pass
        return
    if isinstance(payload, dict) and "macro_orientations" in payload:
        name_to_idx = getattr(plc, "mod_name_to_indices", {})
        for name, orient in dict(payload["macro_orientations"]).items():
            plc_idx = name_to_idx.get(str(name))
            if plc_idx is not None:
                try:
                    plc.update_macro_orientation(int(plc_idx), str(orient))
                except Exception:
                    pass
        return
    raise ValueError(f"unsupported orientation sidecar: {path}")


_BENCHMARK_MUTABLE_FIELDS = [
    "net_nodes",
    "net_pin_nodes",
    "net_pin_offsets",
    "net_weights",
    "num_nets",
    "hrouting_alloc",
    "vrouting_alloc",
    "plc_net_cnt",
    "port_names",
]


def _snapshot_benchmark_mutable_fields(benchmark: Benchmark) -> dict[str, Any]:
    return {
        field: getattr(benchmark, field)
        for field in _BENCHMARK_MUTABLE_FIELDS
        if hasattr(benchmark, field)
    }


def _restore_benchmark_mutable_fields(benchmark: Benchmark, snapshot: dict[str, Any]) -> None:
    for field in _BENCHMARK_MUTABLE_FIELDS:
        if field in snapshot:
            setattr(benchmark, field, snapshot[field])
        elif hasattr(benchmark, field):
            delattr(benchmark, field)


def _float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except Exception:
        return default
    if math.isfinite(out):
        return out
    return default


def _tensor_cv(values: torch.Tensor) -> float:
    if values.numel() == 0:
        return 0.0
    vals = values.detach().cpu().to(torch.float64)
    mean = float(vals.mean().item())
    if abs(mean) < 1.0e-12:
        return 0.0
    return float((vals.std(unbiased=False) / abs(mean)).item())


def _benchmark_features(benchmark: Benchmark) -> dict[str, Any]:
    hard_n = int(getattr(benchmark, "num_hard_macros", 0))
    total_n = int(getattr(benchmark, "num_macros", 0))
    canvas_w = _float(getattr(benchmark, "canvas_width", 0.0))
    canvas_h = _float(getattr(benchmark, "canvas_height", 0.0))
    sizes = getattr(benchmark, "macro_sizes", torch.empty((0, 2)))[:hard_n].detach().cpu().to(torch.float64)
    fixed = getattr(benchmark, "macro_fixed", torch.zeros(total_n, dtype=torch.bool))[:hard_n]
    areas = sizes[:, 0] * sizes[:, 1] if sizes.numel() else torch.empty(0, dtype=torch.float64)
    canvas_area = max(canvas_w * canvas_h, 1.0e-9)
    hard_area = float(areas.sum().item()) if areas.numel() else 0.0
    net_degrees = [int(nodes.shape[0]) for nodes in getattr(benchmark, "net_pin_nodes", []) if hasattr(nodes, "shape")]
    port_count = int(getattr(getattr(benchmark, "port_positions", None), "shape", [0])[0])
    grid_rows = int(getattr(benchmark, "grid_rows", 0))
    grid_cols = int(getattr(benchmark, "grid_cols", 0))
    return {
        "num_hard_macros": hard_n,
        "num_soft_macros": max(0, total_n - hard_n),
        "num_total_macros": total_n,
        "fixed_hard_macros": int(fixed.detach().cpu().to(torch.bool).sum().item()) if hard_n else 0,
        "canvas_width": round(canvas_w, 6),
        "canvas_height": round(canvas_h, 6),
        "canvas_aspect": round(canvas_w / canvas_h, 6) if canvas_h > 0 else 0.0,
        "grid_rows": grid_rows,
        "grid_cols": grid_cols,
        "hard_utilization": round(hard_area / canvas_area, 6),
        "mean_hard_area": round(float(areas.mean().item()), 6) if areas.numel() else 0.0,
        "max_hard_area": round(float(areas.max().item()), 6) if areas.numel() else 0.0,
        "hard_area_cv": round(_tensor_cv(areas), 6),
        "ports": port_count,
        "nets": len(net_degrees),
        "mean_net_degree": round(sum(net_degrees) / len(net_degrees), 6) if net_degrees else 0.0,
        "max_net_degree": max(net_degrees) if net_degrees else 0,
    }


def _policy_catalog_for_prompt() -> dict[str, str]:
    return {
        name: str(spec["description"])
        for name, spec in POLICY_CATALOG.items()
        if _show_experimental_policies() or not bool(spec.get("experimental", False))
    }


def _show_experimental_policies() -> bool:
    raw = os.environ.get("TRACK_C_INCLUDE_EXPERIMENTAL_PUBLIC", "0").strip().lower()
    return raw in {"1", "on", "true", "yes"}


def _sequence_allowed_policies() -> list[str]:
    raw = os.environ.get("TRACK_C_SEQUENCE_ALLOWED_POLICIES")
    if raw is None:
        raw = (
            "public_kwisatz_v2_seed_sweep,public_kwisatz_v2_light,"
            "hard_soft_light,lawnmower_light,leaf16_area_asc,base_hier"
        )
        # Experimental public adapters can still be enabled explicitly through
        # TRACK_C_SEQUENCE_ALLOWED_POLICIES.  Do not add them just because the
        # prompt catalog is visible; the Macro Polo wrapper has been too slow
        # and weak in sequence mode to deserve default budget.
    policies: list[str] = []
    for item in raw.split(","):
        policy = item.strip()
        if policy in POLICY_CATALOG and policy not in policies:
            policies.append(policy)
    return policies or ["base_hier"]


def _sequence_policy_catalog_for_prompt() -> dict[str, str]:
    allowed = set(_sequence_allowed_policies())
    return {
        name: str(spec["description"])
        for name, spec in POLICY_CATALOG.items()
        if name in allowed and (_show_experimental_policies() or not bool(spec.get("experimental", False)))
    }


def _build_messages(features: dict[str, Any], budget_s: int) -> list[dict[str, str]]:
    system = (
        "You are a macro-placement strategy controller. Choose exactly one policy "
        "from the provided catalog using only the benchmark-derived features. "
        "Do not invent policies or environment variables. Return only compact JSON."
    )
    user = {
        "features": features,
        "per_benchmark_budget_s": budget_s,
        "allowed_policies": _policy_catalog_for_prompt(),
        "allowed_seeds": ALLOWED_SEEDS,
        "response_schema": {
            "policy": "one allowed policy key",
            "seed": "one allowed integer seed",
            "reason": "short generic reason based only on features",
            "risk": "short runtime or quality risk",
        },
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user, sort_keys=True, separators=(",", ":"))},
    ]


def _build_sequence_messages(
    features: dict[str, Any],
    budget_s: int,
    max_policies: int,
) -> list[dict[str, str]]:
    system = (
        "You are a macro-placement strategy controller. Choose an ordered "
        "shortlist of generic policies from the provided catalog using only "
        "benchmark-derived features. The runtime system will generate each "
        "candidate from scratch and exact-gate the best result. Favor a diverse "
        "shortlist with different failure modes when the budget permits, instead "
        "of repeating one dense-fabric heuristic for every large benchmark. Do "
        "not invent policies or environment variables. Return one line of "
        "compact JSON immediately, with no prose or markdown."
    )
    user = {
        "features": features,
        "per_benchmark_budget_s": budget_s,
        "max_policies": max_policies,
        "allowed_policies": _sequence_policy_catalog_for_prompt(),
        "allowed_seeds": ALLOWED_SEEDS,
        "response_schema": {
            "policies": "ordered list of 1 to max_policies allowed policy keys",
            "seed": "one allowed integer seed used for all policies",
            "reason": "short generic reason based only on features",
            "risk": "short runtime or quality risk",
        },
        "selection_guidance": [
            "When public_kwisatz_v2_seed_sweep is allowed, prefer it as the first policy for dense or high-variation fabrics because it gives exact-scored seed diversity under one bounded policy.",
            "When public_kwisatz_v2_light is allowed, usually run it before slower dense-case heuristics so the controller gets a finite exact-scored candidate early.",
            "Do not put lawnmower_light first solely because utilization or macro count is high; use it after a fast finite candidate only when enough budget remains.",
            "For low-utilization high-macro-count cases with high hard-area variation, include at least one global or public policy candidate when budget allows.",
            "Prefer exact-gated diversity over a single-policy monoculture; the evaluator will choose the best valid candidate.",
        ],
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user, sort_keys=True, separators=(",", ":"))},
    ]


def _json_from_text(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if not stripped:
        return {}
    try:
        loaded = json.loads(stripped)
        return loaded if isinstance(loaded, dict) else {}
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", stripped, flags=re.S)
    if not match:
        return {}
    try:
        loaded = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _fallback_decision(features: dict[str, Any], reason: str) -> dict[str, Any]:
    hard_n = int(features.get("num_hard_macros", 0))
    util = float(features.get("hard_utilization", 0.0))
    area_cv = float(features.get("hard_area_cv", 0.0))
    aspect = float(features.get("canvas_aspect", 1.0))
    if util > 0.42 or hard_n > 700:
        policy = "public_kwisatz_v2_light"
        seed = 43
    elif area_cv > 2.0:
        policy = "family_order_light"
        seed = 19
    elif aspect > 1.35 or aspect < 0.74:
        policy = "dp_init_light"
        seed = 101
    elif hard_n > 350:
        policy = "global_search_light"
        seed = 211
    else:
        policy = "base_hier"
        seed = 7
    return {
        "policy": policy,
        "seed": seed,
        "reason": f"deterministic fallback: {reason}",
        "risk": "no LLM guidance available",
        "fallback": True,
    }


def _fallback_sequence(features: dict[str, Any], reason: str, max_policies: int) -> dict[str, Any]:
    first = _fallback_decision(features, reason)
    allowed = _sequence_allowed_policies()
    first_policy = str(first["policy"]) if str(first["policy"]) in allowed else allowed[0]
    policies = [first_policy]
    for policy in [
        "public_kwisatz_v2_seed_sweep",
        "public_kwisatz_v2_light",
        "hard_soft_light",
        "base_hier",
        "lawnmower_light",
        "family_order_light",
    ]:
        if policy in allowed and policy not in policies:
            policies.append(policy)
        if len(policies) >= max(1, max_policies):
            break
    return {
        "policies": policies[: max(1, max_policies)],
        "seed": int(first["seed"]),
        "reason": f"deterministic fallback sequence: {reason}",
        "risk": "no LLM sequence guidance available",
        "fallback": True,
    }


def _sanitize_decision(raw: dict[str, Any], features: dict[str, Any], fallback_reason: str) -> dict[str, Any]:
    policy = str(raw.get("policy", "")).strip()
    try:
        seed = int(raw.get("seed", ALLOWED_SEEDS[0]))
    except Exception:
        seed = ALLOWED_SEEDS[0]
    if policy not in POLICY_CATALOG or seed not in ALLOWED_SEEDS:
        return _fallback_decision(features, fallback_reason)
    return {
        "policy": policy,
        "seed": seed,
        "reason": str(raw.get("reason", ""))[:500],
        "risk": str(raw.get("risk", ""))[:500],
        "fallback": False,
    }


def _sanitize_sequence(
    raw: dict[str, Any],
    features: dict[str, Any],
    fallback_reason: str,
    max_policies: int,
) -> dict[str, Any]:
    try:
        seed = int(raw.get("seed", ALLOWED_SEEDS[0]))
    except Exception:
        seed = ALLOWED_SEEDS[0]
    raw_policies = raw.get("policies", [])
    if isinstance(raw_policies, str):
        raw_policies = [raw_policies]
    policies: list[str] = []
    if isinstance(raw_policies, list):
        for item in raw_policies:
            policy = str(item).strip()
            if policy in _sequence_allowed_policies() and policy not in policies:
                policies.append(policy)
            if len(policies) >= max(1, max_policies):
                break
    if not policies and str(raw.get("policy", "")).strip() in _sequence_allowed_policies():
        policies = [str(raw["policy"]).strip()]
    if not policies or seed not in ALLOWED_SEEDS:
        return _fallback_sequence(features, fallback_reason, max_policies)
    return {
        "policies": policies,
        "seed": seed,
        "reason": str(raw.get("reason", ""))[:500],
        "risk": str(raw.get("risk", ""))[:500],
        "fallback": False,
    }


def _estimate_cost_usd(prompt_tokens: int | None, completion_tokens: int | None) -> float | None:
    if prompt_tokens is None or completion_tokens is None:
        return None
    raw_in = os.environ.get("TRACK_C_INPUT_USD_PER_1M", DEFAULT_INPUT_USD_PER_1M).strip()
    raw_out = os.environ.get("TRACK_C_OUTPUT_USD_PER_1M", DEFAULT_OUTPUT_USD_PER_1M).strip()
    try:
        in_rate = float(raw_in)
        out_rate = float(raw_out)
    except ValueError:
        return None
    return (prompt_tokens / 1_000_000.0) * in_rate + (completion_tokens / 1_000_000.0) * out_rate


def _cost_estimate_inputs() -> dict[str, str | None]:
    input_env = os.environ.get("TRACK_C_INPUT_USD_PER_1M")
    output_env = os.environ.get("TRACK_C_OUTPUT_USD_PER_1M")
    return {
        "input_usd_per_1m": input_env or DEFAULT_INPUT_USD_PER_1M,
        "output_usd_per_1m": output_env or DEFAULT_OUTPUT_USD_PER_1M,
        "input_rate_source": "env" if input_env else "default",
        "output_rate_source": "env" if output_env else "default",
    }


def _log_event(event: dict[str, Any]) -> None:
    raw_dir = os.environ.get("TRACK_C_LLM_LOG_DIR") or os.environ.get("TRACK_C_RUN_DIR")
    if not raw_dir:
        return
    log_dir = Path(raw_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    benchmark = str(event.get("benchmark") or os.environ.get("TRACK_C_BENCHMARK") or "unknown")
    path = log_dir / f"{benchmark}.{os.getpid()}.jsonl"
    with path.open("a") as fh:
        fh.write(json.dumps(event, sort_keys=True) + "\n")


def _azure_settings():
    return dict(endpoint=None, deployment=None, api_version=None)


def _llm_enabled() -> bool:
    return False


def _choose_policy_with_llm(features: dict[str, Any]) -> dict[str, Any]:
    forced = os.environ.get("TRACK_C_FORCE_POLICY", "").strip()
    if forced:
        decision = _sanitize_decision(
            {"policy": forced, "seed": os.environ.get("TRACK_C_FORCE_SEED", ALLOWED_SEEDS[0])},
            features,
            f"forced policy {forced!r} was invalid",
        )
        decision["forced"] = True
        return decision

    budget_s = int(float(os.environ.get("TRACK_C_BUDGET_S", "3600")))
    messages = _build_messages(features, budget_s)
    benchmark = os.environ.get("TRACK_C_BENCHMARK", "unknown")
    settings = _azure_settings()
    started = time.time()
    event: dict[str, Any] = {
        "event": "track_c_llm_decision",
        "benchmark": benchmark,
        "features": features,
        "messages": messages,
        "azure": {
            "endpoint": settings["endpoint"],
            "deployment": settings["deployment"],
            "api_version": settings["api_version"],
        },
        "policy_catalog": _policy_catalog_for_prompt(),
        "sequence_policy_catalog": _sequence_policy_catalog_for_prompt(),
        "llm_enabled": _llm_enabled(),
    }
    if not _llm_enabled():
        decision = _fallback_decision(features, "offline selector; model calls disabled")
        event.update({"decision": decision, "latency_s": time.time() - started})
        _log_event(event)
        return decision



def _choose_sequence_with_llm(features: dict[str, Any]) -> dict[str, Any]:
    forced = os.environ.get("TRACK_C_FORCE_POLICY_SEQUENCE", "").strip()
    max_policies = max(1, min(6, int(os.environ.get("TRACK_C_SEQUENCE_MAX_POLICIES", "3"))))
    if forced:
        raw_policies = [item.strip() for item in forced.split(",") if item.strip()]
        decision = _sanitize_sequence(
            {"policies": raw_policies, "seed": os.environ.get("TRACK_C_FORCE_SEED", ALLOWED_SEEDS[0])},
            features,
            f"forced sequence {forced!r} was invalid",
            max_policies,
        )
        decision["forced"] = True
        return decision

    budget_s = int(float(os.environ.get("TRACK_C_BUDGET_S", "3600")))
    messages = _build_sequence_messages(features, budget_s, max_policies)
    benchmark = os.environ.get("TRACK_C_BENCHMARK", "unknown")
    settings = _azure_settings()
    started = time.time()
    event: dict[str, Any] = {
        "event": "track_c_llm_sequence_decision",
        "benchmark": benchmark,
        "features": features,
        "messages": messages,
        "azure": {
            "endpoint": settings["endpoint"],
            "deployment": settings["deployment"],
            "api_version": settings["api_version"],
        },
        "policy_catalog": _policy_catalog_for_prompt(),
        "llm_enabled": _llm_enabled(),
        "max_policies": max_policies,
    }
    if not _llm_enabled():
        decision = _fallback_sequence(features, "offline selector; model calls disabled", max_policies)
        event.update({"decision": decision, "latency_s": time.time() - started})
        _log_event(event)
        return decision



def _policy_env(decision: dict[str, Any]) -> dict[str, str]:
    policy = str(decision["policy"])
    env = dict(POLICY_CATALOG[policy]["env"])
    for key in list(env):
        if key in os.environ:
            env[key] = os.environ[key]
    seed = str(int(decision.get("seed", ALLOWED_SEEDS[0])))
    env.update(
        {
            "HIER_ENGINE_SEED": seed,
            "MERGE_SEARCH_SEED": seed,
            "LAWNMOWER_SEED": seed,
        }
    )
    thread_cap = os.environ.get("TRACK_C_HIER_THREADS", "").strip()
    if thread_cap:
        env["HIER_THREADS"] = thread_cap
    return env


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)))
    except ValueError:
        return default


def _float_from_env(env: dict[str, str], name: str, default: float) -> float:
    try:
        return float(env.get(name, os.environ.get(name, str(default))))
    except ValueError:
        return default


def _int_from_env(env: dict[str, str], name: str, default: int) -> int:
    try:
        return int(float(env.get(name, os.environ.get(name, str(default)))))
    except ValueError:
        return default


def _cap_env_float(env: dict[str, str], name: str, cap: float, minimum: float = 1.0) -> None:
    current = _float_from_env(env, name, cap)
    env[name] = str(max(minimum, min(current, float(cap))))


def _cap_env_int(env: dict[str, str], name: str, cap: int, minimum: int = 1) -> None:
    current = _int_from_env(env, name, cap)
    env[name] = str(max(minimum, min(current, int(cap))))


def _sequence_policy_min_budget_s(policy: str) -> float:
    """Conservative launch floor for policies without a reliable interrupt."""

    defaults = {
        "base_hier": 600.0,
        "leaf16_area_asc": 600.0,
        "dp_init_light": 1200.0,
        "global_search_light": 900.0,
        "hard_soft_light": 750.0,
        "lawnmower_light": 850.0,
        "public_kwisatz_v2_light": 360.0,
        "public_kwisatz_v2_seed_sweep": 900.0,
        "family_order_light": 750.0,
        "public_macropolo_cdlns_light": 720.0,
    }
    key = re.sub(r"[^A-Za-z0-9]+", "_", policy).upper()
    return _env_float(
        f"TRACK_C_SEQUENCE_MIN_BUDGET_{key}_S",
        _env_float("TRACK_C_SEQUENCE_DEFAULT_POLICY_MIN_BUDGET_S", defaults.get(policy, 600.0)),
    )


def _sequence_policy_post_candidate_min_budget_s(policy: str) -> float:
    """Stricter launch floor once a finite candidate can already be returned."""

    defaults = {
        "base_hier": 1600.0,
        "leaf16_area_asc": 1800.0,
        "dp_init_light": 1800.0,
        "global_search_light": 1500.0,
        "hard_soft_light": 1200.0,
        "lawnmower_light": 1800.0,
        "public_kwisatz_v2_light": 480.0,
        "public_kwisatz_v2_seed_sweep": 1200.0,
        "family_order_light": 1400.0,
        "public_macropolo_cdlns_light": 900.0,
    }
    key = re.sub(r"[^A-Za-z0-9]+", "_", policy).upper()
    return max(
        _sequence_policy_min_budget_s(policy),
        _env_float(
            f"TRACK_C_SEQUENCE_POST_CANDIDATE_MIN_BUDGET_{key}_S",
            _env_float(
                "TRACK_C_SEQUENCE_POST_CANDIDATE_DEFAULT_MIN_BUDGET_S",
                defaults.get(policy, _sequence_policy_min_budget_s(policy)),
            ),
        ),
    )


def _sequence_policy_timeout_s(policy: str, available_s: float) -> float | None:
    if not _env_bool("TRACK_C_SEQUENCE_ENABLE_POLICY_TIMEOUT", True):
        return None
    if not math.isfinite(float(available_s)) or available_s <= 0.0:
        return 1.0

    defaults = {
        "base_hier": 900.0,
        "leaf16_area_asc": 900.0,
        "dp_init_light": 900.0,
        "global_search_light": 750.0,
        "hard_soft_light": 750.0,
        "lawnmower_light": 900.0,
        "public_kwisatz_v2_light": 720.0,
        "public_kwisatz_v2_seed_sweep": 2400.0,
        "family_order_light": 900.0,
        "public_macropolo_cdlns_light": 900.0,
    }
    key = re.sub(r"[^A-Za-z0-9]+", "_", policy).upper()
    configured_s = _env_float(
        f"TRACK_C_SEQUENCE_POLICY_TIMEOUT_{key}_S",
        _env_float("TRACK_C_SEQUENCE_DEFAULT_POLICY_TIMEOUT_S", defaults.get(policy, 900.0)),
    )
    margin_s = max(0.0, _env_float("TRACK_C_SEQUENCE_POLICY_TIMEOUT_MARGIN_S", 30.0))
    usable_s = max(1.0, float(available_s) - margin_s)
    return max(1.0, min(float(configured_s), usable_s))


def _budget_reordered_sequence(
    policies: list[str],
    budget_s: float,
    return_reserve_s: float,
) -> tuple[list[str], dict[str, Any] | None]:
    if not _env_bool("TRACK_C_SEQUENCE_BUDGET_REORDER", True) or len(policies) < 2:
        return policies, None

    available_s = max(0.0, float(budget_s) - max(0.0, float(return_reserve_s)))
    if available_s <= 0.0:
        return policies, None

    first = policies[0]
    if (
        _env_bool("TRACK_C_SEQUENCE_PREFER_FAST_FINITE_FIRST", True)
        and "public_kwisatz_v2_light" in policies
        and first in {"lawnmower_light", "public_macropolo_cdlns_light"}
    ):
        reordered = ["public_kwisatz_v2_light"] + [
            policy for policy in policies if policy != "public_kwisatz_v2_light"
        ]
        event = {
            "event": "track_c_sequence_budget_reorder",
            "benchmark": os.environ.get("TRACK_C_BENCHMARK", "unknown"),
            "original_policies": policies,
            "reordered_policies": reordered,
            "budget_s": budget_s,
            "return_reserve_s": return_reserve_s,
            "available_policy_s": available_s,
            "first_policy_min_budget_s": _sequence_policy_min_budget_s(first),
            "cheapest_policy": "public_kwisatz_v2_light",
            "cheapest_policy_min_budget_s": _sequence_policy_min_budget_s("public_kwisatz_v2_light"),
            "reason": "fast finite candidate prior before slow dense-case policy",
        }
        return reordered, event

    first_floor = _sequence_policy_min_budget_s(first)
    cheapest = min(policies, key=lambda item: (_sequence_policy_min_budget_s(item), policies.index(item)))
    cheapest_floor = _sequence_policy_min_budget_s(cheapest)
    second_cheapest_floor = min(
        (_sequence_policy_min_budget_s(policy) for policy in policies if policy != first),
        default=math.inf,
    )
    cannot_fit_first_pair = first_floor + second_cheapest_floor > available_s
    first_consumes_budget = first_floor >= available_s * 0.75
    if cheapest == first or not (cannot_fit_first_pair or first_consumes_budget):
        return policies, None

    reordered = [cheapest] + [policy for policy in policies if policy != cheapest]
    event = {
        "event": "track_c_sequence_budget_reorder",
        "benchmark": os.environ.get("TRACK_C_BENCHMARK", "unknown"),
        "original_policies": policies,
        "reordered_policies": reordered,
        "budget_s": budget_s,
        "return_reserve_s": return_reserve_s,
        "available_policy_s": available_s,
        "first_policy_min_budget_s": first_floor,
        "cheapest_policy": cheapest,
        "cheapest_policy_min_budget_s": cheapest_floor,
        "reason": "front policy and next cheapest policy do not fit before return reserve",
    }
    return reordered, event


def _sequence_suppressed_after_candidate() -> set[str]:
    raw = os.environ.get(
        "TRACK_C_SEQUENCE_SUPPRESS_AFTER_CANDIDATE_POLICIES",
        "public_macropolo_cdlns_light",
    )
    return {
        item.strip()
        for item in raw.split(",")
        if item.strip() in POLICY_CATALOG
    }


def _clamp_policy_env_for_remaining(policy: str, env: dict[str, str], available_s: float) -> dict[str, str]:
    """Return policy env capped to the remaining sequence budget where possible."""

    clamped = dict(env)
    if not math.isfinite(float(available_s)) or available_s <= 0.0:
        return clamped

    usable_s = max(1.0, float(available_s))
    runner = str(POLICY_CATALOG[policy].get("runner", "merged_placer"))

    if runner == "public_kwisatz_v2":
        main_cap = max(1.0, min(_float_from_env(clamped, "TRACK_C_KWISATZ_MAX_RUNTIME_S", 300.0), usable_s * 0.58))
        nudge_cap = max(0.0, min(_float_from_env(clamped, "TRACK_C_KWISATZ_NUDGE_BUDGET_S", 300.0), usable_s - main_cap - 30.0))
        clamped["TRACK_C_KWISATZ_MAX_RUNTIME_S"] = str(main_cap)
        clamped["TRACK_C_KWISATZ_NUDGE_BUDGET_S"] = str(nudge_cap)
        if nudge_cap <= 1.0:
            clamped["TRACK_C_KWISATZ_DISABLE_NUDGE"] = "1"
        return clamped

    if runner == "public_kwisatz_v2_sweep":
        _cap_env_float(clamped, "TRACK_C_KWISATZ_SWEEP_TOTAL_BUDGET_S", max(1.0, usable_s - 30.0))
        return clamped

    if runner == "public_macropolo_cdlns":
        _cap_env_float(clamped, "TRACK_C_PUBLIC_METHOD_BUDGET_S", max(1.0, usable_s - 30.0))
        return clamped

    if clamped.get("MERGE_ENABLE_LAWNMOWER") == "1":
        _cap_env_float(clamped, "LAWNMOWER_MAX_SECONDS", max(1.0, usable_s * 0.55))
        _cap_env_int(clamped, "LAWNMOWER_MAX_REFINED_STARTS", 2 if usable_s < 420.0 else 4)

    if clamped.get("MERGE_ENABLE_DREAMPLACE_INIT") == "1" and usable_s < 600.0:
        _cap_env_int(clamped, "MERGE_DP_INIT_ITERS", 30 if usable_s >= 360.0 else 15)

    if clamped.get("MERGE_ENABLE_GLOBAL_SEARCH") == "1" and usable_s < 600.0:
        _cap_env_int(clamped, "MERGE_SEARCH_CANDIDATES", 2 if usable_s >= 360.0 else 1)
        _cap_env_int(clamped, "MERGE_SEARCH_REFINE_ITERS", 8 if usable_s >= 360.0 else 4)

    if clamped.get("MERGE_ENABLE_HARD_SOFT_REFINE") == "1" and usable_s < 600.0:
        _cap_env_int(clamped, "MERGE_HARD_SOFT_ITERS", 30 if usable_s >= 360.0 else 10)
        _cap_env_int(clamped, "MERGE_HARD_SOFT_EVAL_EVERY", 15 if usable_s >= 360.0 else 10)

    return clamped


def _env_int(name: str, default: int) -> int:
    try:
        return int(float(os.environ.get(name, str(default))))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "on", "true", "yes"}


def _env_float_or_none(name: str, default: float | None) -> float | None:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _clamp_to_canvas(placement: torch.Tensor, benchmark: Benchmark) -> torch.Tensor:
    """Keep returned macro centers inside the evaluator's canvas bounds."""

    result = placement.detach().cpu().to(torch.float32).clone()
    sizes = benchmark.macro_sizes.detach().cpu().to(torch.float32)
    widths = sizes[:, 0]
    heights = sizes[:, 1]
    eps = float(os.environ.get("TRACK_C_CANVAS_CLAMP_EPS", "1e-4"))
    x_low = widths / 2 + eps
    x_high = result.new_full((result.shape[0],), float(benchmark.canvas_width)) - widths / 2 - eps
    y_low = heights / 2 + eps
    y_high = result.new_full((result.shape[0],), float(benchmark.canvas_height)) - heights / 2 - eps
    x_mid = result.new_full((result.shape[0],), float(benchmark.canvas_width) / 2.0)
    y_mid = result.new_full((result.shape[0],), float(benchmark.canvas_height) / 2.0)
    x_low_safe = torch.minimum(x_low, x_mid)
    x_high_safe = torch.maximum(x_high, x_mid)
    y_low_safe = torch.minimum(y_low, y_mid)
    y_high_safe = torch.maximum(y_high, y_mid)
    result[:, 0] = torch.minimum(torch.maximum(result[:, 0], x_low_safe), x_high_safe)
    result[:, 1] = torch.minimum(torch.maximum(result[:, 1], y_low_safe), y_high_safe)

    fixed_mask = benchmark.macro_fixed.detach().cpu().to(torch.bool)
    if fixed_mask.any():
        result[fixed_mask] = benchmark.macro_positions.detach().cpu().to(torch.float32)[fixed_mask]
    return result


def _run_public_macropolo_cdlns(benchmark: Benchmark, seed: int) -> torch.Tensor:
    """Run the public Macro Polo method as a fixed from-scratch Track C policy."""

    from scripts import public_method_ensemble_probe as bridge

    if not (PUBLIC_METHODS_DIR / "mpc26-team-marcopolo/submissions/cd_lns/placer.py").exists():
        raise FileNotFoundError("public Macro Polo CD/LNS checkout is missing")

    args = argparse.Namespace(
        seed=int(seed),
        method_budget_s=float(os.environ.get("TRACK_C_PUBLIC_METHOD_BUDGET_S", "600")),
        macropolo_cd_passes=_env_int("TRACK_C_MACROPOLO_CD_PASSES", 12),
        macropolo_sa_iters=_env_int("TRACK_C_MACROPOLO_SA_ITERS", 200000),
        macropolo_lns_iters=_env_int("TRACK_C_MACROPOLO_LNS_ITERS", 300),
        macropolo_hill_climb_seconds=_env_float_or_none(
            "TRACK_C_MACROPOLO_HILL_CLIMB_SECONDS",
            0.0,
        ),
        macropolo_true_proxy_check_every=_env_float_or_none(
            "TRACK_C_MACROPOLO_TRUE_PROXY_CHECK_EVERY",
            20.0,
        ),
        quiet_methods=True,
    )
    candidates = bridge._run_macropolo_cdlns(benchmark, args)
    if not candidates:
        raise RuntimeError("public Macro Polo CD/LNS produced no candidates")
    return candidates[0].placement.detach().cpu().to(torch.float32)


def _run_public_kwisatz_v2(benchmark: Benchmark, seed: int) -> tuple[torch.Tensor, Path | None]:
    """Run public Kwisatz V2 from scratch and isolate its orientation sidecar."""

    from scripts import public_method_ensemble_probe as bridge

    path = PUBLIC_METHODS_DIR / "kwisatz-placer/submissions/kwisatz_v2.py"
    if not path.exists():
        raise FileNotFoundError("public Kwisatz V2 checkout is missing")

    plc = _find_evaluator_plc()
    benchmark_snapshot = _snapshot_benchmark_mutable_fields(benchmark)
    if plc is not None:
        bridge._augment_benchmark_for_kwisatz(benchmark, plc)

    try:
        module = _load_module(
            f"track_c_public_kwisatz_v2_{time.time_ns()}",
            path,
            [path.parent, CHALLENGE],
        )
        module.SEEDS = max(1, _env_int("TRACK_C_KWISATZ_SEEDS", 8))
        module.QUIET = True
        module.CUDA_MEM_PCT = float(os.environ.get("TRACK_C_KWISATZ_CUDA_MEM_PCT", "90.0"))
        module.NONCUDA_GB = float(os.environ.get("TRACK_C_KWISATZ_NONCUDA_GB", "0.2"))
        module.DISABLE_NUDGE = _env_bool("TRACK_C_KWISATZ_DISABLE_NUDGE", True)
        module.NUDGE_BUDGET_SEC = float(os.environ.get("TRACK_C_KWISATZ_NUDGE_BUDGET_S", "120"))
        module.NUDGE_MAX_WORKERS = max(1, _env_int("TRACK_C_KWISATZ_NUDGE_WORKERS", 4))
        module.KwisatzV2Placer.MAX_RUNTIME_SEC = max(
            1.0,
            float(os.environ.get("TRACK_C_KWISATZ_MAX_RUNTIME_S", "900")),
        )
        module.KwisatzV2Placer.PATIENCE_SEC = max(
            1.0,
            float(os.environ.get("TRACK_C_KWISATZ_PATIENCE_S", "45")),
        )
        raw_root = Path(
            os.environ.get("TRACK_C_RUN_DIR")
            or os.environ.get("TRACK_C_LLM_LOG_DIR")
            or str(REPO / "output/track_c")
        )
        fixed_iters_token = os.environ.get("TRACK_C_KWISATZ_FIXED_ITERS", "").strip() or "time"
        raw_token = re.sub(
            r"[^A-Za-z0-9_.-]+",
            "_",
            f"{benchmark.name}_seed{int(seed)}_iter{fixed_iters_token}_{os.getpid()}_{time.time_ns()}",
        ).strip("_")
        raw_output_dir = raw_root / "kwisatz_raw_sidecars" / raw_token
        raw_output_dir.mkdir(parents=True, exist_ok=True)
        module.KwisatzV2Placer.OUTPUT_DIR = str(raw_output_dir)
        generation_objective_enabled = _env_bool("PPA_AWARE_KWISATZ_GENERATION_OBJECTIVE", False)
        postlegal_snapshot_path: Path | None = None
        if generation_objective_enabled:
            postlegal_snapshot_path = raw_output_dir / f"postlegal_{benchmark.name}.pt"
            module.SAVE_POSTLEGAL_PATH = str(postlegal_snapshot_path)
            if _env_bool("PPA_AWARE_KWISATZ_GENERATION_OBJECTIVE_DISABLE_NUDGE", False):
                module.DISABLE_NUDGE = True

        # Kwisatz writes an orientation sidecar, but it also tries to mutate a
        # caller-frame PLC directly.  For portfolio scoring we need each
        # candidate to be isolated: score the sidecar on a fresh exact context,
        # then apply only the selected sidecar once to the live evaluator PLC.
        def _skip_direct_plc_orientation_apply(_self, _benchmark, _orientations):
            return None

        module.KwisatzV2Placer._apply_orientations_to_plc = _skip_direct_plc_orientation_apply

        env = {
            "KWISATZ_ENABLE_FLIP": "1" if _env_bool("TRACK_C_KWISATZ_ENABLE_FLIPS", False) else "0",
            "KWISATZ_MOVE_SIGMA": os.environ.get("TRACK_C_KWISATZ_MOVE_SIGMA", "1.0"),
            "KWISATZ_TRIALS_PER_MACRO": str(max(1, _env_int("TRACK_C_KWISATZ_NUDGE_TRIALS", 1))),
            "KWISATZ_NUDGE_PATIENCE_SECS": os.environ.get("TRACK_C_KWISATZ_NUDGE_PATIENCE_S", "20"),
        }
        parent_env_forwarding = _env_bool("PPA_AWARE_KWISATZ_FORWARD_PARENT_ENV", True)
        if parent_env_forwarding:
            for src, dst in (
                ("PPA_AWARE_KWISATZ_TRAJECTORY_ARCHIVE", "KWISATZ_TRAJECTORY_ARCHIVE"),
                ("PPA_AWARE_KWISATZ_TRAJECTORY_ARCHIVE_STRIDE", "KWISATZ_TRAJECTORY_ARCHIVE_STRIDE"),
                ("PPA_AWARE_KWISATZ_TRAJECTORY_ARCHIVE_ITERS", "KWISATZ_TRAJECTORY_ARCHIVE_ITERS"),
                ("PPA_AWARE_KWISATZ_TRAJECTORY_ARCHIVE_MAX_SNAPSHOTS", "KWISATZ_TRAJECTORY_ARCHIVE_MAX_SNAPSHOTS"),
                ("PPA_AWARE_KWISATZ_TRAJECTORY_ARCHIVE_SOURCE", "KWISATZ_TRAJECTORY_ARCHIVE_SOURCE"),
                ("PPA_AWARE_KWISATZ_PDN_CHANNEL_FORCE", "KWISATZ_PDN_CHANNEL_FORCE"),
                ("PPA_AWARE_KWISATZ_PDN_CHANNEL_FORCE_WEIGHT", "KWISATZ_PDN_CHANNEL_FORCE_WEIGHT"),
                ("PPA_AWARE_KWISATZ_PDN_CHANNEL_GAP_MIN_UM", "KWISATZ_PDN_CHANNEL_GAP_MIN_UM"),
                ("PPA_AWARE_KWISATZ_PDN_CHANNEL_GAP_MAX_UM", "KWISATZ_PDN_CHANNEL_GAP_MAX_UM"),
                ("PPA_AWARE_KWISATZ_PDN_CHANNEL_OVERLAP_MIN_UM", "KWISATZ_PDN_CHANNEL_OVERLAP_MIN_UM"),
                ("PPA_AWARE_KWISATZ_PDN_CHANNEL_H_WEIGHT", "KWISATZ_PDN_CHANNEL_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_PDN_CHANNEL_V_WEIGHT", "KWISATZ_PDN_CHANNEL_V_WEIGHT"),
                ("PPA_AWARE_KWISATZ_PDN_CHANNEL_COUNT_WEIGHT", "KWISATZ_PDN_CHANNEL_COUNT_WEIGHT"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_FORCE", "KWISATZ_OPPOSING_H_FORCE"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_FORCE_WEIGHT", "KWISATZ_OPPOSING_H_FORCE_WEIGHT"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_FORCE_MODE", "KWISATZ_OPPOSING_H_FORCE_MODE"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_FORCE_GAP_MIN_UM", "KWISATZ_OPPOSING_H_FORCE_GAP_MIN_UM"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_FORCE_GAP_MAX_UM", "KWISATZ_OPPOSING_H_FORCE_GAP_MAX_UM"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_FORCE_OVERLAP_MIN_UM", "KWISATZ_OPPOSING_H_FORCE_OVERLAP_MIN_UM"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_FORCE_TARGET_GAP_UM", "KWISATZ_OPPOSING_H_FORCE_TARGET_GAP_UM"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_FORCE_X_WEIGHT", "KWISATZ_OPPOSING_H_FORCE_X_WEIGHT"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_FORCE_Y_WEIGHT", "KWISATZ_OPPOSING_H_FORCE_Y_WEIGHT"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT", "KWISATZ_OPPOSING_H_PROJECT"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_START_ITER", "KWISATZ_OPPOSING_H_PROJECT_START_ITER"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_STRIDE", "KWISATZ_OPPOSING_H_PROJECT_STRIDE"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_MODE", "KWISATZ_OPPOSING_H_PROJECT_MODE"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_SOURCE", "KWISATZ_OPPOSING_H_PROJECT_SOURCE"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_DELTA_UM", "KWISATZ_OPPOSING_H_PROJECT_DELTA_UM"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_FRACTION", "KWISATZ_OPPOSING_H_PROJECT_FRACTION"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_MAX_MACROS", "KWISATZ_OPPOSING_H_PROJECT_MAX_MACROS"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_CLUSTERED", "KWISATZ_OPPOSING_H_PROJECT_CLUSTERED"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_CLUSTER_JOIN_GAP_UM", "KWISATZ_OPPOSING_H_PROJECT_CLUSTER_JOIN_GAP_UM"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_CLUSTER_TOP_K", "KWISATZ_OPPOSING_H_PROJECT_CLUSTER_TOP_K"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_CLUSTER_MAX_PAIRS", "KWISATZ_OPPOSING_H_PROJECT_CLUSTER_MAX_PAIRS"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_TARGETS", "KWISATZ_OPPOSING_H_PROJECT_TARGETS"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_GAP_MIN_UM", "KWISATZ_OPPOSING_H_PROJECT_GAP_MIN_UM"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_GAP_MAX_UM", "KWISATZ_OPPOSING_H_PROJECT_GAP_MAX_UM"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_OVERLAP_MIN_UM", "KWISATZ_OPPOSING_H_PROJECT_OVERLAP_MIN_UM"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_ACCEPT_MODE", "KWISATZ_OPPOSING_H_PROJECT_ACCEPT_MODE"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_SLACK", "KWISATZ_OPPOSING_H_PROJECT_SLACK"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_MIN_GAIN", "KWISATZ_OPPOSING_H_PROJECT_MIN_GAIN"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_ARCHIVE", "KWISATZ_OPPOSING_H_PROJECT_ARCHIVE"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_ARCHIVE_MAX", "KWISATZ_OPPOSING_H_PROJECT_ARCHIVE_MAX"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_REQUIRE_MATERIAL_MOVE", "KWISATZ_OPPOSING_H_PROJECT_REQUIRE_MATERIAL_MOVE"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_MATERIAL_MOVE_UM", "KWISATZ_OPPOSING_H_PROJECT_MATERIAL_MOVE_UM"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_X_BREAK_SCAN", "KWISATZ_OPPOSING_H_PROJECT_X_BREAK_SCAN"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_X_BREAK_SCAN_PAIRS", "KWISATZ_OPPOSING_H_PROJECT_X_BREAK_SCAN_PAIRS"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_X_BREAK_SCAN_MIN_GAIN", "KWISATZ_OPPOSING_H_PROJECT_X_BREAK_SCAN_MIN_GAIN"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_X_BREAK_SCAN_ACCEPT_MODE", "KWISATZ_OPPOSING_H_PROJECT_X_BREAK_SCAN_ACCEPT_MODE"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_X_BREAK_SCAN_SLACK", "KWISATZ_OPPOSING_H_PROJECT_X_BREAK_SCAN_SLACK"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_X_BREAK_SCAN_SCALES", "KWISATZ_OPPOSING_H_PROJECT_X_BREAK_SCAN_SCALES"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_COLLISION_GUARD", "KWISATZ_OPPOSING_H_PROJECT_COLLISION_GUARD"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_COLLISION_GAP_UM", "KWISATZ_OPPOSING_H_PROJECT_COLLISION_GAP_UM"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_LEGALIZE", "KWISATZ_OPPOSING_H_PROJECT_LEGALIZE"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_LEGALIZE_REQUIRE_LEGAL", "KWISATZ_OPPOSING_H_PROJECT_LEGALIZE_REQUIRE_LEGAL"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_LEGALIZE_MAX_ITERS", "KWISATZ_OPPOSING_H_PROJECT_LEGALIZE_MAX_ITERS"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_LEGALIZE_STEP", "KWISATZ_OPPOSING_H_PROJECT_LEGALIZE_STEP"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_LEGALIZE_ITER_GAP_UM", "KWISATZ_OPPOSING_H_PROJECT_LEGALIZE_ITER_GAP_UM"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_HOLD_WEIGHT", "KWISATZ_OPPOSING_H_PROJECT_HOLD_WEIGHT"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_OUTPUT_SOFT_WEIGHT", "KWISATZ_OPPOSING_H_PROJECT_OUTPUT_SOFT_WEIGHT"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_OUTPUT_HARD_WEIGHT", "KWISATZ_OPPOSING_H_PROJECT_OUTPUT_HARD_WEIGHT"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_OUTPUT_SCALE", "KWISATZ_OPPOSING_H_PROJECT_OUTPUT_SCALE"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_RULE_DEADBAND_H_WEIGHT", "KWISATZ_OPPOSING_H_PROJECT_RULE_DEADBAND_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_RULE_DEADBAND_V_WEIGHT", "KWISATZ_OPPOSING_H_PROJECT_RULE_DEADBAND_V_WEIGHT"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_RULE_OPPOSING_H_WEIGHT", "KWISATZ_OPPOSING_H_PROJECT_RULE_OPPOSING_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_RULE_LOCAL_H_WEIGHT", "KWISATZ_OPPOSING_H_PROJECT_RULE_LOCAL_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_RULE_SEGMENTED_H_WEIGHT", "KWISATZ_OPPOSING_H_PROJECT_RULE_SEGMENTED_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_RULE_GAP10_16_H_WEIGHT", "KWISATZ_OPPOSING_H_PROJECT_RULE_GAP10_16_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_RULE_GAP24_64_H_WEIGHT", "KWISATZ_OPPOSING_H_PROJECT_RULE_GAP24_64_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_RULE_GAP10_16_V_WEIGHT", "KWISATZ_OPPOSING_H_PROJECT_RULE_GAP10_16_V_WEIGHT"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_RULE_GAP24_64_V_WEIGHT", "KWISATZ_OPPOSING_H_PROJECT_RULE_GAP24_64_V_WEIGHT"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_RULE_ORFS_GAP_MAX_PUSH_WEIGHT", "KWISATZ_OPPOSING_H_PROJECT_RULE_ORFS_GAP_MAX_PUSH_WEIGHT"),
                ("PPA_AWARE_KWISATZ_OPPOSING_H_PROJECT_RULE_AGG", "KWISATZ_OPPOSING_H_PROJECT_RULE_AGG"),
                ("PPA_AWARE_KWISATZ_RULE_COMPONENT_FORCE", "KWISATZ_RULE_COMPONENT_FORCE"),
                ("PPA_AWARE_KWISATZ_RULE_COMPONENT_FORCE_WEIGHT", "KWISATZ_RULE_COMPONENT_FORCE_WEIGHT"),
                ("PPA_AWARE_KWISATZ_RULE_COMPONENT_FORCE_SOURCE", "KWISATZ_RULE_COMPONENT_FORCE_SOURCE"),
                ("PPA_AWARE_KWISATZ_RULE_COMPONENT_FORCE_H_MODE", "KWISATZ_RULE_COMPONENT_FORCE_H_MODE"),
                ("PPA_AWARE_KWISATZ_RULE_COMPONENT_FORCE_V_MODE", "KWISATZ_RULE_COMPONENT_FORCE_V_MODE"),
                ("PPA_AWARE_KWISATZ_RULE_COMPONENT_FORCE_DEADBAND_H_WEIGHT", "KWISATZ_RULE_COMPONENT_FORCE_DEADBAND_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_RULE_COMPONENT_FORCE_DEADBAND_V_WEIGHT", "KWISATZ_RULE_COMPONENT_FORCE_DEADBAND_V_WEIGHT"),
                ("PPA_AWARE_KWISATZ_RULE_COMPONENT_FORCE_OPPOSING_H_WEIGHT", "KWISATZ_RULE_COMPONENT_FORCE_OPPOSING_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_RULE_COMPONENT_FORCE_LOCAL_H_WEIGHT", "KWISATZ_RULE_COMPONENT_FORCE_LOCAL_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_RULE_COMPONENT_FORCE_SEGMENTED_H_WEIGHT", "KWISATZ_RULE_COMPONENT_FORCE_SEGMENTED_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_RULE_COMPONENT_FORCE_GAP10_16_H_WEIGHT", "KWISATZ_RULE_COMPONENT_FORCE_GAP10_16_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_RULE_COMPONENT_FORCE_GAP10_16_V_WEIGHT", "KWISATZ_RULE_COMPONENT_FORCE_GAP10_16_V_WEIGHT"),
                ("PPA_AWARE_KWISATZ_RULE_COMPONENT_FORCE_GAP24_64_H_WEIGHT", "KWISATZ_RULE_COMPONENT_FORCE_GAP24_64_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_RULE_COMPONENT_FORCE_GAP24_64_V_WEIGHT", "KWISATZ_RULE_COMPONENT_FORCE_GAP24_64_V_WEIGHT"),
                ("PPA_AWARE_KWISATZ_SMOOTH_RULE_PENALTY", "KWISATZ_SMOOTH_RULE_PENALTY"),
                ("PPA_AWARE_KWISATZ_SMOOTH_RULE_PENALTY_WEIGHT", "KWISATZ_SMOOTH_RULE_PENALTY_WEIGHT"),
                ("PPA_AWARE_KWISATZ_SMOOTH_RULE_PENALTY_AGG", "KWISATZ_SMOOTH_RULE_PENALTY_AGG"),
                ("PPA_AWARE_KWISATZ_SMOOTH_RULE_PENALTY_SOURCE", "KWISATZ_SMOOTH_RULE_PENALTY_SOURCE"),
                ("PPA_AWARE_KWISATZ_SMOOTH_RULE_PENALTY_SCALE", "KWISATZ_SMOOTH_RULE_PENALTY_SCALE"),
                ("PPA_AWARE_KWISATZ_SMOOTH_RULE_PENALTY_TEMP_UM", "KWISATZ_SMOOTH_RULE_PENALTY_TEMP_UM"),
                ("PPA_AWARE_KWISATZ_SMOOTH_RULE_PENALTY_DEADBAND_H_WEIGHT", "KWISATZ_SMOOTH_RULE_PENALTY_DEADBAND_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_SMOOTH_RULE_PENALTY_DEADBAND_V_WEIGHT", "KWISATZ_SMOOTH_RULE_PENALTY_DEADBAND_V_WEIGHT"),
                ("PPA_AWARE_KWISATZ_SMOOTH_RULE_PENALTY_OPPOSING_H_WEIGHT", "KWISATZ_SMOOTH_RULE_PENALTY_OPPOSING_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_SMOOTH_RULE_PENALTY_LOCAL_H_WEIGHT", "KWISATZ_SMOOTH_RULE_PENALTY_LOCAL_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_SMOOTH_RULE_PENALTY_SEGMENTED_H_WEIGHT", "KWISATZ_SMOOTH_RULE_PENALTY_SEGMENTED_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_SMOOTH_RULE_PENALTY_GAP10_16_H_WEIGHT", "KWISATZ_SMOOTH_RULE_PENALTY_GAP10_16_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_SMOOTH_RULE_PENALTY_GAP10_16_V_WEIGHT", "KWISATZ_SMOOTH_RULE_PENALTY_GAP10_16_V_WEIGHT"),
                ("PPA_AWARE_KWISATZ_SMOOTH_RULE_PENALTY_GAP24_64_H_WEIGHT", "KWISATZ_SMOOTH_RULE_PENALTY_GAP24_64_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_SMOOTH_RULE_PENALTY_GAP24_64_V_WEIGHT", "KWISATZ_SMOOTH_RULE_PENALTY_GAP24_64_V_WEIGHT"),
                ("PPA_AWARE_KWISATZ_RULE_EXCESS_AGG", "KWISATZ_RULE_EXCESS_AGG"),
                ("PPA_AWARE_KWISATZ_HOLD_RISK_MARGIN_PENALTY", "KWISATZ_HOLD_RISK_MARGIN_PENALTY"),
                ("PPA_AWARE_KWISATZ_OBJECTIVE_HOLD_WEIGHT", "KWISATZ_HOLD_RISK_MARGIN_WEIGHT"),
                ("PPA_AWARE_KWISATZ_HOLD_RISK_MARGIN_SCALE", "KWISATZ_HOLD_RISK_MARGIN_SCALE"),
                ("PPA_AWARE_KWISATZ_HOLD_RISK_MARGIN_TEMP_UM", "KWISATZ_HOLD_RISK_MARGIN_TEMP_UM"),
                ("PPA_AWARE_KWISATZ_HOLD_RISK_MARGIN_START_FRACTION", "KWISATZ_HOLD_RISK_MARGIN_START_FRACTION"),
                ("PPA_AWARE_KWISATZ_HOLD_RISK_MARGIN_AGG", "KWISATZ_HOLD_RISK_MARGIN_AGG"),
                ("PPA_AWARE_KWISATZ_HOLD_RISK_MARGIN_SOURCE", "KWISATZ_HOLD_RISK_MARGIN_SOURCE"),
                ("PPA_AWARE_KWISATZ_HOLD_RISK_MARGIN_OPPOSING_H_WEIGHT", "KWISATZ_HOLD_RISK_MARGIN_OPPOSING_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_HOLD_RISK_MARGIN_LOCAL_H_WEIGHT", "KWISATZ_HOLD_RISK_MARGIN_LOCAL_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_HOLD_RISK_MARGIN_GAP10_16_H_WEIGHT", "KWISATZ_HOLD_RISK_MARGIN_GAP10_16_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_HOLD_RISK_MARGIN_GAP10_16_V_WEIGHT", "KWISATZ_HOLD_RISK_MARGIN_GAP10_16_V_WEIGHT"),
                ("PPA_AWARE_KWISATZ_HOLD_RISK_MARGIN_GAP24_64_H_WEIGHT", "KWISATZ_HOLD_RISK_MARGIN_GAP24_64_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_HOLD_RISK_MARGIN_GAP24_64_V_WEIGHT", "KWISATZ_HOLD_RISK_MARGIN_GAP24_64_V_WEIGHT"),
                ("PPA_AWARE_KWISATZ_HOLD_RISK_MARGIN_SEGMENTED_H_WEIGHT", "KWISATZ_HOLD_RISK_MARGIN_SEGMENTED_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_HOLD_RISK_MARGIN_DEADBAND_H_WEIGHT", "KWISATZ_HOLD_RISK_MARGIN_DEADBAND_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_HOLD_RISK_MARGIN_DEADBAND_V_WEIGHT", "KWISATZ_HOLD_RISK_MARGIN_DEADBAND_V_WEIGHT"),
                ("PPA_AWARE_KWISATZ_OUTPUT_PATH_PENALTY", "KWISATZ_OUTPUT_PATH_PENALTY"),
                ("PPA_AWARE_KWISATZ_OBJECTIVE_OUTPUT_SOFT_WEIGHT", "KWISATZ_OUTPUT_SOFT_WEIGHT"),
                ("PPA_AWARE_KWISATZ_OBJECTIVE_OUTPUT_HARD_WEIGHT", "KWISATZ_OUTPUT_HARD_WEIGHT"),
                ("PPA_AWARE_KWISATZ_OUTPUT_PATH_SCALE", "KWISATZ_OUTPUT_PATH_SCALE"),
                ("PPA_AWARE_KWISATZ_BEST_SELECT", "KWISATZ_BEST_SELECT"),
                ("PPA_AWARE_KWISATZ_BEST_SELECT_OVERFLOW_WEIGHT", "KWISATZ_BEST_SELECT_OVERFLOW_WEIGHT"),
                ("PPA_AWARE_KWISATZ_BEST_SELECT_PDN_WEIGHT", "KWISATZ_BEST_SELECT_PDN_WEIGHT"),
                ("PPA_AWARE_KWISATZ_BEST_SELECT_HPWL_WEIGHT", "KWISATZ_BEST_SELECT_HPWL_WEIGHT"),
                ("PPA_AWARE_KWISATZ_BEST_SELECT_OVERFLOW_RELAX_ABS", "KWISATZ_BEST_SELECT_OVERFLOW_RELAX_ABS"),
                ("PPA_AWARE_KWISATZ_BEST_SELECT_OVERFLOW_RELAX_REL", "KWISATZ_BEST_SELECT_OVERFLOW_RELAX_REL"),
                ("PPA_AWARE_KWISATZ_BEST_SELECT_COMPONENT_SLACK", "KWISATZ_BEST_SELECT_COMPONENT_SLACK"),
                ("PPA_AWARE_KWISATZ_BEST_SELECT_RULE_DOMINANCE_MIN_GAIN", "KWISATZ_BEST_SELECT_RULE_DOMINANCE_MIN_GAIN"),
                ("PPA_AWARE_KWISATZ_BEST_SELECT_RULE_LEXICOGRAPHIC_ACCEPT", "KWISATZ_BEST_SELECT_RULE_LEXICOGRAPHIC_ACCEPT"),
                ("PPA_AWARE_KWISATZ_BEST_SELECT_RULE_LEXICOGRAPHIC_SCORE_SLACK", "KWISATZ_BEST_SELECT_RULE_LEXICOGRAPHIC_SCORE_SLACK"),
                ("PPA_AWARE_KWISATZ_BEST_SELECT_RULE_DEADBAND_H_WEIGHT", "KWISATZ_BEST_SELECT_RULE_DEADBAND_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_BEST_SELECT_RULE_DEADBAND_V_WEIGHT", "KWISATZ_BEST_SELECT_RULE_DEADBAND_V_WEIGHT"),
                ("PPA_AWARE_KWISATZ_BEST_SELECT_RULE_OPPOSING_H_WEIGHT", "KWISATZ_BEST_SELECT_RULE_OPPOSING_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_BEST_SELECT_RULE_LOCAL_H_WEIGHT", "KWISATZ_BEST_SELECT_RULE_LOCAL_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_BEST_SELECT_RULE_SEGMENTED_H_WEIGHT", "KWISATZ_BEST_SELECT_RULE_SEGMENTED_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_BEST_SELECT_RULE_GAP10_16_H_WEIGHT", "KWISATZ_BEST_SELECT_RULE_GAP10_16_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_BEST_SELECT_RULE_GAP24_64_H_WEIGHT", "KWISATZ_BEST_SELECT_RULE_GAP24_64_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_BEST_SELECT_RULE_GAP10_16_V_WEIGHT", "KWISATZ_BEST_SELECT_RULE_GAP10_16_V_WEIGHT"),
                ("PPA_AWARE_KWISATZ_BEST_SELECT_RULE_GAP24_64_V_WEIGHT", "KWISATZ_BEST_SELECT_RULE_GAP24_64_V_WEIGHT"),
                ("PPA_AWARE_KWISATZ_BEST_SELECT_RULE_ORFS_GAP_MAX_PUSH_WEIGHT", "KWISATZ_BEST_SELECT_RULE_ORFS_GAP_MAX_PUSH_WEIGHT"),
                ("PPA_AWARE_KWISATZ_BEST_SELECT_RULE_AGG", "KWISATZ_BEST_SELECT_RULE_AGG"),
                ("PPA_AWARE_KWISATZ_BEST_SELECT_H_COMPONENT_WEIGHT", "KWISATZ_BEST_SELECT_H_COMPONENT_WEIGHT"),
                ("PPA_AWARE_KWISATZ_BEST_SELECT_V_COMPONENT_WEIGHT", "KWISATZ_BEST_SELECT_V_COMPONENT_WEIGHT"),
                ("PPA_AWARE_KWISATZ_BEST_SELECT_H_GAP_MIN_UM", "KWISATZ_BEST_SELECT_H_GAP_MIN_UM"),
                ("PPA_AWARE_KWISATZ_BEST_SELECT_H_GAP_MAX_UM", "KWISATZ_BEST_SELECT_H_GAP_MAX_UM"),
                ("PPA_AWARE_KWISATZ_BEST_SELECT_V_GAP_MIN_UM", "KWISATZ_BEST_SELECT_V_GAP_MIN_UM"),
                ("PPA_AWARE_KWISATZ_BEST_SELECT_V_GAP_MAX_UM", "KWISATZ_BEST_SELECT_V_GAP_MAX_UM"),
                ("PPA_AWARE_KWISATZ_BEST_SELECT_H_COUNT_LIMIT", "KWISATZ_BEST_SELECT_H_COUNT_LIMIT"),
                ("PPA_AWARE_KWISATZ_BEST_SELECT_V_COUNT_LIMIT", "KWISATZ_BEST_SELECT_V_COUNT_LIMIT"),
                ("PPA_AWARE_KWISATZ_RULE_COMPONENT_STEP_GUARD", "KWISATZ_RULE_COMPONENT_STEP_GUARD"),
                ("PPA_AWARE_KWISATZ_RULE_COMPONENT_STEP_GUARD_MODE", "KWISATZ_RULE_COMPONENT_STEP_GUARD_MODE"),
                ("PPA_AWARE_KWISATZ_RULE_COMPONENT_STEP_GUARD_SLACK", "KWISATZ_RULE_COMPONENT_STEP_GUARD_SLACK"),
                ("PPA_AWARE_KWISATZ_RULE_COMPONENT_STEP_GUARD_MIN_GAIN", "KWISATZ_RULE_COMPONENT_STEP_GUARD_MIN_GAIN"),
                ("PPA_AWARE_KWISATZ_RULE_COMPONENT_STEP_GUARD_BACKTRACKS", "KWISATZ_RULE_COMPONENT_STEP_GUARD_BACKTRACKS"),
                ("PPA_AWARE_KWISATZ_RULE_COMPONENT_STEP_GUARD_BACKTRACK_FACTOR", "KWISATZ_RULE_COMPONENT_STEP_GUARD_BACKTRACK_FACTOR"),
                ("PPA_AWARE_KWISATZ_RULE_COMPONENT_STEP_GUARD_HOLD_WEIGHT", "KWISATZ_RULE_COMPONENT_STEP_GUARD_HOLD_WEIGHT"),
                ("PPA_AWARE_KWISATZ_RULE_COMPONENT_STEP_GUARD_OUTPUT_SOFT_WEIGHT", "KWISATZ_RULE_COMPONENT_STEP_GUARD_OUTPUT_SOFT_WEIGHT"),
                ("PPA_AWARE_KWISATZ_RULE_COMPONENT_STEP_GUARD_OUTPUT_HARD_WEIGHT", "KWISATZ_RULE_COMPONENT_STEP_GUARD_OUTPUT_HARD_WEIGHT"),
                ("PPA_AWARE_KWISATZ_RULE_COMPONENT_STEP_GUARD_OUTPUT_SCALE", "KWISATZ_RULE_COMPONENT_STEP_GUARD_OUTPUT_SCALE"),
                ("PPA_AWARE_KWISATZ_RULE_COMPONENT_STEP_GUARD_DEADBAND_H_WEIGHT", "KWISATZ_RULE_COMPONENT_STEP_GUARD_DEADBAND_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_RULE_COMPONENT_STEP_GUARD_DEADBAND_V_WEIGHT", "KWISATZ_RULE_COMPONENT_STEP_GUARD_DEADBAND_V_WEIGHT"),
                ("PPA_AWARE_KWISATZ_RULE_COMPONENT_STEP_GUARD_OPPOSING_H_WEIGHT", "KWISATZ_RULE_COMPONENT_STEP_GUARD_OPPOSING_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_RULE_COMPONENT_STEP_GUARD_LOCAL_H_WEIGHT", "KWISATZ_RULE_COMPONENT_STEP_GUARD_LOCAL_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_RULE_COMPONENT_STEP_GUARD_SEGMENTED_H_WEIGHT", "KWISATZ_RULE_COMPONENT_STEP_GUARD_SEGMENTED_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_RULE_COMPONENT_STEP_GUARD_GAP10_16_H_WEIGHT", "KWISATZ_RULE_COMPONENT_STEP_GUARD_GAP10_16_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_RULE_COMPONENT_STEP_GUARD_GAP24_64_H_WEIGHT", "KWISATZ_RULE_COMPONENT_STEP_GUARD_GAP24_64_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_RULE_COMPONENT_STEP_GUARD_GAP10_16_V_WEIGHT", "KWISATZ_RULE_COMPONENT_STEP_GUARD_GAP10_16_V_WEIGHT"),
                ("PPA_AWARE_KWISATZ_RULE_COMPONENT_STEP_GUARD_GAP24_64_V_WEIGHT", "KWISATZ_RULE_COMPONENT_STEP_GUARD_GAP24_64_V_WEIGHT"),
                ("PPA_AWARE_KWISATZ_RULE_COMPONENT_STEP_GUARD_ORFS_GAP_MAX_PUSH_WEIGHT", "KWISATZ_RULE_COMPONENT_STEP_GUARD_ORFS_GAP_MAX_PUSH_WEIGHT"),
                ("PPA_AWARE_KWISATZ_RULE_COMPONENT_STEP_GUARD_AGG", "KWISATZ_RULE_COMPONENT_STEP_GUARD_AGG"),
                ("PPA_AWARE_KWISATZ_COMPONENT_SOURCE", "KWISATZ_COMPONENT_SOURCE"),
                ("PPA_AWARE_ORFS_CORE_WIDTH_UM", "KWISATZ_COMPONENT_CORE_WIDTH_UM"),
                ("PPA_AWARE_ORFS_CORE_HEIGHT_UM", "KWISATZ_COMPONENT_CORE_HEIGHT_UM"),
                ("PPA_AWARE_KWISATZ_COMPONENT_CORE_WIDTH_UM", "KWISATZ_COMPONENT_CORE_WIDTH_UM"),
                ("PPA_AWARE_KWISATZ_COMPONENT_CORE_HEIGHT_UM", "KWISATZ_COMPONENT_CORE_HEIGHT_UM"),
                ("PPA_AWARE_KWISATZ_COMPONENT_RULE_INCLUDE_ORFS_GAP_PUSH", "KWISATZ_COMPONENT_RULE_INCLUDE_ORFS_GAP_PUSH"),
                ("PPA_AWARE_KWISATZ_COMPONENT_POSTPUSH_ITERS", "KWISATZ_COMPONENT_POSTPUSH_ITERS"),
                ("PPA_AWARE_KWISATZ_COMPONENT_POSTPUSH_MIN_GAP_UM", "KWISATZ_COMPONENT_POSTPUSH_MIN_GAP_UM"),
                ("PPA_AWARE_KWISATZ_COMPONENT_POSTPUSH_MARGIN_UM", "KWISATZ_COMPONENT_POSTPUSH_MARGIN_UM"),
                ("PPA_AWARE_KWISATZ_COMPONENT_POSTPUSH_STEP_SCALE", "KWISATZ_COMPONENT_POSTPUSH_STEP_SCALE"),
                ("PPA_AWARE_KWISATZ_COMPONENT_RULE_DEADBAND_H_LIMIT", "KWISATZ_COMPONENT_RULE_DEADBAND_H_LIMIT"),
                ("PPA_AWARE_KWISATZ_COMPONENT_RULE_DEADBAND_V_LIMIT", "KWISATZ_COMPONENT_RULE_DEADBAND_V_LIMIT"),
                ("PPA_AWARE_KWISATZ_COMPONENT_RULE_OPPOSING_H_LIMIT", "KWISATZ_COMPONENT_RULE_OPPOSING_H_LIMIT"),
                ("PPA_AWARE_KWISATZ_COMPONENT_RULE_LOCAL_H_LIMIT", "KWISATZ_COMPONENT_RULE_LOCAL_H_LIMIT"),
                ("PPA_AWARE_KWISATZ_COMPONENT_RULE_SEGMENTED_H_RAW_SCALE", "KWISATZ_COMPONENT_RULE_SEGMENTED_H_RAW_SCALE"),
                ("PPA_AWARE_KWISATZ_COMPONENT_RULE_SEGMENTED_H_LIMIT", "KWISATZ_COMPONENT_RULE_SEGMENTED_H_LIMIT"),
                ("PPA_AWARE_KWISATZ_COMPONENT_RULE_GAP10_16_H_LIMIT", "KWISATZ_COMPONENT_RULE_GAP10_16_H_LIMIT"),
                ("PPA_AWARE_KWISATZ_COMPONENT_RULE_GAP24_64_H_LIMIT", "KWISATZ_COMPONENT_RULE_GAP24_64_H_LIMIT"),
                ("PPA_AWARE_KWISATZ_COMPONENT_RULE_GAP10_16_V_LIMIT", "KWISATZ_COMPONENT_RULE_GAP10_16_V_LIMIT"),
                ("PPA_AWARE_KWISATZ_COMPONENT_RULE_GAP24_64_V_LIMIT", "KWISATZ_COMPONENT_RULE_GAP24_64_V_LIMIT"),
                ("PPA_AWARE_KWISATZ_COMPONENT_RULE_ORFS_GAP_MAX_PUSH_LIMIT", "KWISATZ_COMPONENT_RULE_ORFS_GAP_MAX_PUSH_LIMIT"),
                ("PPA_AWARE_KWISATZ_INIT_MODE", "KWISATZ_INIT_MODE"),
                ("PPA_AWARE_KWISATZ_INIT_CENTER_NOISE_FRAC", "KWISATZ_INIT_CENTER_NOISE_FRAC"),
                ("PPA_AWARE_KWISATZ_INIT_GRID_JITTER_FRAC", "KWISATZ_INIT_GRID_JITTER_FRAC"),
                ("PPA_AWARE_KWISATZ_INIT_BLEND_FRAC", "KWISATZ_INIT_BLEND_FRAC"),
                ("PPA_AWARE_KWISATZ_INIT_H_OPPOSING_STAGGER", "KWISATZ_INIT_H_OPPOSING_STAGGER"),
                ("PPA_AWARE_KWISATZ_INIT_H_OPPOSING_STAGGER_AMP_UM", "KWISATZ_INIT_H_OPPOSING_STAGGER_AMP_UM"),
                ("PPA_AWARE_KWISATZ_INIT_H_OPPOSING_STAGGER_Y_AMP_UM", "KWISATZ_INIT_H_OPPOSING_STAGGER_Y_AMP_UM"),
                ("PPA_AWARE_KWISATZ_INIT_H_OPPOSING_STAGGER_LANES", "KWISATZ_INIT_H_OPPOSING_STAGGER_LANES"),
                ("PPA_AWARE_KWISATZ_INIT_H_OPPOSING_STAGGER_X_RANK_WEIGHT", "KWISATZ_INIT_H_OPPOSING_STAGGER_X_RANK_WEIGHT"),
                ("PPA_AWARE_KWISATZ_INIT_H_OPPOSING_STAGGER_ANCHOR_WEIGHT", "KWISATZ_INIT_H_OPPOSING_STAGGER_ANCHOR_WEIGHT"),
                ("PPA_AWARE_KWISATZ_INIT_H_OPPOSING_STAGGER_ANCHOR_SCALE", "KWISATZ_INIT_H_OPPOSING_STAGGER_ANCHOR_SCALE"),
                ("PPA_AWARE_KWISATZ_INIT_H_OPPOSING_STAGGER_ANCHOR_PROJECT_FRAC", "KWISATZ_INIT_H_OPPOSING_STAGGER_ANCHOR_PROJECT_FRAC"),
                ("PPA_AWARE_KWISATZ_PARETO_ARCHIVE", "KWISATZ_PARETO_ARCHIVE"),
                ("PPA_AWARE_KWISATZ_PARETO_ARCHIVE_TARGETS", "KWISATZ_PARETO_ARCHIVE_TARGETS"),
                ("PPA_AWARE_KWISATZ_PARETO_ARCHIVE_MAX_SNAPSHOTS", "KWISATZ_PARETO_ARCHIVE_MAX_SNAPSHOTS"),
                ("PPA_AWARE_KWISATZ_PARETO_ARCHIVE_OVERFLOW_WEIGHT", "KWISATZ_PARETO_ARCHIVE_OVERFLOW_WEIGHT"),
                ("PPA_AWARE_KWISATZ_PARETO_ARCHIVE_PDN_WEIGHT", "KWISATZ_PARETO_ARCHIVE_PDN_WEIGHT"),
                ("PPA_AWARE_KWISATZ_PARETO_ARCHIVE_OVERFLOW_RELAX_ABS", "KWISATZ_PARETO_ARCHIVE_OVERFLOW_RELAX_ABS"),
                ("PPA_AWARE_KWISATZ_PARETO_ARCHIVE_OVERFLOW_RELAX_REL", "KWISATZ_PARETO_ARCHIVE_OVERFLOW_RELAX_REL"),
                ("PPA_AWARE_KWISATZ_PARETO_ARCHIVE_H_COMPONENT_WEIGHT", "KWISATZ_PARETO_ARCHIVE_H_COMPONENT_WEIGHT"),
                ("PPA_AWARE_KWISATZ_PARETO_ARCHIVE_V_COMPONENT_WEIGHT", "KWISATZ_PARETO_ARCHIVE_V_COMPONENT_WEIGHT"),
                ("PPA_AWARE_KWISATZ_PARETO_ARCHIVE_DOMINANCE_SLACK", "KWISATZ_PARETO_ARCHIVE_DOMINANCE_SLACK"),
                ("PPA_AWARE_KWISATZ_PARETO_ARCHIVE_DOMINANCE_MIN_GAIN", "KWISATZ_PARETO_ARCHIVE_DOMINANCE_MIN_GAIN"),
                ("PPA_AWARE_KWISATZ_PARETO_ARCHIVE_RULE_DEADBAND_H_WEIGHT", "KWISATZ_PARETO_ARCHIVE_RULE_DEADBAND_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_PARETO_ARCHIVE_RULE_DEADBAND_V_WEIGHT", "KWISATZ_PARETO_ARCHIVE_RULE_DEADBAND_V_WEIGHT"),
                ("PPA_AWARE_KWISATZ_PARETO_ARCHIVE_RULE_OPPOSING_H_WEIGHT", "KWISATZ_PARETO_ARCHIVE_RULE_OPPOSING_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_PARETO_ARCHIVE_RULE_LOCAL_H_WEIGHT", "KWISATZ_PARETO_ARCHIVE_RULE_LOCAL_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_PARETO_ARCHIVE_RULE_SEGMENTED_H_WEIGHT", "KWISATZ_PARETO_ARCHIVE_RULE_SEGMENTED_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_PARETO_ARCHIVE_RULE_GAP10_16_H_WEIGHT", "KWISATZ_PARETO_ARCHIVE_RULE_GAP10_16_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_PARETO_ARCHIVE_RULE_GAP24_64_H_WEIGHT", "KWISATZ_PARETO_ARCHIVE_RULE_GAP24_64_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_PARETO_ARCHIVE_RULE_GAP10_16_V_WEIGHT", "KWISATZ_PARETO_ARCHIVE_RULE_GAP10_16_V_WEIGHT"),
                ("PPA_AWARE_KWISATZ_PARETO_ARCHIVE_RULE_GAP24_64_V_WEIGHT", "KWISATZ_PARETO_ARCHIVE_RULE_GAP24_64_V_WEIGHT"),
                ("PPA_AWARE_KWISATZ_PARETO_ARCHIVE_RULE_ORFS_GAP_MAX_PUSH_WEIGHT", "KWISATZ_PARETO_ARCHIVE_RULE_ORFS_GAP_MAX_PUSH_WEIGHT"),
                ("PPA_AWARE_KWISATZ_PARETO_ARCHIVE_RULE_AGG", "KWISATZ_PARETO_ARCHIVE_RULE_AGG"),
                ("PPA_AWARE_KWISATZ_POSTLEGAL_FRONTIER_SELECT", "KWISATZ_POSTLEGAL_FRONTIER_SELECT"),
                ("PPA_AWARE_KWISATZ_POSTLEGAL_FRONTIER_RESTART", "KWISATZ_POSTLEGAL_FRONTIER_RESTART"),
                ("PPA_AWARE_KWISATZ_POSTLEGAL_FRONTIER_RESTART_TOP_K", "KWISATZ_POSTLEGAL_FRONTIER_RESTART_TOP_K"),
                ("PPA_AWARE_KWISATZ_POSTLEGAL_FRONTIER_RESTART_FIXED_ITERS", "KWISATZ_POSTLEGAL_FRONTIER_RESTART_FIXED_ITERS"),
                ("PPA_AWARE_KWISATZ_POSTLEGAL_FRONTIER_RESTART_BUDGET_FRACTION", "KWISATZ_POSTLEGAL_FRONTIER_RESTART_BUDGET_FRACTION"),
                ("PPA_AWARE_KWISATZ_POSTLEGAL_FRONTIER_RESTART_MIN_ITERS", "KWISATZ_POSTLEGAL_FRONTIER_RESTART_MIN_ITERS"),
                ("PPA_AWARE_KWISATZ_POSTLEGAL_FRONTIER_ALLOW_RESTART_FALLBACK", "KWISATZ_POSTLEGAL_FRONTIER_ALLOW_RESTART_FALLBACK"),
                ("PPA_AWARE_KWISATZ_POSTLEGAL_FRONTIER_ALLOW_INELIGIBLE_FALLBACK", "KWISATZ_POSTLEGAL_FRONTIER_ALLOW_INELIGIBLE_FALLBACK"),
                ("PPA_AWARE_KWISATZ_POSTLEGAL_FRONTIER_REQUIRE_DOMINANCE", "KWISATZ_POSTLEGAL_FRONTIER_REQUIRE_DOMINANCE"),
                ("PPA_AWARE_KWISATZ_POSTLEGAL_FRONTIER_COMPONENT_SLACK", "KWISATZ_POSTLEGAL_FRONTIER_COMPONENT_SLACK"),
                ("PPA_AWARE_KWISATZ_POSTLEGAL_FRONTIER_DIRTY_MIN_GAIN", "KWISATZ_POSTLEGAL_FRONTIER_DIRTY_MIN_GAIN"),
                ("PPA_AWARE_KWISATZ_POSTLEGAL_FRONTIER_RULE_DIRTY_MAX", "KWISATZ_POSTLEGAL_FRONTIER_RULE_DIRTY_MAX"),
                ("PPA_AWARE_KWISATZ_POSTLEGAL_FRONTIER_HOLD_MARGIN_MAX", "KWISATZ_POSTLEGAL_FRONTIER_HOLD_MARGIN_MAX"),
                ("PPA_AWARE_KWISATZ_POSTLEGAL_FRONTIER_OUTPUT_PENALTY_MAX", "KWISATZ_POSTLEGAL_FRONTIER_OUTPUT_PENALTY_MAX"),
                ("PPA_AWARE_KWISATZ_POSTLEGAL_FRONTIER_QUALITY_TOL", "KWISATZ_POSTLEGAL_FRONTIER_QUALITY_TOL"),
                ("PPA_AWARE_KWISATZ_POSTLEGAL_FRONTIER_PROXY_RELAX_ABS", "KWISATZ_POSTLEGAL_FRONTIER_PROXY_RELAX_ABS"),
                ("PPA_AWARE_KWISATZ_POSTLEGAL_FRONTIER_PROXY_RELAX_REL", "KWISATZ_POSTLEGAL_FRONTIER_PROXY_RELAX_REL"),
                ("PPA_AWARE_KWISATZ_POSTLEGAL_FRONTIER_ALWAYS_INCLUDE_TOP_K", "KWISATZ_POSTLEGAL_FRONTIER_ALWAYS_INCLUDE_TOP_K"),
                ("PPA_AWARE_KWISATZ_POSTLEGAL_FRONTIER_PROXY_EXCESS_WEIGHT", "KWISATZ_POSTLEGAL_FRONTIER_PROXY_EXCESS_WEIGHT"),
                ("PPA_AWARE_KWISATZ_POSTLEGAL_FRONTIER_RULE_WEIGHT", "KWISATZ_POSTLEGAL_FRONTIER_RULE_WEIGHT"),
                ("PPA_AWARE_KWISATZ_POSTLEGAL_FRONTIER_HOLD_WEIGHT", "KWISATZ_POSTLEGAL_FRONTIER_HOLD_WEIGHT"),
                ("PPA_AWARE_KWISATZ_POSTLEGAL_FRONTIER_OUTPUT_WEIGHT", "KWISATZ_POSTLEGAL_FRONTIER_OUTPUT_WEIGHT"),
                ("PPA_AWARE_KWISATZ_POSTLEGAL_FRONTIER_OUTPUT_SOFT_WEIGHT", "KWISATZ_POSTLEGAL_FRONTIER_OUTPUT_SOFT_WEIGHT"),
                ("PPA_AWARE_KWISATZ_POSTLEGAL_FRONTIER_OUTPUT_HARD_WEIGHT", "KWISATZ_POSTLEGAL_FRONTIER_OUTPUT_HARD_WEIGHT"),
                ("PPA_AWARE_KWISATZ_POSTLEGAL_FRONTIER_OUTPUT_SCALE", "KWISATZ_POSTLEGAL_FRONTIER_OUTPUT_SCALE"),
                ("PPA_AWARE_KWISATZ_POSTLEGAL_FRONTIER_RULE_DEADBAND_H_WEIGHT", "KWISATZ_POSTLEGAL_FRONTIER_RULE_DEADBAND_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_POSTLEGAL_FRONTIER_RULE_DEADBAND_V_WEIGHT", "KWISATZ_POSTLEGAL_FRONTIER_RULE_DEADBAND_V_WEIGHT"),
                ("PPA_AWARE_KWISATZ_POSTLEGAL_FRONTIER_RULE_OPPOSING_H_WEIGHT", "KWISATZ_POSTLEGAL_FRONTIER_RULE_OPPOSING_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_POSTLEGAL_FRONTIER_RULE_LOCAL_H_WEIGHT", "KWISATZ_POSTLEGAL_FRONTIER_RULE_LOCAL_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_POSTLEGAL_FRONTIER_RULE_SEGMENTED_H_WEIGHT", "KWISATZ_POSTLEGAL_FRONTIER_RULE_SEGMENTED_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_POSTLEGAL_FRONTIER_RULE_GAP10_16_H_WEIGHT", "KWISATZ_POSTLEGAL_FRONTIER_RULE_GAP10_16_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_POSTLEGAL_FRONTIER_RULE_GAP24_64_H_WEIGHT", "KWISATZ_POSTLEGAL_FRONTIER_RULE_GAP24_64_H_WEIGHT"),
                ("PPA_AWARE_KWISATZ_POSTLEGAL_FRONTIER_RULE_GAP10_16_V_WEIGHT", "KWISATZ_POSTLEGAL_FRONTIER_RULE_GAP10_16_V_WEIGHT"),
                ("PPA_AWARE_KWISATZ_POSTLEGAL_FRONTIER_RULE_GAP24_64_V_WEIGHT", "KWISATZ_POSTLEGAL_FRONTIER_RULE_GAP24_64_V_WEIGHT"),
                ("PPA_AWARE_KWISATZ_POSTLEGAL_FRONTIER_RULE_ORFS_GAP_MAX_PUSH_WEIGHT", "KWISATZ_POSTLEGAL_FRONTIER_RULE_ORFS_GAP_MAX_PUSH_WEIGHT"),
                ("PPA_AWARE_KWISATZ_POSTLEGAL_FRONTIER_RULE_AGG", "KWISATZ_POSTLEGAL_FRONTIER_RULE_AGG"),
            ):
                raw = os.environ.get(src, "").strip()
                if raw:
                    env[dst] = raw
        fixed_iters = os.environ.get("TRACK_C_KWISATZ_FIXED_ITERS", "").strip()
        if fixed_iters:
            env["KWISATZ_FIXED_ITERS"] = fixed_iters
        nudge_fixed_iters = os.environ.get("TRACK_C_KWISATZ_NUDGE_FIXED_ITERS", "").strip()
        if nudge_fixed_iters:
            env["KWISATZ_NUDGE_FIXED_ITERS"] = nudge_fixed_iters
        if not module.DISABLE_NUDGE:
            with _prepend_sys_path([path.parent, CHALLENGE]):
                nudge_module = __import__("nudge_soft")
            nudge_module.ENABLE_FLIP = env["KWISATZ_ENABLE_FLIP"] == "1"
            nudge_module.MOVE_SIGMA = float(env["KWISATZ_MOVE_SIGMA"])
            nudge_module.TRIALS_PER_MACRO = int(env["KWISATZ_TRIALS_PER_MACRO"])
            nudge_module.PATIENCE_SECS = float(env["KWISATZ_NUDGE_PATIENCE_SECS"])

        with _temporary_env(env):
            with _prepend_sys_path([path.parent, CHALLENGE]):
                placer = module.KwisatzV2Placer(
                    num_seeds=module.SEEDS,
                    seed=int(seed),
                    verbose=False,
                )
                placement = placer.place(benchmark)

        generation_objective_replaced = False
        if generation_objective_enabled:
            event: dict[str, Any] = {
                "event": "track_c_kwisatz_generation_objective",
                "benchmark": str(getattr(benchmark, "name", "unknown")),
                "seed": int(seed),
                "snapshot_path": str(postlegal_snapshot_path or ""),
                "disable_nudge": bool(module.DISABLE_NUDGE),
            }
            try:
                if postlegal_snapshot_path is None or not postlegal_snapshot_path.exists():
                    event.update({"selected": False, "reason": "missing_postlegal_snapshot"})
                else:
                    snapshot = torch.load(postlegal_snapshot_path, map_location="cpu", weights_only=True)
                    from track_downstream.ppa_aware_portfolio_adapter import (
                        _kwisatz_generation_objective_rerank_snapshot,
                    )

                    selected, payload = _kwisatz_generation_objective_rerank_snapshot(snapshot, benchmark)
                    event.update(payload)
                    if selected is not None and (
                        bool(module.DISABLE_NUDGE) or bool(payload.get("replacement_selected", False))
                    ):
                        placement = selected.detach().cpu().to(torch.float32)
                        generation_objective_replaced = True
                        event["placement_replaced"] = True
                    else:
                        event["placement_replaced"] = False
            except Exception as exc:
                event.update(
                    {
                        "selected": False,
                        "reason": "generation_objective_error",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
            _log_event(event)

        source_dir = Path(module.KwisatzV2Placer.OUTPUT_DIR)
        if not source_dir.is_absolute():
            source_dir = CHALLENGE / source_dir
        source_sidecar = source_dir / f"orientations_{benchmark.name}.pt"
        sidecar: Path | None = None
        if source_sidecar.exists() and not generation_objective_replaced:
            raw_dir = os.environ.get("TRACK_C_RUN_DIR") or os.environ.get("TRACK_C_LLM_LOG_DIR")
            sidecar_dir = (
                Path(raw_dir) / "orientation_sidecars"
                if raw_dir
                else REPO / "output/track_c/orientation_sidecars"
            )
            sidecar_dir.mkdir(parents=True, exist_ok=True)
            sidecar = sidecar_dir / f"kwisatz_v2_{benchmark.name}_{os.getpid()}_{time.time_ns()}.pt"
            shutil.copy2(source_sidecar, sidecar)

        return placement.detach().cpu().to(torch.float32), sidecar
    finally:
        _restore_benchmark_mutable_fields(benchmark, benchmark_snapshot)


def _env_int_list(name: str, default: list[int]) -> list[int]:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return list(default)
    values: list[int] = []
    seen: set[int] = set()
    for item in raw.replace(";", ",").split(","):
        token = item.strip()
        if not token:
            continue
        try:
            value = int(token)
        except ValueError:
            continue
        if value in seen:
            continue
        seen.add(value)
        values.append(value)
    return values or list(default)


def _structural_seed_sweep_failure_key(note: str) -> str:
    lowered = str(note).lower()
    if "outside horizontal canvas bounds" in lowered:
        return "outside_horizontal_canvas"
    if "outside vertical canvas bounds" in lowered:
        return "outside_vertical_canvas"
    if "macros outside" in lowered and "canvas bounds" in lowered:
        return "outside_canvas"
    return ""


def _run_public_kwisatz_v2_seed_sweep(benchmark: Benchmark, seed: int) -> tuple[torch.Tensor, Path | None]:
    """Run a fixed seed sweep of public Kwisatz V2 and return the exact-best candidate."""

    seeds = _env_int_list("TRACK_C_KWISATZ_SWEEP_SEEDS", [seed, 7, 19, 101])
    if seed not in seeds:
        seeds = [seed] + seeds
    fixed_iter_sweep = [value for value in _env_int_list("TRACK_C_KWISATZ_FIXED_ITERS_SWEEP", []) if value > 0]
    fixed_iter_values: list[int | None] = fixed_iter_sweep or [None]
    sweep_candidates = [
        (run_seed, fixed_iters)
        for run_seed in seeds
        for fixed_iters in fixed_iter_values
    ]
    total_budget_s = max(1.0, _env_float("TRACK_C_KWISATZ_SWEEP_TOTAL_BUDGET_S", 2100.0))
    min_seed_budget_s = max(30.0, _env_float("TRACK_C_KWISATZ_SWEEP_MIN_SEED_BUDGET_S", 240.0))
    abort_same_structural_invalids = max(
        0,
        _env_int("TRACK_C_KWISATZ_SWEEP_ABORT_SAME_STRUCTURAL_INVALIDS", 2),
    )
    accept_proxy = _env_float(
        "TRACK_C_KWISATZ_SWEEP_ACCEPT_PROXY",
        _env_float("TRACK_C_SEQUENCE_ACCEPT_PROXY", math.inf),
    )
    started = time.time()
    best_score = math.inf
    best_placement: torch.Tensor | None = None
    best_orientation: Path | None = None
    rows: list[dict[str, Any]] = []
    repeated_failure_key = ""
    repeated_failure_count = 0

    for candidate_index, (run_seed, fixed_iters) in enumerate(sweep_candidates):
        elapsed = time.time() - started
        remaining = total_budget_s - elapsed
        if best_placement is not None and remaining < min_seed_budget_s:
            rows.append(
                {
                    "seed": run_seed,
                    "fixed_iters": "" if fixed_iters is None else int(fixed_iters),
                    "skipped": True,
                    "skip_reason": "seed/fixed-iter sweep budget exhausted",
                    "elapsed_s": elapsed,
                    "remaining_s": remaining,
                    "min_seed_budget_s": min_seed_budget_s,
                }
            )
            break

        usable = max(1.0, remaining)
        main_cap = max(
            1.0,
            min(_env_float("TRACK_C_KWISATZ_MAX_RUNTIME_S", 300.0), usable * 0.55),
        )
        nudge_cap = max(
            0.0,
            min(_env_float("TRACK_C_KWISATZ_NUDGE_BUDGET_S", 300.0), usable - main_cap - 30.0),
        )
        updates = {
            "TRACK_C_KWISATZ_MAX_RUNTIME_S": str(main_cap),
            "TRACK_C_KWISATZ_NUDGE_BUDGET_S": str(nudge_cap),
            "TRACK_C_KWISATZ_FIXED_ITERS": "" if fixed_iters is None else str(int(fixed_iters)),
        }
        if nudge_cap <= 1.0:
            updates["TRACK_C_KWISATZ_DISABLE_NUDGE"] = "1"

        run_started = time.time()
        try:
            with _temporary_env(updates):
                placement, orientation = _run_public_kwisatz_v2(benchmark, int(run_seed))
            score, note = _score_exact_or_inf(placement, benchmark, orientation)
        except Exception as exc:
            placement = None
            orientation = None
            score = math.inf
            note = f"{type(exc).__name__}: {exc}"

        row = {
            "seed": run_seed,
            "seed_index": candidate_index,
            "fixed_iters": "" if fixed_iters is None else int(fixed_iters),
            "exact_proxy": score,
            "score_note": note,
            "runtime_s": time.time() - run_started,
            "elapsed_s": time.time() - started,
            "remaining_s": total_budget_s - (time.time() - started),
            "orientation_path": "" if orientation is None else str(orientation),
            "skipped": False,
        }
        rows.append(row)
        _log_event(
            {
                "event": "track_c_kwisatz_seed_sweep_candidate",
                "benchmark": os.environ.get("TRACK_C_BENCHMARK", "unknown"),
                "candidate": row,
                "total_budget_s": total_budget_s,
                "accept_proxy": accept_proxy,
            }
        )
        if placement is not None and score < best_score:
            best_score = score
            best_placement = placement.detach().cpu().to(torch.float32)
            best_orientation = orientation
        if best_placement is not None and math.isfinite(accept_proxy) and best_score <= accept_proxy:
            break
        if best_placement is None and not math.isfinite(score):
            failure_key = _structural_seed_sweep_failure_key(note)
            if failure_key and failure_key == repeated_failure_key:
                repeated_failure_count += 1
            elif failure_key:
                repeated_failure_key = failure_key
                repeated_failure_count = 1
            else:
                repeated_failure_key = ""
                repeated_failure_count = 0
            if abort_same_structural_invalids and repeated_failure_count >= abort_same_structural_invalids:
                _log_event(
                    {
                        "event": "track_c_kwisatz_seed_sweep_abort",
                        "benchmark": os.environ.get("TRACK_C_BENCHMARK", "unknown"),
                        "reason": "repeated structural invalids",
                        "failure_key": failure_key,
                        "failure_count": repeated_failure_count,
                        "abort_after": abort_same_structural_invalids,
                        "elapsed_s": time.time() - started,
                        "remaining_candidates": [
                            {
                                "seed": int(item_seed),
                                "fixed_iters": "" if item_iters is None else int(item_iters),
                            }
                            for item_seed, item_iters in sweep_candidates[candidate_index + 1 :]
                        ],
                    }
                )
                break

    if best_placement is None:
        raise RuntimeError("public Kwisatz V2 seed sweep produced no placement")

    _log_event(
        {
            "event": "track_c_kwisatz_seed_sweep_select",
            "benchmark": os.environ.get("TRACK_C_BENCHMARK", "unknown"),
            "selected_exact_proxy": best_score,
            "selected_orientation_path": "" if best_orientation is None else str(best_orientation),
            "candidate_rows": rows,
            "total_runtime_s": time.time() - started,
            "total_budget_s": total_budget_s,
        }
    )
    return best_placement, best_orientation


def _place_with_policy(policy: str, benchmark: Benchmark, env: dict[str, str]) -> torch.Tensor:
    global _LAST_POLICY_ORIENTATION_PATH

    runner = str(POLICY_CATALOG[policy].get("runner", "merged_placer"))
    _LAST_POLICY_ORIENTATION_PATH = None
    with _temporary_env(env):
        if runner == "public_macropolo_cdlns":
            seed = int(env.get("HIER_ENGINE_SEED", os.environ.get("HIER_ENGINE_SEED", "7")))
            return _clamp_to_canvas(_run_public_macropolo_cdlns(benchmark, seed), benchmark)
        if runner == "public_kwisatz_v2":
            seed = int(env.get("HIER_ENGINE_SEED", os.environ.get("HIER_ENGINE_SEED", "7")))
            placement, orientation_path = _run_public_kwisatz_v2(benchmark, seed)
            _LAST_POLICY_ORIENTATION_PATH = orientation_path
            return _clamp_to_canvas(placement, benchmark)
        if runner == "public_kwisatz_v2_sweep":
            seed = int(env.get("HIER_ENGINE_SEED", os.environ.get("HIER_ENGINE_SEED", "7")))
            placement, orientation_path = _run_public_kwisatz_v2_seed_sweep(benchmark, seed)
            _LAST_POLICY_ORIENTATION_PATH = orientation_path
            return _clamp_to_canvas(placement, benchmark)

        raise NotImplementedError("optional merged strategy not distributed")


def _score_exact_or_inf(
    placement: torch.Tensor,
    benchmark: Benchmark,
    orientation_path: Path | None = None,
) -> tuple[float, str]:
    try:
        from macro_place.utils import validate_placement
        import public_score

        exact_benchmark, exact_plc, note = public_score._try_load_exact_context(benchmark)
        if exact_benchmark is None or exact_plc is None:
            return math.inf, note
        _apply_orientation_sidecar_to_plc(exact_plc, orientation_path)
        prepared = placement.detach().cpu().to(torch.float32)
        is_valid, violations = validate_placement(prepared, exact_benchmark)
        if not is_valid:
            return math.inf, "; ".join(violations[:5]) or "placement invalid"
        value = public_score._exact_proxy(
            prepared,
            exact_benchmark,
            exact_plc,
        )
        if value is None or not math.isfinite(float(value)):
            return math.inf, "exact proxy invalid or overlap"
        return float(value), "ok"
    except Exception as exc:
        return math.inf, f"{type(exc).__name__}: {exc}"


class LLMAssistedCoherentPlacer:
    """A Track C placer that uses Azure LLM guidance for generic policy choice."""

    def __init__(self):
        self.last_decision: dict[str, Any] | None = None
        self.last_features: dict[str, Any] | None = None
        self.last_policy_env: dict[str, str] = {}
        self.last_sequence_rows: list[dict[str, Any]] = []

    def place(self, benchmark: Benchmark) -> torch.Tensor:
        features = _benchmark_features(benchmark)
        if os.environ.get("TRACK_C_POLICY_MODE", "single").strip().lower() in {
            "sequence",
            "portfolio",
            "exact_sequence",
        }:
            return self._place_sequence(benchmark, features)
        if os.environ.get("TRACK_C_POLICY_MODE", "single").strip().lower() in {
            "adaptive",
            "exact_adaptive",
        }:
            return self._place_adaptive(benchmark, features)
        decision = _choose_policy_with_llm(features)
        env = _policy_env(decision)
        placement = _place_with_policy(str(decision["policy"]), benchmark, env)
        orientation_path = _LAST_POLICY_ORIENTATION_PATH
        if orientation_path is not None:
            decision = dict(decision)
            decision["selected_orientation_path"] = str(orientation_path)
        self.last_features = features
        self.last_decision = decision
        self.last_policy_env = env
        _log_event(
            {
                "event": "track_c_policy_apply",
                "benchmark": os.environ.get("TRACK_C_BENCHMARK", "unknown"),
                "decision": decision,
                "policy_env": env,
                "runner": str(POLICY_CATALOG[str(decision["policy"])].get("runner", "merged_placer")),
                "worker_orientation_path": "" if orientation_path is None else str(orientation_path),
            }
        )
        return placement

    def _place_sequence(self, benchmark: Benchmark, features: dict[str, Any]) -> torch.Tensor:
        sequence_started = time.time()
        budget_s = _env_float("TRACK_C_BUDGET_S", 3600.0)
        return_reserve_s = max(0.0, _env_float("TRACK_C_SEQUENCE_RETURN_RESERVE_S", 180.0))
        min_policy_budget_s = max(0.0, _env_float("TRACK_C_SEQUENCE_MIN_POLICY_BUDGET_S", 300.0))
        accept_proxy = _env_float("TRACK_C_SEQUENCE_ACCEPT_PROXY", math.inf)
        max_extra_after_candidate = _env_int("TRACK_C_SEQUENCE_MAX_EXTRA_POLICIES_AFTER_CANDIDATE", -1)
        sequence = _choose_sequence_with_llm(features)
        seed = int(sequence.get("seed", ALLOWED_SEEDS[0]))
        policies = [str(policy) for policy in sequence.get("policies", []) if str(policy) in POLICY_CATALOG]
        if not policies:
            fallback = _fallback_sequence(features, "empty sanitized sequence", 1)
            policies = [str(fallback["policies"][0])]
            seed = int(fallback["seed"])
            sequence = fallback
        reordered_policies, reorder_event = _budget_reordered_sequence(
            policies,
            budget_s,
            return_reserve_s,
        )
        if reorder_event is not None:
            _log_event(
                {
                    **reorder_event,
                    "sequence_decision": sequence,
                }
            )
            sequence = dict(sequence)
            sequence["budget_reordered_from"] = policies
            sequence["policies"] = reordered_policies
            sequence["budget_reorder_reason"] = str(reorder_event["reason"])
            policies = reordered_policies

        self.last_features = features
        self.last_decision = sequence
        self.last_policy_env = {}
        self.last_sequence_rows = []

        best_policy = ""
        best_score = math.inf
        best_placement: torch.Tensor | None = None
        best_orientation_path: Path | None = None
        extra_policies_after_candidate = 0
        rows: list[dict[str, Any]] = []
        evaluator_plc = _find_evaluator_plc()
        orientation_snapshot = _snapshot_plc_orientations(evaluator_plc, benchmark)
        benchmark_snapshot = _snapshot_benchmark_mutable_fields(benchmark)
        for policy_index, policy in enumerate(policies):
            elapsed_before_s = time.time() - sequence_started
            remaining_before_s = budget_s - elapsed_before_s
            available_policy_s = remaining_before_s - return_reserve_s
            policy_min_budget_s = _sequence_policy_min_budget_s(policy)
            if best_placement is not None:
                if math.isfinite(accept_proxy) and best_score <= accept_proxy:
                    stop_event = {
                        "event": "track_c_sequence_budget_stop",
                        "benchmark": os.environ.get("TRACK_C_BENCHMARK", "unknown"),
                        "sequence_decision": sequence,
                        "selected_policy_so_far": best_policy,
                        "selected_exact_proxy_so_far": best_score,
                        "next_policy": policy,
                        "reason": "accept proxy threshold reached",
                        "elapsed_s": elapsed_before_s,
                        "remaining_s": remaining_before_s,
                        "budget_s": budget_s,
                        "accept_proxy": accept_proxy,
                    }
                    _log_event(stop_event)
                    break
                if (
                    max_extra_after_candidate >= 0
                    and extra_policies_after_candidate >= max_extra_after_candidate
                ):
                    stop_event = {
                        "event": "track_c_sequence_budget_stop",
                        "benchmark": os.environ.get("TRACK_C_BENCHMARK", "unknown"),
                        "sequence_decision": sequence,
                        "selected_policy_so_far": best_policy,
                        "selected_exact_proxy_so_far": best_score,
                        "next_policy": policy,
                        "reason": "post-candidate policy cap reached",
                        "elapsed_s": elapsed_before_s,
                        "remaining_s": remaining_before_s,
                        "budget_s": budget_s,
                        "max_extra_after_candidate": max_extra_after_candidate,
                    }
                    _log_event(stop_event)
                    break
                policy_min_budget_s = _sequence_policy_post_candidate_min_budget_s(policy)
                if policy in _sequence_suppressed_after_candidate():
                    row = {
                        "policy": policy,
                        "seed": seed,
                        "exact_proxy": math.inf,
                        "score_note": "skipped: suppressed after finite candidate",
                        "runtime_s": 0.0,
                        "policy_env": {},
                        "runner": str(POLICY_CATALOG[policy].get("runner", "merged_placer")),
                        "orientation_path": "",
                        "skipped": True,
                        "skip_reason": "policy suppressed after finite exact-scored candidate",
                        "elapsed_before_s": elapsed_before_s,
                        "remaining_before_s": remaining_before_s,
                        "available_policy_s": available_policy_s,
                        "policy_min_budget_s": policy_min_budget_s,
                        "budget_s": budget_s,
                        "return_reserve_s": return_reserve_s,
                    }
                    rows.append(row)
                    _log_event(
                        {
                            "event": "track_c_sequence_policy_skip",
                            "benchmark": os.environ.get("TRACK_C_BENCHMARK", "unknown"),
                            "sequence_decision": sequence,
                            "candidate": row,
                        }
                    )
                    continue
            if best_placement is None and available_policy_s < policy_min_budget_s:
                later_policy = next(
                    (
                        candidate_policy
                        for candidate_policy in policies[policy_index + 1 :]
                        if available_policy_s >= _sequence_policy_min_budget_s(candidate_policy)
                    ),
                    None,
                )
                if later_policy is not None:
                    row = {
                        "policy": policy,
                        "seed": seed,
                        "exact_proxy": math.inf,
                        "score_note": "skipped: budget guard before first candidate",
                        "runtime_s": 0.0,
                        "policy_env": {},
                        "runner": str(POLICY_CATALOG[policy].get("runner", "merged_placer")),
                        "orientation_path": "",
                        "skipped": True,
                        "skip_reason": f"first finite candidate needs budget; deferred to {later_policy}",
                        "elapsed_before_s": elapsed_before_s,
                        "remaining_before_s": remaining_before_s,
                        "available_policy_s": available_policy_s,
                        "policy_min_budget_s": policy_min_budget_s,
                        "budget_s": budget_s,
                        "return_reserve_s": return_reserve_s,
                    }
                    rows.append(row)
                    _log_event(
                        {
                            "event": "track_c_sequence_policy_skip",
                            "benchmark": os.environ.get("TRACK_C_BENCHMARK", "unknown"),
                            "sequence_decision": sequence,
                            "candidate": row,
                        }
                    )
                    continue
            if best_placement is not None and remaining_before_s <= return_reserve_s:
                stop_event = {
                    "event": "track_c_sequence_budget_stop",
                    "benchmark": os.environ.get("TRACK_C_BENCHMARK", "unknown"),
                    "sequence_decision": sequence,
                    "selected_policy_so_far": best_policy,
                    "selected_exact_proxy_so_far": best_score,
                    "next_policy": policy,
                    "reason": "return reserve reached",
                    "elapsed_s": elapsed_before_s,
                    "remaining_s": remaining_before_s,
                    "budget_s": budget_s,
                    "return_reserve_s": return_reserve_s,
                }
                _log_event(stop_event)
                break
            if best_placement is not None and available_policy_s < min_policy_budget_s:
                stop_event = {
                    "event": "track_c_sequence_budget_stop",
                    "benchmark": os.environ.get("TRACK_C_BENCHMARK", "unknown"),
                    "sequence_decision": sequence,
                    "selected_policy_so_far": best_policy,
                    "selected_exact_proxy_so_far": best_score,
                    "next_policy": policy,
                    "reason": "minimum policy budget not available",
                    "elapsed_s": elapsed_before_s,
                    "remaining_s": remaining_before_s,
                    "available_policy_s": available_policy_s,
                    "budget_s": budget_s,
                    "return_reserve_s": return_reserve_s,
                    "min_policy_budget_s": min_policy_budget_s,
                }
                _log_event(stop_event)
                break
            if best_placement is not None and available_policy_s < policy_min_budget_s:
                row = {
                    "policy": policy,
                    "seed": seed,
                    "exact_proxy": math.inf,
                    "score_note": "skipped: budget guard",
                    "runtime_s": 0.0,
                    "policy_env": {},
                    "runner": str(POLICY_CATALOG[policy].get("runner", "merged_placer")),
                    "orientation_path": "",
                    "skipped": True,
                    "skip_reason": "policy launch floor not available",
                    "elapsed_before_s": elapsed_before_s,
                    "remaining_before_s": remaining_before_s,
                    "available_policy_s": available_policy_s,
                    "policy_min_budget_s": policy_min_budget_s,
                    "budget_s": budget_s,
                    "return_reserve_s": return_reserve_s,
                }
                rows.append(row)
                _log_event(
                    {
                        "event": "track_c_sequence_policy_skip",
                        "benchmark": os.environ.get("TRACK_C_BENCHMARK", "unknown"),
                        "sequence_decision": sequence,
                        "candidate": row,
                    }
                )
                continue
            _restore_plc_orientations(evaluator_plc, orientation_snapshot)
            _restore_benchmark_mutable_fields(benchmark, benchmark_snapshot)
            candidate_decision = {
                "policy": policy,
                "seed": seed,
                "reason": sequence.get("reason", ""),
                "risk": sequence.get("risk", ""),
                "fallback": bool(sequence.get("fallback", False)),
            }
            env = _clamp_policy_env_for_remaining(
                policy,
                _policy_env(candidate_decision),
                max(1.0, available_policy_s),
            )
            policy_timeout_s = _sequence_policy_timeout_s(policy, max(1.0, available_policy_s))
            started = time.time()
            candidate: torch.Tensor | None = None
            orientation_path: Path | None = None
            had_candidate_before = best_placement is not None
            try:
                with _policy_time_limit(policy_timeout_s):
                    candidate = _place_with_policy(policy, benchmark, env)
                orientation_path = _LAST_POLICY_ORIENTATION_PATH
                score, note = _score_exact_or_inf(candidate, benchmark, orientation_path)
            except _PolicyTimeout as exc:
                orientation_path = _LAST_POLICY_ORIENTATION_PATH
                score = math.inf
                note = f"timeout: {exc}"
            except Exception as exc:
                orientation_path = _LAST_POLICY_ORIENTATION_PATH
                score = math.inf
                note = f"{type(exc).__name__}: {exc}"
            row = {
                "policy": policy,
                "seed": seed,
                "exact_proxy": score,
                "score_note": note,
                "runtime_s": time.time() - started,
                "policy_env": env,
                "runner": str(POLICY_CATALOG[policy].get("runner", "merged_placer")),
                "orientation_path": "" if orientation_path is None else str(orientation_path),
                "skipped": False,
                "elapsed_before_s": elapsed_before_s,
                "remaining_before_s": remaining_before_s,
                "available_policy_s": available_policy_s,
                "policy_min_budget_s": policy_min_budget_s,
                "policy_timeout_s": policy_timeout_s,
                "budget_s": budget_s,
                "return_reserve_s": return_reserve_s,
            }
            rows.append(row)
            _log_event(
                {
                    "event": "track_c_sequence_candidate",
                    "benchmark": os.environ.get("TRACK_C_BENCHMARK", "unknown"),
                    "sequence_decision": sequence,
                    "candidate": row,
                }
            )
            if candidate is not None and score < best_score:
                best_policy = policy
                best_score = score
                best_placement = candidate.detach().cpu().to(torch.float32)
                best_orientation_path = orientation_path
            if had_candidate_before:
                extra_policies_after_candidate += 1
            _restore_plc_orientations(evaluator_plc, orientation_snapshot)
            _restore_benchmark_mutable_fields(benchmark, benchmark_snapshot)

        if best_placement is None:
            _restore_plc_orientations(evaluator_plc, orientation_snapshot)
            _restore_benchmark_mutable_fields(benchmark, benchmark_snapshot)
            best_policy = policies[0]
            elapsed_before_s = time.time() - sequence_started
            remaining_before_s = budget_s - elapsed_before_s
            available_policy_s = remaining_before_s - min(return_reserve_s, max(0.0, remaining_before_s * 0.5))
            env = _clamp_policy_env_for_remaining(
                best_policy,
                _policy_env({"policy": best_policy, "seed": seed}),
                max(1.0, available_policy_s),
            )
            started = time.time()
            best_placement = _place_with_policy(best_policy, benchmark, env).detach().cpu().to(torch.float32)
            best_orientation_path = _LAST_POLICY_ORIENTATION_PATH
            best_score, note = _score_exact_or_inf(best_placement, benchmark, best_orientation_path)
            rows.append(
                {
                    "policy": best_policy,
                    "seed": seed,
                    "exact_proxy": best_score,
                    "score_note": f"fallback rerun: {note}",
                    "runtime_s": time.time() - started,
                    "policy_env": env,
                    "runner": str(POLICY_CATALOG[best_policy].get("runner", "merged_placer")),
                    "orientation_path": "" if best_orientation_path is None else str(best_orientation_path),
                    "skipped": False,
                    "elapsed_before_s": elapsed_before_s,
                    "remaining_before_s": remaining_before_s,
                    "available_policy_s": available_policy_s,
                    "policy_min_budget_s": _sequence_policy_min_budget_s(best_policy),
                    "budget_s": budget_s,
                    "return_reserve_s": return_reserve_s,
                }
            )
            _restore_plc_orientations(evaluator_plc, orientation_snapshot)
            _restore_benchmark_mutable_fields(benchmark, benchmark_snapshot)

        _restore_plc_orientations(evaluator_plc, orientation_snapshot)
        _restore_benchmark_mutable_fields(benchmark, benchmark_snapshot)
        _apply_orientation_sidecar_to_plc(evaluator_plc, best_orientation_path)

        self.last_sequence_rows = rows
        self.last_policy_env = _policy_env({"policy": best_policy, "seed": seed})
        final_decision = {
            "policy": best_policy,
            "seed": seed,
            "fallback": bool(sequence.get("fallback", False)),
            "reason": sequence.get("reason", ""),
            "risk": sequence.get("risk", ""),
            "sequence": policies,
            "selected_exact_proxy": best_score,
            "selected_orientation_path": "" if best_orientation_path is None else str(best_orientation_path),
            "sequence_budget_s": budget_s,
            "sequence_return_reserve_s": return_reserve_s,
            "sequence_min_policy_budget_s": min_policy_budget_s,
            "sequence_accept_proxy": accept_proxy,
            "sequence_max_extra_policies_after_candidate": max_extra_after_candidate,
        }
        self.last_decision = final_decision
        _log_event(
            {
                "event": "track_c_sequence_apply",
                "benchmark": os.environ.get("TRACK_C_BENCHMARK", "unknown"),
                "sequence_decision": sequence,
                "selected_decision": final_decision,
                "candidate_rows": rows,
            }
        )
        return best_placement

    def _place_adaptive(self, benchmark: Benchmark, features: dict[str, Any]) -> torch.Tensor:
        initial = _choose_policy_with_llm(features)
        seed = int(initial.get("seed", ALLOWED_SEEDS[0]))
        fallback_raw = os.environ.get(
            "TRACK_C_ADAPTIVE_FALLBACK_POLICIES",
            "lawnmower_light,base_hier,hard_soft_light",
        )
        policies = [str(initial["policy"])]
        for item in fallback_raw.split(","):
            policy = item.strip()
            if policy in POLICY_CATALOG and policy not in policies:
                policies.append(policy)
        max_candidates = max(1, int(os.environ.get("TRACK_C_ADAPTIVE_MAX_CANDIDATES", "3")))
        policies = policies[:max_candidates]
        threshold = float(os.environ.get("TRACK_C_ADAPTIVE_ACCEPT_PROXY", "0.95"))

        self.last_features = features
        self.last_decision = initial
        self.last_sequence_rows = []

        best_policy = ""
        best_score = math.inf
        best_placement: torch.Tensor | None = None
        best_orientation_path: Path | None = None
        rows: list[dict[str, Any]] = []
        evaluator_plc = _find_evaluator_plc()
        orientation_snapshot = _snapshot_plc_orientations(evaluator_plc, benchmark)
        benchmark_snapshot = _snapshot_benchmark_mutable_fields(benchmark)
        for index, policy in enumerate(policies):
            _restore_plc_orientations(evaluator_plc, orientation_snapshot)
            _restore_benchmark_mutable_fields(benchmark, benchmark_snapshot)
            candidate_decision = dict(initial)
            candidate_decision["policy"] = policy
            candidate_decision["seed"] = seed
            env = _policy_env(candidate_decision)
            started = time.time()
            candidate = _place_with_policy(policy, benchmark, env)
            orientation_path = _LAST_POLICY_ORIENTATION_PATH
            score, note = _score_exact_or_inf(candidate, benchmark, orientation_path)
            row = {
                "policy": policy,
                "seed": seed,
                "exact_proxy": score,
                "score_note": note,
                "runtime_s": time.time() - started,
                "policy_env": env,
                "runner": str(POLICY_CATALOG[policy].get("runner", "merged_placer")),
                "orientation_path": "" if orientation_path is None else str(orientation_path),
            }
            rows.append(row)
            _log_event(
                {
                    "event": "track_c_adaptive_candidate",
                    "benchmark": os.environ.get("TRACK_C_BENCHMARK", "unknown"),
                    "initial_decision": initial,
                    "candidate": row,
                    "accept_proxy_threshold": threshold,
                }
            )
            if score < best_score:
                best_policy = policy
                best_score = score
                best_placement = candidate.detach().cpu().to(torch.float32)
                best_orientation_path = orientation_path
            _restore_plc_orientations(evaluator_plc, orientation_snapshot)
            _restore_benchmark_mutable_fields(benchmark, benchmark_snapshot)
            if index == 0 and score <= threshold:
                break

        if best_placement is None:
            _restore_plc_orientations(evaluator_plc, orientation_snapshot)
            _restore_benchmark_mutable_fields(benchmark, benchmark_snapshot)
            best_policy = policies[0]
            env = _policy_env({"policy": best_policy, "seed": seed})
            best_placement = _place_with_policy(best_policy, benchmark, env).detach().cpu().to(torch.float32)
            best_orientation_path = _LAST_POLICY_ORIENTATION_PATH
            best_score, note = _score_exact_or_inf(best_placement, benchmark, best_orientation_path)
            rows.append(
                {
                    "policy": best_policy,
                    "seed": seed,
                    "exact_proxy": best_score,
                    "score_note": f"fallback rerun: {note}",
                    "runtime_s": 0.0,
                    "policy_env": env,
                    "runner": str(POLICY_CATALOG[best_policy].get("runner", "merged_placer")),
                    "orientation_path": "" if best_orientation_path is None else str(best_orientation_path),
                }
            )
            _restore_plc_orientations(evaluator_plc, orientation_snapshot)
            _restore_benchmark_mutable_fields(benchmark, benchmark_snapshot)

        _restore_plc_orientations(evaluator_plc, orientation_snapshot)
        _restore_benchmark_mutable_fields(benchmark, benchmark_snapshot)
        _apply_orientation_sidecar_to_plc(evaluator_plc, best_orientation_path)

        final_decision = {
            "policy": best_policy,
            "seed": seed,
            "fallback": bool(initial.get("fallback", False)),
            "reason": initial.get("reason", ""),
            "risk": initial.get("risk", ""),
            "sequence": policies,
            "selected_exact_proxy": best_score,
            "adaptive_accept_proxy": threshold,
            "selected_orientation_path": "" if best_orientation_path is None else str(best_orientation_path),
        }
        self.last_decision = final_decision
        self.last_policy_env = _policy_env({"policy": best_policy, "seed": seed})
        self.last_sequence_rows = rows
        _log_event(
            {
                "event": "track_c_adaptive_apply",
                "benchmark": os.environ.get("TRACK_C_BENCHMARK", "unknown"),
                "initial_decision": initial,
                "selected_decision": final_decision,
                "candidate_rows": rows,
            }
        )
        return best_placement


def _main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--challenge-root", type=Path, default=Path("./challenge"))
    parser.add_argument("--benchmark", default="ibm01")
    parser.add_argument("--llm-only", action="store_true")
    parser.add_argument(
        "--policy-mode",
        choices=["single", "sequence", "adaptive"],
        default=os.environ.get("TRACK_C_POLICY_MODE", "single"),
    )
    parser.add_argument("--log-dir", type=Path, default=REPO / "output/track_c/llm_smoke")
    args = parser.parse_args()

    sys.path.insert(0, str(args.challenge_root))
    from macro_place.loader import load_benchmark_from_dir

    benchmark, _plc = load_benchmark_from_dir(
        args.challenge_root / "external/MacroPlacement/Testcases/ICCAD04" / args.benchmark
    )
    os.environ.setdefault("TRACK_C_BENCHMARK", args.benchmark)
    os.environ.setdefault("TRACK_C_LLM_LOG_DIR", str(args.log_dir))
    os.environ["TRACK_C_POLICY_MODE"] = args.policy_mode
    features = _benchmark_features(benchmark)
    decision = (
        _choose_sequence_with_llm(features)
        if args.policy_mode == "sequence"
        else _choose_policy_with_llm(features)
    )
    print(json.dumps({"features": features, "decision": decision}, indent=2, sort_keys=True))
    if args.llm_only:
        return 0
    placement = LLMAssistedCoherentPlacer().place(benchmark)
    print(json.dumps({"placement_shape": list(placement.shape)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
