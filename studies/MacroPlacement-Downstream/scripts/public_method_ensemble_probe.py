#!/usr/bin/env python3
"""Exact-gated bridge for public placers and local ensemble methods.

This script turns external/public placers into the same saved-CSV artifact used
by the local probe pipeline:

    benchmark,label,proxy,overlaps,valid,placement_path

The portfolio builder can then select public-method candidates, local
lawnmower candidates, and older probe candidates with one exact-evaluated gate.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
from dataclasses import dataclass
import importlib.util
import math
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Iterator

import torch


REPO = Path(__file__).resolve().parents[1]
CHALLENGE = Path(os.environ.get("MACRO_PLACE_ROOT", "./challenge"))
PUBLIC = REPO / "third_party/public_methods"

for path in (CHALLENGE, REPO / "submission"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from macro_place.evaluate import IBM_BENCHMARKS  # noqa: E402
from macro_place.loader import load_benchmark_from_dir  # noqa: E402
from macro_place.objective import compute_proxy_cost  # noqa: E402
from macro_place.utils import validate_placement  # noqa: E402



@dataclass
class GeneratedCandidate:
    label: str
    placement: torch.Tensor
    source: str
    source_score: float | None = None
    runtime_s: float = 0.0
    note: str = ""
    orientation_path: Path | None = None


@contextmanager
def _pushd(path: Path) -> Iterator[None]:
    old = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


@contextmanager
def _temporary_env(values: dict[str, str | None]) -> Iterator[None]:
    old = {key: os.environ.get(key) for key in values}
    for key, value in values.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = str(value)
    try:
        yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@contextmanager
def _prepend_sys_path(paths: list[Path]) -> Iterator[None]:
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


def _load_placement(path: Path) -> torch.Tensor:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(payload, dict):
        for key in ("placement", "best_placement", "positions"):
            if key in payload:
                payload = payload[key]
                break
    if not isinstance(payload, torch.Tensor):
        raise TypeError(f"{path} did not contain a placement tensor")
    return payload.detach().cpu().to(torch.float32)


def _parse_int_tuple(raw: str) -> tuple[int, ...]:
    if not raw.strip():
        return ()
    return tuple(int(part.strip()) for part in raw.split(",") if part.strip())


def _parse_float_tuple(raw: str) -> tuple[float, ...]:
    if not raw.strip():
        return ()
    return tuple(float(part.strip()) for part in raw.split(",") if part.strip())


def _read_baseline(base_csv: Path, benchmark: str) -> tuple[float, Path]:
    with base_csv.open(newline="") as fh:
        for row in csv.DictReader(fh):
            if str(row.get("benchmark", "")).strip() != benchmark:
                continue
            raw_path = str(row.get("placement_path", "")).strip()
            raw_proxy = str(row.get("proxy", "")).strip()
            if not raw_path or not raw_proxy:
                raise RuntimeError(f"baseline row for {benchmark} is missing proxy/path")
            path = Path(raw_path)
            if not path.is_absolute():
                path = REPO / path
            return float(raw_proxy), path.resolve()
    raise RuntimeError(f"{benchmark} not found in {base_csv}")


def _exact_eval(
    candidate: GeneratedCandidate,
    benchmark: Any,
    plc: Any,
) -> dict[str, Any]:
    placement = candidate.placement.detach().cpu().to(torch.float32)
    is_valid, violations = validate_placement(placement, benchmark)
    if candidate.orientation_path is not None:
        _apply_orientation_sidecar(plc, candidate.orientation_path)
    costs = compute_proxy_cost(placement, benchmark, plc)
    return {
        "benchmark": benchmark.name,
        "label": candidate.label,
        "source": candidate.source,
        "source_score": "" if candidate.source_score is None else float(candidate.source_score),
        "proxy": float(costs["proxy_cost"]),
        "wirelength": float(costs["wirelength_cost"]),
        "density": float(costs["density_cost"]),
        "congestion": float(costs["congestion_cost"]),
        "overlaps": int(costs["overlap_count"]),
        "valid": bool(is_valid and int(costs["overlap_count"]) == 0),
        "violations": "; ".join(violations[:5]),
        "runtime_s": float(candidate.runtime_s),
        "note": candidate.note,
        "orientation_path": "" if candidate.orientation_path is None else str(candidate.orientation_path),
        "placement": placement,
    }


def _apply_orientation_sidecar(plc: Any, path: Path) -> None:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(payload, dict) and "plc_indices" in payload and "orientations" in payload:
        for plc_idx, orient in zip(payload["plc_indices"], payload["orientations"]):
            plc.update_macro_orientation(int(plc_idx), str(orient))
        return
    if isinstance(payload, dict) and "macro_orientations" in payload:
        for name, orient in dict(payload["macro_orientations"]).items():
            plc_idx = plc.mod_name_to_indices.get(str(name))
            if plc_idx is not None:
                plc.update_macro_orientation(int(plc_idx), str(orient))
        return
    raise ValueError(f"unsupported orientation sidecar: {path}")


def _run_macropolo_cdlns(benchmark: Any, args: argparse.Namespace) -> list[GeneratedCandidate]:
    path = PUBLIC / "mpc26-team-marcopolo/submissions/cd_lns/placer.py"
    module = _load_module(
        f"public_macropolo_cdlns_{time.time_ns()}",
        path,
        [path.parent, CHALLENGE],
    )
    started = time.time()
    placer = module.CDLNSPlacer(
        seed=int(args.seed),
        max_seconds=float(args.method_budget_s),
        cd_passes=max(1, int(args.macropolo_cd_passes)),
        sa_iters=max(0, int(args.macropolo_sa_iters)),
        lns_iters=max(0, int(args.macropolo_lns_iters)),
        hill_climb_seconds=(
            0.0
            if args.macropolo_hill_climb_seconds is None
            else float(args.macropolo_hill_climb_seconds)
        ),
        true_proxy_check_every=(
            0.0
            if args.macropolo_true_proxy_check_every is None
            else float(args.macropolo_true_proxy_check_every)
        ),
        soft_opt_steps=(0, 0, 0),
        verbose=not args.quiet_methods,
    )
    with _pushd(CHALLENGE):
        placement = placer.place(benchmark)
    return [
        GeneratedCandidate(
            label=f"public_macropolo_cdlns_s{args.seed}",
            placement=placement,
            source="macropolo_cdlns",
            runtime_s=time.time() - started,
            note=f"repo=ronitamitra/mpc26-team-marcopolo commit={_git_short(path.parents[2])}",
        )
    ]


def _run_macropolo_multistart(
    benchmark: Any,
    args: argparse.Namespace,
    preset: str = "",
) -> list[GeneratedCandidate]:
    path = PUBLIC / "mpc26-team-marcopolo/submissions/cd_lns/multistart_placer.py"
    module = _load_module(
        f"public_macropolo_multistart_{time.time_ns()}",
        path,
        [path.parent, CHALLENGE],
    )
    started = time.time()
    n_restarts = max(1, int(args.restarts))
    per_run = max(1.0, float(args.method_budget_s) / n_restarts)
    parsed_seeds = _parse_int_tuple(args.macropolo_seeds)
    parsed_perturbations = _parse_float_tuple(args.macropolo_perturbations)
    if parsed_seeds:
        seeds = parsed_seeds
    elif preset == "ms5hc":
        seeds = (42, 7, 2024, 1234, 31415)
    else:
        seeds = tuple(int(args.seed) + 1009 * idx for idx in range(n_restarts))
    perturbations = parsed_perturbations or tuple(0.0 for _ in range(n_restarts))
    hill_climb_seconds = (
        12.0
        if preset == "ms5hc" and args.macropolo_hill_climb_seconds is None
        else (
            0.0
            if args.macropolo_hill_climb_seconds is None
            else float(args.macropolo_hill_climb_seconds)
        )
    )
    true_proxy_check_every = (
        12.0
        if preset == "ms5hc" and args.macropolo_true_proxy_check_every is None
        else (
            0.0
            if args.macropolo_true_proxy_check_every is None
            else float(args.macropolo_true_proxy_check_every)
        )
    )
    placer = module.MultiStartPlacer(
        n_restarts=n_restarts,
        per_run_seconds=per_run,
        seeds=seeds,
        hill_climb_seconds=hill_climb_seconds,
        true_proxy_check_every=true_proxy_check_every,
        perturbations=perturbations,
        verbose=not args.quiet_methods,
    )
    with _pushd(CHALLENGE):
        placement = placer.place(benchmark)
    return [
        GeneratedCandidate(
            label=(
                f"public_macropolo_{preset or 'multistart'}_"
                f"s{args.seed}_n{n_restarts}_hc{hill_climb_seconds:g}_"
                f"tp{true_proxy_check_every:g}"
            ),
            placement=placement,
            source=f"macropolo_{preset or 'multistart'}",
            runtime_s=time.time() - started,
            note=(
                f"repo=ronitamitra/mpc26-team-marcopolo commit={_git_short(path.parents[2])}; "
                f"per_run={per_run:g}; seeds={seeds}; perturbations={perturbations}"
            ),
        )
    ]


def _lawnmower_env(args: argparse.Namespace) -> dict[str, str]:
    env = {
        "LAWNMOWER_SEED": str(args.seed),
        "LAWNMOWER_MAX_SECONDS": str(args.method_budget_s),
    }
    if args.quick_lawnmower:
        env.update(
            {
                "LAWNMOWER_MAX_REFINED_STARTS": "1",
                "LAWNMOWER_ENABLE_DREAMPLACE": "0",
                "LAWNMOWER_ENABLE_XPLACE": "0",
                "LAWNMOWER_ENABLE_TRANSFORM_STARTS": "0",
                "LAWNMOWER_ENABLE_JITTER_STARTS": "0",
                "LAWNMOWER_CD_STEPS": "2,1,0.5",
                "LAWNMOWER_CD_MAX_SWEEPS_PER_STEP": "1",
                "LAWNMOWER_CD_MAX_ACCEPTS": "16",
                "LAWNMOWER_ENABLE_HESSIAN": "0",
                "LAWNMOWER_ENABLE_HARD_SWAP": "0",
                "LAWNMOWER_ENABLE_ALNS": "0",
                "LAWNMOWER_ENABLE_FINAL_CD": "0",
                "LAWNMOWER_ENABLE_PAIR_POLISH": "0",
                "LAWNMOWER_ENABLE_SA_CD": "0",
                "LAWNMOWER_ENABLE_VISUAL_LNS": "0",
                "LAWNMOWER_ENABLE_SPREAD": "0",
                "LAWNMOWER_SA_ITERS": "0",
            }
        )
    return env


def _run_lawnmower_refine(
    benchmark: Any,
    baseline: torch.Tensor,
    args: argparse.Namespace,
) -> list[GeneratedCandidate]:
    import lawnmower

    started = time.time()
    with _temporary_env(_lawnmower_env(args)):
        candidates = lawnmower.generate_lawnmower_candidates(
            baseline.detach().cpu().to(torch.float32),
            benchmark,
            seed=int(args.seed),
        )
    out: list[GeneratedCandidate] = []
    for label, placement, stats in candidates:
        out.append(
            GeneratedCandidate(
                label=f"local_lawnmower_refine_{label}".replace("/", "_"),
                placement=placement,
                source="local_lawnmower_refine",
                source_score=stats.final_proxy,
                runtime_s=time.time() - started,
                note=f"stats_reason={stats.reason}",
            )
        )
    return out


def _run_lawnmower_pure_starts(benchmark: Any, args: argparse.Namespace) -> list[GeneratedCandidate]:
    import lawnmower

    started = time.time()
    with _temporary_env(_lawnmower_env(args)):
        candidates = lawnmower.generate_pure_lawnmower_start_candidates(
            benchmark,
            seed=int(args.seed),
            deadline=time.time() + max(1.0, float(args.method_budget_s)),
        )
    out: list[GeneratedCandidate] = []
    for label, placement, stats in candidates:
        out.append(
            GeneratedCandidate(
                label=f"local_lawnmower_pure_start_{label}".replace("/", "_"),
                placement=placement,
                source="local_lawnmower_pure_starts",
                source_score=stats.final_proxy,
                runtime_s=time.time() - started,
                note=f"stats_reason={stats.reason}",
            )
        )
    return out


def _run_vmallela_v7(benchmark: Any, args: argparse.Namespace) -> list[GeneratedCandidate]:
    path = PUBLIC / "vmallela-macro-place/submissions/vmallela_v7/placer.py"
    method_dir = path.parent
    env = {
        "PLACER_BASE_SEED": str(args.seed),
        "PLACER_TOTAL_BUDGET": str(int(args.method_budget_s)),
        "PLACER_V7_HESSIAN_BUDGET": str(max(1, int(float(args.method_budget_s) * 0.30))),
    }
    if args.quick_vmallela:
        env.update(
            {
                "PLACER_V7_HESSIAN": "0",
                "PLACER_V7_LAPLACIAN": "1",
                "PLACER_V6_WORKERS": "1",
                "PLACER_V6_GPU_WORKERS": "0",
                "PLACER_V6_CONSENSUS": "0",
            }
        )
    started = time.time()
    with _temporary_env(env):
        module = _load_module(
            f"public_vmallela_v7_{time.time_ns()}",
            path,
            [
                method_dir,
                method_dir.parent / "vmallela",
                method_dir.parent / "vmallela_v2",
                method_dir.parent / "vmallela_v6",
                CHALLENGE,
            ],
        )
        with _prepend_sys_path(
            [
                method_dir,
                method_dir.parent / "vmallela",
                method_dir.parent / "vmallela_v2",
                method_dir.parent / "vmallela_v6",
                CHALLENGE,
            ]
        ):
            with _pushd(CHALLENGE):
                placement = module.OptimalPlacer(seed=int(args.seed)).place(benchmark)
    return [
        GeneratedCandidate(
            label=f"public_vmallela_v7_s{args.seed}",
            placement=placement,
            source="vmallela_v7",
            runtime_s=time.time() - started,
            note=f"repo=vmallela0/macro-place-challenge-2026 commit={_git_short(path.parents[2])}",
        )
    ]


def _run_vmallela_v8(benchmark: Any, args: argparse.Namespace) -> list[GeneratedCandidate]:
    path = PUBLIC / "vmallela-v8/submissions/vmallela_v8/placer.py"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found; create the detached origin/v8 worktree before running vmallela_v8"
        )
    method_dir = path.parent
    budget = max(1, int(float(args.method_budget_s)))
    env = {
        "PLACER_BASE_SEED": str(args.seed),
        "PLACER_TOTAL_BUDGET": str(budget),
        "PLACER_V6_WORKERS": "1",
        "PLACER_V6_GPU_WORKERS": "1",
        "PLACER_V6_CONSENSUS": "0",
        "PLACER_SA_T0": "0.00005",
        "PLACER_ESC_HARD_DESTROY": "80",
        "PLACER_V7_LAPLACIAN": "1",
        "PLACER_V7_LAPLACIAN_PASSES": "2",
        "PLACER_V7_LAPLACIAN_BUDGET_FRAC": "0.04",
        "PLACER_V7_BASIN_HOPS": "0",
        "PLACER_V7_HESSIAN": "1",
        "PLACER_V7_HESSIAN_STEPS": "0.02,-0.02,0.05,-0.05",
        "PLACER_V7_HESSIAN_BUDGET": str(max(1, int(budget * 0.40))),
        "PLACER_V7_HESSIAN_LANCZOS": "50",
        "PLACER_V7_HESSIAN_MAX_ITERS": "1",
        "PLACER_SLJ2_POOL": str(max(1, int(args.vmallela_v8_slj2_pool))),
        "PLACER_V8_ARC": "0" if args.vmallela_v8_disable_arc else "1",
        "PLACER_V8_REPLICA": "0" if args.vmallela_v8_disable_replica else "1",
        "PLACER_V8_RIEMANNIAN": "0" if args.vmallela_v8_disable_riemannian else "1",
        "PLACER_V8_PT_CHAINS": str(max(1, int(args.vmallela_v8_pt_chains))),
        "PLACER_V8_PT_STEPS": str(max(1, int(args.vmallela_v8_pt_steps))),
        "PLACER_V8_RIEM_STEPS": str(max(1, int(args.vmallela_v8_riem_steps))),
    }
    started = time.time()
    with _temporary_env(env):
        module = _load_module(
            f"public_vmallela_v8_{time.time_ns()}",
            path,
            [
                method_dir,
                method_dir.parent / "vmallela",
                method_dir.parent / "vmallela_v2",
                method_dir.parent / "vmallela_v6",
                method_dir.parent / "vmallela_v7",
                CHALLENGE,
            ],
        )
        with _prepend_sys_path(
            [
                method_dir,
                method_dir.parent / "vmallela",
                method_dir.parent / "vmallela_v2",
                method_dir.parent / "vmallela_v6",
                method_dir.parent / "vmallela_v7",
                CHALLENGE,
            ]
        ):
            with _pushd(path.parents[2]):
                placement = module.OptimalPlacer(seed=int(args.seed)).place(benchmark)
    return [
        GeneratedCandidate(
            label=f"public_vmallela_v8_s{args.seed}",
            placement=placement,
            source="vmallela_v8",
            runtime_s=time.time() - started,
            note=(
                f"repo=vmallela0/macro-place-challenge-2026 branch=v8 "
                f"commit={_git_short(path.parents[2])}; budget={budget}; "
                f"arc={env['PLACER_V8_ARC']}; replica={env['PLACER_V8_REPLICA']}; "
                f"riem={env['PLACER_V8_RIEMANNIAN']}"
            ),
        )
    ]


def _augment_benchmark_for_kwisatz(benchmark: Any, plc: Any) -> None:
    pin_map: dict[str, list[list[float]]] = {}
    pin_slot: dict[str, tuple[str, int]] = {}
    for idx in plc.hard_macro_pin_indices:
        pin = plc.modules_w_pins[idx]
        pin_macro = pin.get_macro_name() if hasattr(pin, "get_macro_name") else None
        if not pin_macro:
            continue
        slot = len(pin_map.setdefault(pin_macro, []))
        pin_map[pin_macro].append(
            [float(getattr(pin, "x_offset", 0.0) or 0.0), float(getattr(pin, "y_offset", 0.0) or 0.0)]
        )
        if hasattr(pin, "get_name"):
            pin_slot[pin.get_name()] = (pin_macro, slot)

    hard_indices = list(benchmark.hard_macro_indices)
    soft_indices = list(benchmark.soft_macro_indices)
    plc_idx_to_bench: dict[int, int] = {}
    for bench_idx, plc_idx in enumerate(hard_indices):
        plc_idx_to_bench[int(plc_idx)] = bench_idx
    for bench_idx_offset, plc_idx in enumerate(soft_indices):
        plc_idx_to_bench[int(plc_idx)] = int(benchmark.num_hard_macros) + bench_idx_offset
    for port_offset, plc_idx in enumerate(plc.port_indices):
        plc_idx_to_bench[int(plc_idx)] = int(benchmark.num_macros) + port_offset

    name_to_bench: dict[str, int] = {}
    for plc_idx, bench_idx in plc_idx_to_bench.items():
        mod = plc.modules_w_pins[plc_idx]
        name_to_bench[mod.get_name()] = bench_idx
    benchmark.port_names = [
        plc.modules_w_pins[plc_idx].get_name()
        for plc_idx in plc.port_indices
    ]

    net_nodes: list[torch.Tensor] = []
    net_pin_nodes: list[torch.Tensor] = []
    net_pin_offsets: list[torch.Tensor] = []
    net_weights: list[float] = []
    for driver, sinks in plc.nets.items():
        driver_idx = plc.mod_name_to_indices.get(driver)
        net_weight = 1.0
        if driver_idx is not None:
            driver_obj = plc.modules_w_pins[driver_idx]
            if hasattr(driver_obj, "get_weight"):
                raw_weight = driver_obj.get_weight()
                if raw_weight is not None:
                    net_weight = float(raw_weight)

        pins_in_net: list[list[int]] = []
        offsets_in_net: list[list[float]] = []
        nodes_in_net: set[int] = set()
        for pin_name in [driver] + sinks:
            pin_plc_idx = plc.mod_name_to_indices.get(pin_name)
            dx = dy = 0.0
            if pin_plc_idx is not None:
                pin_obj = plc.modules_w_pins[pin_plc_idx]
                dx = float(getattr(pin_obj, "x_offset", 0.0) or 0.0)
                dy = float(getattr(pin_obj, "y_offset", 0.0) or 0.0)
            if pin_name in pin_slot:
                macro_name, slot = pin_slot[pin_name]
                if macro_name in name_to_bench:
                    owner = int(name_to_bench[macro_name])
                    pins_in_net.append([owner, int(slot)])
                    offsets_in_net.append([dx, dy])
                    nodes_in_net.add(owner)
            else:
                parent = pin_name.split("/")[0]
                if parent in name_to_bench:
                    owner = int(name_to_bench[parent])
                    pins_in_net.append([owner, 0])
                    offsets_in_net.append([dx, dy])
                    nodes_in_net.add(owner)
        if nodes_in_net:
            net_nodes.append(torch.tensor(sorted(nodes_in_net), dtype=torch.long))
            net_pin_nodes.append(torch.tensor(pins_in_net, dtype=torch.long))
            net_pin_offsets.append(torch.tensor(offsets_in_net, dtype=torch.float64))
            net_weights.append(net_weight)

    benchmark.net_nodes = net_nodes
    benchmark.net_pin_nodes = net_pin_nodes
    benchmark.net_pin_offsets = net_pin_offsets
    benchmark.net_weights = (
        torch.tensor(net_weights, dtype=torch.float32)
        if net_weights
        else torch.zeros(0, dtype=torch.float32)
    )
    benchmark.num_nets = len(net_nodes)
    benchmark.hrouting_alloc = float(getattr(plc, "hrouting_alloc", 0.0) or 0.0)
    benchmark.vrouting_alloc = float(getattr(plc, "vrouting_alloc", 0.0) or 0.0)
    benchmark.plc_net_cnt = int(getattr(plc, "net_cnt", benchmark.num_nets))


def _run_kwisatz_v2(
    benchmark: Any,
    plc: Any,
    args: argparse.Namespace,
) -> list[GeneratedCandidate]:
    path = PUBLIC / "kwisatz-placer/submissions/kwisatz_v2.py"
    _augment_benchmark_for_kwisatz(benchmark, plc)
    module = _load_module(
        f"public_kwisatz_v2_{time.time_ns()}",
        path,
        [path.parent, CHALLENGE],
    )
    seeds = max(1, int(args.kwisatz_seeds))
    module.SEEDS = seeds
    module.QUIET = bool(args.quiet_methods)
    module.CUDA_MEM_PCT = float(args.kwisatz_cuda_mem_pct)
    module.NONCUDA_GB = float(args.kwisatz_noncuda_gb)
    module.DISABLE_NUDGE = bool(args.kwisatz_disable_nudge)
    module.NUDGE_BUDGET_SEC = float(args.kwisatz_nudge_budget_s)
    module.NUDGE_MAX_WORKERS = max(1, int(args.kwisatz_nudge_workers))
    module.KwisatzV2Placer.MAX_RUNTIME_SEC = max(1.0, float(args.method_budget_s))
    module.KwisatzV2Placer.PATIENCE_SEC = max(1.0, float(args.kwisatz_patience_s))
    if not args.kwisatz_disable_nudge:
        with _prepend_sys_path([path.parent, CHALLENGE]):
            nudge_module = __import__("nudge_soft")
        nudge_module.ENABLE_FLIP = bool(args.kwisatz_enable_flips)
        nudge_module.MOVE_SIGMA = float(args.kwisatz_move_sigma)
        nudge_module.TRIALS_PER_MACRO = max(1, int(args.kwisatz_nudge_trials))
        nudge_module.PATIENCE_SECS = float(args.kwisatz_nudge_patience_s)
    started = time.time()
    env = {
        "KWISATZ_ENABLE_FLIP": "1" if args.kwisatz_enable_flips else "0",
        "KWISATZ_MOVE_SIGMA": str(float(args.kwisatz_move_sigma)),
        "KWISATZ_TRIALS_PER_MACRO": str(max(1, int(args.kwisatz_nudge_trials))),
        "KWISATZ_NUDGE_PATIENCE_SECS": str(float(args.kwisatz_nudge_patience_s)),
    }
    orientation_path: Path | None = None
    with _temporary_env(env):
        with _prepend_sys_path([path.parent, CHALLENGE]):
            with _pushd(CHALLENGE):
                placement = module.KwisatzV2Placer(
                    num_seeds=seeds,
                    seed=int(args.seed),
                    verbose=not args.quiet_methods,
                ).place(benchmark)
                sidecar = CHALLENGE / module.KwisatzV2Placer.OUTPUT_DIR / f"orientations_{benchmark.name}.pt"
                if sidecar.exists():
                    orientation_path = sidecar.resolve()
    return [
        GeneratedCandidate(
            label=(
                f"public_kwisatz_v2_s{args.seed}_n{seeds}_"
                f"nudge{0 if args.kwisatz_disable_nudge else 1}"
            ),
            placement=placement,
            source="kwisatz_v2",
            runtime_s=time.time() - started,
            note=(
                f"repo=tobias-x/kwisatz-placer commit={_git_short(path.parents[2])}; "
                f"disable_nudge={bool(args.kwisatz_disable_nudge)}; "
                f"enable_flips={bool(args.kwisatz_enable_flips)}"
            ),
            orientation_path=orientation_path,
        )
    ]


def _run_kwisatz_baseline_nudge(
    benchmark: Any,
    plc: Any,
    baseline: torch.Tensor,
    args: argparse.Namespace,
) -> list[GeneratedCandidate]:
    path = PUBLIC / "kwisatz-placer/submissions/kwisatz_v2.py"
    _augment_benchmark_for_kwisatz(benchmark, plc)
    module = _load_module(
        f"public_kwisatz_nudge_{time.time_ns()}",
        path,
        [path.parent, CHALLENGE],
    )
    started = time.time()
    n_hard = int(benchmark.num_hard_macros)
    n_mac = int(benchmark.num_macros)
    positions = baseline.detach().cpu().to(torch.float32)[:n_mac]
    cpu = torch.device("cpu")
    (
        _pin_mac,
        _pin_net,
        _fix_xy,
        _fix_net,
        _pin_offset,
        pair_src,
        pair_snk,
        pair_src_off,
        pair_snk_off,
        pair_w,
    ) = module._build_nets(benchmark, cpu)
    pair_tensors = (
        pair_src,
        pair_snk,
        pair_src_off,
        pair_snk_off,
        pair_w,
        benchmark.port_positions.float(),
    )
    jobs = [
        {
            "seed_idx": int(args.seed) + idx,
            "positions": positions.numpy().astype("float64"),
            "live_dump_path": None,
        }
        for idx in range(max(1, int(args.kwisatz_nudge_workers)))
    ]
    with _prepend_sys_path([path.parent, CHALLENGE]):
        nudge_module = __import__("nudge_soft")
    nudge_module.ENABLE_FLIP = bool(args.kwisatz_enable_flips)
    nudge_module.MOVE_SIGMA = float(args.kwisatz_move_sigma)
    nudge_module.TRIALS_PER_MACRO = max(1, int(args.kwisatz_nudge_trials))
    nudge_module.PATIENCE_SECS = float(args.kwisatz_nudge_patience_s)
    env = {
        "KWISATZ_ENABLE_FLIP": "1" if args.kwisatz_enable_flips else "0",
        "KWISATZ_MOVE_SIGMA": str(float(args.kwisatz_move_sigma)),
        "KWISATZ_TRIALS_PER_MACRO": str(max(1, int(args.kwisatz_nudge_trials))),
        "KWISATZ_NUDGE_PATIENCE_SECS": str(float(args.kwisatz_nudge_patience_s)),
    }
    with _temporary_env(env):
        with _prepend_sys_path([path.parent, CHALLENGE]):
            results = nudge_module.parallel_nudge(
                jobs=jobs,
                benchmark=benchmark,
                pair_tensors=pair_tensors,
                sizes=benchmark.macro_sizes.detach().cpu().numpy()[:n_mac],
                fixed=benchmark.macro_fixed.detach().cpu().numpy()[:n_mac],
                n_hard=n_hard,
                gr=int(benchmark.grid_rows),
                gc=int(benchmark.grid_cols),
                cw=float(benchmark.canvas_width),
                ch=float(benchmark.canvas_height),
                n_workers=max(1, int(args.kwisatz_nudge_workers)),
                time_budget_sec=float(args.kwisatz_nudge_budget_s),
            )
    if not results:
        return []
    winner = min(results, key=lambda row: float(row["proxy"]))
    new_full = baseline.detach().cpu().clone().to(torch.float32)
    new_pos = torch.tensor(winner["positions"], dtype=torch.float32)
    new_full[: new_pos.shape[0]] = new_pos
    orientation_path = args.out_dir / f"kwisatz_baseline_nudge_{benchmark.name}_{time.time_ns()}_orientations.pt"
    torch.save(
        {
            "name": benchmark.name,
            "orientations": list(winner.get("orientations", [])),
            "plc_indices": list(benchmark.hard_macro_indices)[:n_hard],
        },
        orientation_path,
    )
    return [
        GeneratedCandidate(
            label=(
                f"kwisatz_baseline_nudge_s{args.seed}_w{args.kwisatz_nudge_workers}_"
                f"flip{1 if args.kwisatz_enable_flips else 0}"
            ),
            placement=new_full,
            source="kwisatz_baseline_nudge",
            source_score=float(winner["proxy"]),
            runtime_s=time.time() - started,
            note=(
                f"repo=tobias-x/kwisatz-placer commit={_git_short(path.parents[2])}; "
                f"start_proxy={float(winner.get('start_proxy', math.nan)):.9f}; "
                f"flip_hits={int(winner.get('flip_hits', 0))}; "
                f"enable_flips={bool(args.kwisatz_enable_flips)}"
            ),
            orientation_path=orientation_path,
        )
    ]


def _run_official_challenge_method(
    benchmark: Any,
    args: argparse.Namespace,
    method: str,
) -> list[GeneratedCandidate]:
    if method == "official_greedy_row":
        path = CHALLENGE / "submissions/examples/greedy_row_placer.py"
        class_name = "GreedyRowPlacer"
        init_kwargs: dict[str, Any] = {}
    elif method == "official_simple_random":
        path = CHALLENGE / "submissions/examples/simple_random_placer.py"
        class_name = "SimpleRandomPlacer"
        init_kwargs = {"seed": int(args.seed)}
    elif method == "official_will_seed":
        path = CHALLENGE / "submissions/will_seed/placer.py"
        class_name = "WillSeedPlacer"
        init_kwargs = {
            "seed": int(args.seed),
            "refine_iters": max(0, int(args.will_seed_refine_iters)),
        }
    else:
        raise ValueError(f"unknown official method: {method}")

    module = _load_module(
        f"public_{method}_{time.time_ns()}",
        path,
        [path.parent, CHALLENGE],
    )
    started = time.time()
    placer = getattr(module, class_name)(**init_kwargs)
    with _pushd(CHALLENGE):
        placement = placer.place(benchmark)
    return [
        GeneratedCandidate(
            label=f"{method}_s{args.seed}",
            placement=placement,
            source=method,
            runtime_s=time.time() - started,
            note=f"repo=partcleda/macro-place-challenge-2026 path={path.relative_to(CHALLENGE)}",
        )
    ]


def _git_short(path: Path) -> str:
    head = path / ".git/HEAD"
    try:
        raw = head.read_text().strip()
        if raw.startswith("ref:"):
            ref = raw.split(" ", 1)[1].strip()
            return (path / ".git" / ref).read_text().strip()[:7]
        return raw[:7]
    except Exception:
        return "unknown"


def _generate_candidates(
    methods: list[str],
    benchmark: Any,
    plc: Any,
    baseline: torch.Tensor,
    args: argparse.Namespace,
) -> list[GeneratedCandidate]:
    out: list[GeneratedCandidate] = []
    for method in methods:
        method = method.strip()
        if not method:
            continue
        print(f"[method] {method}", flush=True)
        if method == "macropolo_cdlns":
            out.extend(_run_macropolo_cdlns(benchmark, args))
        elif method == "macropolo_multistart":
            out.extend(_run_macropolo_multistart(benchmark, args))
        elif method == "macropolo_ms5hc":
            out.extend(_run_macropolo_multistart(benchmark, args, preset="ms5hc"))
        elif method == "lawnmower_refine":
            out.extend(_run_lawnmower_refine(benchmark, baseline, args))
        elif method == "lawnmower_pure_starts":
            out.extend(_run_lawnmower_pure_starts(benchmark, args))
        elif method == "vmallela_v7":
            out.extend(_run_vmallela_v7(benchmark, args))
        elif method == "vmallela_v8":
            out.extend(_run_vmallela_v8(benchmark, args))
        elif method == "kwisatz_v2":
            out.extend(_run_kwisatz_v2(benchmark, plc, args))
        elif method == "kwisatz_baseline_nudge":
            out.extend(_run_kwisatz_baseline_nudge(benchmark, plc, baseline, args))
        elif method in {
            "official_greedy_row",
            "official_simple_random",
            "official_will_seed",
        }:
            out.extend(_run_official_challenge_method(benchmark, args, method))
        else:
            raise ValueError(f"unknown method: {method}")
    return out


def _candidate_sort_key(candidate: GeneratedCandidate) -> tuple[float, str]:
    if candidate.source_score is None or not math.isfinite(float(candidate.source_score)):
        return (math.inf, candidate.label)
    return (float(candidate.source_score), candidate.label)


def _repair_candidates(
    candidates: list[GeneratedCandidate],
    benchmark: Any,
) -> list[GeneratedCandidate]:
    repaired: list[GeneratedCandidate] = []
    for candidate in candidates:
        original = candidate.placement.detach().cpu().to(torch.float32)
        raise NotImplementedError("optional legalization fallback not distributed")
        fixed = _final_bounds_repair(fixed, benchmark)
        max_delta = float(torch.max(torch.abs(fixed - original)).item()) if fixed.numel() else 0.0
        note = candidate.note
        label = candidate.label
        if max_delta > 1.0e-7:
            label = f"{label}_repaired"
            note = f"{note}; " if note else ""
            note += f"repair=clamp_legalize max_delta={max_delta:.6g}"
        repaired.append(
            GeneratedCandidate(
                label=label,
                placement=fixed,
                source=candidate.source,
                source_score=candidate.source_score,
                runtime_s=candidate.runtime_s,
                note=note,
                orientation_path=candidate.orientation_path,
            )
        )
    return repaired


def _final_bounds_repair(placement: torch.Tensor, benchmark: Any) -> torch.Tensor:
    out = placement.detach().cpu().clone().to(torch.float32)
    sizes = benchmark.macro_sizes.detach().cpu().to(dtype=out.dtype)
    fixed = benchmark.macro_fixed.detach().cpu().to(dtype=torch.bool)
    half = sizes / 2.0
    movable = ~fixed
    if bool(movable.any()):
        out[movable, 0] = torch.maximum(
            out[movable, 0],
            half[movable, 0] + 1.0e-4,
        )
        out[movable, 0] = torch.minimum(
            out[movable, 0],
            torch.tensor(float(benchmark.canvas_width), dtype=out.dtype) - half[movable, 0] - 1.0e-4,
        )
        out[movable, 1] = torch.maximum(
            out[movable, 1],
            half[movable, 1] + 1.0e-4,
        )
        out[movable, 1] = torch.minimum(
            out[movable, 1],
            torch.tensor(float(benchmark.canvas_height), dtype=out.dtype) - half[movable, 1] - 1.0e-4,
        )
    if bool(fixed.any()):
        out[fixed] = benchmark.macro_positions.detach().cpu().to(dtype=out.dtype)[fixed]
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", required=True, choices=IBM_BENCHMARKS)
    parser.add_argument(
        "--methods",
        default="macropolo_cdlns,lawnmower_refine",
        help=(
            "Comma-separated methods: macropolo_cdlns, macropolo_multistart, macropolo_ms5hc, "
            "lawnmower_refine, lawnmower_pure_starts, vmallela_v7, vmallela_v8, kwisatz_v2, "
            "kwisatz_baseline_nudge, "
            "official_greedy_row, official_simple_random, official_will_seed"
        ),
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--restarts", type=int, default=5)
    parser.add_argument("--method-budget-s", type=float, default=300.0)
    parser.add_argument("--max-exact-candidates", type=int, default=64)
    parser.add_argument("--macropolo-cd-passes", type=int, default=12)
    parser.add_argument("--macropolo-sa-iters", type=int, default=200000)
    parser.add_argument("--macropolo-lns-iters", type=int, default=300)
    parser.add_argument(
        "--macropolo-seeds",
        default="",
        help="Comma-separated multistart seeds; blank uses method defaults.",
    )
    parser.add_argument(
        "--macropolo-perturbations",
        default="",
        help="Comma-separated multistart initial perturbation factors; blank uses zeros.",
    )
    parser.add_argument("--macropolo-hill-climb-seconds", type=float)
    parser.add_argument("--macropolo-true-proxy-check-every", type=float)
    parser.add_argument("--quick-lawnmower", action="store_true")
    parser.add_argument("--quick-vmallela", action="store_true")
    parser.add_argument("--vmallela-v8-slj2-pool", type=int, default=8)
    parser.add_argument("--vmallela-v8-pt-chains", type=int, default=8)
    parser.add_argument("--vmallela-v8-pt-steps", type=int, default=200)
    parser.add_argument("--vmallela-v8-riem-steps", type=int, default=200)
    parser.add_argument("--vmallela-v8-disable-arc", action="store_true")
    parser.add_argument("--vmallela-v8-disable-replica", action="store_true")
    parser.add_argument("--vmallela-v8-disable-riemannian", action="store_true")
    parser.add_argument("--kwisatz-seeds", type=int, default=256)
    parser.add_argument("--kwisatz-disable-nudge", action="store_true")
    parser.add_argument("--kwisatz-enable-flips", action="store_true")
    parser.add_argument("--kwisatz-nudge-budget-s", type=float, default=600.0)
    parser.add_argument("--kwisatz-nudge-workers", type=int, default=16)
    parser.add_argument("--kwisatz-nudge-trials", type=int, default=1)
    parser.add_argument("--kwisatz-move-sigma", type=float, default=1.0)
    parser.add_argument("--kwisatz-nudge-patience-s", type=float, default=20.0)
    parser.add_argument("--kwisatz-cuda-mem-pct", type=float, default=100.0)
    parser.add_argument("--kwisatz-noncuda-gb", type=float, default=0.2)
    parser.add_argument("--kwisatz-patience-s", type=float, default=20.0)
    parser.add_argument("--will-seed-refine-iters", type=int, default=3000)
    parser.add_argument("--quiet-methods", action="store_true")
    parser.add_argument(
        "--no-repair-candidates",
        action="store_true",
        help="Exact-score raw method outputs without the standard clamp/legalize repair.",
    )
    parser.add_argument(
        "--base-csv",
        type=Path,
        default=REPO / "output/probe/current_best_plus_saved_csv_portfolio_eval_v122.csv",
    )
    parser.add_argument("--baseline-placement", type=Path)
    parser.add_argument("--baseline-proxy", type=float)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO / "output/probe/public_method_ensemble",
    )
    parser.add_argument("--accept-nonimproving", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    bench, plc = load_benchmark_from_dir(
        str(CHALLENGE / "external/MacroPlacement/Testcases/ICCAD04" / args.benchmark)
    )

    if args.baseline_placement is not None:
        baseline_path = args.baseline_placement.resolve()
        if args.baseline_proxy is None:
            costs = compute_proxy_cost(_load_placement(baseline_path), bench, plc)
            baseline_proxy = float(costs["proxy_cost"])
        else:
            baseline_proxy = float(args.baseline_proxy)
    else:
        baseline_proxy, baseline_path = _read_baseline(args.base_csv, args.benchmark)
    baseline = _load_placement(baseline_path)
    print(
        f"[baseline] {args.benchmark} proxy={baseline_proxy:.12f} path={baseline_path}",
        flush=True,
    )

    methods = [part.strip() for part in str(args.methods).split(",") if part.strip()]
    generated = _generate_candidates(methods, bench, plc, baseline, args)
    if not args.no_repair_candidates:
        generated = _repair_candidates(generated, bench)
    generated.sort(key=_candidate_sort_key)
    generated = generated[: max(1, int(args.max_exact_candidates))]
    print(f"[generated] exact_scoring={len(generated)}", flush=True)

    rows: list[dict[str, Any]] = []
    for candidate in generated:
        try:
            row = _exact_eval(candidate, bench, plc)
        except Exception as exc:  # noqa: BLE001
            row = {
                "benchmark": args.benchmark,
                "label": candidate.label,
                "source": candidate.source,
                "source_score": "" if candidate.source_score is None else candidate.source_score,
                "proxy": math.inf,
                "wirelength": math.inf,
                "density": math.inf,
                "congestion": math.inf,
                "overlaps": -1,
                "valid": False,
                "violations": str(exc),
                "runtime_s": candidate.runtime_s,
                "note": candidate.note,
                "orientation_path": "" if candidate.orientation_path is None else str(candidate.orientation_path),
                "placement": candidate.placement,
            }
        rows.append(row)
        print(
            f"[exact] {row['label']} proxy={float(row['proxy']):.12f} "
            f"overlaps={row['overlaps']} valid={row['valid']}",
            flush=True,
        )

    rows.sort(key=lambda row: (not bool(row["valid"]), int(row["overlaps"]) != 0, float(row["proxy"])))
    detail_path = args.out_dir / f"public_method_ensemble_{args.benchmark}_detail.csv"
    saved_path = args.out_dir / f"public_method_ensemble_{args.benchmark}_saved.csv"
    generic_saved_path = args.out_dir / "saved.csv"

    detail_fields = [
        "benchmark",
        "label",
        "source",
        "source_score",
        "proxy",
        "wirelength",
        "density",
        "congestion",
        "overlaps",
        "valid",
        "violations",
        "runtime_s",
        "note",
        "orientation_path",
    ]
    with detail_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=detail_fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in detail_fields})

    saved_rows: list[dict[str, Any]] = []
    best = rows[0] if rows else None
    if best is not None:
        improved = (
            bool(best["valid"])
            and int(best["overlaps"]) == 0
            and float(best["proxy"]) < baseline_proxy - 1.0e-9
        )
        if improved or args.accept_nonimproving:
            stem = f"public_method_ensemble_{args.benchmark}_{float(best['proxy']):.9f}"
            pt_path = args.out_dir / f"{stem}.pt"
            torch.save(best["placement"].detach().cpu().to(torch.float32), pt_path)
            orientation_path = ""
            raw_orientation_path = str(best.get("orientation_path", "")).strip()
            if raw_orientation_path:
                src_orientation = Path(raw_orientation_path)
                if src_orientation.exists():
                    dst_orientation = args.out_dir / f"{stem}_orientations.pt"
                    shutil.copyfile(src_orientation, dst_orientation)
                    orientation_path = str(dst_orientation)
            saved_rows.append(
                {
                    "benchmark": args.benchmark,
                    "label": stem,
                    "proxy": float(best["proxy"]),
                    "overlaps": int(best["overlaps"]),
                    "valid": bool(best["valid"]),
                    "placement_path": str(pt_path),
                    "orientation_path": orientation_path,
                    "source": best["source"],
                    "source_label": best["label"],
                    "baseline_proxy": baseline_proxy,
                    "baseline_path": str(baseline_path),
                }
            )
            print(f"[accepted] {pt_path}", flush=True)
        else:
            print(
                f"[rejected] best={float(best['proxy']):.12f} "
                f"baseline={baseline_proxy:.12f}",
                flush=True,
            )

    saved_fields = [
        "benchmark",
        "label",
        "proxy",
        "overlaps",
        "valid",
        "placement_path",
        "orientation_path",
        "source",
        "source_label",
        "baseline_proxy",
        "baseline_path",
    ]
    for path in (saved_path, generic_saved_path):
        with path.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=saved_fields)
            writer.writeheader()
            writer.writerows(saved_rows)
    print(f"[wrote] {detail_path}")
    print(f"[wrote] {saved_path}")
    print(f"[wrote] {generic_saved_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
