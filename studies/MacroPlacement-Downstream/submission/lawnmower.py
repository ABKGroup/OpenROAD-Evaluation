"""AlanPMA Lawnmower-style macro placement pipeline.

This module recreates the public method description from
https://alanpma.com/macro-placer as an optional local pipeline:

1. produce diverse analytical starts;
2. best-of-11 legalization orderings;
3. coarse-to-fine coordinate descent using an incremental proxy evaluator;
4. paired "Hessian escape" moves for directions that need two macros to move;
5. hard-macro swaps and an incremental SA polish.

The original AlanPMA source is not public in the page bundle.  This file is a
clean-room implementation of the described method using the primitives already
present in this workspace.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field, replace
import importlib.util
import math
import os
from pathlib import Path
import subprocess
import time
from typing import Any, Iterable

import numpy as np
import torch

from macro_place.benchmark import Benchmark

import dreamplace_init
import engine


DEFAULT_LEGALIZE_POLICIES = (
    "area_desc",
    "area_asc",
    "x_asc",
    "x_desc",
    "y_asc",
    "y_desc",
    "center_asc",
    "center_desc",
    "wide_first",
    "tall_first",
    "random",
)

DEFAULT_PURE_LEGALIZE_METHODS = (
    "spiral",
    "nearest_scan",
)

DEFAULT_SCAN_LEGALIZE_POLICIES = (
    "area_desc",
    "center_asc",
    "random",
)


@dataclass
class LawnmowerStats:
    enabled: bool = True
    reason: str = ""
    starts: int = 0
    chosen_start: str = ""
    initial_proxy: float | None = None
    best_proxy: float | None = None
    final_proxy: float | None = None
    cd_moves: int = 0
    hessian_moves: int = 0
    hard_swaps: int = 0
    alns_moves: int = 0
    sa_iters: int = 0
    start_scores: dict[str, float] = field(default_factory=dict)
    elapsed_s: float = 0.0


@dataclass
class _RunnerCheckpoint:
    label: str
    pos: np.ndarray
    proxy: float
    cd_moves: int
    hessian_moves: int
    hard_swaps: int
    alns_moves: int
    sa_iters: int
    elapsed_s: float


def env_flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _pure_move_default() -> str:
    return "1" if (
        env_flag("LAWNMOWER_PURE_MODE", "0")
        or env_flag("LAWNMOWER_PURE_REFINEMENT", "0")
    ) else "0"


def refine_lawnmower(
    placement: torch.Tensor,
    benchmark: Benchmark,
    *,
    seed: int | None = None,
) -> tuple[torch.Tensor, LawnmowerStats]:
    """Run the Lawnmower pipeline as a guarded refiner.

    The returned placement is accepted only when the internal incremental proxy
    improves over the input unless ``LAWNMOWER_ACCEPT_NONIMPROVING=1`` is set.
    Offline exact-gated scripts should still use PlacementCost as final arbiter.
    """

    candidates = generate_lawnmower_candidates(placement, benchmark, seed=seed)
    if not candidates:
        return placement.detach().cpu().to(torch.float32), LawnmowerStats(
            enabled=True,
            reason="no candidates",
        )

    base_np = placement.detach().cpu().to(torch.float32).numpy().astype(np.float64)
    ctx = _Context(benchmark, base_np)
    base_proxy = ctx.score(base_np)
    best_label = "base"
    best_proxy = base_proxy
    best_tensor = placement.detach().cpu().to(torch.float32)
    best_stats = candidates[-1][2]

    for label, tensor, stats in candidates:
        proxy = ctx.score(tensor.detach().cpu().numpy().astype(np.float64))
        if proxy < best_proxy - 1.0e-12:
            best_label = label
            best_proxy = proxy
            best_tensor = tensor.detach().cpu().to(torch.float32)
            best_stats = stats

    best_stats = replace(best_stats)
    best_stats.chosen_start = best_label
    best_stats.initial_proxy = base_proxy
    best_stats.best_proxy = best_proxy
    best_stats.final_proxy = best_proxy
    if (
        best_proxy < base_proxy - 1.0e-12
        or env_flag("LAWNMOWER_ACCEPT_NONIMPROVING", "0")
    ):
        best_stats.reason = "fast improved" if best_proxy < base_proxy else "accepted"
        return best_tensor, best_stats

    best_stats.reason = "fast rejected"
    return placement.detach().cpu().to(torch.float32), best_stats


def place_pure_lawnmower(
    benchmark: Benchmark,
    *,
    seed: int | None = None,
) -> tuple[torch.Tensor, LawnmowerStats]:
    """Run Lawnmower as a standalone placer from benchmark-native starts.

    This deliberately bypasses HierRTLMP, saved portfolios, and continuation
    placements.  It is the path to use when evaluating the AlanPMA-style method
    on its own rather than as a post-refiner.
    """

    candidates = generate_pure_lawnmower_candidates(benchmark, seed=seed)
    if not candidates:
        base = torch.tensor(_pure_base_seed_np(benchmark, int(seed or 7)), dtype=torch.float32)
        return base, LawnmowerStats(enabled=True, reason="no pure candidates")

    best_label = ""
    best_proxy = math.inf
    best_tensor = candidates[0][1].detach().cpu().to(torch.float32)
    best_stats = candidates[0][2]
    ctx = _Context(benchmark, best_tensor.numpy().astype(np.float64))
    for label, tensor, stats in candidates:
        proxy = ctx.score(tensor.detach().cpu().numpy().astype(np.float64))
        if proxy < best_proxy - 1.0e-12:
            best_label = label
            best_proxy = proxy
            best_tensor = tensor.detach().cpu().to(torch.float32)
            best_stats = stats
    best_stats = replace(best_stats)
    best_stats.chosen_start = best_label
    best_stats.final_proxy = best_proxy
    best_stats.reason = "pure"
    return best_tensor, best_stats


def generate_pure_lawnmower_candidates(
    benchmark: Benchmark,
    *,
    seed: int | None = None,
) -> list[tuple[str, torch.Tensor, LawnmowerStats]]:
    """Generate Lawnmower candidates without any external starting placement."""

    seed_i = int(seed if seed is not None else os.environ.get("LAWNMOWER_SEED", "7"))
    seed_count = int(os.environ.get("LAWNMOWER_PURE_SEED_COUNT", "1"))
    if seed_count > 1:
        out: list[tuple[str, torch.Tensor, LawnmowerStats]] = []
        with _temporary_env({"LAWNMOWER_PURE_SEED_COUNT": "1", "LAWNMOWER_PURE_MODE": "1"}):
            for worker_i, worker_seed in _pure_seed_values(seed_i, seed_count):
                candidates = generate_pure_lawnmower_candidates(
                    benchmark,
                    seed=worker_seed,
                )
                for label, tensor, stats in candidates:
                    snap = replace(stats)
                    if snap.chosen_start:
                        snap.chosen_start = f"seed{worker_i}_{snap.chosen_start}"
                    out.append((f"seed{worker_i}_{label}", tensor, snap))
        return out

    base_np = _pure_base_seed_np(benchmark, seed_i)
    base = torch.tensor(base_np, dtype=torch.float32)
    with _temporary_env({"LAWNMOWER_PURE_MODE": "1"}):
        return generate_lawnmower_candidates(base, benchmark, seed=seed_i)


def generate_pure_lawnmower_start_candidates(
    benchmark: Benchmark,
    *,
    seed: int | None = None,
    deadline: float | None = None,
) -> list[tuple[str, torch.Tensor, LawnmowerStats]]:
    """Generate legalized pure starts before expensive Lawnmower refinement.

    The offline IBM probes can exact-score these legal starts first, then spend
    refinement time only on the starts that the challenge objective actually
    likes.  This still uses only benchmark-native starts and never reads a saved
    portfolio placement.
    """

    seed_i = int(seed if seed is not None else os.environ.get("LAWNMOWER_SEED", "7"))
    seed_count = int(os.environ.get("LAWNMOWER_PURE_SEED_COUNT", "1"))
    if seed_count > 1:
        out: list[tuple[str, torch.Tensor, LawnmowerStats]] = []
        with _temporary_env({"LAWNMOWER_PURE_SEED_COUNT": "1", "LAWNMOWER_PURE_MODE": "1"}):
            for worker_i, worker_seed in _pure_seed_values(seed_i, seed_count):
                if _deadline_exceeded(deadline):
                    break
                candidates = generate_pure_lawnmower_start_candidates(
                    benchmark,
                    seed=worker_seed,
                    deadline=deadline,
                )
                for label, tensor, stats in candidates:
                    snap = replace(stats)
                    if snap.chosen_start:
                        snap.chosen_start = f"seed{worker_i}_{snap.chosen_start}"
                    out.append((f"seed{worker_i}_{label}", tensor, snap))
        return out

    base_np = _pure_base_seed_np(benchmark, seed_i)
    ctx = _Context(benchmark, base_np)
    with _temporary_env({"LAWNMOWER_PURE_MODE": "1"}):
        starts = _pure_starts(benchmark, base_np, seed_i, deadline=deadline)
    out: list[tuple[str, torch.Tensor, LawnmowerStats]] = []
    base_proxy = ctx.score(base_np)
    start_time = time.time()
    for label, start_np in starts:
        if _deadline_exceeded(deadline):
            break
        with _temporary_env({"LAWNMOWER_PURE_MODE": "1"}):
            variants = _prepare_start_variants(ctx, start_np, seed_i, deadline=deadline)
        for variant_label, candidate, proxy in variants:
            full_label = f"{label}_{variant_label}:legal"
            stats = LawnmowerStats(
                enabled=True,
                reason="pure_start",
                starts=len(starts),
                chosen_start=full_label,
                initial_proxy=base_proxy,
                best_proxy=min(base_proxy, proxy),
                final_proxy=proxy,
                elapsed_s=time.time() - start_time,
            )
            stats.start_scores[full_label] = proxy
            out.append((full_label, torch.tensor(candidate, dtype=torch.float32), stats))
    return out


def generate_lawnmower_candidates(
    placement: torch.Tensor,
    benchmark: Benchmark,
    *,
    seed: int | None = None,
) -> list[tuple[str, torch.Tensor, LawnmowerStats]]:
    """Generate stage candidates for exact-gated offline selection."""

    start_time = time.time()
    max_seconds = float(os.environ.get("LAWNMOWER_MAX_SECONDS", "0") or "0")
    deadline = start_time + max_seconds if max_seconds > 0.0 else None
    seed = int(seed if seed is not None else os.environ.get("LAWNMOWER_SEED", "7"))

    base_np = placement.detach().cpu().to(torch.float32).numpy().astype(np.float64)
    ctx = _Context(benchmark, base_np)
    base_proxy = ctx.score(base_np)

    starts = _build_starts(benchmark, base_np, seed, deadline=deadline)
    if not starts:
        return []

    out: list[tuple[str, torch.Tensor, LawnmowerStats]] = []
    prepared: list[tuple[float, str, np.ndarray, LawnmowerStats]] = []
    for label, start_np in starts:
        if _deadline_exceeded(deadline):
            break
        stats = LawnmowerStats(
            enabled=True,
            starts=len(starts),
            initial_proxy=base_proxy,
            best_proxy=base_proxy,
            final_proxy=base_proxy,
        )
        candidate = _prepare_start(ctx, start_np, seed, deadline=deadline)
        start_proxy = ctx.score(candidate)
        stats.start_scores[f"{label}:legal"] = start_proxy
        stats.chosen_start = f"{label}:legal"
        stats.best_proxy = min(base_proxy, start_proxy)
        stats.final_proxy = start_proxy
        stats.elapsed_s = time.time() - start_time
        out.append((f"{label}:legal", torch.tensor(candidate, dtype=torch.float32), replace(stats)))
        prepared.append((start_proxy, label, candidate, replace(stats)))

    if not env_flag("LAWNMOWER_KEEP_START_ORDER", "0"):
        prepared.sort(key=lambda item: (item[0], item[1]))

    max_refined_starts = int(os.environ.get("LAWNMOWER_MAX_REFINED_STARTS", "1000000"))
    for _start_proxy, label, candidate, stats in prepared[: max(1, max_refined_starts)]:
        if _deadline_exceeded(deadline):
            break

        runner = _LawnmowerRun(
            ctx,
            candidate,
            seed=seed,
            deadline=deadline,
            start_time=start_time,
        )
        if env_flag("LAWNMOWER_ENABLE_START_PAIR_POLISH", "0"):
            runner.final_pair_polish()
            _append_runner_candidate(out, label, "startpair", runner, stats, start_time)
        runner.coordinate_descent()
        _append_runner_candidate(out, label, "cd", runner, stats, start_time)
        runner.hessian_escape()
        _append_runner_candidate(out, label, "hessian", runner, stats, start_time)
        runner.hard_swap()
        _append_runner_candidate(out, label, "swap", runner, stats, start_time)
        if env_flag("LAWNMOWER_ENABLE_EARLY_PAIR_POLISH", "0"):
            runner.final_pair_polish()
            _append_runner_candidate(out, label, "earlypair", runner, stats, start_time)
        runner.chain_swap_escape()
        _append_runner_candidate(out, label, "chain", runner, stats, start_time)
        runner.sa_cd_explore()
        _append_runner_candidate(out, label, "sacd", runner, stats, start_time)
        runner.density_congestion_spread()
        _append_runner_candidate(out, label, "spread", runner, stats, start_time)
        runner.visual_route_lns()
        _append_runner_candidate(out, label, "visual", runner, stats, start_time)
        runner.alns()
        _append_runner_candidate(out, label, "alns", runner, stats, start_time)
        if env_flag("LAWNMOWER_ENABLE_POST_ALNS_SPREAD", _pure_move_default()):
            runner.density_congestion_spread()
            _append_runner_candidate(out, label, "postspread", runner, stats, start_time)
        runner.final_coordinate_descent()
        _append_runner_candidate(out, label, "finalcd", runner, stats, start_time)
        runner.final_pair_polish()
        _append_runner_candidate(out, label, "pairpolish", runner, stats, start_time)
        if env_flag("LAWNMOWER_ENABLE_POST_PAIR_FINAL_CD", _pure_move_default()):
            with _temporary_env(
                {
                    "LAWNMOWER_FINAL_CD_PHASES": os.environ.get(
                        "LAWNMOWER_POST_PAIR_FINAL_CD_PHASES",
                        "0.125,0.0625,0.03125,0.015625,0.0078125,0.00390625",
                    ),
                    "LAWNMOWER_FINAL_CD_MAX_ACCEPTS": os.environ.get(
                        "LAWNMOWER_POST_PAIR_FINAL_CD_MAX_ACCEPTS",
                        "768" if _pure_move_default() == "1" else "256",
                    ),
                    "LAWNMOWER_FINAL_GPU_HEAT_MIX_WEIGHT": os.environ.get(
                        "LAWNMOWER_POST_PAIR_FINAL_GPU_HEAT_MIX_WEIGHT",
                        "0.18" if _pure_move_default() == "1" else "0.30",
                    ),
                }
            ):
                runner.final_coordinate_descent()
            _append_runner_candidate(out, label, "postpaircd", runner, stats, start_time)
        runner.sa_polish()
        _append_runner_candidate(out, label, "final", runner, stats, start_time)
        _append_checkpoint_candidates(out, label, runner, stats)
        if _deadline_exceeded(deadline):
            break

    return out


def _append_runner_candidate(
    out: list[tuple[str, torch.Tensor, LawnmowerStats]],
    label: str,
    stage: str,
    runner: "_LawnmowerRun",
    stats: LawnmowerStats,
    start_time: float,
) -> None:
    snap = replace(stats)
    snap.chosen_start = f"{label}:{stage}"
    snap.final_proxy = runner.proxy.current_proxy
    snap.best_proxy = min(
        value for value in [stats.initial_proxy, runner.proxy.current_proxy]
        if value is not None
    )
    snap.cd_moves = runner.cd_moves
    snap.hessian_moves = runner.hessian_moves
    snap.hard_swaps = runner.hard_swaps
    snap.alns_moves = runner.alns_moves
    snap.sa_iters = runner.sa_iters
    snap.elapsed_s = time.time() - start_time
    snap.reason = stage
    out.append(
        (
            f"{label}:{stage}",
            torch.tensor(runner.proxy.pos.copy(), dtype=torch.float32),
            snap,
        )
    )


def _append_checkpoint_candidates(
    out: list[tuple[str, torch.Tensor, LawnmowerStats]],
    label: str,
    runner: "_LawnmowerRun",
    stats: LawnmowerStats,
) -> None:
    for checkpoint in runner.checkpoints:
        snap = replace(stats)
        snap.chosen_start = f"{label}:{checkpoint.label}"
        snap.final_proxy = checkpoint.proxy
        snap.best_proxy = min(
            value for value in [stats.initial_proxy, checkpoint.proxy]
            if value is not None
        )
        snap.cd_moves = checkpoint.cd_moves
        snap.hessian_moves = checkpoint.hessian_moves
        snap.hard_swaps = checkpoint.hard_swaps
        snap.alns_moves = checkpoint.alns_moves
        snap.sa_iters = checkpoint.sa_iters
        snap.elapsed_s = checkpoint.elapsed_s
        snap.reason = "checkpoint"
        out.append(
            (
                f"{label}:{checkpoint.label}",
                torch.tensor(checkpoint.pos.copy(), dtype=torch.float32),
                snap,
            )
        )


class _Context:
    def __init__(self, benchmark: Benchmark, base_np: np.ndarray):
        self.benchmark = benchmark
        self.n_hard = int(benchmark.num_hard_macros)
        self.n_total = int(benchmark.num_macros)
        self.cw = float(benchmark.canvas_width)
        self.ch = float(benchmark.canvas_height)
        self.grid_w = self.cw / max(1, int(benchmark.grid_cols))
        self.grid_h = self.ch / max(1, int(benchmark.grid_rows))
        self.sizes = benchmark.macro_sizes.detach().cpu().numpy().astype(np.float64)
        self.fixed = benchmark.macro_fixed.detach().cpu().numpy().astype(bool)
        self.original = (
            benchmark.macro_positions.detach().cpu().numpy().astype(np.float64)
        )
        self.half_w = self.sizes[:, 0] / 2.0
        self.half_h = self.sizes[:, 1] / 2.0
        self.large_mask = _large_mask(self.sizes, self.fixed, self.n_hard, self.cw, self.ch)
        self.pin_owner, self.pin_offset, self.pin_net, self.port_pos = (
            engine._build_pin_arrays_np(benchmark)
        )
        self.num_nets = len(benchmark.net_pin_nodes)
        self.macro_to_nets = engine._build_macro_to_nets(
            self.pin_owner, self.pin_net, self.n_total
        )
        self.nets_pin_indices = engine._net_pin_index_table(
            self.pin_net, self.num_nets
        )
        self.wl_norm = max((self.cw + self.ch) * max(self.num_nets, 1), engine.EPS)
        self.degree = np.asarray([len(x) for x in self.macro_to_nets], dtype=np.float64)
        self.base_np = self.clamp(base_np)

    def clamp(self, pos: np.ndarray) -> np.ndarray:
        out = np.asarray(pos, dtype=np.float64).copy()
        out[:, 0] = np.clip(
            out[:, 0],
            self.half_w + engine.GAP,
            self.cw - self.half_w - engine.GAP,
        )
        out[:, 1] = np.clip(
            out[:, 1],
            self.half_h + engine.GAP,
            self.ch - self.half_h - engine.GAP,
        )
        out[self.fixed] = self.original[self.fixed]
        return out

    def legalize(self, pos: np.ndarray) -> np.ndarray:
        out = self.clamp(pos)
        out[: self.n_hard] = engine._legalize_large_then_small(
            out[: self.n_hard],
            self.sizes[: self.n_hard],
            self.fixed[: self.n_hard],
            self.large_mask[: self.n_hard],
            self.cw,
            self.ch,
            gap=engine.GAP,
        )
        out[self.fixed] = self.original[self.fixed]
        return self.clamp(out)

    def legalize_with_method(self, pos: np.ndarray, method: str) -> np.ndarray:
        method = str(method or "spiral").strip().lower()
        if method in {"spiral", "default", "robust"}:
            return self.legalize(pos)
        if method in {"nearest", "nearest_scan", "scan"}:
            return self._scan_legalize(pos, mode="nearest")
        if method in {"row", "row_scan", "lawnmower", "lawnmower_row"}:
            return self._scan_legalize(pos, mode="row")
        if method in {"col", "column", "col_scan", "column_scan", "lawnmower_col"}:
            return self._scan_legalize(pos, mode="col")
        return self.legalize(pos)

    def _scan_legalize(self, pos: np.ndarray, *, mode: str) -> np.ndarray:
        """Legalize hard macros by scanning grid slots around each target.

        AlanPMA describes legalization as a searched stage, not just one
        insertion order.  The existing spiral legalizer is displacement-local;
        this scan variant tries row/column lawnmower slots and exact-gates the
        resulting starts, which exposes legalization basins the spiral repair
        can miss after dense analytical starts.
        """

        out = self.clamp(pos)
        if self.n_hard <= 1:
            return out
        hard_pos = out[: self.n_hard].copy()
        hard_sizes = self.sizes[: self.n_hard]
        hard_fixed = self.fixed[: self.n_hard].copy()
        hard_large = self.large_mask[: self.n_hard].copy()

        def place_stage(
            cur: np.ndarray,
            *,
            active_mask: np.ndarray,
            placed_mask: np.ndarray,
        ) -> np.ndarray | None:
            active = np.where(active_mask & ~hard_fixed)[0]
            if active.size == 0:
                return cur.copy()
            staged = cur.copy()
            placed: list[int] = [int(i) for i in np.where(placed_mask)[0]]
            order = engine._legalize_order_indices(
                active,
                cur,
                hard_sizes,
                self.cw,
                self.ch,
            )
            for idx in order:
                idx = int(idx)
                x0 = float(
                    np.clip(
                        cur[idx, 0],
                        self.half_w[idx] + engine.GAP,
                        self.cw - self.half_w[idx] - engine.GAP,
                    )
                )
                y0 = float(
                    np.clip(
                        cur[idx, 1],
                        self.half_h[idx] + engine.GAP,
                        self.ch - self.half_h[idx] - engine.GAP,
                    )
                )
                if not self._scan_overlaps(staged, placed, idx, x0, y0):
                    staged[idx] = (x0, y0)
                    placed.append(idx)
                    continue
                found = False
                for cand_x, cand_y in self._scan_candidate_points(idx, x0, y0, mode):
                    if self._scan_overlaps(staged, placed, idx, cand_x, cand_y):
                        continue
                    staged[idx] = (cand_x, cand_y)
                    placed.append(idx)
                    found = True
                    break
                if not found:
                    return None
            return staged

        if np.any(hard_large & ~hard_fixed):
            placed_mask = hard_fixed.copy()
            legal_large = place_stage(
                hard_pos,
                active_mask=hard_large,
                placed_mask=placed_mask,
            )
            if legal_large is None:
                return self.legalize(pos)
            hard_pos = legal_large

        fixed_for_small = hard_fixed.copy()
        fixed_for_small[hard_large] = True
        legal_all = place_stage(
            hard_pos,
            active_mask=~fixed_for_small,
            placed_mask=fixed_for_small,
        )
        if legal_all is None:
            return self.legalize(pos)
        hard_pos = legal_all

        if engine._has_hard_overlaps(hard_pos, hard_sizes, gap=0.0, use_float32=True):
            return self.legalize(pos)
        out[: self.n_hard] = hard_pos
        out[self.fixed] = self.original[self.fixed]
        return self.clamp(out)

    def _scan_overlaps(
        self,
        pos: np.ndarray,
        placed: list[int],
        idx: int,
        x: float,
        y: float,
    ) -> bool:
        if not placed:
            return False
        js = np.asarray(placed, dtype=np.int64)
        dx = np.abs(float(x) - pos[js, 0])
        dy = np.abs(float(y) - pos[js, 1])
        sep_x = self.half_w[idx] + self.half_w[js] + engine.GAP
        sep_y = self.half_h[idx] + self.half_h[js] + engine.GAP
        return bool(np.any((dx < sep_x) & (dy < sep_y)))

    def _scan_candidate_points(
        self,
        idx: int,
        x0: float,
        y0: float,
        mode: str,
    ) -> Iterable[tuple[float, float]]:
        x_lo = float(self.half_w[idx] + engine.GAP)
        x_hi = float(self.cw - self.half_w[idx] - engine.GAP)
        y_lo = float(self.half_h[idx] + engine.GAP)
        y_hi = float(self.ch - self.half_h[idx] - engine.GAP)
        if x_hi < x_lo or y_hi < y_lo:
            return []
        pitch_scale = max(
            0.25,
            float(os.environ.get("LAWNMOWER_SCAN_PITCH_CELLS", "1.0")),
        )
        xs = _axis_scan_values(
            x_lo,
            x_hi,
            max(engine.EPS, self.grid_w * pitch_scale),
            x0,
        )
        ys = _axis_scan_values(
            y_lo,
            y_hi,
            max(engine.EPS, self.grid_h * pitch_scale),
            y0,
        )
        if mode == "nearest":
            max_points = int(os.environ.get("LAWNMOWER_SCAN_MAX_POINTS", "12000"))
            points: list[tuple[float, float]] = []
            ordered_x = _nearest_axis_order(xs, x0)
            for y in _nearest_axis_order(ys, y0):
                row_xs = ordered_x if len(points) % 2 == 0 else list(reversed(ordered_x))
                for x in row_xs:
                    points.append((float(x), float(y)))
                    if len(points) >= max(1, max_points):
                        return points
            return points
        if mode == "col":
            points: list[tuple[float, float]] = []
            ordered_y = _lawnmower_axis_order(ys, y0)
            for col_i, x in enumerate(_lawnmower_axis_order(xs, x0)):
                col_ys = ordered_y if col_i % 2 == 0 else list(reversed(ordered_y))
                for y in col_ys:
                    points.append((float(x), float(y)))
            return points

        points = []
        ordered_x = _lawnmower_axis_order(xs, x0)
        for row_i, y in enumerate(_lawnmower_axis_order(ys, y0)):
            row_xs = ordered_x if row_i % 2 == 0 else list(reversed(ordered_x))
            for x in row_xs:
                points.append((float(x), float(y)))
        return points

    def score(self, pos: np.ndarray) -> float:
        scorer = _IncrementalProxy(self, self.clamp(pos))
        return scorer.current_proxy


class _IncrementalProxy:
    """PlacementCost-shaped incremental proxy.

    The density term matches the challenge evaluator closely.  Wirelength and
    congestion use the same local primitives as the rest of this submission, so
    their default weights include the empirical calibration already used by the
    fast proxy path.
    """

    def __init__(self, ctx: _Context, pos: np.ndarray):
        self.ctx = ctx
        self.pos = ctx.clamp(pos)
        self.cur_hpwl = engine._all_net_hpwls_vec(
            ctx.pin_owner,
            ctx.pin_offset,
            ctx.pin_net,
            self.pos,
            ctx.port_pos,
            ctx.n_total,
            ctx.num_nets,
        )
        self.den_eval = engine._IncrementalDensityCost(ctx.benchmark, self.pos, ctx.sizes)
        self.cong_eval = engine._IncrementalCongestionCost(
            ctx.benchmark,
            self.pos,
            ctx.sizes,
            ctx.pin_owner,
            ctx.pin_offset,
            ctx.nets_pin_indices,
            ctx.port_pos,
        )
        pure_exact_default = _pure_move_default() == "1"
        self.wl_scale = float(
            os.environ.get(
                "LAWNMOWER_PROXY_WL_SCALE",
                "1.0" if pure_exact_default else "0.84",
            )
        )
        self.density_weight = float(
            os.environ.get("LAWNMOWER_PROXY_DENSITY_WEIGHT", "0.5")
        )
        self.congestion_weight = float(
            os.environ.get(
                "LAWNMOWER_PROXY_CONGESTION_WEIGHT",
                "0.5" if pure_exact_default else "0.68",
            )
        )
        self.current_proxy = self._proxy(
            self.cur_hpwl.sum() / ctx.wl_norm,
            self.den_eval.current_cost,
            self.cong_eval.current_cost,
        )

    def _proxy(self, wl: float, density: float, congestion: float) -> float:
        return float(
            self.wl_scale * wl
            + self.density_weight * density
            + self.congestion_weight * congestion
        )

    def evaluate_move(self, indices: Iterable[int], new_xy: np.ndarray) -> float:
        result = self._move(indices, new_xy, commit=False)
        return result if result is not None else math.inf

    def apply_move(self, indices: Iterable[int], new_xy: np.ndarray) -> float | None:
        return self._move(indices, new_xy, commit=True)

    def _move(
        self,
        indices: Iterable[int],
        new_xy: np.ndarray,
        *,
        commit: bool,
    ) -> float | None:
        ctx = self.ctx
        idx = np.asarray([int(i) for i in indices], dtype=np.int64)
        if idx.size == 0:
            return self.current_proxy
        new_xy = np.asarray(new_xy, dtype=np.float64).reshape((idx.size, 2)).copy()

        for out_i, macro_i in enumerate(idx):
            new_xy[out_i, 0] = np.clip(
                new_xy[out_i, 0],
                ctx.half_w[macro_i] + engine.GAP,
                ctx.cw - ctx.half_w[macro_i] - engine.GAP,
            )
            new_xy[out_i, 1] = np.clip(
                new_xy[out_i, 1],
                ctx.half_h[macro_i] + engine.GAP,
                ctx.ch - ctx.half_h[macro_i] - engine.GAP,
            )
            if ctx.fixed[macro_i]:
                new_xy[out_i] = ctx.original[macro_i]

        old_xy = self.pos[idx].copy()
        self.pos[idx] = new_xy
        if not self._hard_legal_after(idx):
            self.pos[idx] = old_xy
            return None

        affected = sorted(
            {
                int(net_i)
                for macro_i in idx
                for net_i in ctx.macro_to_nets[int(macro_i)]
            }
        )
        moved_hard = [int(i) for i in idx if int(i) < ctx.n_hard]

        if idx.size == 1:
            only = int(idx[0])
            new_den, den_token = self.den_eval.begin_single_update(
                only, float(new_xy[0, 0]), float(new_xy[0, 1])
            )
            new_cong, cong_token = self.cong_eval.begin_single_update(
                only, affected
            )
        else:
            new_den, den_token = self.den_eval.begin_update(idx, new_xy)
            new_cong, cong_token = self.cong_eval.begin_update(moved_hard, affected)

        old_wl = 0.0
        new_wl = 0.0
        wl_updates: list[tuple[int, float]] = []
        for net_i in affected:
            hpwl = engine._net_hpwl_world(
                ctx.pin_owner,
                ctx.pin_offset,
                ctx.nets_pin_indices[net_i],
                self.pos,
                ctx.port_pos,
                ctx.n_total,
            )
            old_wl += float(self.cur_hpwl[net_i])
            new_wl += hpwl
            wl_updates.append((net_i, hpwl))

        wl_cost = (self.cur_hpwl.sum() - old_wl + new_wl) / ctx.wl_norm
        candidate_proxy = self._proxy(wl_cost, new_den, new_cong)

        if commit:
            for net_i, hpwl in wl_updates:
                self.cur_hpwl[net_i] = hpwl
            if idx.size == 1:
                self.den_eval.accept_single(
                    den_token, int(idx[0]), float(new_xy[0, 0]), float(new_xy[0, 1])
                )
            else:
                self.den_eval.accept(den_token, idx, new_xy)
            self.cong_eval.accept(cong_token)
            self.current_proxy = candidate_proxy
        else:
            self.den_eval.reject(den_token)
            self.cong_eval.reject(cong_token)
            self.pos[idx] = old_xy

        return candidate_proxy

    def _hard_legal_after(self, moved: np.ndarray) -> bool:
        if not np.any(moved < self.ctx.n_hard):
            return True
        return not engine._has_hard_overlaps(
            self.pos[: self.ctx.n_hard],
            self.ctx.sizes[: self.ctx.n_hard],
            gap=0.0,
            use_float32=True,
        )


class _LawnmowerRun:
    def __init__(
        self,
        ctx: _Context,
        start_np: np.ndarray,
        *,
        seed: int,
        deadline: float | None = None,
        start_time: float | None = None,
    ):
        self.ctx = ctx
        self.seed = int(seed)
        self.deadline = deadline
        self.start_time = time.time() if start_time is None else float(start_time)
        self.proxy = _IncrementalProxy(ctx, start_np)
        self.cd_moves = 0
        self.hessian_moves = 0
        self.hard_swaps = 0
        self.alns_moves = 0
        self.sa_iters = 0
        self.checkpoint_every = int(os.environ.get("LAWNMOWER_CHECKPOINT_EVERY", "0"))
        self.max_checkpoints = int(os.environ.get("LAWNMOWER_MAX_CHECKPOINTS", "128"))
        self.checkpoints: list[_RunnerCheckpoint] = []
        self._last_checkpoint_move = 0

    def _accepted_count(self) -> int:
        return self.cd_moves + self.hessian_moves + self.hard_swaps + self.alns_moves

    def _maybe_checkpoint(self, stage: str) -> None:
        if self.checkpoint_every <= 0:
            return
        if len(self.checkpoints) >= max(0, self.max_checkpoints):
            return
        accepted = self._accepted_count()
        if accepted <= 0:
            return
        if accepted - self._last_checkpoint_move < max(1, self.checkpoint_every):
            return
        self._last_checkpoint_move = accepted
        self._record_checkpoint(f"{stage}_m{accepted}")

    def _record_checkpoint(self, label: str) -> None:
        if len(self.checkpoints) >= max(0, self.max_checkpoints):
            return
        self.checkpoints.append(
            _RunnerCheckpoint(
                label=label,
                pos=self.proxy.pos.copy(),
                proxy=float(self.proxy.current_proxy),
                cd_moves=self.cd_moves,
                hessian_moves=self.hessian_moves,
                hard_swaps=self.hard_swaps,
                alns_moves=self.alns_moves,
                sa_iters=self.sa_iters,
                elapsed_s=time.time() - self.start_time,
            )
        )

    def _append_archive_checkpoint(self, checkpoint: _RunnerCheckpoint) -> bool:
        limit = max(0, self.max_checkpoints)
        if limit <= 0:
            return False
        if len(self.checkpoints) < limit:
            self.checkpoints.append(checkpoint)
            return True
        if not env_flag("LAWNMOWER_ARCHIVE_REPLACE_CHECKPOINTS", _pure_move_default()):
            return False

        def proxy_key(item: _RunnerCheckpoint) -> float:
            proxy = float(item.proxy)
            return proxy if math.isfinite(proxy) else float("inf")

        if env_flag("LAWNMOWER_ARCHIVE_FAMILY_RESERVE", _pure_move_default()):
            family = _archive_family(checkpoint.label)
            if family and not any(_archive_family(item.label) == family for item in self.checkpoints):
                candidates = [
                    idx
                    for idx, item in enumerate(self.checkpoints)
                    if not _archive_family(item.label)
                ]
                if not candidates:
                    candidates = list(range(len(self.checkpoints)))
                replace_i = max(candidates, key=lambda i: proxy_key(self.checkpoints[i]))
                self.checkpoints[replace_i] = checkpoint
                return True

        worst_i = max(range(len(self.checkpoints)), key=lambda i: proxy_key(self.checkpoints[i]))
        if proxy_key(self.checkpoints[worst_i]) <= proxy_key(checkpoint):
            return False
        self.checkpoints[worst_i] = checkpoint
        return True

    def coordinate_descent(self) -> None:
        if not env_flag("LAWNMOWER_ENABLE_CD", "1"):
            return
        ctx = self.ctx
        steps = _parse_float_list(
            os.environ.get("LAWNMOWER_CD_STEPS", "16,8,4,2,1,0.5,0.25,0.125")
        )
        rounds = int(os.environ.get("LAWNMOWER_CD_ROUNDS", "1"))
        max_sweeps = int(os.environ.get("LAWNMOWER_CD_MAX_SWEEPS_PER_STEP", "8"))
        max_accepts = int(os.environ.get("LAWNMOWER_CD_MAX_ACCEPTS", "1000000"))
        move_hard = env_flag("LAWNMOWER_CD_MOVE_HARD", _pure_move_default())
        indices = _ranked_indices(ctx, include_hard=move_hard)
        max_macros = int(os.environ.get("LAWNMOWER_CD_MAX_MACROS", "1000000"))
        indices = indices[: max(1, max_macros)]
        directions = _directions(include_diagonal=env_flag("LAWNMOWER_CD_DIAGONAL", "1"))
        gpu_screen = env_flag(
            "LAWNMOWER_ENABLE_GPU_HPWL_SCREEN",
            _pure_move_default(),
        )
        gpu_only = env_flag("LAWNMOWER_CD_GPU_ONLY", "0")
        pure_gpu_default = _pure_move_default() == "1"
        gpu_topk = int(
            os.environ.get(
                "LAWNMOWER_GPU_HPWL_TOPK_PER_STEP",
                "2048" if pure_gpu_default else "512",
            )
        )
        gpu_evals = int(
            os.environ.get(
                "LAWNMOWER_GPU_HPWL_FULL_EVALS",
                "1024" if pure_gpu_default else "256",
            )
        )
        cd_archive_total = max(
            0,
            int(
                os.environ.get(
                    "LAWNMOWER_CD_ARCHIVE_CHECKPOINTS",
                    "64" if pure_gpu_default else "0",
                )
            ),
        )
        cd_archive_per_screen = max(
            0,
            int(
                os.environ.get(
                    "LAWNMOWER_CD_ARCHIVE_PER_SCREEN",
                    "8" if pure_gpu_default else "0",
                )
            ),
        )
        cd_archive_pool = max(
            cd_archive_per_screen,
            int(
                os.environ.get(
                    "LAWNMOWER_CD_ARCHIVE_POOL_PER_SCREEN",
                    "64" if pure_gpu_default else str(cd_archive_per_screen),
                )
            ),
        )

        accepts = 0
        for _round in range(max(1, rounds)):
            for step in steps:
                improved_in_step = True
                sweeps = 0
                while improved_in_step and sweeps < max(1, max_sweeps):
                    if _deadline_exceeded(self.deadline):
                        return
                    sweeps += 1
                    improved_in_step = False
                    if gpu_screen:
                        screened = _gpu_hpwl_screen_moves(
                            ctx,
                            self.proxy.pos,
                            indices,
                            step,
                            directions,
                            current_hpwl_sum=float(self.proxy.cur_hpwl.sum()),
                            max_candidates=gpu_topk,
                            proxy=self.proxy,
                            deadline=self.deadline,
                        )
                        if cd_archive_total > 0 and cd_archive_per_screen > 0:
                            self._record_cd_archive(
                                screened[: max(1, cd_archive_pool)],
                                step=step,
                                max_items=cd_archive_per_screen,
                                max_total=cd_archive_total,
                            )
                        screened_accepts = 0
                        for _wl_score, idx, new_xy in screened[: max(1, gpu_evals)]:
                            if _deadline_exceeded(self.deadline):
                                return
                            score = self.proxy.evaluate_move([idx], new_xy)
                            if score < self.proxy.current_proxy - 1.0e-12:
                                committed = self.proxy.apply_move([idx], new_xy)
                                if committed is not None:
                                    accepts += 1
                                    screened_accepts += 1
                                    self.cd_moves += 1
                                    improved_in_step = True
                                    self._maybe_checkpoint(f"cd_gpu_s{step:g}")
                                    if accepts >= max_accepts:
                                        return
                        if screened_accepts > 0:
                            continue
                        if gpu_only:
                            continue
                    for idx in indices:
                        if _deadline_exceeded(self.deadline):
                            return
                        best_score = self.proxy.current_proxy
                        best_xy = None
                        for dx, dy in directions:
                            new_xy = self.proxy.pos[idx].copy()
                            new_xy[0] += dx * step * ctx.grid_w
                            new_xy[1] += dy * step * ctx.grid_h
                            score = self.proxy.evaluate_move([idx], new_xy)
                            if score < best_score - 1.0e-12:
                                best_score = score
                                best_xy = new_xy
                        if best_xy is not None:
                            committed = self.proxy.apply_move([idx], best_xy)
                            if committed is not None:
                                accepts += 1
                                self.cd_moves += 1
                                improved_in_step = True
                                self._maybe_checkpoint(f"cd_s{step:g}")
                                if accepts >= max_accepts:
                                    return

    def final_coordinate_descent(self) -> None:
        if not env_flag("LAWNMOWER_ENABLE_FINAL_CD", _pure_move_default()):
            return
        explicit_steps = os.environ.get("LAWNMOWER_FINAL_CD_STEPS")
        phase_raw = os.environ.get("LAWNMOWER_FINAL_CD_PHASES", "").strip()
        if phase_raw and explicit_steps is None:
            phase_steps = [part.strip() for part in phase_raw.split("|") if part.strip()]
        elif explicit_steps is not None:
            passes = max(1, int(os.environ.get("LAWNMOWER_FINAL_CD_PASSES", "1")))
            phase_steps = [explicit_steps] * passes
        elif _pure_move_default() == "1":
            phase_steps = [
                "2,1,0.5,0.25,0.125,0.0625",
                "2,1,0.5,0.25,0.125,0.0625",
                "1,0.5,0.25,0.125,0.0625,0.03125",
                "0.5,0.25,0.125,0.0625,0.03125,0.015625",
                "0.25,0.125,0.0625,0.03125,0.015625,0.0078125",
            ]
            if "LAWNMOWER_FINAL_CD_PASSES" in os.environ:
                phase_steps = phase_steps[
                    : max(1, min(len(phase_steps), int(os.environ["LAWNMOWER_FINAL_CD_PASSES"])))
                ]
        else:
            passes = max(1, int(os.environ.get("LAWNMOWER_FINAL_CD_PASSES", "1")))
            default_steps = os.environ.get("LAWNMOWER_CD_STEPS", "2,1,0.5,0.25")
            phase_steps = [default_steps] * passes
        if not phase_steps:
            return
        overrides = {
            "LAWNMOWER_CD_MAX_SWEEPS_PER_STEP": os.environ.get(
                "LAWNMOWER_FINAL_CD_MAX_SWEEPS_PER_STEP",
                "6" if _pure_move_default() == "1" else os.environ.get("LAWNMOWER_CD_MAX_SWEEPS_PER_STEP", "2"),
            ),
            "LAWNMOWER_CD_MAX_ACCEPTS": os.environ.get(
                "LAWNMOWER_FINAL_CD_MAX_ACCEPTS",
                "1536" if _pure_move_default() == "1" else os.environ.get("LAWNMOWER_CD_MAX_ACCEPTS", "256"),
            ),
            "LAWNMOWER_GPU_HPWL_TOPK_PER_STEP": os.environ.get(
                "LAWNMOWER_FINAL_GPU_HPWL_TOPK_PER_STEP",
                os.environ.get(
                    "LAWNMOWER_GPU_HPWL_TOPK_PER_STEP",
                    "6144" if _pure_move_default() == "1" else "512",
                ),
            ),
            "LAWNMOWER_GPU_HPWL_FULL_EVALS": os.environ.get(
                "LAWNMOWER_FINAL_GPU_HPWL_FULL_EVALS",
                os.environ.get(
                    "LAWNMOWER_GPU_HPWL_FULL_EVALS",
                    "3072" if _pure_move_default() == "1" else "256",
                ),
            ),
            "LAWNMOWER_GPU_HPWL_HEAT_MIX": os.environ.get(
                "LAWNMOWER_FINAL_GPU_HPWL_HEAT_MIX",
                "1" if _pure_move_default() == "1" else os.environ.get("LAWNMOWER_GPU_HPWL_HEAT_MIX", "0"),
            ),
            "LAWNMOWER_GPU_HEAT_MIX_WEIGHT": os.environ.get(
                "LAWNMOWER_FINAL_GPU_HEAT_MIX_WEIGHT",
                "0.26" if _pure_move_default() == "1" else os.environ.get("LAWNMOWER_GPU_HEAT_MIX_WEIGHT", "0.35"),
            ),
        }
        for steps in phase_steps:
            if _deadline_exceeded(self.deadline):
                return
            before = self.cd_moves
            phase_overrides = dict(overrides)
            phase_overrides["LAWNMOWER_CD_STEPS"] = steps
            with _temporary_env(phase_overrides):
                self.coordinate_descent()
                if self.cd_moves == before:
                    return

    def _record_cd_archive(
        self,
        records: list[tuple[float, int, np.ndarray]],
        *,
        step: float,
        max_items: int,
        max_total: int,
    ) -> None:
        if max_items <= 0 or max_total <= 0 or not records:
            return
        existing_cd = sum(
            1 for checkpoint in self.checkpoints
            if _archive_family(checkpoint.label) == "cd"
        )
        remaining = max(0, int(max_total) - existing_cd)
        if remaining <= 0:
            return
        seen = {_slot_key_all_np(checkpoint.pos) for checkpoint in self.checkpoints}
        emitted = 0
        for rank, (score, idx, new_xy) in enumerate(records):
            if emitted >= min(max_items, remaining):
                return
            idx = int(idx)
            pos = self.proxy.pos.copy()
            pos[idx] = np.asarray(new_xy, dtype=np.float64).reshape(2)
            pos = self.ctx.clamp(pos)
            if idx < self.ctx.n_hard and engine._has_hard_overlaps(
                pos[: self.ctx.n_hard],
                self.ctx.sizes[: self.ctx.n_hard],
                gap=0.0,
                use_float32=True,
            ):
                continue
            key = _slot_key_all_np(pos)
            if key in seen:
                continue
            seen.add(key)
            checkpoint = _RunnerCheckpoint(
                label=f"cd_r{existing_cd + emitted}_s{step:g}_m{idx}_k{rank}",
                pos=pos.copy(),
                proxy=float(score),
                cd_moves=self.cd_moves,
                hessian_moves=self.hessian_moves,
                hard_swaps=self.hard_swaps,
                alns_moves=self.alns_moves,
                sa_iters=self.sa_iters,
                elapsed_s=time.time() - self.start_time,
            )
            if not self._append_archive_checkpoint(checkpoint):
                return
            emitted += 1

    def final_pair_polish(self) -> None:
        """Late connected-pair screen for the Lawnmower final polish.

        The near-target `ibm02` basin improves through soft-macro swaps and
        pair translations after heat-mix CD.  This stage brings that move
        family into the pure pipeline: screen connected pairs with the full
        incremental proxy, archive the best predicted layouts for exact gating,
        and commit a small number of proxy-improving moves.
        """

        if not env_flag("LAWNMOWER_ENABLE_PAIR_POLISH", _pure_move_default()):
            return
        ctx = self.ctx
        if ctx.n_total < 2:
            return
        include_hard = env_flag("LAWNMOWER_PAIR_POLISH_HARD", "0")
        max_pairs = max(1, int(os.environ.get("LAWNMOWER_PAIR_POLISH_MAX_PAIRS", "4096")))
        top_k = max(2, int(os.environ.get("LAWNMOWER_PAIR_POLISH_TOP_K", "128")))
        shortlist = max(1, int(os.environ.get("LAWNMOWER_PAIR_POLISH_SHORTLIST", "384")))
        per_pair = max(1, int(os.environ.get("LAWNMOWER_PAIR_POLISH_PER_PAIR", "1")))
        max_accepts = max(0, int(os.environ.get("LAWNMOWER_PAIR_POLISH_MAX_ACCEPTS", "8")))
        archive_size = max(0, int(os.environ.get("LAWNMOWER_PAIR_POLISH_ARCHIVE_CHECKPOINTS", "96")))
        screen_proxy = os.environ.get(
            "LAWNMOWER_PAIR_POLISH_SCREEN_PROXY",
            "gpu_full" if _pure_move_default() == "1" else "full",
        ).strip().lower()
        default_modes = "opposite,same,swap,one" if _pure_move_default() == "1" else "opposite,same,swap"
        modes = _parse_pair_modes(os.environ.get("LAWNMOWER_PAIR_POLISH_MODES", default_modes))
        steps = _parse_float_list(
            os.environ.get(
                "LAWNMOWER_PAIR_POLISH_STEPS",
                (
                    "1,0.75,0.5,0.375,0.25,0.125,0.0625,0.03125,0.015625"
                    if _pure_move_default() == "1"
                    else "0.5,0.25,0.125,0.0625,0.03125,0.015625"
                ),
            )
        )
        dirs = _directions(include_diagonal=env_flag("LAWNMOWER_PAIR_POLISH_DIAGONAL", "1"))
        indices = _pair_polish_ranked_indices(ctx, self.proxy, include_hard=include_hard)
        pairs = _connected_pairs(ctx, indices, max_pairs=max_pairs, top_k=top_k)
        if not pairs:
            return

        base_pos = self.proxy.pos
        base_proxy = float(self.proxy.current_proxy)
        rows: list[tuple[float, str, int, int, np.ndarray]] = []
        seen: set[tuple[int, int, tuple[int, ...]]] = set()

        def add_row(label: str, i: int, j: int, new_xy: np.ndarray) -> None:
            if screen_proxy in {"hpwl", "gpu_full"}:
                scored = _pair_hpwl_screen_score(ctx, base_pos, self.proxy.cur_hpwl, i, j, new_xy)
                if scored is None:
                    return
                score, trial = scored
            else:
                score = self.proxy.evaluate_move([i, j], new_xy)
                if not math.isfinite(score):
                    return
                trial_xy = np.asarray(new_xy, dtype=np.float64).reshape((2, 2)).copy()
                trial = base_pos.copy()
                trial[[i, j]] = trial_xy
                trial = ctx.clamp(trial)
            key = (min(i, j), max(i, j), _pair_slot_key_np(trial, i, j))
            if key in seen:
                return
            seen.add(key)
            rows.append((float(score), label, int(i), int(j), trial[[i, j]].copy()))

        for pair_rank, (i, j) in enumerate(pairs):
            if _deadline_exceeded(self.deadline):
                return
            pair_rows_before = len(rows)
            if "swap" in modes:
                add_row(f"swap_{i}_{j}", i, j, base_pos[[j, i]].copy())
            for step in steps:
                if _deadline_exceeded(self.deadline):
                    return
                for dx, dy in dirs:
                    if _deadline_exceeded(self.deadline):
                        return
                    delta = np.asarray(
                        [float(dx) * float(step) * ctx.grid_w, float(dy) * float(step) * ctx.grid_h],
                        dtype=np.float64,
                    )
                    if "same" in modes:
                        new_xy = base_pos[[i, j]].copy()
                        new_xy[0] += delta
                        new_xy[1] += delta
                        add_row(f"same_{i}_{j}_{step:g}_{dx}_{dy}", i, j, new_xy)
                    if "opposite" in modes:
                        new_xy = base_pos[[i, j]].copy()
                        new_xy[0] += delta
                        new_xy[1] -= delta
                        add_row(f"opposite_{i}_{j}_{step:g}_{dx}_{dy}", i, j, new_xy)
                    if "onei" in modes:
                        new_xy = base_pos[[i, j]].copy()
                        new_xy[0] += delta
                        add_row(f"onei_{i}_{j}_{step:g}_{dx}_{dy}", i, j, new_xy)
                    if "onej" in modes:
                        new_xy = base_pos[[i, j]].copy()
                        new_xy[1] += delta
                        add_row(f"onej_{i}_{j}_{step:g}_{dx}_{dy}", i, j, new_xy)
            keep_per_pair = per_pair
            if screen_proxy == "gpu_full":
                keep_per_pair = max(
                    keep_per_pair,
                    int(os.environ.get("LAWNMOWER_PAIR_POLISH_GPU_KEEP_PER_PAIR", "4")),
                )
            if len(rows) - pair_rows_before > keep_per_pair:
                rows[pair_rows_before:] = sorted(
                    rows[pair_rows_before:],
                    key=lambda row: (row[0], row[1]),
                )[:keep_per_pair]
            prune_factor = 16 if screen_proxy == "gpu_full" else 4
            if pair_rank % 128 == 127 and len(rows) > shortlist * prune_factor:
                rows.sort(key=lambda row: (row[0], row[1]))
                del rows[shortlist * prune_factor :]

        rows.sort(key=lambda row: (row[0], row[1]))
        if screen_proxy == "gpu_full":
            reranked = _gpu_full_pair_rank(
                ctx,
                base_pos,
                rows,
                self.proxy,
                limit=shortlist,
            )
            if reranked:
                rows = reranked
            else:
                rows = rows[:shortlist]
        else:
            rows = rows[:shortlist]
        if not rows:
            return
        self._record_pair_archive(rows, max_items=archive_size)
        if not env_flag(
            "LAWNMOWER_PAIR_POLISH_COMMIT",
            "0" if _pure_move_default() == "1" else "1",
        ):
            return

        accepted = 0
        for _score, _label, i, j, new_xy in rows:
            if _deadline_exceeded(self.deadline):
                return
            score = self.proxy.evaluate_move([i, j], new_xy)
            if score >= self.proxy.current_proxy - 1.0e-12:
                continue
            committed = self.proxy.apply_move([i, j], new_xy)
            if committed is None:
                continue
            accepted += 1
            self.hessian_moves += 1
            self._maybe_checkpoint("pair")
            if committed < base_proxy - 1.0e-12 and accepted >= max_accepts:
                return

    def _record_pair_archive(
        self,
        records: list[tuple[float, str, int, int, np.ndarray]],
        *,
        max_items: int,
    ) -> None:
        if max_items <= 0:
            return
        seen = {_slot_key_all_np(checkpoint.pos) for checkpoint in self.checkpoints}
        for rank, (score, label, i, j, new_xy) in enumerate(records[:max_items]):
            pos = self.proxy.pos.copy()
            pos[[i, j]] = np.asarray(new_xy, dtype=np.float64).reshape((2, 2))
            pos = self.ctx.clamp(pos)
            key = _slot_key_all_np(pos)
            if key in seen:
                continue
            seen.add(key)
            checkpoint = _RunnerCheckpoint(
                label=f"pair_r{rank}_{label}",
                pos=pos.copy(),
                proxy=float(score),
                cd_moves=self.cd_moves,
                hessian_moves=self.hessian_moves,
                hard_swaps=self.hard_swaps,
                alns_moves=self.alns_moves,
                sa_iters=self.sa_iters,
                elapsed_s=time.time() - self.start_time,
            )
            if not self._append_archive_checkpoint(checkpoint):
                return

    def hessian_escape(self) -> None:
        if not env_flag("LAWNMOWER_ENABLE_HESSIAN", "1"):
            return
        ctx = self.ctx
        max_pairs = int(os.environ.get("LAWNMOWER_HESSIAN_PAIRS", "256"))
        max_accepts = int(os.environ.get("LAWNMOWER_HESSIAN_MAX_ACCEPTS", "16"))
        step = float(os.environ.get("LAWNMOWER_HESSIAN_STEP", "1.0"))
        archive_size = max(
            0,
            int(os.environ.get("LAWNMOWER_HESSIAN_ARCHIVE_CHECKPOINTS", "64")),
        )
        archive_pool = max(archive_size, archive_size * 8)
        indices = _ranked_indices(
            ctx,
            include_hard=env_flag("LAWNMOWER_HESSIAN_HARD", _pure_move_default()),
        )
        pairs = _connected_pairs(ctx, indices, max_pairs=max_pairs)
        directions = ((1, 0), (-1, 0), (0, 1), (0, -1))
        accepts = 0
        records: list[tuple[float, str, np.ndarray]] = []

        def add_record(score: float, label: str, i: int, j: int, new_xy: np.ndarray) -> None:
            if archive_size <= 0 or not math.isfinite(score):
                return
            pos = self.proxy.pos.copy()
            pos[[int(i), int(j)]] = np.asarray(new_xy, dtype=np.float64).reshape((2, 2))
            pos = ctx.clamp(pos)
            if engine._has_hard_overlaps(
                pos[: ctx.n_hard],
                ctx.sizes[: ctx.n_hard],
                gap=0.0,
                use_float32=True,
            ):
                return
            records.append((float(score), label, pos.copy()))
            if len(records) > archive_pool:
                records.sort(key=lambda item: (item[0], item[1]))
                del records[archive_pool:]

        for i, j in pairs:
            if _deadline_exceeded(self.deadline):
                self._record_hessian_archive(records, max_items=archive_size)
                return
            base = self.proxy.current_proxy
            best_score = base
            best_xy = None
            for dx, dy in directions:
                # Two-macro finite-difference escape: try the negative
                # cross-curvature directions, both in-phase and out-of-phase.
                for sign in (-1.0, 1.0):
                    new_xy = self.proxy.pos[[i, j]].copy()
                    new_xy[0, 0] += dx * step * ctx.grid_w
                    new_xy[0, 1] += dy * step * ctx.grid_h
                    new_xy[1, 0] += sign * -dx * step * ctx.grid_w
                    new_xy[1, 1] += sign * -dy * step * ctx.grid_h
                    score = self.proxy.evaluate_move([i, j], new_xy)
                    add_record(score, f"h{i}_{j}_{dx}_{dy}_{sign:g}", i, j, new_xy)
                    if score < best_score - 1.0e-12:
                        best_score = score
                        best_xy = new_xy
            if best_xy is not None:
                committed = self.proxy.apply_move([i, j], best_xy)
                if committed is not None and committed < base - 1.0e-12:
                    accepts += 1
                    self.hessian_moves += 1
                    self._maybe_checkpoint("hessian")
                    if accepts >= max_accepts:
                        self._record_hessian_archive(records, max_items=archive_size)
                        return
        self._record_hessian_archive(records, max_items=archive_size)

    def _record_hessian_archive(
        self,
        records: list[tuple[float, str, np.ndarray]],
        *,
        max_items: int,
    ) -> None:
        if max_items <= 0 or not records:
            return
        seen = {_slot_key_all_np(checkpoint.pos) for checkpoint in self.checkpoints}
        for rank, (score, label, pos) in enumerate(
            sorted(records, key=lambda item: (item[0], item[1]))[:max_items]
        ):
            key = _slot_key_all_np(pos)
            if key in seen:
                continue
            seen.add(key)
            checkpoint = _RunnerCheckpoint(
                label=f"hessian_r{rank}_{label}",
                pos=pos.copy(),
                proxy=float(score),
                cd_moves=self.cd_moves,
                hessian_moves=self.hessian_moves,
                hard_swaps=self.hard_swaps,
                alns_moves=self.alns_moves,
                sa_iters=self.sa_iters,
                elapsed_s=time.time() - self.start_time,
            )
            if not self._append_archive_checkpoint(checkpoint):
                return

    def hard_swap(self) -> None:
        if not env_flag("LAWNMOWER_ENABLE_HARD_SWAP", "1"):
            return
        ctx = self.ctx
        movable = [i for i in range(ctx.n_hard) if not ctx.fixed[i]]
        if len(movable) < 2:
            return
        limit = int(os.environ.get("LAWNMOWER_HARD_SWAP_TOP_K", "96"))
        area_ratio = float(os.environ.get("LAWNMOWER_HARD_SWAP_AREA_RATIO", "3.0"))
        ranked = sorted(movable, key=lambda i: (-ctx.degree[i], -ctx.sizes[i].prod()))
        ranked = ranked[: max(2, limit)]
        max_pairs = int(os.environ.get("LAWNMOWER_HARD_SWAP_PAIRS", "30000"))
        archive_size = max(
            0,
            int(os.environ.get("LAWNMOWER_HARD_SWAP_ARCHIVE_CHECKPOINTS", "64")),
        )
        rows: list[tuple[float, str, np.ndarray, int]] = []
        pairs_seen = 0
        for a, i in enumerate(ranked):
            if _deadline_exceeded(self.deadline):
                self._record_hard_swap_archive(rows, max_items=archive_size)
                return
            area_i = max(float(ctx.sizes[i].prod()), engine.EPS)
            for j in ranked[a + 1 :]:
                if _deadline_exceeded(self.deadline):
                    self._record_hard_swap_archive(rows, max_items=archive_size)
                    return
                area_j = max(float(ctx.sizes[j].prod()), engine.EPS)
                if max(area_i, area_j) / min(area_i, area_j) > area_ratio:
                    continue
                pairs_seen += 1
                if pairs_seen > max_pairs:
                    self._record_hard_swap_archive(rows, max_items=archive_size)
                    return
                new_xy = self.proxy.pos[[j, i]].copy()
                score = self.proxy.evaluate_move([i, j], new_xy)
                if math.isfinite(score):
                    pos = self.proxy.pos.copy()
                    pos[[i, j]] = new_xy
                    rows.append((float(score), f"h{i}_{j}", pos, int(self.hard_swaps)))
                if score < self.proxy.current_proxy - 1.0e-12:
                    committed = self.proxy.apply_move([i, j], new_xy)
                    if committed is not None:
                        self.hard_swaps += 1
                        self._maybe_checkpoint("swap")
        self._record_hard_swap_archive(rows, max_items=archive_size)

    def _record_hard_swap_archive(
        self,
        records: list[tuple[float, str, np.ndarray, int]],
        *,
        max_items: int,
    ) -> None:
        if max_items <= 0 or not records:
            return
        seen = {_slot_key_np(checkpoint.pos, self.ctx.n_hard) for checkpoint in self.checkpoints}
        for rank, (score, label, pos, hard_swaps) in enumerate(
            sorted(records, key=lambda item: (item[0], item[1]))[:max_items]
        ):
            pos = self.ctx.clamp(pos)
            key = _slot_key_np(pos, self.ctx.n_hard)
            if key in seen:
                continue
            if engine._has_hard_overlaps(
                pos[: self.ctx.n_hard],
                self.ctx.sizes[: self.ctx.n_hard],
                gap=0.0,
                use_float32=True,
            ):
                continue
            seen.add(key)
            checkpoint = _RunnerCheckpoint(
                label=f"swap_r{rank}_{label}",
                pos=pos.copy(),
                proxy=float(score),
                cd_moves=self.cd_moves,
                hessian_moves=self.hessian_moves,
                hard_swaps=int(hard_swaps),
                alns_moves=self.alns_moves,
                sa_iters=self.sa_iters,
                elapsed_s=time.time() - self.start_time,
            )
            if not self._append_archive_checkpoint(checkpoint):
                return

    def chain_swap_escape(self) -> None:
        if not env_flag("LAWNMOWER_ENABLE_CHAIN_SWAP", _pure_move_default()):
            return
        ctx = self.ctx
        movable = [i for i in range(ctx.n_hard) if not ctx.fixed[i]]
        if len(movable) < 2:
            return

        default_iters = "20000" if _pure_move_default() == "1" else "0"
        iters = int(os.environ.get("LAWNMOWER_CHAIN_SWAP_ITERS", default_iters))
        if iters <= 0:
            return
        hot_k = int(os.environ.get("LAWNMOWER_CHAIN_HOT_K", "160"))
        cool_k = int(os.environ.get("LAWNMOWER_CHAIN_COOL_K", "192"))
        cycle_prob = float(os.environ.get("LAWNMOWER_CHAIN_CYCLE_PROB", "0.30"))
        random_pair_prob = float(os.environ.get("LAWNMOWER_CHAIN_RANDOM_PAIR_PROB", "0.20"))
        size_ratio = max(1.0, float(os.environ.get("LAWNMOWER_CHAIN_SIZE_RATIO", "3.5")))
        temp_start = max(0.0, float(os.environ.get("LAWNMOWER_CHAIN_TEMP_START", "0.006")))
        temp_end = max(0.0, float(os.environ.get("LAWNMOWER_CHAIN_TEMP_END", "0.00002")))
        archive_every = int(os.environ.get("LAWNMOWER_CHAIN_CHECKPOINT_EVERY", "256"))
        archive_size = int(os.environ.get("LAWNMOWER_CHAIN_ARCHIVE_SIZE", "32"))

        area = ctx.sizes[: ctx.n_hard, 0] * ctx.sizes[: ctx.n_hard, 1]
        heat = _route_density_heat(self.proxy)
        macro_heat = np.asarray(
            [
                _macro_heat_at_grid(
                    heat,
                    self.proxy.pos[idx],
                    ctx.sizes[idx],
                    ctx.grid_w,
                    ctx.grid_h,
                )
                for idx in range(ctx.n_hard)
            ],
            dtype=np.float64,
        )
        degree_norm = ctx.degree[: ctx.n_hard] / max(
            float(ctx.degree[: ctx.n_hard].max(initial=0.0)),
            engine.EPS,
        )
        impact = macro_heat * (1.0 + degree_norm) * np.sqrt(np.maximum(area, 1.0))
        movable_mask = np.asarray(
            [idx in movable for idx in range(ctx.n_hard)],
            dtype=bool,
        )
        hot = [
            int(idx)
            for idx in np.argsort(-impact, kind="mergesort").tolist()
            if bool(movable_mask[int(idx)])
        ][: max(2, min(len(movable), hot_k))]
        cool = [
            int(idx)
            for idx in np.argsort(macro_heat, kind="mergesort").tolist()
            if bool(movable_mask[int(idx)])
        ][: max(2, min(len(movable), cool_k))]
        if len(hot) < 2 or len(cool) < 2:
            return
        rng = np.random.default_rng(int(self.seed) + 94001 + self.hard_swaps)
        best_score = float(self.proxy.current_proxy)
        best_pos = self.proxy.pos.copy()
        accepted = 0
        archive: list[tuple[float, int, np.ndarray]] = [
            (best_score, 0, best_pos.copy())
        ]
        archive_keys: set[tuple[int, ...]] = {_slot_key_np(best_pos, ctx.n_hard)}

        def size_compatible(indices: list[int]) -> bool:
            for a_i, a in enumerate(indices):
                for b in indices[a_i + 1:]:
                    ar = float(area[a] / max(area[b], engine.EPS))
                    wr = float(ctx.sizes[a, 0] / max(ctx.sizes[b, 0], engine.EPS))
                    hr = float(ctx.sizes[a, 1] / max(ctx.sizes[b, 1], engine.EPS))
                    if (
                        ar > size_ratio or ar < 1.0 / size_ratio
                        or wr > size_ratio or wr < 1.0 / size_ratio
                        or hr > size_ratio or hr < 1.0 / size_ratio
                    ):
                        return False
            return True

        def pick_pair() -> list[int] | None:
            for _try in range(80):
                if rng.random() < random_pair_prob:
                    i = int(rng.choice(movable))
                    j = int(rng.choice(movable))
                else:
                    i = int(rng.choice(hot))
                    j = int(rng.choice(cool if rng.random() < 0.75 else movable))
                if i != j and size_compatible([i, j]):
                    return [i, j]
            return None

        def pick_cycle() -> list[int] | None:
            pair = pick_pair()
            if pair is None:
                return None
            i, j = pair
            for _try in range(80):
                k = int(rng.choice(cool if rng.random() < 0.70 else movable))
                if k not in (i, j) and size_compatible([i, j, k]):
                    return [i, j, k]
            return pair

        for it in range(max(1, iters)):
            if _deadline_exceeded(self.deadline):
                break
            indices = pick_cycle() if rng.random() < cycle_prob else pick_pair()
            if indices is None:
                continue
            old_xy = self.proxy.pos[indices].copy()
            if len(indices) == 2:
                new_xy = old_xy[[1, 0]].copy()
            else:
                new_xy = old_xy[[1, 2, 0]].copy()
            score = self.proxy.evaluate_move(indices, new_xy)
            if not math.isfinite(score):
                continue
            frac = it / max(1, iters - 1)
            temp = temp_start * ((temp_end / max(temp_start, engine.EPS)) ** frac) if temp_start > 0.0 else 0.0
            delta = float(score - self.proxy.current_proxy)
            accept = delta < -1.0e-12
            if not accept and temp > 0.0:
                accept = rng.random() < math.exp(-max(0.0, delta) / max(temp, engine.EPS))
            if not accept:
                continue
            committed = self.proxy.apply_move(indices, new_xy)
            if committed is None:
                continue
            accepted += 1
            self.hard_swaps += 1
            if committed < best_score - 1.0e-12:
                best_score = float(committed)
                best_pos = self.proxy.pos.copy()
            if archive_size > 0:
                key = _slot_key_np(self.proxy.pos, ctx.n_hard)
                if key not in archive_keys:
                    archive_keys.add(key)
                    archive.append((float(committed), accepted, self.proxy.pos.copy()))
                    archive.sort(key=lambda item: item[0])
                    while len(archive) > max(1, archive_size):
                        removed = archive.pop()
                        archive_keys.discard(_slot_key_np(removed[2], ctx.n_hard))
            if archive_every > 0 and accepted % archive_every == 0:
                self._maybe_checkpoint("chain")

        if best_score < self.proxy.current_proxy - 1.0e-12:
            self.proxy = _IncrementalProxy(ctx, best_pos)
        if accepted > 0:
            self._record_chain_archive(archive)
            self._record_checkpoint("chain")

    def sa_cd_explore(self) -> None:
        """Non-monotone SA proposals followed by bounded CD cleanup.

        AlanPMA describes SA plus CD exploration as a search stage, not just a
        final accept-if-better polish.  This stage keeps that behavior in the
        exact-gated pure path by archiving SA->CD candidates even when the fast
        proxy would not commit them.
        """

        if not env_flag("LAWNMOWER_ENABLE_SA_CD", _pure_move_default()):
            return
        rounds = max(0, int(os.environ.get("LAWNMOWER_SA_CD_ROUNDS", "1")))
        iters = max(0, int(os.environ.get("LAWNMOWER_SA_CD_ITERS", "2048")))
        if rounds <= 0 or iters <= 0:
            return
        ctx = self.ctx
        records: list[tuple[float, str, np.ndarray, int]] = []
        best_score = float(self.proxy.current_proxy)
        best_pos: np.ndarray | None = None
        total_iters = 0

        for round_i in range(rounds):
            if _deadline_exceeded(self.deadline):
                break
            candidate = engine._sa_all_macro_incremental(
                pos=self.proxy.pos.copy(),
                n_hard=ctx.n_hard,
                sizes_np=ctx.sizes,
                fixed_np=ctx.fixed,
                cw=ctx.cw,
                ch=ctx.ch,
                pin_owner_np=ctx.pin_owner,
                pin_offset_np=ctx.pin_offset,
                pin_net_np=ctx.pin_net,
                macro_to_nets=ctx.macro_to_nets,
                nets_pin_indices=ctx.nets_pin_indices,
                port_pos_np=ctx.port_pos,
                benchmark=ctx.benchmark,
                seed=self.seed + 21001 + 101 * round_i,
                congestion_weight=float(os.environ.get("LAWNMOWER_SA_CD_CONG_WEIGHT", "0.8")),
                density_weight=float(os.environ.get("LAWNMOWER_SA_CD_DENSITY_WEIGHT", "0.5")),
                max_iters=iters,
            )
            total_iters += iters
            candidate = ctx.legalize(candidate)
            if env_flag("LAWNMOWER_SA_CD_ENABLE_CD", "1"):
                tmp = _LawnmowerRun(
                    ctx,
                    candidate,
                    seed=self.seed + 23011 + 101 * round_i,
                    deadline=self.deadline,
                    start_time=self.start_time,
                )
                with _temporary_env(
                    {
                        "LAWNMOWER_ENABLE_CD": "1",
                        "LAWNMOWER_ENABLE_FINAL_CD": "1",
                        "LAWNMOWER_FINAL_CD_PHASES": os.environ.get(
                            "LAWNMOWER_SA_CD_FINAL_CD_PHASES",
                            "1,0.5,0.25,0.125|0.5,0.25,0.125,0.0625",
                        ),
                        "LAWNMOWER_FINAL_CD_MAX_ACCEPTS": os.environ.get(
                            "LAWNMOWER_SA_CD_FINAL_CD_MAX_ACCEPTS",
                            "192",
                        ),
                        "LAWNMOWER_FINAL_CD_MAX_SWEEPS_PER_STEP": os.environ.get(
                            "LAWNMOWER_SA_CD_FINAL_CD_MAX_SWEEPS_PER_STEP",
                            "2",
                        ),
                        "LAWNMOWER_FINAL_GPU_HPWL_TOPK_PER_STEP": os.environ.get(
                            "LAWNMOWER_SA_CD_GPU_HPWL_TOPK_PER_STEP",
                            "1024",
                        ),
                        "LAWNMOWER_FINAL_GPU_HPWL_FULL_EVALS": os.environ.get(
                            "LAWNMOWER_SA_CD_GPU_HPWL_FULL_EVALS",
                            "512",
                        ),
                    }
                ):
                    tmp.final_coordinate_descent()
                candidate = tmp.proxy.pos.copy()
                score = float(tmp.proxy.current_proxy)
                cd_moves = int(tmp.cd_moves)
            else:
                score = float(ctx.score(candidate))
                cd_moves = 0
            records.append((score, f"r{round_i}_cd{cd_moves}", candidate.copy(), total_iters))
            if score < best_score - 1.0e-12:
                best_score = score
                best_pos = candidate.copy()

        if total_iters > 0:
            self.sa_iters += total_iters
        if records:
            self._record_sa_cd_archive(
                records,
                max_items=max(0, int(os.environ.get("LAWNMOWER_SA_CD_ARCHIVE_CHECKPOINTS", "8"))),
            )
        if best_pos is not None:
            self.proxy = _IncrementalProxy(ctx, best_pos)
            self._record_checkpoint("sacd")

    def _record_sa_cd_archive(
        self,
        records: list[tuple[float, str, np.ndarray, int]],
        *,
        max_items: int,
    ) -> None:
        if max_items <= 0:
            return
        seen = {_slot_key_all_np(checkpoint.pos) for checkpoint in self.checkpoints}
        for rank, (score, label, pos, sa_iters) in enumerate(
            sorted(records, key=lambda item: (item[0], item[1]))[:max_items]
        ):
            key = _slot_key_all_np(pos)
            if key in seen:
                continue
            seen.add(key)
            checkpoint = _RunnerCheckpoint(
                label=f"sacd_r{rank}_{label}",
                pos=pos.copy(),
                proxy=float(score),
                cd_moves=self.cd_moves,
                hessian_moves=self.hessian_moves,
                hard_swaps=self.hard_swaps,
                alns_moves=self.alns_moves,
                sa_iters=sa_iters,
                elapsed_s=time.time() - self.start_time,
            )
            if not self._append_archive_checkpoint(checkpoint):
                return

    def visual_route_lns(self) -> None:
        """Route-heat visual LNS candidates from the public Lawnmower stack.

        The standalone exact probe showed that useful moves can be ranked by
        route heat even when this module's incremental proxy is too conservative
        to commit them.  This stage therefore both tries bounded fast commits and
        records a small route-predicted archive for offline exact gating.
        """

        if not env_flag("LAWNMOWER_ENABLE_VISUAL_LNS", _pure_move_default()):
            return
        ctx = self.ctx
        if ctx.n_hard <= 0:
            return
        rounds = max(1, int(os.environ.get("LAWNMOWER_VISUAL_LNS_ROUNDS", "1")))
        limit = max(1, int(os.environ.get("LAWNMOWER_VISUAL_LNS_LIMIT", "192")))
        hot_k = max(1, int(os.environ.get("LAWNMOWER_VISUAL_LNS_HOT_K", "224")))
        apply_top = max(0, int(os.environ.get("LAWNMOWER_VISUAL_LNS_APPLY_TOP", "32")))
        archive_size = max(
            0,
            int(os.environ.get("LAWNMOWER_VISUAL_LNS_ARCHIVE_CHECKPOINTS", "160")),
        )
        variants = max(1, int(os.environ.get("LAWNMOWER_VISUAL_LNS_VARIANTS", "2")))
        variant_step = max(1, int(os.environ.get("LAWNMOWER_VISUAL_LNS_VARIANT_STEP", "1")))
        legalize_overlap = env_flag("LAWNMOWER_VISUAL_LNS_LEGALIZE_OVERLAP", "0")

        for round_i in range(rounds):
            if _deadline_exceeded(self.deadline):
                return
            records: list[tuple[float, str, np.ndarray]] = []
            first_variant = round_i * variants * variant_step
            for variant_i in range(variants):
                if _deadline_exceeded(self.deadline):
                    return
                variant = first_variant + variant_i * variant_step
                variant_records = _visual_route_lns_records(
                    ctx,
                    self.proxy.pos,
                    self.proxy,
                    limit=limit,
                    hot_k=hot_k,
                    variant=variant,
                    legalize_overlap=legalize_overlap,
                    deadline=self.deadline,
                )
                records.extend(
                    (pred, f"{label}_v{variant}", pos)
                    for pred, label, pos in variant_records
                )
            records.sort(key=lambda item: (-item[0], item[1]))
            records = records[:limit]
            if not records:
                return
            self._record_visual_archive(records, max_items=archive_size)

            best_score = self.proxy.current_proxy
            best_pos = None
            best_indices: list[int] | None = None
            for _pred, _label, candidate in records[:apply_top]:
                if _deadline_exceeded(self.deadline):
                    return
                changed = np.flatnonzero(
                    np.any(np.abs(candidate - self.proxy.pos) > 1.0e-6, axis=1)
                )
                if changed.size == 0:
                    continue
                new_xy = candidate[changed]
                score = self.proxy.evaluate_move(changed.tolist(), new_xy)
                if score < best_score - 1.0e-12:
                    best_score = score
                    best_pos = new_xy.copy()
                    best_indices = changed.tolist()
            if best_indices is None or best_pos is None:
                continue
            committed = self.proxy.apply_move(best_indices, best_pos)
            if committed is None:
                continue
            self.alns_moves += 1
            self._maybe_checkpoint("visual")

    def density_congestion_spread(self) -> None:
        """Density/congestion hotspot spread stage for pure Lawnmower.

        The current clean ibm02 gap is dominated by density/congestion after
        GPU-screened CD has already reduced HPWL.  This stage therefore targets
        macros sitting in hot density/route cells, tries low-heat target cells
        and heat-gradient escapes, then accepts only full incremental-proxy
        improvements.  A predicted archive is kept for exact gating because the
        fast proxy is still imperfect around congestion discontinuities.
        """

        if not env_flag("LAWNMOWER_ENABLE_SPREAD", _pure_move_default()):
            return
        ctx = self.ctx
        if ctx.n_total <= 0:
            return
        rounds = max(1, int(os.environ.get("LAWNMOWER_SPREAD_ROUNDS", "1")))
        hot_k = max(1, int(os.environ.get("LAWNMOWER_SPREAD_HOT_K", "96")))
        cool_k = max(1, int(os.environ.get("LAWNMOWER_SPREAD_COOL_K", "160")))
        per_macro = max(1, int(os.environ.get("LAWNMOWER_SPREAD_PER_MACRO", "8")))
        apply_top = max(0, int(os.environ.get("LAWNMOWER_SPREAD_APPLY_TOP", "48")))
        archive_size = max(0, int(os.environ.get("LAWNMOWER_SPREAD_ARCHIVE_CHECKPOINTS", "48")))
        max_accepts = max(0, int(os.environ.get("LAWNMOWER_SPREAD_MAX_ACCEPTS", "24")))
        legalize_overlap = env_flag("LAWNMOWER_SPREAD_LEGALIZE_OVERLAP", "0")
        include_soft = env_flag("LAWNMOWER_SPREAD_SOFT", "1")

        accepted = 0
        for round_i in range(rounds):
            if _deadline_exceeded(self.deadline):
                return
            records = _density_spread_records(
                ctx,
                self.proxy.pos,
                self.proxy,
                hot_k=hot_k,
                cool_k=cool_k,
                per_macro=per_macro,
                variant=round_i,
                include_soft=include_soft,
                legalize_overlap=legalize_overlap,
                deadline=self.deadline,
            )
            if not records:
                return
            self._record_spread_archive(records, max_items=archive_size)

            for _pred, _label, candidate in records[:apply_top]:
                if _deadline_exceeded(self.deadline):
                    return
                changed = np.flatnonzero(
                    np.any(np.abs(candidate - self.proxy.pos) > 1.0e-6, axis=1)
                )
                if changed.size == 0:
                    continue
                score = self.proxy.evaluate_move(changed.tolist(), candidate[changed])
                if score >= self.proxy.current_proxy - 1.0e-12:
                    continue
                committed = self.proxy.apply_move(changed.tolist(), candidate[changed])
                if committed is None:
                    continue
                accepted += 1
                self.alns_moves += 1
                self._maybe_checkpoint("spread")
                if accepted >= max_accepts:
                    return

    def _record_spread_archive(
        self,
        records: list[tuple[float, str, np.ndarray]],
        *,
        max_items: int,
    ) -> None:
        if max_items <= 0:
            return
        seen = {_slot_key_all_np(checkpoint.pos) for checkpoint in self.checkpoints}
        for rank, (pred, label, pos) in enumerate(records[:max_items]):
            key = _slot_key_all_np(pos)
            if key in seen:
                continue
            seen.add(key)
            checkpoint = _RunnerCheckpoint(
                label=f"spread_r{rank}_{label}",
                pos=pos.copy(),
                proxy=-float(pred),
                cd_moves=self.cd_moves,
                hessian_moves=self.hessian_moves,
                hard_swaps=self.hard_swaps,
                alns_moves=self.alns_moves,
                sa_iters=self.sa_iters,
                elapsed_s=time.time() - self.start_time,
            )
            if not self._append_archive_checkpoint(checkpoint):
                return

    def _record_visual_archive(
        self,
        records: list[tuple[float, str, np.ndarray]],
        *,
        max_items: int,
    ) -> None:
        if max_items <= 0:
            return
        seen = {_slot_key_np(checkpoint.pos, self.ctx.n_hard) for checkpoint in self.checkpoints}
        for rank, (pred, label, pos) in enumerate(records[:max_items]):
            key = _slot_key_np(pos, self.ctx.n_hard)
            if key in seen:
                continue
            seen.add(key)
            checkpoint = _RunnerCheckpoint(
                label=f"visual_r{rank}_{label}",
                pos=pos.copy(),
                proxy=-float(pred),
                cd_moves=self.cd_moves,
                hessian_moves=self.hessian_moves,
                hard_swaps=self.hard_swaps,
                alns_moves=self.alns_moves,
                sa_iters=self.sa_iters,
                elapsed_s=time.time() - self.start_time,
            )
            if not self._append_archive_checkpoint(checkpoint):
                return

    def _record_chain_archive(self, archive: list[tuple[float, int, np.ndarray]]) -> None:
        if not archive:
            return
        max_items = int(os.environ.get("LAWNMOWER_CHAIN_ARCHIVE_CHECKPOINTS", "32"))
        for rank, (score, accepted, pos) in enumerate(archive[: max(0, max_items)]):
            if accepted <= 0:
                continue
            checkpoint = _RunnerCheckpoint(
                label=f"chain_a{rank}_m{accepted}",
                pos=pos.copy(),
                proxy=float(score),
                cd_moves=self.cd_moves,
                hessian_moves=self.hessian_moves,
                hard_swaps=self.hard_swaps,
                alns_moves=self.alns_moves,
                sa_iters=self.sa_iters,
                elapsed_s=time.time() - self.start_time,
            )
            if not self._append_archive_checkpoint(checkpoint):
                return

    def alns(self) -> None:
        """Adaptive large-neighborhood stage from the public Lawnmower stack.

        This is intentionally bounded: form connected neighborhoods around
        high-degree/hot macros, then try coarse group translations and
        expansion/contraction moves.  It complements single-macro CD by making
        compound moves that keep local net structure coherent.
        """

        if not env_flag("LAWNMOWER_ENABLE_ALNS", "1"):
            return
        ctx = self.ctx
        rounds = int(os.environ.get("LAWNMOWER_ALNS_ROUNDS", "1"))
        anchors = _ranked_indices(
            ctx,
            include_hard=env_flag("LAWNMOWER_ALNS_HARD", _pure_move_default()),
        )[: max(1, int(os.environ.get("LAWNMOWER_ALNS_ANCHORS", "48")))]
        group_size = max(
            2,
            int(os.environ.get("LAWNMOWER_ALNS_GROUP_SIZE", "10" if _pure_move_default() == "1" else "8")),
        )
        max_accepts = int(os.environ.get("LAWNMOWER_ALNS_MAX_ACCEPTS", "64"))
        step_fracs = _parse_float_list(
            os.environ.get(
                "LAWNMOWER_ALNS_STEPS",
                "4,2,1,0.5" if _pure_move_default() == "1" else "8,4,2,1",
            )
        )
        archive_size = max(
            0,
            int(os.environ.get("LAWNMOWER_ALNS_ARCHIVE_CHECKPOINTS", "96" if _pure_move_default() == "1" else "64")),
        )
        archive_pool = max(archive_size, archive_size * 8)
        records: list[tuple[float, str, np.ndarray]] = []
        accepts = 0

        def add_record(score: float, label: str, group: list[int], trial: np.ndarray) -> None:
            if archive_size <= 0 or not math.isfinite(score):
                return
            pos = self.proxy.pos.copy()
            pos[group] = np.asarray(trial, dtype=np.float64).reshape((len(group), 2))
            pos = ctx.clamp(pos)
            if engine._has_hard_overlaps(
                pos[: ctx.n_hard],
                ctx.sizes[: ctx.n_hard],
                gap=0.0,
                use_float32=True,
            ):
                return
            records.append((float(score), label, pos.copy()))
            if len(records) > archive_pool:
                records.sort(key=lambda item: (item[0], item[1]))
                del records[archive_pool:]

        for round_i in range(max(1, rounds)):
            for anchor in anchors:
                if _deadline_exceeded(self.deadline):
                    self._record_alns_archive(records, max_items=archive_size)
                    return
                group = _connected_group(ctx, anchor, group_size)
                if len(group) < 2:
                    continue
                base_xy = self.proxy.pos[group].copy()
                center = base_xy.mean(axis=0)
                best_score = self.proxy.current_proxy
                best_xy = None

                for step in step_fracs:
                    dx_world = step * ctx.grid_w
                    dy_world = step * ctx.grid_h
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        trial = base_xy.copy()
                        trial[:, 0] += dx * dx_world
                        trial[:, 1] += dy * dy_world
                        score = self.proxy.evaluate_move(group, trial)
                        add_record(
                            score,
                            f"r{round_i}_a{anchor}_t{step:g}_{dx}_{dy}",
                            group,
                            trial,
                        )
                        if score < best_score - 1.0e-12:
                            best_score = score
                            best_xy = trial

                    for scale in (0.85, 1.15):
                        trial = center[None, :] + (base_xy - center[None, :]) * scale
                        # Small deterministic nudge avoids symmetric no-ops.
                        trial[:, 0] += 0.25 * step * ctx.grid_w
                        score = self.proxy.evaluate_move(group, trial)
                        add_record(
                            score,
                            f"r{round_i}_a{anchor}_s{scale:g}_{step:g}",
                            group,
                            trial,
                        )
                        if score < best_score - 1.0e-12:
                            best_score = score
                            best_xy = trial

                if best_xy is not None:
                    committed = self.proxy.apply_move(group, best_xy)
                    if committed is not None:
                        self.alns_moves += 1
                        accepts += 1
                        self._maybe_checkpoint("alns")
                        if accepts >= max_accepts:
                            self._record_alns_archive(records, max_items=archive_size)
                            return
        self._record_alns_archive(records, max_items=archive_size)

    def _record_alns_archive(
        self,
        records: list[tuple[float, str, np.ndarray]],
        *,
        max_items: int,
    ) -> None:
        if max_items <= 0 or not records:
            return
        seen = {_slot_key_all_np(checkpoint.pos) for checkpoint in self.checkpoints}
        for rank, (score, label, pos) in enumerate(
            sorted(records, key=lambda item: (item[0], item[1]))[:max_items]
        ):
            key = _slot_key_all_np(pos)
            if key in seen:
                continue
            seen.add(key)
            checkpoint = _RunnerCheckpoint(
                label=f"alns_r{rank}_{label}",
                pos=pos.copy(),
                proxy=float(score),
                cd_moves=self.cd_moves,
                hessian_moves=self.hessian_moves,
                hard_swaps=self.hard_swaps,
                alns_moves=self.alns_moves,
                sa_iters=self.sa_iters,
                elapsed_s=time.time() - self.start_time,
            )
            if not self._append_archive_checkpoint(checkpoint):
                return

    def sa_polish(self) -> None:
        max_iters = int(os.environ.get("LAWNMOWER_SA_ITERS", "0"))
        if max_iters <= 0:
            return
        ctx = self.ctx
        candidate = engine._sa_all_macro_incremental(
            pos=self.proxy.pos.copy(),
            n_hard=ctx.n_hard,
            sizes_np=ctx.sizes,
            fixed_np=ctx.fixed,
            cw=ctx.cw,
            ch=ctx.ch,
            pin_owner_np=ctx.pin_owner,
            pin_offset_np=ctx.pin_offset,
            pin_net_np=ctx.pin_net,
            macro_to_nets=ctx.macro_to_nets,
            nets_pin_indices=ctx.nets_pin_indices,
            port_pos_np=ctx.port_pos,
            benchmark=ctx.benchmark,
            seed=self.seed + 17001,
            congestion_weight=float(os.environ.get("LAWNMOWER_SA_CONG_WEIGHT", "0.8")),
            density_weight=float(os.environ.get("LAWNMOWER_SA_DENSITY_WEIGHT", "0.5")),
            max_iters=max_iters,
        )
        candidate = ctx.legalize(candidate)
        score = ctx.score(candidate)
        if score < self.proxy.current_proxy - 1.0e-12:
            self.proxy = _IncrementalProxy(ctx, candidate)
            self.sa_iters += max_iters
            self._record_checkpoint("sa")
        else:
            self.sa_iters += max_iters


def _build_starts(
    benchmark: Benchmark,
    base_np: np.ndarray,
    seed: int,
    *,
    deadline: float | None = None,
) -> list[tuple[str, np.ndarray]]:
    if env_flag("LAWNMOWER_PURE_MODE", "0"):
        return _pure_starts(benchmark, base_np, seed, deadline=deadline)

    starts: list[tuple[str, np.ndarray]] = [("base", base_np.copy())]
    if env_flag("LAWNMOWER_ENABLE_TRANSFORM_STARTS", "0"):
        count = int(os.environ.get("LAWNMOWER_TRANSFORM_STARTS", "32"))
        starts.extend(_transform_starts(benchmark, base_np, count))
    if env_flag("LAWNMOWER_ENABLE_JITTER_STARTS", "0"):
        count = int(os.environ.get("LAWNMOWER_JITTER_STARTS", "16"))
        starts.extend(_jitter_starts(benchmark, base_np, seed, count))
    if env_flag("LAWNMOWER_ENABLE_DREAMPLACE", "0"):
        count = int(os.environ.get("LAWNMOWER_DREAMPLACE_STARTS", "18"))
        starts.extend(_dreamplace_starts(benchmark, base_np, seed, count, deadline=deadline))
    if env_flag("LAWNMOWER_ENABLE_XPLACE", "0"):
        xplace = _xplace_start(benchmark, deadline=deadline)
        if xplace is not None:
            starts.append(("xplace", xplace))
    return starts


def _pure_starts(
    benchmark: Benchmark,
    base_np: np.ndarray,
    seed: int,
    *,
    deadline: float | None = None,
) -> list[tuple[str, np.ndarray]]:
    """Benchmark-native Lawnmower starts from the public method description."""

    starts: list[tuple[str, np.ndarray]] = []
    if env_flag("LAWNMOWER_PURE_ENABLE_ANALYTIC_STARTS", "1"):
        starts.extend(
            [
                ("barycenter", np.asarray(base_np, dtype=np.float64).copy()),
                ("grid_spread", _grid_spread_seed_np(benchmark, seed)),
            ]
        )

    if env_flag("LAWNMOWER_PURE_ENABLE_INPUT_START", "0"):
        starts.append(
            (
                "input",
                benchmark.macro_positions.detach().cpu().numpy().astype(np.float64),
            )
        )

    if env_flag("LAWNMOWER_PURE_ENABLE_CENTER", "0"):
        starts.append(("center", _center_seed_np(benchmark, seed)))

    dp_default = "1" if env_flag("LAWNMOWER_PURE_DEFAULT_DREAMPLACE", "1") else "0"
    if env_flag("LAWNMOWER_ENABLE_DREAMPLACE", dp_default):
        count = int(os.environ.get("LAWNMOWER_DREAMPLACE_STARTS", "18"))
        if not _deadline_exceeded(deadline):
            starts.extend(_dreamplace_starts(benchmark, base_np, seed, count, deadline=deadline))

    transform_count = int(os.environ.get("LAWNMOWER_PURE_TRANSFORM_STARTS", "0"))
    if transform_count > 0 and not _deadline_exceeded(deadline):
        starts.extend(_transform_starts(benchmark, base_np, transform_count))

    jitter_count = int(os.environ.get("LAWNMOWER_PURE_JITTER_STARTS", "0"))
    if jitter_count > 0 and not _deadline_exceeded(deadline):
        starts.extend(_jitter_starts(benchmark, base_np, seed, jitter_count))

    if env_flag("LAWNMOWER_ENABLE_XPLACE", "0") and not _deadline_exceeded(deadline):
        starts.extend(
            _xplace_starts(
                benchmark,
                seed,
                int(os.environ.get("LAWNMOWER_XPLACE_STARTS", "8")),
                deadline=deadline,
            )
        )

    return starts


def _pure_seed_values(seed: int, count: int) -> list[tuple[int, int]]:
    stride = int(os.environ.get("LAWNMOWER_PURE_SEED_STRIDE", "1009"))
    return [
        (worker_i, int(seed) + worker_i * max(1, stride))
        for worker_i in range(max(1, int(count)))
    ]


def _pure_base_seed_np(benchmark: Benchmark, seed: int) -> np.ndarray:
    """Connectivity barycenter seed used before Nesterov/DREAMPlace starts."""

    n_total = int(benchmark.num_macros)
    cw = float(benchmark.canvas_width)
    ch = float(benchmark.canvas_height)
    sizes = benchmark.macro_sizes.detach().cpu().numpy().astype(np.float64)
    fixed = benchmark.macro_fixed.detach().cpu().numpy().astype(bool)
    original = benchmark.macro_positions.detach().cpu().numpy().astype(np.float64)
    out = _center_seed_np(benchmark, seed)
    if n_total <= 0:
        return out

    try:
        pin_owner, pin_offset, pin_net, port_pos = engine._build_pin_arrays_np(benchmark)
        num_nets = len(benchmark.net_pin_nodes)
        net_pins = engine._net_pin_index_table(pin_net, num_nets)
    except Exception:
        return out

    rng = np.random.default_rng(int(seed) + 19001)
    for macro_i in range(n_total):
        if fixed[macro_i]:
            out[macro_i] = original[macro_i]
            continue
        target_sum = np.zeros(2, dtype=np.float64)
        target_weight = 0.0
        macro_pin_idx = np.where(pin_owner == macro_i)[0]
        for pin_idx in macro_pin_idx:
            net_i = int(pin_net[int(pin_idx)])
            if net_i < 0 or net_i >= len(net_pins):
                continue
            for other_pin in net_pins[net_i]:
                other = int(other_pin)
                owner = int(pin_owner[other])
                if owner == macro_i:
                    continue
                if 0 <= owner < n_total:
                    anchor = original[owner] + pin_offset[other]
                    weight = 2.0 if fixed[owner] else 0.45
                else:
                    port_i = owner - n_total
                    if port_i < 0 or port_i >= len(port_pos):
                        continue
                    anchor = port_pos[port_i]
                    weight = 2.5
                target_sum += weight * np.asarray(anchor, dtype=np.float64)
                target_weight += weight
        if target_weight > 0.0:
            out[macro_i] = target_sum / target_weight
        else:
            angle = 2.0 * math.pi * (macro_i / max(1, n_total))
            radius = 0.08 + 0.20 * rng.random()
            out[macro_i, 0] = 0.5 * cw + math.cos(angle) * radius * cw
            out[macro_i, 1] = 0.5 * ch + math.sin(angle) * radius * ch

    _clamp_seed_np(out, sizes, fixed, original, cw, ch)
    return out


def _center_seed_np(benchmark: Benchmark, seed: int) -> np.ndarray:
    n_total = int(benchmark.num_macros)
    cw = float(benchmark.canvas_width)
    ch = float(benchmark.canvas_height)
    sizes = benchmark.macro_sizes.detach().cpu().numpy().astype(np.float64)
    fixed = benchmark.macro_fixed.detach().cpu().numpy().astype(bool)
    original = benchmark.macro_positions.detach().cpu().numpy().astype(np.float64)
    out = original.copy()
    rng = np.random.default_rng(int(seed) + 17011)
    movable = ~fixed
    out[movable, 0] = 0.5 * cw + rng.normal(0.0, 1.0e-3, size=int(movable.sum()))
    out[movable, 1] = 0.5 * ch + rng.normal(0.0, 1.0e-3, size=int(movable.sum()))
    _clamp_seed_np(out, sizes, fixed, original, cw, ch)
    return out


def _grid_spread_seed_np(benchmark: Benchmark, seed: int) -> np.ndarray:
    n_total = int(benchmark.num_macros)
    cw = float(benchmark.canvas_width)
    ch = float(benchmark.canvas_height)
    sizes = benchmark.macro_sizes.detach().cpu().numpy().astype(np.float64)
    fixed = benchmark.macro_fixed.detach().cpu().numpy().astype(bool)
    original = benchmark.macro_positions.detach().cpu().numpy().astype(np.float64)
    out = original.copy()
    movable = [idx for idx in range(n_total) if not fixed[idx]]
    if not movable:
        return out
    movable.sort(key=lambda idx: (-float(sizes[idx, 0] * sizes[idx, 1]), idx))
    cols = max(1, int(math.ceil(math.sqrt(len(movable) * cw / max(ch, engine.EPS)))))
    rows = max(1, int(math.ceil(len(movable) / cols)))
    xs = np.linspace(0.12 * cw, 0.88 * cw, cols)
    ys = np.linspace(0.12 * ch, 0.88 * ch, rows)
    rng = np.random.default_rng(int(seed) + 18041)
    cells = [(x, y) for y in ys for x in xs]
    rng.shuffle(cells)
    for idx, (x, y) in zip(movable, cells):
        out[idx] = (x, y)
    _clamp_seed_np(out, sizes, fixed, original, cw, ch)
    return out


def _clamp_seed_np(
    pos: np.ndarray,
    sizes: np.ndarray,
    fixed: np.ndarray,
    original: np.ndarray,
    cw: float,
    ch: float,
) -> None:
    half_w = sizes[:, 0] * 0.5
    half_h = sizes[:, 1] * 0.5
    pos[:, 0] = np.clip(pos[:, 0], half_w + engine.GAP, cw - half_w - engine.GAP)
    pos[:, 1] = np.clip(pos[:, 1], half_h + engine.GAP, ch - half_h - engine.GAP)
    pos[fixed] = original[fixed]


def _transform_starts(
    benchmark: Benchmark,
    base_np: np.ndarray,
    count: int,
) -> list[tuple[str, np.ndarray]]:
    if count <= 0:
        return []
    pos = np.asarray(base_np, dtype=np.float64)
    cw = float(benchmark.canvas_width)
    ch = float(benchmark.canvas_height)
    if cw <= 0.0 or ch <= 0.0:
        return []
    sizes = benchmark.macro_sizes.detach().cpu().numpy().astype(np.float64)
    half_w = sizes[:, 0] * 0.5
    half_h = sizes[:, 1] * 0.5
    center = np.array([0.5 * cw, 0.5 * ch], dtype=np.float64)
    specs: list[tuple[str, np.ndarray]] = []

    def clamp(candidate: np.ndarray) -> np.ndarray:
        out = np.asarray(candidate, dtype=np.float64).copy()
        out[:, 0] = np.clip(out[:, 0], half_w + engine.GAP, cw - half_w - engine.GAP)
        out[:, 1] = np.clip(out[:, 1], half_h + engine.GAP, ch - half_h - engine.GAP)
        return out

    def wrap_axis(values: np.ndarray, length: float, half: np.ndarray, delta: float) -> np.ndarray:
        span = np.maximum(length - 2.0 * half, 1.0e-4)
        return np.remainder(values - half + float(delta), span) + half

    def add(label: str, candidate: np.ndarray) -> None:
        if len(specs) >= count:
            return
        specs.append((label, clamp(candidate)))

    x = pos[:, 0]
    y = pos[:, 1]
    add("mirror_x", np.column_stack([cw - x, y]))
    add("mirror_y", np.column_stack([x, ch - y]))
    add("rotate_180", np.column_stack([cw - x, ch - y]))
    add("swap_xy", np.column_stack([y / ch * cw, x / cw * ch]))
    add("swap_xy_mirror", np.column_stack([cw - y / ch * cw, ch - x / cw * ch]))

    for dx_frac, dy_frac in (
        (0.125, 0.0),
        (0.25, 0.0),
        (0.375, 0.0),
        (0.5, 0.0),
        (0.0, 0.125),
        (0.0, 0.25),
        (0.0, 0.375),
        (0.0, 0.5),
        (0.125, 0.125),
        (0.25, 0.25),
        (0.375, 0.125),
        (0.125, 0.375),
        (0.5, 0.25),
        (0.25, 0.5),
        (-0.25, 0.25),
        (0.25, -0.25),
    ):
        cand = pos.copy()
        cand[:, 0] = wrap_axis(cand[:, 0], cw, half_w, dx_frac * cw)
        cand[:, 1] = wrap_axis(cand[:, 1], ch, half_h, dy_frac * ch)
        add(f"wrap_{dx_frac:g}_{dy_frac:g}", cand)

    for sx, sy in (
        (0.90, 0.90),
        (0.94, 0.94),
        (1.06, 1.06),
        (1.10, 1.10),
        (0.90, 1.0),
        (0.94, 1.0),
        (1.06, 1.0),
        (1.10, 1.0),
        (1.0, 0.90),
        (1.0, 0.94),
        (1.0, 1.06),
        (1.0, 1.10),
        (0.94, 1.06),
        (1.06, 0.94),
    ):
        add(f"scale_{sx:g}_{sy:g}", (pos - center) * np.array([sx, sy]) + center)

    return specs[:count]


def _jitter_starts(
    benchmark: Benchmark,
    base_np: np.ndarray,
    seed: int,
    count: int,
) -> list[tuple[str, np.ndarray]]:
    if count <= 0:
        return []
    pos = np.asarray(base_np, dtype=np.float64)
    fixed = benchmark.macro_fixed.detach().cpu().numpy().astype(bool)
    sizes = benchmark.macro_sizes.detach().cpu().numpy().astype(np.float64)
    cw = float(benchmark.canvas_width)
    ch = float(benchmark.canvas_height)
    grid_w = cw / max(1, int(benchmark.grid_cols))
    grid_h = ch / max(1, int(benchmark.grid_rows))
    half_w = sizes[:, 0] * 0.5
    half_h = sizes[:, 1] * 0.5
    scales = _parse_float_list(os.environ.get("LAWNMOWER_JITTER_GRID_SCALES", "0.5,1,2,4"))
    move_hard = env_flag("LAWNMOWER_JITTER_HARD", "1")
    rng = np.random.default_rng(int(seed) + 50021)
    movable = ~fixed
    if not move_hard:
        movable[: int(benchmark.num_hard_macros)] = False
    out: list[tuple[str, np.ndarray]] = []
    for n in range(count):
        scale = scales[n % len(scales)]
        cand = pos.copy()
        jitter = rng.normal(0.0, 1.0, size=cand.shape)
        cand[movable, 0] += jitter[movable, 0] * scale * grid_w
        cand[movable, 1] += jitter[movable, 1] * scale * grid_h
        if n % 3 == 1:
            # Low-frequency drift gives a different basin from pure white noise.
            drift = rng.normal(0.0, 0.35, size=(1, 2))
            cand[movable, 0] += drift[0, 0] * scale * grid_w
            cand[movable, 1] += drift[0, 1] * scale * grid_h
        cand[:, 0] = np.clip(cand[:, 0], half_w + engine.GAP, cw - half_w - engine.GAP)
        cand[:, 1] = np.clip(cand[:, 1], half_h + engine.GAP, ch - half_h - engine.GAP)
        out.append((f"jitter{n}_g{scale:g}", cand))
    return out


def _dreamplace_starts(
    benchmark: Benchmark,
    base_np: np.ndarray,
    seed: int,
    count: int,
    *,
    deadline: float | None = None,
) -> list[tuple[str, np.ndarray]]:
    if count <= 0:
        return []
    specs = _dreamplace_specs(count)
    if specs:
        return _dreamplace_spec_starts(
            benchmark,
            base_np,
            seed,
            specs[:count],
            deadline=deadline,
        )

    lrs = _parse_float_list(os.environ.get("LAWNMOWER_DP_LRS", "0.006,0.010,0.015"))
    densities = _parse_float_list(os.environ.get("LAWNMOWER_DP_DENSITIES", "3,6,10"))
    routes = _parse_float_list(os.environ.get("LAWNMOWER_DP_ROUTE_WEIGHTS", "0,0.05"))
    iters = int(os.environ.get("LAWNMOWER_DP_ITERS", "120"))
    device = os.environ.get("LAWNMOWER_DP_DEVICE", "auto")
    optimizer = os.environ.get("LAWNMOWER_DP_OPTIMIZER", "adam")
    out: list[tuple[str, np.ndarray]] = []
    spec_id = 0
    for lr in lrs:
        for density in densities:
            for route in routes:
                if _deadline_exceeded(deadline):
                    return out
                if len(out) >= count:
                    return out
                try:
                    if env_flag("LAWNMOWER_PROGRESS", "0"):
                        print(
                            f"[lawnmower] dreamplace grid {spec_id + 1}/{count} "
                            f"seed={seed} opt={optimizer} lr={lr:g} den={density:g} rt={route:g}",
                            flush=True,
                        )
                    pos, _stats = dreamplace_init.build_dreamplace_seed(
                        benchmark,
                        base_seed=base_np,
                        n_iters=iters,
                        lr=lr,
                        density_weight=density,
                        route_weight=route,
                        device_policy=device,
                        optimizer=optimizer,
                        seed=seed + 7919 * (spec_id + 1),
                    )
                    out.append(
                        (
                            f"dp{spec_id}_{optimizer}_lr{lr:g}_den{density:g}_rt{route:g}",
                            pos,
                        )
                    )
                except Exception as exc:
                    print(
                        f"[lawnmower] dreamplace start {spec_id} failed: "
                        f"{type(exc).__name__}: {exc}",
                        flush=True,
                    )
                spec_id += 1
    return out


def _dreamplace_specs(count: int) -> list[dict[str, float | str]]:
    raw = os.environ.get("LAWNMOWER_DP_SPECS", "").strip()
    if not raw and env_flag("LAWNMOWER_PURE_MODE", "0"):
        raw = (
            "nesterov:0.035:3.0:1.35:0.12:0.00,"
            "nesterov:0.028:7.5:0.70:0.35:0.00,"
            "nesterov:0.026:5.0:0.85:0.25:0.00,"
            "adam:0.010:4.0:1.00:0.35:0.00,"
            "adam:0.014:6.0:0.80:0.20:0.00,"
            "adam:0.018:8.5:1.15:0.45:0.00,"
            "adamw:0.012:10.0:0.55:0.70:0.00,"
            "adam:0.008:3.5:1.25:0.20:0.03,"
            "adam:0.012:5.0:0.95:0.30:0.03,"
            "adam:0.016:7.0:0.75:0.45:0.03,"
            "adamw:0.010:9.0:0.65:0.55:0.03,"
            "nesterov:0.022:6.0:0.90:0.25:0.03,"
            "adam:0.006:4.0:1.45:0.15:0.06,"
            "adam:0.010:6.5:1.05:0.35:0.06,"
            "adam:0.014:9.5:0.70:0.60:0.06,"
            "adamw:0.009:12.0:0.50:0.80:0.06,"
            "nesterov:0.020:8.0:0.80:0.40:0.06,"
            "nesterov:0.018:11.0:0.60:0.60:0.06"
        )
    specs: list[dict[str, float | str]] = []
    for spec_id, part in enumerate(raw.split(",")):
        item = part.strip()
        if not item:
            continue
        fields = [field.strip() for field in item.split(":")]
        try:
            if len(fields) == 5:
                optimizer = os.environ.get("LAWNMOWER_DP_OPTIMIZER", "adam")
                lr, density, wire, overlap, route = fields
            elif len(fields) == 6:
                optimizer, lr, density, wire, overlap, route = fields
            else:
                raise ValueError("expected optimizer:lr:density:wire:overlap:route")
            specs.append(
                {
                    "id": str(spec_id),
                    "optimizer": str(optimizer),
                    "lr": float(lr),
                    "density": float(density),
                    "wire": float(wire),
                    "overlap": float(overlap),
                    "route": float(route),
                }
            )
        except Exception as exc:
            print(f"[lawnmower] bad DP spec {item!r}: {exc}", flush=True)
    return specs[: max(0, int(count))]


def _dreamplace_spec_starts(
    benchmark: Benchmark,
    base_np: np.ndarray,
    seed: int,
    specs: list[dict[str, float | str]],
    *,
    deadline: float | None = None,
) -> list[tuple[str, np.ndarray]]:
    iters = int(os.environ.get("LAWNMOWER_DP_ITERS", "120"))
    device = os.environ.get("LAWNMOWER_DP_DEVICE", "auto")
    out: list[tuple[str, np.ndarray]] = []
    for spec_id, spec in enumerate(specs):
        if _deadline_exceeded(deadline):
            break
        optimizer = str(spec["optimizer"])
        lr = float(spec["lr"])
        density = float(spec["density"])
        wire = float(spec["wire"])
        overlap = float(spec["overlap"])
        route = float(spec["route"])
        try:
            if env_flag("LAWNMOWER_PROGRESS", "0"):
                print(
                    f"[lawnmower] dreamplace spec {spec_id + 1}/{len(specs)} "
                    f"seed={seed} opt={optimizer} lr={lr:g} den={density:g}",
                    flush=True,
                )
            pos, _stats = dreamplace_init.build_dreamplace_seed(
                benchmark,
                base_seed=base_np,
                n_iters=iters,
                lr=lr,
                density_weight=density,
                wirelength_weight=wire,
                overlap_weight=overlap,
                route_weight=route,
                device_policy=device,
                optimizer=optimizer,
                seed=seed + 7919 * (spec_id + 1),
            )
            out.append(
                (
                    f"dp{spec_id}_{optimizer}_lr{lr:g}_den{density:g}_w{wire:g}_ov{overlap:g}_rt{route:g}",
                    pos,
                )
            )
        except Exception as exc:
            print(
                f"[lawnmower] dreamplace spec {spec_id} failed: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
    return out


def _xplace_start(benchmark: Benchmark, *, deadline: float | None = None) -> np.ndarray | None:
    min_remaining = float(os.environ.get("LAWNMOWER_XPLACE_MIN_REMAINING_SECONDS", "120"))
    timeout_s = _xplace_timeout_seconds(deadline, min_remaining)
    if timeout_s is not None and timeout_s <= 0.0:
        return None
    path = Path(
        os.environ.get(
            "LAWNMOWER_XPLACE_WRAPPER",
            "./run/xplace_v3.py",
        )
    )
    if not path.exists():
        return None
    try:
        pos = _run_xplace_wrapper(
            path,
            benchmark,
            seed=int(os.environ.get("LAWNMOWER_SEED", "7")),
            timeout_s=timeout_s,
            module_name="_lawnmower_xplace",
        )
        original = benchmark.macro_positions.detach().cpu().numpy().astype(np.float64)
        if (
            not env_flag("LAWNMOWER_XPLACE_KEEP_FALLBACK", "0")
            and pos.shape == original.shape
            and np.allclose(pos, original, rtol=0.0, atol=1.0e-6)
        ):
            print(
                f"[lawnmower] xplace wrapper {path} returned input fallback; skipped",
                flush=True,
            )
            return None
        return pos
    except Exception as exc:
        print(
            f"[lawnmower] xplace start failed: {type(exc).__name__}: {exc}",
            flush=True,
        )
        return None


def _xplace_starts(
    benchmark: Benchmark,
    seed: int,
    count: int,
    *,
    deadline: float | None = None,
) -> list[tuple[str, np.ndarray]]:
    if count <= 0:
        return []
    min_remaining = float(os.environ.get("LAWNMOWER_XPLACE_MIN_REMAINING_SECONDS", "120"))
    raw = os.environ.get("LAWNMOWER_XPLACE_WRAPPERS", "").strip()
    if not raw:
        raw = ",".join(
            [
                "./run/xplace_v1.py",
                "./run/xplace_v2.py",
                "./run/xplace_v3.py",
                "./run/xplace_v4.py",
                "./run/xplace_v5.py",
                "./run/xplace_v6.py",
                "./run/xplace_warm.py",
                "./run/route_aware_v37.py",
            ]
        )
    out: list[tuple[str, np.ndarray]] = []
    for idx, item in enumerate(part.strip() for part in raw.split(",") if part.strip()):
        if len(out) >= count:
            break
        timeout_s = _xplace_timeout_seconds(deadline, min_remaining)
        if timeout_s is not None and timeout_s <= 0.0:
            if env_flag("LAWNMOWER_PROGRESS", "0"):
                print(
                    "[lawnmower] xplace starts stopped for benchmark deadline reserve",
                    flush=True,
                )
            break
        path = Path(item)
        if not path.exists():
            continue
        try:
            pos = _run_xplace_wrapper(
                path,
                benchmark,
                seed=int(seed) + idx,
                timeout_s=timeout_s,
                module_name=f"_lawnmower_xplace_{idx}",
            )
            original = benchmark.macro_positions.detach().cpu().numpy().astype(np.float64)
            if (
                not env_flag("LAWNMOWER_XPLACE_KEEP_FALLBACK", "0")
                and pos.shape == original.shape
                and np.allclose(pos, original, rtol=0.0, atol=1.0e-6)
            ):
                print(
                    f"[lawnmower] xplace wrapper {path} returned input fallback; skipped",
                    flush=True,
                )
                continue
            out.append((f"xplace{idx}_{path.stem}", pos))
        except Exception as exc:
            print(
                f"[lawnmower] xplace wrapper {path} failed: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
    return out


def _xplace_timeout_seconds(deadline: float | None, min_remaining: float) -> float | None:
    max_wrapper = float(os.environ.get("LAWNMOWER_XPLACE_WRAPPER_MAX_SECONDS", "0") or "0")
    timeout_s: float | None = max_wrapper if max_wrapper > 0.0 else None
    if deadline is not None:
        remaining = _deadline_remaining(deadline) - max(0.0, float(min_remaining))
        if remaining <= 0.0:
            return 0.0
        timeout_s = remaining if timeout_s is None else min(timeout_s, remaining)
    return timeout_s


@contextmanager
def _clamped_subprocess_timeout(timeout_s: float | None):
    if timeout_s is None or not math.isfinite(float(timeout_s)):
        yield
        return
    cap = max(1.0e-3, float(timeout_s))
    original_run = subprocess.run

    def run_with_cap(*args, **kwargs):
        existing = kwargs.get("timeout")
        kwargs["timeout"] = cap if existing is None else min(float(existing), cap)
        return original_run(*args, **kwargs)

    subprocess.run = run_with_cap
    try:
        yield
    finally:
        subprocess.run = original_run


def _run_xplace_wrapper(
    path: Path,
    benchmark: Benchmark,
    *,
    seed: int,
    timeout_s: float | None,
    module_name: str,
) -> np.ndarray:
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not import {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    placer = mod.XPlacer(seed=int(seed))
    with _clamped_subprocess_timeout(timeout_s):
        tensor = placer.place(benchmark)
    if hasattr(tensor, "detach"):
        return tensor.detach().cpu().numpy().astype(np.float64)
    return np.asarray(tensor, dtype=np.float64)


def _prepare_start(
    ctx: _Context,
    start_np: np.ndarray,
    seed: int,
    *,
    deadline: float | None = None,
) -> np.ndarray:
    variants = _prepare_start_variants(ctx, start_np, seed, deadline=deadline)
    if not variants:
        return ctx.legalize(start_np)
    variants.sort(key=lambda item: (item[2], item[0]))
    return variants[0][1]


def _prepare_start_variants(
    ctx: _Context,
    start_np: np.ndarray,
    seed: int,
    *,
    deadline: float | None = None,
) -> list[tuple[str, np.ndarray, float]]:
    if not env_flag("LAWNMOWER_MULTI_LEGALIZE", "1"):
        candidate = ctx.legalize(start_np)
        return [("spiral", candidate, ctx.score(candidate))]
    default_methods = (
        ",".join(DEFAULT_PURE_LEGALIZE_METHODS)
        if env_flag("LAWNMOWER_PURE_MODE", "0")
        else "spiral"
    )
    methods = [
        item.strip()
        for item in os.environ.get(
            "LAWNMOWER_LEGALIZE_METHODS",
            default_methods,
        ).split(",")
        if item.strip()
    ]
    policies = [
        item.strip()
        for item in os.environ.get(
            "LAWNMOWER_LEGALIZE_POLICIES",
            ",".join(DEFAULT_LEGALIZE_POLICIES),
        ).split(",")
        if item.strip()
    ]
    scan_policies = [
        item.strip()
        for item in os.environ.get(
            "LAWNMOWER_SCAN_LEGALIZE_POLICIES",
            ",".join(DEFAULT_SCAN_LEGALIZE_POLICIES),
        ).split(",")
        if item.strip()
    ]
    variants: list[tuple[str, np.ndarray, float]] = []
    seen: set[tuple[int, ...]] = set()

    def add(label: str, candidate: np.ndarray) -> None:
        key = _slot_key_np(candidate, ctx.n_hard)
        if key in seen:
            return
        seen.add(key)
        variants.append((label, candidate, ctx.score(candidate)))

    add("spiral_default", ctx.legalize(start_np))
    for method_i, method in enumerate(methods):
        method_name = str(method).strip().lower()
        method_policies = (
            policies
            if method_name in {"spiral", "default", "robust"}
            else (scan_policies or policies[:1])
        )
        for policy_i, policy in enumerate(method_policies):
            if _deadline_exceeded(deadline):
                return variants
            with _temporary_env(
                {
                    "HIER_LEGALIZE_ORDER_POLICY": policy,
                    "HIER_LEGALIZE_ORDER_SEED": str(seed + method_i * 1009 + policy_i),
                }
            ):
                candidate = ctx.legalize_with_method(start_np, method)
            add(f"{method_name}_{policy}", candidate)
    return variants


def _ranked_indices(ctx: _Context, *, include_hard: bool) -> list[int]:
    soft = [i for i in range(ctx.n_hard, ctx.n_total) if not ctx.fixed[i]]
    hard = [i for i in range(ctx.n_hard) if include_hard and not ctx.fixed[i]]
    indices = soft + hard
    if not indices:
        indices = [i for i in range(ctx.n_total) if not ctx.fixed[i]]
    return sorted(indices, key=lambda i: (-ctx.degree[i], -ctx.sizes[i].prod(), i))


def _pair_polish_ranked_indices(
    ctx: _Context,
    proxy: _IncrementalProxy,
    *,
    include_hard: bool,
) -> list[int]:
    base = _ranked_indices(ctx, include_hard=include_hard)
    if not base:
        return base
    mode = os.environ.get(
        "LAWNMOWER_PAIR_POLISH_RANK",
        "hybrid" if _pure_move_default() == "1" else "degree",
    ).strip().lower()
    if mode in {"degree", "default"}:
        return base
    try:
        heat = _route_density_heat(proxy)
        macro_heat = np.asarray(
            [
                _macro_heat_at_grid(
                    heat,
                    proxy.pos[idx],
                    ctx.sizes[idx],
                    ctx.grid_w,
                    ctx.grid_h,
                )
                for idx in range(ctx.n_total)
            ],
            dtype=np.float64,
        )
    except Exception:
        return base

    area = ctx.sizes[:, 0] * ctx.sizes[:, 1]
    degree_scale = max(float(ctx.degree.max(initial=0.0)), engine.EPS)
    impact = macro_heat * (1.0 + ctx.degree / degree_scale) * np.sqrt(np.maximum(area, 1.0))
    hot = sorted(base, key=lambda i: (-float(impact[i]), -float(ctx.degree[i]), i))
    if mode in {"heat", "hot"}:
        return hot

    out: list[int] = []
    seen: set[int] = set()
    for a, b in zip(base, hot):
        if a not in seen:
            out.append(int(a))
            seen.add(int(a))
        if b not in seen:
            out.append(int(b))
            seen.add(int(b))
    for idx in base:
        if idx not in seen:
            out.append(int(idx))
            seen.add(int(idx))
    return out


def _connected_pairs(
    ctx: _Context,
    indices: list[int],
    *,
    max_pairs: int,
    top_k: int | None = None,
) -> list[tuple[int, int]]:
    if top_k is None:
        top_k = int(os.environ.get("LAWNMOWER_HESSIAN_TOP_K", "96"))
    idx = indices[: max(2, int(top_k))]
    net_sets = {i: set(int(n) for n in ctx.macro_to_nets[i]) for i in idx}
    pairs: list[tuple[int, int]] = []
    for a, i in enumerate(idx):
        for j in idx[a + 1 :]:
            if net_sets[i].intersection(net_sets[j]):
                pairs.append((i, j))
                if len(pairs) >= max_pairs:
                    return pairs
    if not pairs:
        for a, i in enumerate(idx):
            for j in idx[a + 1 :]:
                pairs.append((i, j))
                if len(pairs) >= max_pairs:
                    return pairs
    return pairs


def _parse_pair_modes(raw: str) -> set[str]:
    modes = {
        part.strip().lower()
        for part in str(raw).replace(";", ",").split(",")
        if part.strip()
    }
    if "one" in modes or "onesided" in modes or "one-sided" in modes:
        modes.update({"onei", "onej"})
        modes.difference_update({"one", "onesided", "one-sided"})
    valid = {"opposite", "same", "swap", "onei", "onej"}
    return modes.intersection(valid) or {"opposite"}


def _archive_family(label: str) -> str:
    text = str(label)
    for family in ("cd", "hessian", "pair", "swap", "sacd", "visual", "spread", "alns", "chain"):
        if text.startswith(f"{family}_") or f":{family}_" in text:
            return family
    return ""


def _pair_hpwl_screen_score(
    ctx: _Context,
    pos: np.ndarray,
    cur_hpwl: np.ndarray,
    i: int,
    j: int,
    new_xy: np.ndarray,
) -> tuple[float, np.ndarray] | None:
    trial = np.asarray(pos, dtype=np.float64).copy()
    trial[[int(i), int(j)]] = np.asarray(new_xy, dtype=np.float64).reshape((2, 2))
    trial = ctx.clamp(trial)
    if (int(i) < ctx.n_hard or int(j) < ctx.n_hard) and engine._has_hard_overlaps(
        trial[: ctx.n_hard],
        ctx.sizes[: ctx.n_hard],
        gap=0.0,
        use_float32=True,
    ):
        return None
    affected = sorted(
        {
            int(net_i)
            for macro_i in (int(i), int(j))
            for net_i in ctx.macro_to_nets[int(macro_i)]
        }
    )
    old_wl = 0.0
    new_wl = 0.0
    for net_i in affected:
        old_wl += float(cur_hpwl[net_i])
        new_wl += engine._net_hpwl_world(
            ctx.pin_owner,
            ctx.pin_offset,
            ctx.nets_pin_indices[net_i],
            trial,
            ctx.port_pos,
            ctx.n_total,
        )
    score = float((float(cur_hpwl.sum()) - old_wl + new_wl) / ctx.wl_norm)
    return score, trial


def _connected_group(ctx: _Context, anchor: int, limit: int) -> list[int]:
    group = [int(anchor)]
    seen = {int(anchor)}
    anchor_nets = sorted(
        (int(net_i) for net_i in ctx.macro_to_nets[int(anchor)]),
        key=lambda net_i: len(ctx.nets_pin_indices[net_i]) if net_i < len(ctx.nets_pin_indices) else 0,
    )
    for net_i in anchor_nets:
        if net_i >= len(ctx.nets_pin_indices):
            continue
        owners: list[int] = []
        for pin_idx in ctx.nets_pin_indices[net_i]:
            owner = int(ctx.pin_owner[int(pin_idx)])
            if 0 <= owner < ctx.n_total and not ctx.fixed[owner] and owner not in seen:
                owners.append(owner)
        owners.sort(key=lambda idx: (-ctx.degree[idx], -ctx.sizes[idx].prod(), idx))
        for owner in owners:
            seen.add(owner)
            group.append(owner)
            if len(group) >= limit:
                return group
    return group


def _directions(*, include_diagonal: bool) -> tuple[tuple[int, int], ...]:
    base = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    if include_diagonal:
        base.extend([(1, 1), (1, -1), (-1, 1), (-1, -1)])
    return tuple(base)


def _axis_scan_values(lo: float, hi: float, pitch: float, target: float) -> list[float]:
    lo = float(lo)
    hi = float(hi)
    pitch = max(engine.EPS, float(pitch))
    target = float(np.clip(float(target), lo, hi))
    if hi < lo:
        return [target]
    values = np.arange(lo, hi + 0.5 * pitch, pitch, dtype=np.float64)
    if values.size == 0 or values[-1] < hi - 1.0e-9:
        values = np.append(values, hi)
    values = np.append(values, target)
    values = np.unique(np.round(values, 9))
    values = values[(values >= lo - 1.0e-9) & (values <= hi + 1.0e-9)]
    if values.size == 0:
        return [target]
    return [float(np.clip(v, lo, hi)) for v in values.tolist()]


def _lawnmower_axis_order(values: Iterable[float], target: float) -> list[float]:
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return []
    start = min(range(len(ordered)), key=lambda i: (abs(ordered[i] - float(target)), i))
    return ordered[start:] + ordered[:start]


def _nearest_axis_order(values: Iterable[float], target: float) -> list[float]:
    return sorted((float(v) for v in values), key=lambda v: (abs(v - float(target)), v))


def _gpu_hpwl_screen_moves(
    ctx: _Context,
    pos: np.ndarray,
    indices: list[int],
    step: float,
    directions: tuple[tuple[int, int], ...],
    *,
    current_hpwl_sum: float,
    max_candidates: int,
    proxy: _IncrementalProxy | None = None,
    deadline: float | None = None,
) -> list[tuple[float, int, np.ndarray]]:
    """GPU first-stage screen for Lawnmower coordinate descent.

    AlanPMA's public stack uses cheap GPU screens before spending full proxy
    work on a much smaller move shortlist.  This function scores full
    pin-level HPWL of every one-macro CD candidate on CUDA.  In pure mode it
    also mixes in route/density heat candidates so the shortlist is not
    dominated by wirelength after HPWL has already converged.
    """

    if max_candidates <= 0 or not indices or not directions:
        return []
    try:
        if not torch.cuda.is_available():
            return []
    except Exception:
        return []
    if ctx.pin_owner.size == 0 or ctx.pin_net.size == 0 or ctx.num_nets <= 0:
        return []

    cand_idx: list[int] = []
    cand_xy: list[tuple[float, float]] = []
    for idx in indices:
        if _deadline_exceeded(deadline):
            break
        if ctx.fixed[int(idx)]:
            continue
        base = pos[int(idx)]
        for dx, dy in directions:
            nx = float(base[0] + float(dx) * float(step) * ctx.grid_w)
            ny = float(base[1] + float(dy) * float(step) * ctx.grid_h)
            nx = float(
                np.clip(
                    nx,
                    ctx.half_w[int(idx)] + engine.GAP,
                    ctx.cw - ctx.half_w[int(idx)] - engine.GAP,
                )
            )
            ny = float(
                np.clip(
                    ny,
                    ctx.half_h[int(idx)] + engine.GAP,
                    ctx.ch - ctx.half_h[int(idx)] - engine.GAP,
                )
            )
            if abs(nx - float(base[0])) <= 1.0e-12 and abs(ny - float(base[1])) <= 1.0e-12:
                continue
            cand_idx.append(int(idx))
            cand_xy.append((nx, ny))
    if not cand_idx:
        return []

    device = torch.device("cuda")
    chunk = max(1, int(os.environ.get("LAWNMOWER_GPU_HPWL_CHUNK", "384")))
    owner_cpu = np.asarray(ctx.pin_owner, dtype=np.int64)
    net_cpu = np.asarray(ctx.pin_net, dtype=np.int64)
    valid_pin_cpu = (net_cpu >= 0) & (net_cpu < ctx.num_nets)
    if not bool(valid_pin_cpu.any()):
        return []
    owner_cpu = owner_cpu[valid_pin_cpu]
    net_cpu = net_cpu[valid_pin_cpu]
    offset_cpu = np.asarray(ctx.pin_offset, dtype=np.float32)[valid_pin_cpu]

    owner = torch.as_tensor(owner_cpu, device=device, dtype=torch.long)
    net = torch.as_tensor(net_cpu, device=device, dtype=torch.long)
    offset = torch.as_tensor(offset_cpu, device=device, dtype=torch.float32)
    base_pos = torch.as_tensor(
        np.asarray(pos, dtype=np.float32),
        device=device,
        dtype=torch.float32,
    )
    if ctx.port_pos.size:
        port_pos = torch.as_tensor(
            np.asarray(ctx.port_pos, dtype=np.float32),
            device=device,
            dtype=torch.float32,
        )
    else:
        port_pos = torch.zeros((1, 2), device=device, dtype=torch.float32)

    is_macro = (owner >= 0) & (owner < ctx.n_total)
    safe_macro = torch.where(is_macro, owner, torch.zeros_like(owner))
    safe_port = torch.clamp(owner - ctx.n_total, min=0, max=max(0, int(ctx.port_pos.shape[0]) - 1))
    base_pin = torch.empty((owner.numel(), 2), device=device, dtype=torch.float32)
    base_pin[:, 0] = base_pos[safe_macro, 0] + offset[:, 0]
    base_pin[:, 1] = base_pos[safe_macro, 1] + offset[:, 1]
    if ctx.port_pos.size:
        base_pin = torch.where(is_macro[:, None], base_pin, port_pos[safe_port])

    records: list[tuple[float, int, np.ndarray]] = []
    fill_max = torch.finfo(torch.float32).min
    fill_min = torch.finfo(torch.float32).max
    num_nets = int(ctx.num_nets)
    for start in range(0, len(cand_idx), chunk):
        if _deadline_exceeded(deadline):
            break
        stop = min(len(cand_idx), start + chunk)
        idx_t = torch.as_tensor(cand_idx[start:stop], device=device, dtype=torch.long)
        xy_t = torch.as_tensor(cand_xy[start:stop], device=device, dtype=torch.float32)
        batch = int(idx_t.numel())
        pin_x = base_pin[:, 0].expand(batch, -1).clone()
        pin_y = base_pin[:, 1].expand(batch, -1).clone()

        moved_pin = owner.unsqueeze(0) == idx_t[:, None]
        if bool(moved_pin.any().detach().cpu()):
            pin_x = torch.where(
                moved_pin,
                xy_t[:, 0:1] + offset[:, 0].unsqueeze(0),
                pin_x,
            )
            pin_y = torch.where(
                moved_pin,
                xy_t[:, 1:2] + offset[:, 1].unsqueeze(0),
                pin_y,
            )

        net_idx = net.unsqueeze(0).expand(batch, -1)
        max_x = torch.full((batch, num_nets), fill_max, device=device, dtype=torch.float32)
        min_x = torch.full((batch, num_nets), fill_min, device=device, dtype=torch.float32)
        max_y = torch.full((batch, num_nets), fill_max, device=device, dtype=torch.float32)
        min_y = torch.full((batch, num_nets), fill_min, device=device, dtype=torch.float32)
        max_x.scatter_reduce_(1, net_idx, pin_x, reduce="amax", include_self=True)
        min_x.scatter_reduce_(1, net_idx, pin_x, reduce="amin", include_self=True)
        max_y.scatter_reduce_(1, net_idx, pin_y, reduce="amax", include_self=True)
        min_y.scatter_reduce_(1, net_idx, pin_y, reduce="amin", include_self=True)
        has_pin = max_x > fill_max * 0.5
        hpwl = torch.where(
            has_pin,
            (max_x - min_x) + (max_y - min_y),
            torch.zeros_like(max_x),
        ).sum(dim=1)
        # Keep the absolute HPWL score for deterministic ordering.  The current
        # sum is passed in so callers can preserve a delta-like scale in logs or
        # future hybrid rankers without recomputing the base value.
        scores = (hpwl - float(current_hpwl_sum)).detach().cpu().numpy()
        for local_i, score in enumerate(scores.tolist()):
            records.append(
                (
                    float(score),
                    int(cand_idx[start + local_i]),
                    np.asarray(cand_xy[start + local_i], dtype=np.float64),
                )
            )

    limit = max(1, int(max_candidates))
    records.sort(key=lambda item: (item[0], item[1], float(item[2][0]), float(item[2][1])))
    screen_proxy = os.environ.get(
        "LAWNMOWER_GPU_SCREEN_PROXY",
        "full" if _pure_move_default() == "1" else "hpwl",
    ).strip().lower()
    if proxy is not None and screen_proxy in {"full", "proxy", "density"}:
        ranked = _gpu_full_proxy_rank(
            ctx,
            pos,
            records,
            proxy,
            current_hpwl_sum=float(current_hpwl_sum),
            limit=limit,
            deadline=deadline,
        )
        if ranked:
            return ranked
    if (
        proxy is None
        or not env_flag("LAWNMOWER_GPU_HPWL_HEAT_MIX", "0")
        or not records
    ):
        return records[:limit]

    try:
        heat = _route_density_heat(proxy)
        density = proxy.den_eval.occupied.astype(np.float64, copy=False) / max(
            proxy.den_eval.grid_area,
            engine.EPS,
        )
        hotspot = heat + float(os.environ.get("LAWNMOWER_GPU_HEAT_DENSITY_WEIGHT", "0.75")) * density
        pad = np.pad(hotspot, 1, mode="edge")
        hotspot = (
            pad[:-2, 1:-1]
            + pad[1:-1, :-2]
            + 4.0 * pad[1:-1, 1:-1]
            + pad[1:-1, 2:]
            + pad[2:, 1:-1]
        ) / 8.0
    except Exception:
        return records[:limit]

    area = ctx.sizes[:, 0] * ctx.sizes[:, 1]
    old_heat_cache: dict[int, float] = {}
    scored: list[tuple[float, float, float, int, np.ndarray]] = []
    min_dim = max(engine.EPS, min(ctx.cw, ctx.ch))
    for hpwl_delta, idx, xy in records:
        idx = int(idx)
        old_heat = old_heat_cache.get(idx)
        if old_heat is None:
            old_heat = _macro_heat_at_grid(
                hotspot,
                pos[idx],
                ctx.sizes[idx],
                ctx.grid_w,
                ctx.grid_h,
            )
            old_heat_cache[idx] = old_heat
        new_heat = _macro_heat_at_grid(
            hotspot,
            xy,
            ctx.sizes[idx],
            ctx.grid_w,
            ctx.grid_h,
        )
        heat_gain = (old_heat - new_heat) * math.sqrt(max(float(area[idx]), 1.0))
        move_norm = float(np.linalg.norm(np.asarray(xy, dtype=np.float64) - pos[idx])) / min_dim
        scored.append((float(hpwl_delta), float(heat_gain), move_norm, idx, xy))

    gain_values = np.asarray([abs(item[1]) for item in scored], dtype=np.float64)
    heat_norm = float(np.percentile(gain_values, 80)) if gain_values.size else 1.0
    heat_norm = max(heat_norm, engine.EPS)
    heat_weight = float(os.environ.get("LAWNMOWER_GPU_HEAT_MIX_WEIGHT", "0.35"))
    move_weight = float(os.environ.get("LAWNMOWER_GPU_HEAT_MOVE_WEIGHT", "0.015"))

    def hybrid_key(item: tuple[float, float, float, int, np.ndarray]) -> tuple[float, float, int, float, float]:
        hpwl_delta, heat_gain, move_norm, idx, xy = item
        hybrid = (hpwl_delta / max(ctx.wl_norm, engine.EPS)) - heat_weight * (heat_gain / heat_norm)
        hybrid += move_weight * move_norm
        return (hybrid, hpwl_delta, idx, float(xy[0]), float(xy[1]))

    def hpwl_key(item: tuple[float, float, float, int, np.ndarray]) -> tuple[float, int, float, float]:
        hpwl_delta, _heat_gain, _move_norm, idx, xy = item
        return (hpwl_delta, idx, float(xy[0]), float(xy[1]))

    def heat_key(item: tuple[float, float, float, int, np.ndarray]) -> tuple[float, float, int, float, float]:
        hpwl_delta, heat_gain, _move_norm, idx, xy = item
        return (-heat_gain, hpwl_delta, idx, float(xy[0]), float(xy[1]))

    hybrid_keep = max(1, int(limit * float(os.environ.get("LAWNMOWER_GPU_HEAT_HYBRID_FRAC", "0.40"))))
    heat_keep = max(1, int(limit * float(os.environ.get("LAWNMOWER_GPU_HEAT_ONLY_FRAC", "0.30"))))
    selected: list[tuple[float, int, np.ndarray]] = []
    seen: set[tuple[int, int, int]] = set()

    def add_items(
        items: Iterable[tuple[float, float, float, int, np.ndarray]],
        count: int,
        *,
        use_hybrid_score: bool,
    ) -> None:
        added = 0
        for hpwl_delta, heat_gain, move_norm, idx, xy in items:
            if added >= count or len(selected) >= limit:
                return
            key = (int(idx), int(round(float(xy[0]) * 1000.0)), int(round(float(xy[1]) * 1000.0)))
            if key in seen:
                continue
            seen.add(key)
            score = float(hpwl_delta)
            if use_hybrid_score:
                score = (score / max(ctx.wl_norm, engine.EPS)) - heat_weight * (heat_gain / heat_norm)
                score += move_weight * move_norm
            selected.append((score, int(idx), np.asarray(xy, dtype=np.float64)))
            added += 1

    add_items(sorted(scored, key=hybrid_key), hybrid_keep, use_hybrid_score=True)
    positive_heat = [item for item in scored if item[1] > 0.0]
    add_items(sorted(positive_heat, key=heat_key), heat_keep, use_hybrid_score=True)
    add_items(sorted(scored, key=hpwl_key), limit, use_hybrid_score=False)
    return selected[:limit]


def _gpu_full_proxy_rank(
    ctx: _Context,
    pos: np.ndarray,
    records: list[tuple[float, int, np.ndarray]],
    proxy: _IncrementalProxy,
    *,
    current_hpwl_sum: float,
    limit: int,
    deadline: float | None = None,
) -> list[tuple[float, int, np.ndarray]]:
    """Rank one-macro CD candidates with a batched proxy on CUDA.

    This is not a replacement for the exact incremental evaluator.  It is the
    Lawnmower-style first-stage screen: exact batched pin HPWL from the caller,
    batched density-top cost, and a route/density heat congestion term.  The
    shortlisted moves still go through `_IncrementalProxy.evaluate_move`.
    """

    if not records or limit <= 0:
        return []
    try:
        if not torch.cuda.is_available():
            return []
    except Exception:
        return []
    device = torch.device("cuda")
    chunk = max(1, int(os.environ.get("LAWNMOWER_GPU_FULL_CHUNK", "512")))
    cand_idx_np = np.asarray([int(item[1]) for item in records], dtype=np.int64)
    cand_xy_np = np.asarray([item[2] for item in records], dtype=np.float32)
    hpwl_delta_np = np.asarray([float(item[0]) for item in records], dtype=np.float32)

    sizes_t = torch.as_tensor(ctx.sizes, device=device, dtype=torch.float32)
    pos_t = torch.as_tensor(np.asarray(pos, dtype=np.float32), device=device, dtype=torch.float32)
    occ_t = torch.as_tensor(
        np.asarray(proxy.den_eval.occupied, dtype=np.float32),
        device=device,
        dtype=torch.float32,
    )
    rows = int(proxy.den_eval.grid_row)
    cols = int(proxy.den_eval.grid_col)
    xs0 = torch.arange(cols, device=device, dtype=torch.float32) * float(proxy.den_eval.grid_w)
    xs1 = xs0 + float(proxy.den_eval.grid_w)
    ys0 = torch.arange(rows, device=device, dtype=torch.float32) * float(proxy.den_eval.grid_h)
    ys1 = ys0 + float(proxy.den_eval.grid_h)
    grid_area = float(proxy.den_eval.grid_area)
    top_count = max(1, min(int(proxy.den_eval.top_count), rows * cols))

    heat_np = _route_density_heat(proxy)
    heat_t = torch.as_tensor(np.asarray(heat_np, dtype=np.float32), device=device)
    area_np = ctx.sizes[:, 0] * ctx.sizes[:, 1]
    area_t = torch.as_tensor(np.asarray(area_np, dtype=np.float32), device=device)
    current_cong = float(proxy.cong_eval.current_cost)
    cong_heat_weight = float(os.environ.get("LAWNMOWER_GPU_FULL_CONG_HEAT_WEIGHT", "0.18"))
    move_weight = float(os.environ.get("LAWNMOWER_GPU_FULL_MOVE_WEIGHT", "0.006"))
    scores_all: list[tuple[float, int, np.ndarray]] = []

    def overlap_area(idx_t: torch.Tensor, xy_t: torch.Tensor) -> torch.Tensor:
        wh = sizes_t[idx_t]
        lx = xy_t[:, 0:1] - 0.5 * wh[:, 0:1]
        ux = xy_t[:, 0:1] + 0.5 * wh[:, 0:1]
        ly = xy_t[:, 1:2] - 0.5 * wh[:, 1:2]
        uy = xy_t[:, 1:2] + 0.5 * wh[:, 1:2]
        ox = (torch.minimum(ux, xs1[None, :]) - torch.maximum(lx, xs0[None, :])).clamp_min(0.0)
        oy = (torch.minimum(uy, ys1[None, :]) - torch.maximum(ly, ys0[None, :])).clamp_min(0.0)
        return oy[:, :, None] * ox[:, None, :]

    with torch.no_grad():
        for start in range(0, len(records), chunk):
            if _deadline_exceeded(deadline):
                break
            stop = min(len(records), start + chunk)
            idx_t = torch.as_tensor(cand_idx_np[start:stop], device=device, dtype=torch.long)
            xy_t = torch.as_tensor(cand_xy_np[start:stop], device=device, dtype=torch.float32)
            old_xy_t = pos_t[idx_t]
            hpwl_delta_t = torch.as_tensor(
                hpwl_delta_np[start:stop],
                device=device,
                dtype=torch.float32,
            )

            old_area = overlap_area(idx_t, old_xy_t)
            new_area = overlap_area(idx_t, xy_t)
            occ = (occ_t[None, :, :] - old_area + new_area).clamp_min(0.0)
            density = (occ / max(grid_area, engine.EPS)).flatten(1)
            den_cost = 0.5 * torch.topk(density, top_count, dim=1).values.mean(dim=1)

            old_area_sum = old_area.flatten(1).sum(dim=1).clamp_min(1.0e-12)
            new_area_sum = new_area.flatten(1).sum(dim=1).clamp_min(1.0e-12)
            old_heat = (old_area * heat_t[None, :, :]).flatten(1).sum(dim=1) / old_area_sum
            new_heat = (new_area * heat_t[None, :, :]).flatten(1).sum(dim=1) / new_area_sum
            heat_gain = (old_heat - new_heat) * torch.sqrt(area_t[idx_t].clamp_min(1.0))
            heat_norm = torch.quantile(heat_gain.abs(), 0.80).clamp_min(1.0e-6)
            cong_cost = (
                torch.full_like(den_cost, current_cong)
                - float(cong_heat_weight) * heat_gain / heat_norm
            ).clamp_min(0.0)

            wl_cost = (float(current_hpwl_sum) + hpwl_delta_t) / max(ctx.wl_norm, engine.EPS)
            move_norm = torch.linalg.norm(xy_t - old_xy_t, dim=1) / max(
                engine.EPS,
                min(ctx.cw, ctx.ch),
            )
            score_t = (
                float(proxy.wl_scale) * wl_cost
                + float(proxy.density_weight) * den_cost
                + float(proxy.congestion_weight) * cong_cost
                + float(move_weight) * move_norm
            )
            score_np = score_t.detach().cpu().numpy()
            for local_i, score in enumerate(score_np.tolist()):
                rec_i = start + local_i
                scores_all.append(
                    (
                        float(score),
                        int(cand_idx_np[rec_i]),
                        np.asarray(cand_xy_np[rec_i], dtype=np.float64),
                    )
                )

    scores_all.sort(key=lambda item: (item[0], item[1], float(item[2][0]), float(item[2][1])))
    return scores_all[: max(1, int(limit))]


def _macro_overlap_area_torch(
    xy_t: torch.Tensor,
    sizes_t: torch.Tensor,
    xs0: torch.Tensor,
    xs1: torch.Tensor,
    ys0: torch.Tensor,
    ys1: torch.Tensor,
) -> torch.Tensor:
    lx = xy_t[:, 0:1] - 0.5 * sizes_t[:, 0:1]
    ux = xy_t[:, 0:1] + 0.5 * sizes_t[:, 0:1]
    ly = xy_t[:, 1:2] - 0.5 * sizes_t[:, 1:2]
    uy = xy_t[:, 1:2] + 0.5 * sizes_t[:, 1:2]
    ox = (torch.minimum(ux, xs1[None, :]) - torch.maximum(lx, xs0[None, :])).clamp_min(0.0)
    oy = (torch.minimum(uy, ys1[None, :]) - torch.maximum(ly, ys0[None, :])).clamp_min(0.0)
    return oy[:, :, None] * ox[:, None, :]


def _gpu_full_pair_rank(
    ctx: _Context,
    pos: np.ndarray,
    records: list[tuple[float, str, int, int, np.ndarray]],
    proxy: _IncrementalProxy,
    *,
    limit: int,
) -> list[tuple[float, str, int, int, np.ndarray]]:
    if not records or limit <= 0:
        return []
    try:
        if not torch.cuda.is_available():
            return []
    except Exception:
        return []

    device = torch.device("cuda")
    chunk = max(1, int(os.environ.get("LAWNMOWER_GPU_PAIR_FULL_CHUNK", "384")))
    pair_idx_np = np.asarray([[int(item[2]), int(item[3])] for item in records], dtype=np.int64)
    new_xy_np = np.asarray([item[4] for item in records], dtype=np.float32)
    hpwl_score_np = np.asarray([float(item[0]) for item in records], dtype=np.float32)

    sizes_t = torch.as_tensor(ctx.sizes, device=device, dtype=torch.float32)
    pos_t = torch.as_tensor(np.asarray(pos, dtype=np.float32), device=device, dtype=torch.float32)
    occ_t = torch.as_tensor(
        np.asarray(proxy.den_eval.occupied, dtype=np.float32),
        device=device,
        dtype=torch.float32,
    )
    rows_n = int(proxy.den_eval.grid_row)
    cols_n = int(proxy.den_eval.grid_col)
    xs0 = torch.arange(cols_n, device=device, dtype=torch.float32) * float(proxy.den_eval.grid_w)
    xs1 = xs0 + float(proxy.den_eval.grid_w)
    ys0 = torch.arange(rows_n, device=device, dtype=torch.float32) * float(proxy.den_eval.grid_h)
    ys1 = ys0 + float(proxy.den_eval.grid_h)
    grid_area = float(proxy.den_eval.grid_area)
    top_count = max(1, min(int(proxy.den_eval.top_count), rows_n * cols_n))
    heat_t = torch.as_tensor(np.asarray(_route_density_heat(proxy), dtype=np.float32), device=device)
    area_t = torch.as_tensor(
        np.asarray(ctx.sizes[:, 0] * ctx.sizes[:, 1], dtype=np.float32),
        device=device,
    )
    current_cong = float(proxy.cong_eval.current_cost)
    heat_weight = float(os.environ.get("LAWNMOWER_GPU_PAIR_CONG_HEAT_WEIGHT", "0.18"))
    move_weight = float(os.environ.get("LAWNMOWER_GPU_PAIR_MOVE_WEIGHT", "0.006"))
    scored: list[tuple[float, int]] = []

    with torch.no_grad():
        for start in range(0, len(records), chunk):
            stop = min(len(records), start + chunk)
            idx_t = torch.as_tensor(pair_idx_np[start:stop], device=device, dtype=torch.long)
            new_xy_t = torch.as_tensor(new_xy_np[start:stop], device=device, dtype=torch.float32)
            hpwl_t = torch.as_tensor(hpwl_score_np[start:stop], device=device, dtype=torch.float32)
            old_xy_t = pos_t[idx_t]

            old0 = _macro_overlap_area_torch(old_xy_t[:, 0, :], sizes_t[idx_t[:, 0]], xs0, xs1, ys0, ys1)
            old1 = _macro_overlap_area_torch(old_xy_t[:, 1, :], sizes_t[idx_t[:, 1]], xs0, xs1, ys0, ys1)
            new0 = _macro_overlap_area_torch(new_xy_t[:, 0, :], sizes_t[idx_t[:, 0]], xs0, xs1, ys0, ys1)
            new1 = _macro_overlap_area_torch(new_xy_t[:, 1, :], sizes_t[idx_t[:, 1]], xs0, xs1, ys0, ys1)
            occ = (occ_t[None, :, :] - old0 - old1 + new0 + new1).clamp_min(0.0)
            density = (occ / max(grid_area, engine.EPS)).flatten(1)
            den_cost = 0.5 * torch.topk(density, top_count, dim=1).values.mean(dim=1)

            def heat_avg(area_grid: torch.Tensor) -> torch.Tensor:
                denom = area_grid.flatten(1).sum(dim=1).clamp_min(1.0e-12)
                return (area_grid * heat_t[None, :, :]).flatten(1).sum(dim=1) / denom

            heat_gain0 = (heat_avg(old0) - heat_avg(new0)) * torch.sqrt(area_t[idx_t[:, 0]].clamp_min(1.0))
            heat_gain1 = (heat_avg(old1) - heat_avg(new1)) * torch.sqrt(area_t[idx_t[:, 1]].clamp_min(1.0))
            heat_gain = heat_gain0 + heat_gain1
            heat_norm = torch.quantile(heat_gain.abs(), 0.80).clamp_min(1.0e-6)
            cong_cost = (
                torch.full_like(den_cost, current_cong)
                - float(heat_weight) * heat_gain / heat_norm
            ).clamp_min(0.0)
            move_norm = torch.linalg.norm(new_xy_t - old_xy_t, dim=2).sum(dim=1) / max(
                engine.EPS,
                min(ctx.cw, ctx.ch),
            )
            score_t = (
                float(proxy.wl_scale) * hpwl_t
                + float(proxy.density_weight) * den_cost
                + float(proxy.congestion_weight) * cong_cost
                + float(move_weight) * move_norm
            )
            for local_i, score in enumerate(score_t.detach().cpu().numpy().tolist()):
                scored.append((float(score), start + local_i))

    out: list[tuple[float, str, int, int, np.ndarray]] = []
    for score, rec_i in sorted(
        scored,
        key=lambda item: (
            item[0],
            records[item[1]][1],
            records[item[1]][2],
            records[item[1]][3],
        ),
    )[: max(1, int(limit))]:
        _old_score, label, i, j, new_xy = records[rec_i]
        out.append((float(score), label, int(i), int(j), np.asarray(new_xy, dtype=np.float64)))
    return out


def _route_density_heat(proxy: _IncrementalProxy) -> np.ndarray:
    cong = proxy.cong_eval
    heat = np.maximum(
        cong.v_route + cong.v_macro,
        cong.h_route + cong.h_macro,
    ).astype(np.float64, copy=True)
    den = proxy.den_eval
    if getattr(den, "occupied", None) is not None:
        heat += 0.25 * (den.occupied.astype(np.float64, copy=False) / max(den.grid_area, engine.EPS))
    for _ in range(2):
        pad = np.pad(heat, 1, mode="edge")
        heat = (
            pad[:-2, :-2]
            + 2.0 * pad[:-2, 1:-1]
            + pad[:-2, 2:]
            + 2.0 * pad[1:-1, :-2]
            + 4.0 * pad[1:-1, 1:-1]
            + 2.0 * pad[1:-1, 2:]
            + pad[2:, :-2]
            + 2.0 * pad[2:, 1:-1]
            + pad[2:, 2:]
        ) / 16.0
    return heat


def _density_spread_records(
    ctx: _Context,
    pos: np.ndarray,
    proxy: _IncrementalProxy,
    *,
    hot_k: int,
    cool_k: int,
    per_macro: int,
    variant: int,
    include_soft: bool,
    legalize_overlap: bool,
    deadline: float | None,
) -> list[tuple[float, str, np.ndarray]]:
    heat = _route_density_heat(proxy)
    density = proxy.den_eval.occupied.astype(np.float64, copy=False) / max(
        proxy.den_eval.grid_area,
        engine.EPS,
    )
    # Use a denser hotspot map than visual LNS: ibm02's remaining gap after CD
    # is mostly top-bin density and congestion, so emphasize both.
    hotspot = heat + 0.75 * density
    for _ in range(1):
        pad = np.pad(hotspot, 1, mode="edge")
        hotspot = (
            pad[:-2, 1:-1]
            + pad[1:-1, :-2]
            + 4.0 * pad[1:-1, 1:-1]
            + pad[1:-1, 2:]
            + pad[2:, 1:-1]
        ) / 8.0
    grad_y, grad_x = np.gradient(hotspot, ctx.grid_h, ctx.grid_w)
    cur = np.asarray(pos, dtype=np.float64)
    movable = [
        int(idx)
        for idx in range(ctx.n_total if include_soft else ctx.n_hard)
        if not ctx.fixed[int(idx)]
    ]
    if not movable:
        return []

    area = ctx.sizes[:, 0] * ctx.sizes[:, 1]
    macro_heat = np.asarray(
        [
            _macro_heat_at_grid(
                hotspot,
                cur[idx],
                ctx.sizes[idx],
                ctx.grid_w,
                ctx.grid_h,
            )
            for idx in range(ctx.n_total)
        ],
        dtype=np.float64,
    )
    degree_norm = ctx.degree / max(float(ctx.degree.max(initial=0.0)), engine.EPS)
    impact = macro_heat * (1.0 + 0.35 * degree_norm) * np.sqrt(np.maximum(area, 1.0))
    movable_set = set(movable)
    hot = [
        idx
        for idx in np.argsort(-impact, kind="mergesort").tolist()
        if idx in movable_set
    ][: max(1, min(len(movable), int(hot_k)))]
    if not hot:
        return []

    cool_cells = _cool_route_cells_grid(
        hotspot,
        ctx.cw,
        ctx.ch,
        limit=max(1, int(cool_k)),
    )
    anchors = _all_macro_anchor_vectors(ctx, cur)
    min_dim = min(ctx.cw, ctx.ch)
    center = np.asarray([0.5 * ctx.cw, 0.5 * ctx.ch], dtype=np.float64)
    variant_i = max(0, int(variant))
    records: list[tuple[float, str, np.ndarray]] = []
    seen: set[tuple[int, ...]] = {_slot_key_all_np(cur)}
    max_keep = max(1, int(hot_k) * max(1, int(per_macro)))

    def trim_records() -> None:
        if len(records) <= max_keep:
            return
        records.sort(key=lambda item: (-item[0], item[1]))
        del records[max_keep:]

    def add_record(label: str, idx: int, target: np.ndarray, pred_bias: float = 0.0) -> None:
        candidate = cur.copy()
        target = np.asarray(target, dtype=np.float64).copy()
        half_w = float(ctx.half_w[idx])
        half_h = float(ctx.half_h[idx])
        target[0] = float(np.clip(target[0], half_w + engine.GAP, ctx.cw - half_w - engine.GAP))
        target[1] = float(np.clip(target[1], half_h + engine.GAP, ctx.ch - half_h - engine.GAP))
        if float(np.linalg.norm(target - cur[idx])) < 0.001 * min_dim:
            return
        candidate[idx] = target
        if idx < ctx.n_hard and _has_hard_overlap_np(ctx, candidate):
            if not legalize_overlap:
                return
            candidate = ctx.legalize(candidate)
            if _has_hard_overlap_np(ctx, candidate):
                return
            target = candidate[idx]
        key = _slot_key_all_np(candidate)
        if key in seen:
            return
        seen.add(key)
        old_heat = _macro_heat_at_grid(hotspot, cur[idx], ctx.sizes[idx], ctx.grid_w, ctx.grid_h)
        new_heat = _macro_heat_at_grid(hotspot, target, ctx.sizes[idx], ctx.grid_w, ctx.grid_h)
        heat_gain = (old_heat - new_heat) * math.sqrt(max(float(area[idx]), 1.0))
        anchor_target = cur[idx] + anchors[idx]
        old_anchor = float(np.linalg.norm(cur[idx] - anchor_target))
        new_anchor = float(np.linalg.norm(target - anchor_target))
        anchor_gain = (old_anchor - new_anchor) / max(min_dim, engine.EPS)
        move_penalty = float(np.linalg.norm(target - cur[idx])) / max(min_dim, engine.EPS)
        pred = heat_gain + 0.10 * math.sqrt(max(1.0, float(ctx.degree[idx]))) * anchor_gain
        pred -= 0.012 * move_penalty
        pred += float(pred_bias)
        if math.isfinite(pred):
            records.append((float(pred), label, candidate))

    def add_group_record(
        label: str,
        indices: list[int],
        targets: np.ndarray,
        pred_bias: float = 0.0,
    ) -> None:
        if not indices:
            return
        idx_arr = [int(idx) for idx in indices if not ctx.fixed[int(idx)]]
        if len(idx_arr) != len(indices):
            return
        targets = np.asarray(targets, dtype=np.float64).reshape((len(idx_arr), 2)).copy()
        candidate = cur.copy()
        total_move = 0.0
        for local_i, idx in enumerate(idx_arr):
            targets[local_i, 0] = float(
                np.clip(
                    targets[local_i, 0],
                    ctx.half_w[idx] + engine.GAP,
                    ctx.cw - ctx.half_w[idx] - engine.GAP,
                )
            )
            targets[local_i, 1] = float(
                np.clip(
                    targets[local_i, 1],
                    ctx.half_h[idx] + engine.GAP,
                    ctx.ch - ctx.half_h[idx] - engine.GAP,
                )
            )
            total_move += float(np.linalg.norm(targets[local_i] - cur[idx]))
            candidate[idx] = targets[local_i]
        if total_move < 0.001 * min_dim:
            return
        if any(idx < ctx.n_hard for idx in idx_arr) and _has_hard_overlap_np(ctx, candidate):
            if not legalize_overlap:
                return
            candidate = ctx.legalize(candidate)
            if _has_hard_overlap_np(ctx, candidate):
                return
            targets = candidate[idx_arr]
        key = _slot_key_all_np(candidate)
        if key in seen:
            return
        seen.add(key)

        old_hot = 0.0
        new_hot = 0.0
        old_den = 0.0
        new_den = 0.0
        old_anchor_dist = 0.0
        new_anchor_dist = 0.0
        degree_sum = 0.0
        for local_i, idx in enumerate(idx_arr):
            area_scale = math.sqrt(max(float(area[idx]), 1.0))
            old_hot += _macro_heat_at_grid(
                hotspot,
                cur[idx],
                ctx.sizes[idx],
                ctx.grid_w,
                ctx.grid_h,
            ) * area_scale
            new_hot += _macro_heat_at_grid(
                hotspot,
                targets[local_i],
                ctx.sizes[idx],
                ctx.grid_w,
                ctx.grid_h,
            ) * area_scale
            old_den += _macro_heat_at_grid(
                density,
                cur[idx],
                ctx.sizes[idx],
                ctx.grid_w,
                ctx.grid_h,
            ) * area_scale
            new_den += _macro_heat_at_grid(
                density,
                targets[local_i],
                ctx.sizes[idx],
                ctx.grid_w,
                ctx.grid_h,
            ) * area_scale
            anchor_target = cur[idx] + anchors[idx]
            old_anchor_dist += float(np.linalg.norm(cur[idx] - anchor_target))
            new_anchor_dist += float(np.linalg.norm(targets[local_i] - anchor_target))
            degree_sum += float(ctx.degree[idx])

        heat_gain = old_hot - new_hot
        den_gain = old_den - new_den
        anchor_gain = (old_anchor_dist - new_anchor_dist) / max(min_dim, engine.EPS)
        move_penalty = total_move / (max(1, len(idx_arr)) * max(min_dim, engine.EPS))
        pred = heat_gain + 0.35 * den_gain
        pred += 0.07 * math.sqrt(max(1.0, degree_sum)) * anchor_gain
        pred -= 0.014 * move_penalty
        pred += float(pred_bias)
        if math.isfinite(pred):
            records.append((float(pred), label, candidate))

    compass = (
        (1.0, 0.0),
        (-1.0, 0.0),
        (0.0, 1.0),
        (0.0, -1.0),
        (1.0, 1.0),
        (1.0, -1.0),
        (-1.0, 1.0),
        (-1.0, -1.0),
    )
    step_fracs = (0.012, 0.02, 0.032, 0.05, 0.08, 0.12, 0.18)
    if variant_i:
        scale = 1.0 + 0.08 * ((variant_i % 5) - 2)
        step_fracs = tuple(float(np.clip(v * scale, 0.006, 0.24)) for v in step_fracs)

    hot_budget = max(1, int(per_macro))
    for hot_rank, idx in enumerate(hot):
        if _deadline_exceeded(deadline):
            break
        half_w = float(ctx.half_w[idx])
        half_h = float(ctx.half_h[idx])
        added_before = len(records)
        row, col = _point_cell_grid(cur[idx], ctx.grid_w, ctx.grid_h, hotspot.shape[0], hotspot.shape[1])
        grad = np.asarray([grad_x[row, col], grad_y[row, col]], dtype=np.float64)
        dirs = _route_visual_dirs(grad)
        for vec in (anchors[idx], cur[idx] - center, center - cur[idx]):
            norm = float(np.linalg.norm(vec))
            if norm > 1.0e-9:
                dirs.append(tuple((vec / norm).tolist()))
        dirs.extend(compass)
        dirs = _dedupe_unit_dirs(dirs)
        if dirs:
            offset = (variant_i + hot_rank) % len(dirs)
            dirs = dirs[offset:] + dirs[:offset]

        for frac in step_fracs:
            if _deadline_exceeded(deadline) or len(records) - added_before >= hot_budget:
                break
            delta = float(frac) * min_dim
            for dx, dy in dirs[:8]:
                if _deadline_exceeded(deadline) or len(records) - added_before >= hot_budget:
                    break
                target = cur[idx] + delta * np.asarray([float(dx), float(dy)], dtype=np.float64)
                add_record(f"grad_{idx}_{frac:g}_{dx:g}_{dy:g}", idx, target)

        if len(records) - added_before < hot_budget:
            start = (variant_i * 17 + hot_rank * 3) % max(1, len(cool_cells))
            ordered_cells = cool_cells[start:] + cool_cells[:start]
            added = len(records) - added_before
            for _cell_heat, tx, ty, row_i, col_i in ordered_cells:
                if _deadline_exceeded(deadline) or added >= hot_budget:
                    break
                tx = float(np.clip(tx, half_w + engine.GAP, ctx.cw - half_w - engine.GAP))
                ty = float(np.clip(ty, half_h + engine.GAP, ctx.ch - half_h - engine.GAP))
                before = len(records)
                add_record(
                    f"cool_{idx}_{row_i}_{col_i}",
                    idx,
                    np.asarray([tx, ty], dtype=np.float64),
                    pred_bias=0.01,
                )
                if len(records) > before:
                    added += 1
        trim_records()

    if env_flag("LAWNMOWER_SPREAD_GROUPS", _pure_move_default()) and ctx.n_hard > 1:
        hard_neighbors = _hard_neighbor_lists(ctx)
        group_hot = [idx for idx in hot if 0 <= idx < ctx.n_hard and not ctx.fixed[idx]]
        group_hot_k = max(
            1,
            int(
                os.environ.get(
                    "LAWNMOWER_SPREAD_GROUP_HOT_K",
                    str(max(4, min(len(group_hot), max(1, int(hot_k) // 6)))),
                )
            ),
        )
        group_per_hot = max(1, int(os.environ.get("LAWNMOWER_SPREAD_GROUP_PER_HOT", "8")))
        group_neighbor_k = max(1, int(os.environ.get("LAWNMOWER_SPREAD_GROUP_NEIGHBORS", "5")))
        group_target_k = max(1, int(os.environ.get("LAWNMOWER_SPREAD_GROUP_TARGETS", "5")))
        group_steps = tuple(
            float(step)
            for step in _parse_float_list(
                os.environ.get("LAWNMOWER_SPREAD_GROUP_STEPS", "0.008,0.014,0.024,0.04,0.065")
            )
            if float(step) > 0.0
        ) or (0.01, 0.02, 0.04)
        group_scales = tuple(
            float(scale)
            for scale in _parse_float_list(
                os.environ.get("LAWNMOWER_SPREAD_GROUP_SCALES", "1.06,1.12,1.20")
            )
            if float(scale) > 1.0
        )

        for hot_rank, idx in enumerate(group_hot[:group_hot_k]):
            if _deadline_exceeded(deadline):
                break
            added_before = len(records)
            nbrs = [
                int(nbr)
                for nbr, _weight in hard_neighbors[idx][: max(1, group_neighbor_k)]
                if int(nbr) != idx and not ctx.fixed[int(nbr)]
            ]
            if not nbrs:
                continue
            groups: list[tuple[int, ...]] = []
            for nbr in nbrs[: min(len(nbrs), 3)]:
                groups.append((idx, int(nbr)))
            if len(nbrs) >= 2:
                groups.append((idx, int(nbrs[0]), int(nbrs[1])))
            if len(nbrs) >= 3:
                groups.append((idx, int(nbrs[0]), int(nbrs[1]), int(nbrs[2])))

            # Keep only compact connected groups; wide groups tend to create
            # illegal translations and waste exact-gating slots.
            compact_groups: list[tuple[float, tuple[int, ...]]] = []
            for group in groups:
                pts = cur[list(group)]
                spread = float(np.max(np.linalg.norm(pts - pts.mean(axis=0), axis=1)))
                link_score = 0.0
                tail = set(group[1:])
                for nbr, weight in hard_neighbors[idx]:
                    if int(nbr) in tail:
                        link_score += float(weight)
                heat_score = sum(float(macro_heat[g]) for g in group) / max(1, len(group))
                compact_groups.append((link_score * (1.0 + heat_score) - 0.02 * spread / max(min_dim, engine.EPS), group))

            for _group_score, group in sorted(compact_groups, reverse=True)[:3]:
                if _deadline_exceeded(deadline) or len(records) - added_before >= group_per_hot:
                    break
                group_idx = list(group)
                group_pos = cur[group_idx]
                group_sizes = ctx.sizes[group_idx]
                min_x = float(np.min(group_pos[:, 0] - 0.5 * group_sizes[:, 0]))
                max_x = float(np.max(group_pos[:, 0] + 0.5 * group_sizes[:, 0]))
                min_y = float(np.min(group_pos[:, 1] - 0.5 * group_sizes[:, 1]))
                max_y = float(np.max(group_pos[:, 1] + 0.5 * group_sizes[:, 1]))
                bbox_center = np.asarray([(min_x + max_x) * 0.5, (min_y + max_y) * 0.5], dtype=np.float64)
                half_bbox = np.asarray([(max_x - min_x) * 0.5, (max_y - min_y) * 0.5], dtype=np.float64)
                if half_bbox[0] <= 0.0 or half_bbox[1] <= 0.0:
                    continue

                group_grad = np.zeros((2,), dtype=np.float64)
                group_anchor = np.zeros((2,), dtype=np.float64)
                for macro_i in group_idx:
                    row, col = _point_cell_grid(cur[macro_i], ctx.grid_w, ctx.grid_h, hotspot.shape[0], hotspot.shape[1])
                    group_grad += np.asarray([grad_x[row, col], grad_y[row, col]], dtype=np.float64)
                    group_anchor += anchors[macro_i]
                dirs = _route_visual_dirs(group_grad)
                for vec in (group_anchor, bbox_center - center, center - bbox_center):
                    norm = float(np.linalg.norm(vec))
                    if norm > 1.0e-9:
                        dirs.append(tuple((vec / norm).tolist()))
                dirs.extend(compass)
                dirs = _dedupe_unit_dirs(dirs)
                if dirs:
                    offset_i = (variant_i + hot_rank + sum(group_idx)) % len(dirs)
                    dirs = dirs[offset_i:] + dirs[:offset_i]

                added_group = 0
                cool_offset = (variant_i * 11 + hot_rank * 5 + len(group_idx)) % max(1, len(cool_cells))
                ordered_cells = cool_cells[cool_offset:] + cool_cells[:cool_offset]
                for cell_rank, (_cell_heat, tx, ty, row_i, col_i) in enumerate(ordered_cells[:group_target_k]):
                    if _deadline_exceeded(deadline) or len(records) - added_before >= group_per_hot:
                        break
                    tx = float(np.clip(tx, half_bbox[0] + engine.GAP, ctx.cw - half_bbox[0] - engine.GAP))
                    ty = float(np.clip(ty, half_bbox[1] + engine.GAP, ctx.ch - half_bbox[1] - engine.GAP))
                    offset = np.asarray([tx, ty], dtype=np.float64) - bbox_center
                    targets = group_pos + offset[None, :]
                    before = len(records)
                    add_group_record(
                        f"groupcool_{'_'.join(str(g) for g in group_idx)}_{row_i}_{col_i}",
                        group_idx,
                        targets,
                        pred_bias=0.012 - 0.001 * cell_rank,
                    )
                    if len(records) > before:
                        added_group += 1

                for frac in group_steps:
                    if _deadline_exceeded(deadline) or len(records) - added_before >= group_per_hot:
                        break
                    delta = float(frac) * min_dim
                    for dx, dy in dirs[:6]:
                        if _deadline_exceeded(deadline) or len(records) - added_before >= group_per_hot:
                            break
                        offset = delta * np.asarray([float(dx), float(dy)], dtype=np.float64)
                        add_group_record(
                            f"groupmove_{'_'.join(str(g) for g in group_idx)}_{frac:g}_{dx:g}_{dy:g}",
                            group_idx,
                            group_pos + offset[None, :],
                        )

                if group_scales and len(records) - added_before < group_per_hot:
                    local_center = group_pos.mean(axis=0)
                    nudge_dirs = dirs[:3] if dirs else [(0.0, 0.0)]
                    for scale in group_scales:
                        if _deadline_exceeded(deadline) or len(records) - added_before >= group_per_hot:
                            break
                        for dx, dy in nudge_dirs:
                            if _deadline_exceeded(deadline) or len(records) - added_before >= group_per_hot:
                                break
                            nudge = 0.008 * min_dim * np.asarray([float(dx), float(dy)], dtype=np.float64)
                            targets = local_center[None, :] + (group_pos - local_center[None, :]) * float(scale)
                            targets = targets + nudge[None, :]
                            add_group_record(
                                f"groupexpand_{'_'.join(str(g) for g in group_idx)}_{scale:g}_{dx:g}_{dy:g}",
                                group_idx,
                                targets,
                                pred_bias=0.004,
                            )
                if added_group > 0:
                    trim_records()
            trim_records()

    records.sort(key=lambda item: (-item[0], item[1]))
    return records[:max_keep]


def _visual_route_lns_records(
    ctx: _Context,
    pos: np.ndarray,
    proxy: _IncrementalProxy,
    *,
    limit: int,
    hot_k: int,
    variant: int,
    legalize_overlap: bool,
    deadline: float | None,
) -> list[tuple[float, str, np.ndarray]]:
    heat = _route_density_heat(proxy)
    grad_y, grad_x = np.gradient(heat, ctx.grid_h, ctx.grid_w)
    cur = np.asarray(pos, dtype=np.float64)
    area = ctx.sizes[: ctx.n_hard, 0] * ctx.sizes[: ctx.n_hard, 1]
    macro_heat = np.asarray(
        [
            _macro_heat_at_grid(heat, cur[idx], ctx.sizes[idx], ctx.grid_w, ctx.grid_h)
            for idx in range(ctx.n_hard)
        ],
        dtype=np.float64,
    )
    degree_norm = ctx.degree[: ctx.n_hard] / max(
        float(ctx.degree[: ctx.n_hard].max(initial=0.0)),
        engine.EPS,
    )
    impact = macro_heat * (1.0 + degree_norm) * np.sqrt(np.maximum(area, 1.0))
    ranked_hot = [
        int(idx)
        for idx in np.argsort(-impact, kind="mergesort").tolist()
        if 0 <= int(idx) < ctx.n_hard and not ctx.fixed[int(idx)]
    ]
    if not ranked_hot:
        return []

    variant_idx = max(0, int(variant))
    hot_limit = max(1, int(hot_k))
    if variant_idx <= 0:
        movable_hot = ranked_hot[:hot_limit]
    else:
        offset = variant_idx % max(1, min(len(ranked_hot), max(1, hot_limit // 2)))
        stride = 1 + (variant_idx % 3)
        movable_hot = []
        for idx in (
            ranked_hot[offset : offset + hot_limit]
            + ranked_hot[offset::stride][: max(1, hot_limit // 3)]
            + ranked_hot[: max(1, hot_limit // 4)]
        ):
            if idx not in movable_hot:
                movable_hot.append(idx)
            if len(movable_hot) >= hot_limit:
                break
    cool_macros = [
        int(idx)
        for idx in np.argsort(macro_heat, kind="mergesort").tolist()
        if 0 <= int(idx) < ctx.n_hard and not ctx.fixed[int(idx)]
    ][: max(64, hot_limit * 4)]

    records: list[tuple[float, str, np.ndarray]] = []
    seen: set[tuple[int, ...]] = {_slot_key_np(cur, ctx.n_hard)}
    max_keep = max(limit * 8, limit)
    min_dim = min(ctx.cw, ctx.ch)
    center = np.asarray([ctx.cw * 0.5, ctx.ch * 0.5], dtype=np.float64)
    anchors = _net_anchor_vectors(ctx, cur)
    hard_neighbors = _hard_neighbor_lists(ctx)
    base_steps = np.asarray(
        (0.006, 0.01, 0.015, 0.02, 0.03, 0.045, 0.06, 0.09, 0.12, 0.18),
        dtype=np.float64,
    )
    if variant_idx <= 0:
        steps = tuple(float(v) for v in base_steps)
    else:
        scale = 1.0 + 0.08 * ((variant_idx % 7) - 3)
        jitter = 1.0 + 0.035 * np.sin(
            np.arange(base_steps.shape[0], dtype=np.float64) + float(variant_idx)
        )
        variant_steps = np.clip(base_steps * scale * jitter, 0.003, 0.24)
        if variant_idx % 2:
            variant_steps = np.concatenate(
                [variant_steps, np.asarray((0.024, 0.075, 0.15), dtype=np.float64) * scale]
            )
        steps = tuple(float(round(v, 5)) for v in sorted(set(variant_steps.tolist())))

    def out_of_time() -> bool:
        return _deadline_exceeded(deadline)

    def trim_records() -> None:
        if len(records) <= max_keep:
            return
        records.sort(key=lambda item: (-item[0], item[1]))
        del records[max_keep:]

    compass = (
        (1.0, 0.0),
        (-1.0, 0.0),
        (0.0, 1.0),
        (0.0, -1.0),
        (1.0, 1.0),
        (1.0, -1.0),
        (-1.0, 1.0),
        (-1.0, -1.0),
    )

    for idx in movable_hot:
        if out_of_time():
            break
        row, col = _point_cell_grid(cur[idx], ctx.grid_w, ctx.grid_h, heat.shape[0], heat.shape[1])
        grad = np.asarray([grad_x[row, col], grad_y[row, col]], dtype=np.float64)
        dirs = _route_visual_dirs(grad)
        for vec in (cur[idx] - center, anchors[idx], center - cur[idx]):
            norm = float(np.linalg.norm(vec))
            if norm > 1.0e-9:
                dirs.append(tuple((vec / norm).tolist()))
        dirs.extend(compass)
        if variant_idx > 0:
            angle_base = math.radians(7.5 * ((variant_idx % 5) - 2))
            extra_dirs: list[tuple[float, float]] = []
            for angle in (
                angle_base,
                -angle_base,
                math.radians(15.0 + 3.0 * (variant_idx % 4)),
            ):
                c = math.cos(angle)
                s = math.sin(angle)
                for dx, dy in dirs[:10]:
                    extra_dirs.append(
                        (
                            c * float(dx) - s * float(dy),
                            s * float(dx) + c * float(dy),
                        )
                    )
            dirs.extend(extra_dirs)
        ordered_dirs = _dedupe_unit_dirs(dirs)
        if variant_idx > 0 and ordered_dirs:
            offset = variant_idx % len(ordered_dirs)
            ordered_dirs = ordered_dirs[offset:] + ordered_dirs[:offset]
        for frac in steps:
            if out_of_time():
                break
            delta = float(frac) * min_dim
            for dx, dy in ordered_dirs[: 12 + (4 if variant_idx > 0 else 0)]:
                if out_of_time():
                    break
                candidate = cur.copy()
                target = candidate[idx].copy()
                target[0] += float(dx) * delta
                target[1] += float(dy) * delta
                candidate[idx] = target
                pred = _route_move_gain_grid(
                    heat,
                    cur,
                    ctx.sizes,
                    idx,
                    target,
                    ctx.grid_w,
                    ctx.grid_h,
                )
                _add_visual_record(
                    records,
                    seen,
                    f"move_{idx}_{frac:g}_{dx:g}_{dy:g}",
                    candidate,
                    pred,
                    ctx,
                    legalize_overlap=legalize_overlap,
                )
        trim_records()

    for hot in movable_hot[: max(8, hot_limit // 2)]:
        if out_of_time():
            break
        hot_area = max(float(area[hot]), 1.0)
        pairs: list[tuple[float, int]] = []
        for cool in cool_macros:
            if out_of_time():
                break
            if cool == hot:
                continue
            cool_area = max(float(area[cool]), 1.0)
            area_penalty = abs(math.log(hot_area / cool_area))
            if area_penalty > 1.35:
                continue
            pred = _route_move_gain_grid(
                heat,
                cur,
                ctx.sizes,
                hot,
                cur[cool],
                ctx.grid_w,
                ctx.grid_h,
            )
            pred += 0.5 * _route_move_gain_grid(
                heat,
                cur,
                ctx.sizes,
                cool,
                cur[hot],
                ctx.grid_w,
                ctx.grid_h,
            )
            pred -= 0.08 * area_penalty
            pairs.append((pred, cool))
        sorted_pairs = sorted(pairs, reverse=True)
        for pred, cool in sorted_pairs[:10]:
            if out_of_time():
                break
            candidate = cur.copy()
            candidate[[hot, cool]] = candidate[[cool, hot]]
            _add_visual_record(
                records,
                seen,
                f"swap_{hot}_{cool}",
                candidate,
                pred,
                ctx,
                legalize_overlap=legalize_overlap,
            )
        cycle_cools = [cool for _pred, cool in sorted_pairs[:5]]
        for first_i, first in enumerate(cycle_cools):
            if out_of_time():
                break
            for second in cycle_cools[first_i + 1 :]:
                if out_of_time():
                    break
                for direction, order in (
                    ("fwd", (hot, int(first), int(second))),
                    ("rev", (hot, int(second), int(first))),
                ):
                    if out_of_time():
                        break
                    candidate = cur.copy()
                    candidate[order[0]] = cur[order[1]]
                    candidate[order[1]] = cur[order[2]]
                    candidate[order[2]] = cur[order[0]]
                    pred = 0.0
                    for src, dst, weight in (
                        (order[0], order[1], 1.0),
                        (order[1], order[2], 0.75),
                        (order[2], order[0], 0.75),
                    ):
                        pred += weight * _route_move_gain_grid(
                            heat,
                            cur,
                            ctx.sizes,
                            src,
                            cur[dst],
                            ctx.grid_w,
                            ctx.grid_h,
                        )
                    _add_visual_record(
                        records,
                        seen,
                        f"cycle_{hot}_{first}_{second}_{direction}",
                        candidate,
                        pred,
                        ctx,
                        legalize_overlap=legalize_overlap,
                    )
        trim_records()

    cool_cells = _cool_route_cells_grid(
        heat,
        ctx.cw,
        ctx.ch,
        limit=max(48, hot_limit * 2),
    )
    for hot in movable_hot[: max(6, hot_limit // 5)]:
        if out_of_time():
            break
        half_w = float(ctx.sizes[hot, 0]) * 0.5
        half_h = float(ctx.sizes[hot, 1]) * 0.5
        anchor_point = cur[hot] + anchors[hot]
        anchor_point[0] = float(np.clip(anchor_point[0], half_w, ctx.cw - half_w))
        anchor_point[1] = float(np.clip(anchor_point[1], half_h, ctx.ch - half_h))
        old_anchor_dist = float(np.linalg.norm(cur[hot] - anchor_point))
        added = 0
        for _cell_heat, tx, ty, row, col in cool_cells:
            if out_of_time() or added >= 10:
                break
            tx = float(np.clip(tx, half_w + engine.GAP, ctx.cw - half_w - engine.GAP))
            ty = float(np.clip(ty, half_h + engine.GAP, ctx.ch - half_h - engine.GAP))
            target = np.asarray([tx, ty], dtype=np.float64)
            move_dist = float(np.linalg.norm(target - cur[hot]))
            if move_dist < 0.01 * min_dim:
                continue
            route_gain = _route_move_gain_grid(
                heat,
                cur,
                ctx.sizes,
                hot,
                target,
                ctx.grid_w,
                ctx.grid_h,
            )
            anchor_gain = (
                old_anchor_dist - float(np.linalg.norm(target - anchor_point))
            ) / max(min_dim, engine.EPS)
            pred = route_gain + 0.12 * math.sqrt(max(1.0, float(ctx.degree[hot]))) * anchor_gain
            pred -= 0.015 * move_dist / max(min_dim, engine.EPS)
            candidate = cur.copy()
            candidate[hot] = target
            before = len(records)
            _add_visual_record(
                records,
                seen,
                f"coolcell_{hot}_{row}_{col}",
                candidate,
                pred,
                ctx,
                legalize_overlap=legalize_overlap,
            )
            if len(records) > before:
                added += 1
        trim_records()

    for hot in movable_hot[: max(4, hot_limit // 14)]:
        if out_of_time():
            break
        neighbor_ids: list[int] = []
        for nbr, _weight in hard_neighbors[hot]:
            if len(neighbor_ids) >= 4:
                break
            if int(nbr) == hot or ctx.fixed[int(nbr)]:
                continue
            neighbor_ids.append(int(nbr))
        group_specs: list[tuple[float, tuple[int, ...]]] = []
        for group_size in (2, 3, 4):
            if len(neighbor_ids) < group_size - 1:
                continue
            group = tuple([hot, *neighbor_ids[: group_size - 1]])
            tail = set(group[1:])
            link_score = sum(
                float(weight)
                for nbr, weight in hard_neighbors[hot]
                if int(nbr) in tail
            )
            heat_score = sum(float(macro_heat[idx]) for idx in group) / max(1, len(group))
            group_specs.append((link_score * (1.0 + heat_score), group))
        for _group_score, group in sorted(group_specs, reverse=True)[:2]:
            if out_of_time():
                break
            group_idx = list(group)
            group_pos = cur[group_idx]
            group_sizes = ctx.sizes[group_idx]
            min_x = float(np.min(group_pos[:, 0] - 0.5 * group_sizes[:, 0]))
            max_x = float(np.max(group_pos[:, 0] + 0.5 * group_sizes[:, 0]))
            min_y = float(np.min(group_pos[:, 1] - 0.5 * group_sizes[:, 1]))
            max_y = float(np.max(group_pos[:, 1] + 0.5 * group_sizes[:, 1]))
            bbox_center = np.asarray(
                [(min_x + max_x) * 0.5, (min_y + max_y) * 0.5],
                dtype=np.float64,
            )
            half_bbox = np.asarray(
                [(max_x - min_x) * 0.5, (max_y - min_y) * 0.5],
                dtype=np.float64,
            )
            if half_bbox[0] <= 0.0 or half_bbox[1] <= 0.0:
                continue
            group_anchor = np.zeros((2,), dtype=np.float64)
            group_grad = np.zeros((2,), dtype=np.float64)
            for idx in group_idx:
                group_anchor += anchors[idx]
                row, col = _point_cell_grid(
                    cur[idx],
                    ctx.grid_w,
                    ctx.grid_h,
                    heat.shape[0],
                    heat.shape[1],
                )
                group_grad += np.asarray([grad_x[row, col], grad_y[row, col]], dtype=np.float64)
            grad_dirs = _route_visual_dirs(group_grad)
            target_points: list[tuple[float, float, int, int]] = []
            target_seen: set[tuple[float, float]] = set()

            def add_group_target(tx: float, ty: float, row: int, col: int) -> None:
                tx = float(np.clip(tx, half_bbox[0] + engine.GAP, ctx.cw - half_bbox[0] - engine.GAP))
                ty = float(np.clip(ty, half_bbox[1] + engine.GAP, ctx.ch - half_bbox[1] - engine.GAP))
                key = (round(tx, 4), round(ty, 4))
                if key in target_seen:
                    return
                target_seen.add(key)
                target_points.append((tx, ty, int(row), int(col)))

            target_budget = 5 + (2 if variant_idx > 0 else 0)
            for _cell_heat, tx, ty, row, col in cool_cells:
                if out_of_time() or len(target_points) >= target_budget:
                    break
                add_group_target(float(tx), float(ty), int(row), int(col))
            for dx, dy in grad_dirs[:3]:
                if len(target_points) >= target_budget:
                    break
                norm = math.hypot(float(dx), float(dy))
                if norm <= 1.0e-12:
                    continue
                step = (0.045 + 0.01 * (variant_idx % 3)) * min_dim
                target = bbox_center + step * np.asarray([float(dx) / norm, float(dy) / norm])
                add_group_target(float(target[0]), float(target[1]), -1, -1)
            anchor_norm = float(np.linalg.norm(group_anchor))
            if anchor_norm > 1.0e-9 and len(target_points) < target_budget:
                step = min(0.09 * min_dim, anchor_norm / max(1.0, len(group_idx)))
                target = bbox_center + step * group_anchor / anchor_norm
                add_group_target(float(target[0]), float(target[1]), -1, -1)

            old_anchor_dist = sum(
                float(np.linalg.norm(cur[idx] - (cur[idx] + anchors[idx])))
                for idx in group_idx
            )
            for tx, ty, row, col in target_points:
                if out_of_time():
                    break
                target_center = np.asarray([tx, ty], dtype=np.float64)
                offset = target_center - bbox_center
                move_dist = float(np.linalg.norm(offset))
                if move_dist < 0.01 * min_dim:
                    continue
                candidate = cur.copy()
                pred = 0.0
                new_anchor_dist = 0.0
                for local_i, idx in enumerate(group_idx):
                    weight = 1.0 if local_i == 0 else 0.65
                    target = cur[idx] + offset
                    candidate[idx] = target
                    pred += weight * _route_move_gain_grid(
                        heat,
                        cur,
                        ctx.sizes,
                        idx,
                        target,
                        ctx.grid_w,
                        ctx.grid_h,
                    )
                    new_anchor_dist += float(np.linalg.norm(target - (cur[idx] + anchors[idx])))
                anchor_gain = (old_anchor_dist - new_anchor_dist) / max(min_dim, engine.EPS)
                pred += 0.08 * math.sqrt(
                    max(1.0, float(sum(ctx.degree[idx] for idx in group_idx)))
                ) * anchor_gain
                pred -= 0.012 * move_dist / max(min_dim, engine.EPS)
                _add_visual_record(
                    records,
                    seen,
                    f"groupcool_{'_'.join(str(idx) for idx in group_idx)}_{row}_{col}",
                    candidate,
                    pred,
                    ctx,
                    legalize_overlap=legalize_overlap,
                )
        trim_records()

    pair_steps = tuple(float(v) for v in steps if 0.008 <= float(v) <= 0.075)[:4]
    if not pair_steps:
        pair_steps = (0.01, 0.02, 0.045)
    for hot in movable_hot[: max(6, hot_limit // 6)]:
        if out_of_time():
            break
        hot_area = max(float(area[hot]), 1.0)
        partner_scores: list[tuple[float, int]] = []
        for partner in movable_hot:
            if out_of_time():
                break
            if partner == hot:
                continue
            partner_area = max(float(area[partner]), 1.0)
            area_penalty = abs(math.log(hot_area / partner_area))
            if area_penalty > 1.1:
                continue
            dist = float(np.linalg.norm(cur[partner] - cur[hot]))
            heat_gain = max(0.0, float(macro_heat[hot] - macro_heat[partner]))
            score = heat_gain - 0.15 * area_penalty - 0.015 * dist / max(min_dim, engine.EPS)
            partner_scores.append((score, int(partner)))
        for _score, partner in sorted(partner_scores, reverse=True)[:2]:
            if out_of_time():
                break
            pair_center = 0.5 * (cur[hot] + cur[partner])
            pair_grad = np.zeros((2,), dtype=np.float64)
            for idx in (hot, partner):
                row, col = _point_cell_grid(cur[idx], ctx.grid_w, ctx.grid_h, heat.shape[0], heat.shape[1])
                pair_grad += np.asarray([grad_x[row, col], grad_y[row, col]], dtype=np.float64)
            dirs = _route_visual_dirs(pair_grad)
            for vec in (pair_center - center, center - pair_center, anchors[hot] + anchors[partner]):
                norm = float(np.linalg.norm(vec))
                if norm > 1.0e-9:
                    dirs.append(tuple((vec / norm).tolist()))
            dirs.extend(compass)
            ordered_dirs = _dedupe_unit_dirs(dirs)
            if ordered_dirs:
                offset_i = (variant_idx + hot + partner) % len(ordered_dirs)
                ordered_dirs = ordered_dirs[offset_i:] + ordered_dirs[:offset_i]
            for frac in pair_steps:
                if out_of_time():
                    break
                delta = float(frac) * min_dim
                for dx, dy in ordered_dirs[:6]:
                    if out_of_time():
                        break
                    offset = np.asarray([float(dx) * delta, float(dy) * delta], dtype=np.float64)
                    candidate = cur.copy()
                    hot_target = cur[hot] + offset
                    partner_target = cur[partner] + offset
                    candidate[hot] = hot_target
                    candidate[partner] = partner_target
                    pred = _route_move_gain_grid(
                        heat,
                        cur,
                        ctx.sizes,
                        hot,
                        hot_target,
                        ctx.grid_w,
                        ctx.grid_h,
                    )
                    pred += 0.75 * _route_move_gain_grid(
                        heat,
                        cur,
                        ctx.sizes,
                        partner,
                        partner_target,
                        ctx.grid_w,
                        ctx.grid_h,
                    )
                    _add_visual_record(
                        records,
                        seen,
                        f"pair_{hot}_{partner}_{frac:g}_{dx:g}_{dy:g}",
                        candidate,
                        pred,
                        ctx,
                        legalize_overlap=legalize_overlap,
                    )
        trim_records()

    cluster_steps = tuple(float(v) for v in steps if 0.008 <= float(v) <= 0.075)[:3]
    if not cluster_steps:
        cluster_steps = (0.01, 0.02, 0.045)
    for hot in movable_hot[: max(4, hot_limit // 10)]:
        if out_of_time():
            break
        hot_area = max(float(area[hot]), 1.0)
        neighbor_scores: list[tuple[float, int]] = []
        for partner in movable_hot:
            if out_of_time():
                break
            if partner == hot:
                continue
            partner_area = max(float(area[partner]), 1.0)
            area_penalty = abs(math.log(hot_area / partner_area))
            if area_penalty > 1.2:
                continue
            dist = float(np.linalg.norm(cur[partner] - cur[hot]))
            heat_gain = max(0.0, float(macro_heat[hot] - macro_heat[partner]))
            score = heat_gain - 0.12 * area_penalty - 0.02 * dist / max(min_dim, engine.EPS)
            neighbor_scores.append((score, partner))
        neighbors = [idx for _score, idx in sorted(neighbor_scores, reverse=True)[:4]]
        for first_i, first in enumerate(neighbors):
            if out_of_time():
                break
            for second in neighbors[first_i + 1 :]:
                if out_of_time():
                    break
                group = (hot, int(first), int(second))
                group_center = np.mean(cur[list(group)], axis=0)
                group_grad = np.zeros((2,), dtype=np.float64)
                group_anchor = np.zeros((2,), dtype=np.float64)
                for idx in group:
                    row, col = _point_cell_grid(
                        cur[idx],
                        ctx.grid_w,
                        ctx.grid_h,
                        heat.shape[0],
                        heat.shape[1],
                    )
                    group_grad += np.asarray([grad_x[row, col], grad_y[row, col]], dtype=np.float64)
                    group_anchor += anchors[idx]
                dirs = _route_visual_dirs(group_grad)
                for vec in (group_center - center, center - group_center, group_anchor):
                    norm = float(np.linalg.norm(vec))
                    if norm > 1.0e-9:
                        dirs.append(tuple((vec / norm).tolist()))
                dirs.extend(compass)
                ordered_dirs = _dedupe_unit_dirs(dirs)
                if ordered_dirs:
                    offset = (variant_idx + hot + int(first) + int(second)) % len(ordered_dirs)
                    ordered_dirs = ordered_dirs[offset:] + ordered_dirs[:offset]
                for frac in cluster_steps:
                    if out_of_time():
                        break
                    delta = float(frac) * min_dim
                    for dx, dy in ordered_dirs[:5]:
                        if out_of_time():
                            break
                        offset = np.asarray([float(dx) * delta, float(dy) * delta], dtype=np.float64)
                        candidate = cur.copy()
                        pred = 0.0
                        for weight, idx in ((1.0, hot), (0.65, int(first)), (0.65, int(second))):
                            target = cur[idx] + offset
                            candidate[idx] = target
                            pred += weight * _route_move_gain_grid(
                                heat,
                                cur,
                                ctx.sizes,
                                idx,
                                target,
                                ctx.grid_w,
                                ctx.grid_h,
                            )
                        _add_visual_record(
                            records,
                            seen,
                            f"cluster_{hot}_{first}_{second}_{frac:g}_{dx:g}_{dy:g}",
                            candidate,
                            pred,
                            ctx,
                            legalize_overlap=legalize_overlap,
                        )
        trim_records()

    # Connected group translations keep local net structure intact while moving
    # a hot macro cluster out of congested cells.
    group_steps = tuple(float(v) for v in steps if 0.006 <= float(v) <= 0.06)[:4]
    if not group_steps:
        group_steps = (0.008, 0.015, 0.03)
    for hot in movable_hot[: max(4, hot_limit // 12)]:
        if out_of_time():
            break
        neighbor_ids = [
            int(nbr)
            for nbr, _weight in hard_neighbors[hot]
            if int(nbr) != hot and not ctx.fixed[int(nbr)]
        ][:5]
        if len(neighbor_ids) < 2:
            continue
        group = tuple([hot, *neighbor_ids[:2]])
        group_center = np.mean(cur[list(group)], axis=0)
        group_grad = np.zeros((2,), dtype=np.float64)
        group_anchor = np.zeros((2,), dtype=np.float64)
        for idx in group:
            row, col = _point_cell_grid(cur[idx], ctx.grid_w, ctx.grid_h, heat.shape[0], heat.shape[1])
            group_grad += np.asarray([grad_x[row, col], grad_y[row, col]], dtype=np.float64)
            group_anchor += anchors[idx]
        dirs = _route_visual_dirs(group_grad)
        for vec in (group_anchor, group_center - center, center - group_center):
            norm = float(np.linalg.norm(vec))
            if norm > 1.0e-9:
                dirs.append(tuple((vec / norm).tolist()))
        dirs.extend(compass)
        ordered_dirs = _dedupe_unit_dirs(dirs)
        if ordered_dirs:
            offset = (variant_idx + hot + sum(group)) % len(ordered_dirs)
            ordered_dirs = ordered_dirs[offset:] + ordered_dirs[:offset]
        for frac in group_steps:
            if out_of_time():
                break
            delta = float(frac) * min_dim
            for dx, dy in ordered_dirs[:5]:
                if out_of_time():
                    break
                offset = np.asarray([float(dx) * delta, float(dy) * delta], dtype=np.float64)
                candidate = cur.copy()
                pred = 0.0
                for local_i, idx in enumerate(group):
                    weight = 1.0 if local_i == 0 else 0.55
                    target = cur[idx] + offset
                    candidate[idx] = target
                    pred += weight * _route_move_gain_grid(
                        heat,
                        cur,
                        ctx.sizes,
                        idx,
                        target,
                        ctx.grid_w,
                        ctx.grid_h,
                    )
                _add_visual_record(
                    records,
                    seen,
                    f"netgroup_{'_'.join(str(idx) for idx in group)}_{frac:g}_{dx:g}_{dy:g}",
                    candidate,
                    pred,
                    ctx,
                    legalize_overlap=legalize_overlap,
                )
        trim_records()

    records.sort(key=lambda item: (-item[0], item[1]))
    return records[: max(1, int(limit))]


def _add_visual_record(
    records: list[tuple[float, str, np.ndarray]],
    seen: set[tuple[int, ...]],
    label: str,
    candidate: np.ndarray,
    pred: float,
    ctx: _Context,
    *,
    legalize_overlap: bool,
) -> None:
    if not math.isfinite(float(pred)):
        return
    out = ctx.clamp(candidate)
    if _has_hard_overlap_np(ctx, out):
        if not legalize_overlap:
            return
        out = ctx.legalize(out)
        if _has_hard_overlap_np(ctx, out):
            return
    key = _slot_key_np(out, ctx.n_hard)
    if key in seen:
        return
    seen.add(key)
    records.append((float(pred), label, out))


def _has_hard_overlap_np(ctx: _Context, pos: np.ndarray) -> bool:
    return engine._has_hard_overlaps(
        pos[: ctx.n_hard],
        ctx.sizes[: ctx.n_hard],
        gap=0.0,
        use_float32=True,
    )


def _net_anchor_vectors(ctx: _Context, pos: np.ndarray) -> np.ndarray:
    anchors = np.zeros((ctx.n_hard, 2), dtype=np.float64)
    weights = np.zeros((ctx.n_hard,), dtype=np.float64)
    for pins in ctx.nets_pin_indices:
        points: list[np.ndarray] = []
        macros: list[int] = []
        for pin_idx in pins:
            owner = int(ctx.pin_owner[int(pin_idx)])
            if 0 <= owner < ctx.n_total:
                points.append(pos[owner])
                if owner < ctx.n_hard:
                    macros.append(owner)
            elif ctx.n_total <= owner < ctx.n_total + len(ctx.port_pos):
                points.append(ctx.port_pos[owner - ctx.n_total])
        if len(points) < 2:
            continue
        center = np.mean(np.asarray(points, dtype=np.float64), axis=0)
        weight = 1.0 / max(1.0, float(len(points) - 1))
        for owner in macros:
            anchors[owner] += center * weight
            weights[owner] += weight
    out = np.zeros((ctx.n_hard, 2), dtype=np.float64)
    mask = weights > 0.0
    out[mask] = anchors[mask] / weights[mask, None] - pos[: ctx.n_hard][mask]
    return out


def _all_macro_anchor_vectors(ctx: _Context, pos: np.ndarray) -> np.ndarray:
    anchors = np.zeros((ctx.n_total, 2), dtype=np.float64)
    weights = np.zeros((ctx.n_total,), dtype=np.float64)
    for pins in ctx.nets_pin_indices:
        points: list[np.ndarray] = []
        macros: list[int] = []
        for pin_idx in pins:
            owner = int(ctx.pin_owner[int(pin_idx)])
            if 0 <= owner < ctx.n_total:
                points.append(pos[owner])
                macros.append(owner)
            elif ctx.n_total <= owner < ctx.n_total + len(ctx.port_pos):
                points.append(ctx.port_pos[owner - ctx.n_total])
        if len(points) < 2:
            continue
        center = np.mean(np.asarray(points, dtype=np.float64), axis=0)
        weight = 1.0 / max(1.0, float(len(points) - 1))
        for owner in macros:
            anchors[owner] += center * weight
            weights[owner] += weight
    out = np.zeros((ctx.n_total, 2), dtype=np.float64)
    mask = weights > 0.0
    out[mask] = anchors[mask] / weights[mask, None] - pos[: ctx.n_total][mask]
    return out


def _hard_neighbor_lists(
    ctx: _Context,
    *,
    max_net_hard: int = 12,
) -> list[list[tuple[int, float]]]:
    neighbors: list[dict[int, float]] = [dict() for _ in range(ctx.n_hard)]
    for pins in ctx.nets_pin_indices:
        hard_nodes = sorted(
            {
                int(ctx.pin_owner[int(pin_idx)])
                for pin_idx in pins
                if 0 <= int(ctx.pin_owner[int(pin_idx)]) < ctx.n_hard
            }
        )
        if len(hard_nodes) < 2 or len(hard_nodes) > max(2, int(max_net_hard)):
            continue
        weight = 1.0 / max(1.0, float(len(hard_nodes) - 1))
        for src in hard_nodes:
            nbrs = neighbors[src]
            for dst in hard_nodes:
                if dst == src:
                    continue
                nbrs[dst] = nbrs.get(dst, 0.0) + weight
    return [sorted(nbrs.items(), key=lambda item: (-item[1], item[0])) for nbrs in neighbors]


def _route_visual_dirs(grad: np.ndarray) -> list[tuple[float, float]]:
    dirs: list[tuple[float, float]] = []
    norm = float(np.linalg.norm(grad))
    if norm > 1.0e-12:
        dx, dy = (-grad / norm).tolist()
        dirs.extend([(dx, dy), (-dx, -dy), (-dy, dx), (dy, -dx)])
    dirs.extend(
        [
            (1.0, 0.0),
            (-1.0, 0.0),
            (0.0, 1.0),
            (0.0, -1.0),
            (1.0, 1.0),
            (1.0, -1.0),
            (-1.0, 1.0),
            (-1.0, -1.0),
        ]
    )
    return _dedupe_unit_dirs(dirs)


def _dedupe_unit_dirs(dirs: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    seen: set[tuple[float, float]] = set()
    for dx, dy in dirs:
        norm = math.hypot(float(dx), float(dy))
        if norm <= 1.0e-12:
            continue
        key = (round(float(dx) / norm, 4), round(float(dy) / norm, 4))
        if key in seen:
            continue
        seen.add(key)
        out.append(key)
    return out


def _point_cell_grid(
    point: np.ndarray,
    grid_w: float,
    grid_h: float,
    rows: int,
    cols: int,
) -> tuple[int, int]:
    col = int(np.clip(math.floor(float(point[0]) / max(grid_w, engine.EPS)), 0, cols - 1))
    row = int(np.clip(math.floor(float(point[1]) / max(grid_h, engine.EPS)), 0, rows - 1))
    return row, col


def _route_move_gain_grid(
    heat: np.ndarray,
    pos: np.ndarray,
    sizes: np.ndarray,
    idx: int,
    target: np.ndarray,
    grid_w: float,
    grid_h: float,
) -> float:
    start = _macro_heat_at_grid(heat, pos[idx], sizes[idx], grid_w, grid_h)
    finish = _macro_heat_at_grid(heat, target, sizes[idx], grid_w, grid_h)
    area = max(float(sizes[idx, 0] * sizes[idx, 1]), 1.0)
    return (start - finish) * math.sqrt(area)


def _cool_route_cells_grid(
    heat: np.ndarray,
    width: float,
    height: float,
    *,
    limit: int,
) -> list[tuple[float, float, float, int, int]]:
    rows, cols = heat.shape
    grid_w = float(width) / max(1.0, float(cols))
    grid_h = float(height) / max(1.0, float(rows))
    out: list[tuple[float, float, float, int, int]] = []
    for flat_idx in np.argsort(heat.reshape(-1), kind="mergesort").tolist():
        row = int(flat_idx // cols)
        col = int(flat_idx % cols)
        out.append(
            (
                float(heat[row, col]),
                (float(col) + 0.5) * grid_w,
                (float(row) + 0.5) * grid_h,
                row,
                col,
            )
        )
        if len(out) >= max(1, int(limit)):
            break
    return out


def _macro_heat_at_grid(
    heat: np.ndarray,
    center: np.ndarray,
    size: np.ndarray,
    grid_w: float,
    grid_h: float,
) -> float:
    rows, cols = heat.shape
    x, y = float(center[0]), float(center[1])
    w, h = float(size[0]), float(size[1])
    col0 = max(0, int(math.floor((x - 0.5 * w) / max(grid_w, engine.EPS))))
    col1 = min(cols - 1, int(math.floor((x + 0.5 * w) / max(grid_w, engine.EPS))))
    row0 = max(0, int(math.floor((y - 0.5 * h) / max(grid_h, engine.EPS))))
    row1 = min(rows - 1, int(math.floor((y + 0.5 * h) / max(grid_h, engine.EPS))))
    if col0 > col1 or row0 > row1:
        col = int(np.clip(math.floor(x / max(grid_w, engine.EPS)), 0, cols - 1))
        row = int(np.clip(math.floor(y / max(grid_h, engine.EPS)), 0, rows - 1))
        return float(heat[row, col])
    return float(heat[row0 : row1 + 1, col0 : col1 + 1].mean())


def _slot_key_np(pos: np.ndarray, n_hard: int) -> tuple[int, ...]:
    return tuple(np.round(pos[:n_hard].reshape(-1) * 1000.0).astype(np.int64).tolist())


def _slot_key_all_np(pos: np.ndarray) -> tuple[int, ...]:
    return tuple(np.round(np.asarray(pos).reshape(-1) * 1000.0).astype(np.int64).tolist())


def _pair_slot_key_np(pos: np.ndarray, i: int, j: int) -> tuple[int, ...]:
    pair = np.concatenate([np.asarray(pos[int(i)]), np.asarray(pos[int(j)])])
    return tuple(np.round(pair * 1000.0).astype(np.int64).tolist())


def _large_mask(
    sizes: np.ndarray,
    fixed: np.ndarray,
    n_hard: int,
    cw: float,
    ch: float,
) -> np.ndarray:
    threshold = engine.LARGE_MACRO_AREA_FRAC * float(cw) * float(ch)
    large = np.zeros(len(sizes), dtype=bool)
    for i in range(n_hard):
        large[i] = (not fixed[i]) and float(sizes[i, 0] * sizes[i, 1]) > threshold
    return large


def _parse_float_list(raw: str) -> list[float]:
    values = [float(part) for part in str(raw).replace(";", ",").split(",") if part.strip()]
    return values or [1.0]


def _deadline_exceeded(deadline: float | None) -> bool:
    return deadline is not None and time.time() >= deadline


def _deadline_remaining(deadline: float | None) -> float:
    if deadline is None:
        return float("inf")
    return max(0.0, float(deadline) - time.time())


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
