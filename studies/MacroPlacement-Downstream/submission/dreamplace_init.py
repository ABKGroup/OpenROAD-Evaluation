"""Small DREAMPlace-style analytical initializer for the merged placer.

This is not a vendored DREAMPlace dependency.  It keeps the useful part for the
contest entrypoint: a GPU-friendly smooth wirelength + density seed optimizer
that can be blended with the hierarchy seed before the existing HierRTLMP
legalization and SA path takes over.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch

import fast_proxy


@dataclass
class DreamplaceInitStats:
    enabled: bool
    device: str
    n_iters: int
    optimizer: str = "adam"
    route_weight: float = 0.0
    initial_loss: float | None = None
    final_loss: float | None = None
    best_loss: float | None = None
    reason: str = ""


def select_device(policy: str = "auto") -> torch.device:
    raw = (policy or "auto").strip().lower()
    if raw == "cpu":
        return torch.device("cpu")
    if raw == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if raw == "auto" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_dreamplace_seed(
    benchmark: Any,
    *,
    base_seed: np.ndarray | None = None,
    n_iters: int = 80,
    lr: float = 0.015,
    density_weight: float = 6.0,
    wirelength_weight: float = 1.0,
    overlap_weight: float = 0.25,
    route_weight: float = 0.0,
    device_policy: str = "auto",
    optimizer: str = "adam",
    seed: int = 7,
) -> tuple[np.ndarray, DreamplaceInitStats]:
    """Return an analytical seed for all macros.

    Coordinates are optimized in normalized canvas units for numerical
    stability, then converted back to database units.  Fixed macros are frozen.
    """

    stats = DreamplaceInitStats(
        enabled=True,
        device="cpu",
        n_iters=max(0, int(n_iters)),
        optimizer=_normalize_optimizer(optimizer),
        route_weight=max(0.0, float(route_weight)),
    )
    n_total = int(getattr(benchmark, "num_macros", 0))
    if n_total <= 0:
        stats.reason = "empty benchmark"
        return np.zeros((0, 2), dtype=np.float64), stats
    if stats.n_iters <= 0:
        stats.reason = "zero init iterations"
        seed_np = _initial_seed_np(benchmark, base_seed, seed)
        return seed_np, stats
    if not getattr(benchmark, "net_pin_nodes", None):
        stats.reason = "benchmark has no pin-level net data"
        seed_np = _initial_seed_np(benchmark, base_seed, seed)
        return seed_np, stats

    device = select_device(device_policy)
    stats.device = str(device)
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    width = float(benchmark.canvas_width)
    height = float(benchmark.canvas_height)
    if width <= 0.0 or height <= 0.0:
        stats.reason = "invalid canvas"
        seed_np = _initial_seed_np(benchmark, base_seed, seed)
        return seed_np, stats

    torch.manual_seed(int(seed))
    init_np = _initial_seed_np(benchmark, base_seed, seed)
    sizes_np = benchmark.macro_sizes.detach().cpu().numpy().astype(np.float64)
    fixed_np = benchmark.macro_fixed.detach().cpu().numpy().astype(bool)
    movable_np = ~fixed_np
    if not movable_np.any():
        stats.reason = "no movable macros"
        return init_np, stats

    scale = torch.tensor([width, height], device=device, dtype=torch.float32)
    pos0 = torch.tensor(init_np, device=device, dtype=torch.float32) / scale
    sizes = benchmark.macro_sizes.to(device=device, dtype=torch.float32) / scale
    fixed = benchmark.macro_fixed.to(device=device, dtype=torch.bool)
    movable = ~fixed

    owner_ids, pin_offsets, net_ids, n_nets, n_macros, n_ports = fast_proxy.build_net_index(
        benchmark, device
    )
    if n_nets <= 0 or owner_ids.numel() == 0:
        stats.reason = "no multi-pin nets"
        return init_np, stats
    pin_offsets = pin_offsets.to(device=device, dtype=torch.float32) / scale
    if n_ports > 0:
        port_pos = benchmark.port_positions.to(device=device, dtype=torch.float32) / scale
        port_pos_phys = benchmark.port_positions.to(device=device, dtype=torch.float32)
    else:
        port_pos = torch.zeros((0, 2), device=device, dtype=torch.float32)
        port_pos_phys = torch.zeros((0, 2), device=device, dtype=torch.float32)

    opt_pos = pos0.clone().detach()
    opt_pos.requires_grad_(True)
    opt = _make_optimizer(opt_pos, stats.optimizer, float(lr))
    rows, cols = _density_grid_shape(benchmark, n_total)
    hard_n = int(getattr(benchmark, "num_hard_macros", n_total))
    hard_area = float((sizes[:hard_n, 0] * sizes[:hard_n, 1]).sum().detach().cpu())
    target_density = min(0.92, max(0.35, hard_area * 1.25))
    steiner_idx = None
    if stats.route_weight > 0.0:
        raise NotImplementedError("optional congestion loss not distributed")

    best_loss = math.inf
    best_pos = opt_pos.detach().clone()
    initial_loss = None
    final_loss = None
    lo = sizes / 2.0 + 1.0e-6
    hi = 1.0 - sizes / 2.0 - 1.0e-6

    for it in range(stats.n_iters):
        opt.zero_grad()
        gamma = _annealed_gamma(it, stats.n_iters)
        clipped = torch.where(movable[:, None], opt_pos, pos0)
        wl = _weighted_average_wirelength(
            clipped,
            port_pos,
            owner_ids,
            pin_offsets,
            net_ids,
            n_nets,
            n_macros,
            n_ports,
            gamma,
        )
        rho = _density_grid_norm(clipped, sizes, rows, cols)
        overflow = torch.relu(rho - target_density)
        density = (overflow * overflow).mean() + 0.04 * torch.topk(
            rho.flatten(), max(1, rho.numel() // 10)
        ).values.mean()
        overlap = _hard_overlap_penalty(clipped, sizes, hard_n)
        route = clipped.new_tensor(0.0)
        if steiner_idx is not None:
            route = _steiner_route_congestion(
                clipped * scale,
                port_pos_phys,
                steiner_idx,
                benchmark,
                rows,
                cols,
            )
        loss = (
            float(wirelength_weight) * wl
            + float(density_weight) * density
            + float(overlap_weight) * overlap
            + float(stats.route_weight) * route
        )
        loss.backward()
        opt.step()
        with torch.no_grad():
            opt_pos.data[:, 0].clamp_(lo[:, 0], hi[:, 0])
            opt_pos.data[:, 1].clamp_(lo[:, 1], hi[:, 1])
            opt_pos.data[fixed] = pos0[fixed]

        value = float(loss.detach().cpu())
        if initial_loss is None:
            initial_loss = value
        final_loss = value
        if value < best_loss:
            best_loss = value
            best_pos = opt_pos.detach().clone()

    out = (best_pos * scale).detach().cpu().numpy().astype(np.float64)
    out[fixed_np] = benchmark.macro_positions.detach().cpu().numpy().astype(np.float64)[
        fixed_np
    ]
    _clamp_np(out, sizes_np, fixed_np, width, height, margin=1.0e-3)
    stats.initial_loss = initial_loss
    stats.final_loss = final_loss
    stats.best_loss = best_loss if math.isfinite(best_loss) else None
    stats.reason = "ok"
    return out, stats


def _normalize_optimizer(raw: str) -> str:
    name = str(raw or "adam").strip().lower().replace("-", "_")
    if name in {"nesterov", "sgd_nesterov", "nesterov_sgd"}:
        return "nesterov"
    if name == "adamw":
        return "adamw"
    return "adam"


def _make_optimizer(
    opt_pos: torch.Tensor, optimizer: str, lr: float
) -> torch.optim.Optimizer:
    if optimizer == "nesterov":
        return torch.optim.SGD(
            [opt_pos],
            lr=float(lr),
            momentum=0.90,
            nesterov=True,
        )
    if optimizer == "adamw":
        return torch.optim.AdamW([opt_pos], lr=float(lr), betas=(0.9, 0.98))
    return torch.optim.Adam([opt_pos], lr=float(lr), betas=(0.9, 0.98))


def _initial_seed_np(
    benchmark: Any, base_seed: np.ndarray | None, seed: int
) -> np.ndarray:
    n_total = int(benchmark.num_macros)
    width = float(benchmark.canvas_width)
    height = float(benchmark.canvas_height)
    sizes = benchmark.macro_sizes.detach().cpu().numpy().astype(np.float64)
    fixed = benchmark.macro_fixed.detach().cpu().numpy().astype(bool)
    original = benchmark.macro_positions.detach().cpu().numpy().astype(np.float64)

    if base_seed is not None and np.asarray(base_seed).shape == (n_total, 2):
        out = np.asarray(base_seed, dtype=np.float64).copy()
    else:
        out = original.copy()
        rng = np.random.RandomState(int(seed))
        jitter = rng.uniform(-1.0e-3, 1.0e-3, size=(n_total, 2))
        movable = ~fixed
        out[movable, 0] = width / 2.0 + jitter[movable, 0]
        out[movable, 1] = height / 2.0 + jitter[movable, 1]

    out[fixed] = original[fixed]
    _clamp_np(out, sizes, fixed, width, height, margin=1.0e-3)
    return out


def _clamp_np(
    pos: np.ndarray,
    sizes: np.ndarray,
    fixed: np.ndarray,
    width: float,
    height: float,
    margin: float,
) -> None:
    half_w = sizes[:, 0] / 2.0
    half_h = sizes[:, 1] / 2.0
    movable = ~fixed
    pos[movable, 0] = np.clip(
        pos[movable, 0], half_w[movable] + margin, width - half_w[movable] - margin
    )
    pos[movable, 1] = np.clip(
        pos[movable, 1], half_h[movable] + margin, height - half_h[movable] - margin
    )


def _density_grid_shape(benchmark: Any, n_total: int) -> tuple[int, int]:
    rows = int(getattr(benchmark, "grid_rows", 0) or 0)
    cols = int(getattr(benchmark, "grid_cols", 0) or 0)
    if rows <= 0 or cols <= 0:
        side = max(8, min(48, int(math.sqrt(max(1, n_total))) * 2))
        return side, side
    return max(4, min(64, rows)), max(4, min(64, cols))


def _annealed_gamma(iter_idx: int, n_iters: int) -> float:
    if n_iters <= 1:
        return 0.025
    t = float(iter_idx) / float(max(1, n_iters - 1))
    return 0.05 * (1.0 - t) + 0.012 * t


def _pin_coords_norm(
    positions: torch.Tensor,
    port_pos: torch.Tensor,
    owner_ids: torch.Tensor,
    pin_offsets: torch.Tensor,
    n_macros: int,
    n_ports: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    is_macro = owner_ids < n_macros
    macro_idx = torch.clamp(owner_ids, min=0, max=max(0, n_macros - 1))
    macro_pos = positions[macro_idx] + pin_offsets.to(
        device=positions.device, dtype=positions.dtype
    )
    if n_ports > 0:
        port_idx = torch.clamp(owner_ids - n_macros, min=0, max=n_ports - 1)
        port_at = port_pos[port_idx].to(dtype=positions.dtype)
    else:
        port_at = torch.zeros_like(macro_pos)
    px = torch.where(is_macro, macro_pos[:, 0], port_at[:, 0])
    py = torch.where(is_macro, macro_pos[:, 1], port_at[:, 1])
    return px, py


def _scatter_add(src: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.zeros((n,), device=src.device, dtype=src.dtype)
    return out.scatter_add(0, index, src)


def _scatter_amax(src: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.full((n,), -1.0e9, device=src.device, dtype=src.dtype)
    return out.scatter_reduce(0, index, src, "amax", include_self=True)


def _weighted_average_axis(
    coord: torch.Tensor,
    net_ids: torch.Tensor,
    n_nets: int,
    gamma: float,
) -> torch.Tensor:
    gamma_t = coord.new_tensor(max(1.0e-4, float(gamma)))
    max_pos = _scatter_amax(coord, net_ids, n_nets)
    exp_pos = torch.exp((coord - max_pos[net_ids]) / gamma_t)
    sum_pos = _scatter_add(exp_pos, net_ids, n_nets).clamp_min(1.0e-12)
    avg_pos = _scatter_add(coord * exp_pos, net_ids, n_nets) / sum_pos

    neg = -coord
    max_neg = _scatter_amax(neg, net_ids, n_nets)
    exp_neg = torch.exp((neg - max_neg[net_ids]) / gamma_t)
    sum_neg = _scatter_add(exp_neg, net_ids, n_nets).clamp_min(1.0e-12)
    avg_neg = _scatter_add(coord * exp_neg, net_ids, n_nets) / sum_neg
    return (avg_pos - avg_neg).clamp_min(0.0)


def _weighted_average_wirelength(
    positions: torch.Tensor,
    port_pos: torch.Tensor,
    owner_ids: torch.Tensor,
    pin_offsets: torch.Tensor,
    net_ids: torch.Tensor,
    n_nets: int,
    n_macros: int,
    n_ports: int,
    gamma: float,
) -> torch.Tensor:
    px, py = _pin_coords_norm(
        positions, port_pos, owner_ids, pin_offsets, n_macros, n_ports
    )
    wx = _weighted_average_axis(px, net_ids, n_nets, gamma)
    wy = _weighted_average_axis(py, net_ids, n_nets, gamma)
    return (wx + wy).sum() / max(1, int(n_nets))


def _steiner_route_congestion(
    positions_phys: torch.Tensor,
    port_pos_phys: torch.Tensor,
    steiner_idx: tuple[torch.Tensor, ...],
    benchmark: Any,
    rows: int,
    cols: int,
) -> torch.Tensor:
    src_ids, src_offsets, dst_ids, dst_offsets, n_sub, n_macros, n_ports = steiner_idx
    if int(n_sub) <= 0:
        return positions_phys.new_tensor(0.0)
    raise NotImplementedError("optional congestion loss not distributed")


def _density_grid_norm(
    positions: torch.Tensor, sizes: torch.Tensor, rows: int, cols: int
) -> torch.Tensor:
    xs = torch.linspace(0.0, 1.0, cols + 1, device=positions.device, dtype=positions.dtype)
    ys = torch.linspace(0.0, 1.0, rows + 1, device=positions.device, dtype=positions.dtype)
    cx, cy = positions[:, 0], positions[:, 1]
    w, h = sizes[:, 0], sizes[:, 1]
    xl, xr = cx - w / 2.0, cx + w / 2.0
    yl, yu = cy - h / 2.0, cy + h / 2.0
    xo = (torch.minimum(xr[:, None], xs[1:]) - torch.maximum(xl[:, None], xs[:-1])).clamp_min(0.0)
    yo = (torch.minimum(yu[:, None], ys[1:]) - torch.maximum(yl[:, None], ys[:-1])).clamp_min(0.0)
    return torch.einsum("nr,nc->rc", yo, xo) * float(rows * cols)


def _hard_overlap_penalty(
    positions: torch.Tensor, sizes: torch.Tensor, hard_n: int
) -> torch.Tensor:
    if hard_n <= 1:
        return positions.new_tensor(0.0)
    hard_pos = positions[:hard_n]
    hard_sizes = sizes[:hard_n]
    dx = torch.abs(hard_pos[:, 0:1] - hard_pos[:, 0:1].T)
    dy = torch.abs(hard_pos[:, 1:2] - hard_pos[:, 1:2].T)
    sep_x = (hard_sizes[:, 0:1] + hard_sizes[:, 0:1].T) / 2.0
    sep_y = (hard_sizes[:, 1:2] + hard_sizes[:, 1:2].T) / 2.0
    ox = torch.relu(sep_x - dx)
    oy = torch.relu(sep_y - dy)
    overlap = ox * oy
    overlap.fill_diagonal_(0.0)
    return overlap.mean()
