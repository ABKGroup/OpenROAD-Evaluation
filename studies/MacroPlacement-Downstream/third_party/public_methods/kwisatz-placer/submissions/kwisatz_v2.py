# June research snapshot and public release adaptation; see NOTICE and provenance.csv.
from __future__ import annotations

import math
import os
import sys
import time
import logging
from collections import deque
from typing import Optional

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from macro_place.benchmark import Benchmark
from triton_kernels import (
    batched_wa_wirelength,
    batched_density_scatter,
    batched_route_demand,
)

log = logging.getLogger(__name__)

GAMMA_COEF     = 24.0
GAMMA_INIT_MUL = 10.0
UPPER_PCOF     = 1.05
LOWER_PCOF     = 0.95
LAM_FLOOR      = 1e-4
WARMUP_ITERS   = 50
LAM_UPDATE_N   = 50

SEEDS              = 256
QUIET              = True
CUDA_MEM_PCT       = 100.0
NONCUDA_GB         = 0.2

ENABLE_ROUTE_FORCE             = True
ROUTE_FORCE_SIGMA_BINS         = 4.0
ROUTE_FORCE_CONG_POWER         = 2.0
CONGEST_WEIGHT                 = 0.1
ROUTE_FORCE_OVERFLOW_THRESHOLD = 0.2
ROUTE_FORCE_RAMP_ITERS         = 100
ROUTE_FORCE_GRACE_ITERS        = 200

USE_MACRO_BLOCKAGE = False   
ALIGNED_SMOOTHING  = False   
ATTRIBUTED_FORCE   = False   

DISABLE_NUDGE         = False
NUDGE_MAX_WORKERS     = 16
NUDGE_BUDGET_SEC      = 600.0

SAVE_POSTLEGAL_PATH: Optional[str] = None
_LAST_OPPOSING_H_PROJECT_DETAIL: dict[str, object] = {}

def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return bool(default)
    return raw.strip().lower() in {"1", "true", "yes", "on"}

def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return int(default)
    try:
        return int(raw)
    except ValueError:
        return int(default)

def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return float(default)
    try:
        return float(raw)
    except ValueError:
        return float(default)

def _env_int_set(name: str) -> set[int]:
    out: set[int] = set()
    for token in os.environ.get(name, "").replace(";", ",").split(","):
        token = token.strip()
        if not token:
            continue
        try:
            value = int(token)
        except ValueError:
            continue
        if value > 0:
            out.add(value)
    return out

def _xy(p: torch.Tensor, N: int):

    return p[:, :N], p[:, N:]

def _clamp_batch(p, lo_x, hi_x, lo_y, hi_y, N):

    x = torch.max(torch.min(p[:, :N], hi_x), lo_x)
    y = torch.max(torch.min(p[:, N:], hi_y), lo_y)
    return torch.cat([x, y], dim=1)

def _overflow_batch(p, N, hw, hh, bin_x_lo, bin_x_hi, bin_y_lo, bin_y_hi,
                    cell_area, tgt, areas):

    dmap = batched_density_scatter(p, N, hw, hh, bin_x_lo, bin_x_hi,
                                   bin_y_lo, bin_y_hi)
    of_area = (dmap - tgt * cell_area).clamp(0).sum(dim=[1, 2])
    return of_area / areas.sum().clamp(min=1e-12)

def _hpwl_batch(p, N, pin_mac, pin_net, fix_xy, fix_net, num_nets, nw, pin_offset):

    B = p.shape[0]
    px, py = _xy(p, N)
    mpx = px[:, pin_mac] + pin_offset[:, 0]
    mpy = py[:, pin_mac] + pin_offset[:, 1]
    if fix_xy.shape[0] > 0:
        fx = fix_xy[:, 0].unsqueeze(0).expand(B, -1)
        fy = fix_xy[:, 1].unsqueeze(0).expand(B, -1)
        apx = torch.cat([mpx, fx], 1)
        apy = torch.cat([mpy, fy], 1)
        anet = torch.cat([pin_net, fix_net])
    else:
        apx, apy, anet = mpx, mpy, pin_net
    inf_ = float('inf')
    mx = torch.full((B, num_nets), -inf_, device=p.device)
    mn = torch.full((B, num_nets),  inf_, device=p.device)
    my = torch.full((B, num_nets), -inf_, device=p.device)
    ny = torch.full((B, num_nets),  inf_, device=p.device)
    ne = anet.unsqueeze(0).expand(B, -1)
    mx.scatter_reduce_(1, ne, apx, reduce='amax', include_self=True)
    mn.scatter_reduce_(1, ne, apx, reduce='amin', include_self=True)
    my.scatter_reduce_(1, ne, apy, reduce='amax', include_self=True)
    ny.scatter_reduce_(1, ne, apy, reduce='amin', include_self=True)
    return (nw * ((mx - mn) + (my - ny))).clamp(0).sum(1)

def _update_lam_batch(lam, delta_hpwl, it, ref_hpwl, upper_pcof=1.05):

    improving = delta_hpwl < 0
    mu_imp = upper_pcof * max(0.9999 ** it, 0.98)
    pcof_t = torch.tensor(upper_pcof, device=lam.device, dtype=lam.dtype)
    mu_wl  = upper_pcof * torch.pow(
        pcof_t, -delta_hpwl / ref_hpwl
    ).clamp(min=LOWER_PCOF, max=upper_pcof)
    mu = torch.where(improving, torch.full_like(lam, mu_imp), mu_wl)
    return (lam * mu).clamp(max=1e6)

def _build_nets(benchmark: Benchmark, device: torch.device):

    nm     = int(benchmark.num_macros)
    nw_host = (benchmark.net_weights.cpu().tolist()
               if hasattr(benchmark.net_weights, "cpu")
               else list(benchmark.net_weights))
    port_pos_np = (benchmark.port_positions.cpu().float().numpy()
                   if hasattr(benchmark.port_positions, "cpu")
                   else np.asarray(benchmark.port_positions, dtype=np.float32))

    pin_mac_list, pin_mac_offset_list, pin_mac_net_list = [], [], []
    fix_xy_list, fix_net_list = [], []
    pair_src_nodes, pair_src_offsets = [], []
    pair_snk_nodes, pair_snk_offsets = [], []
    pair_weights = []

    for net_idx, net_pins in enumerate(benchmark.net_pin_nodes):
        net_pins_list = (net_pins.tolist() if hasattr(net_pins, "tolist")
                         else list(net_pins))
        if not net_pins_list:
            continue
        net_offs = benchmark.net_pin_offsets[net_idx]
        net_offs_list = (net_offs.tolist() if hasattr(net_offs, "tolist")
                         else list(net_offs))
        w = float(nw_host[net_idx]) if net_idx < len(nw_host) else 1.0

        resolved = []
        for k, owner_slot in enumerate(net_pins_list):
            o = int(owner_slot[0])
            dx = float(net_offs_list[k][0])
            dy = float(net_offs_list[k][1])
            if o < nm:

                resolved.append((o, dx, dy, True))
                pin_mac_list.append(o)
                pin_mac_offset_list.append([dx, dy])
                pin_mac_net_list.append(net_idx)
            else:

                p = port_pos_np[o - nm]
                px, py = float(p[0]) + dx, float(p[1]) + dy
                resolved.append((o, px, py, False))
                fix_xy_list.append([px, py])
                fix_net_list.append(net_idx)

        if len(resolved) < 2:
            continue
        src_o, src_dx, src_dy, _ = resolved[0]
        for k in range(1, len(resolved)):
            snk_o, snk_dx, snk_dy, _ = resolved[k]
            pair_src_nodes.append(src_o)
            pair_src_offsets.append([src_dx, src_dy])
            pair_snk_nodes.append(snk_o)
            pair_snk_offsets.append([snk_dx, snk_dy])
            pair_weights.append(w)

    def _t_long(xs):
        return (torch.tensor(xs, dtype=torch.long, device=device)
                if xs else torch.zeros(0, dtype=torch.long, device=device))

    def _t_xy(xs):
        return (torch.tensor(xs, dtype=torch.float32, device=device)
                if xs else torch.zeros(0, 2, dtype=torch.float32, device=device))

    def _t_f(xs):
        return (torch.tensor(xs, dtype=torch.float32, device=device)
                if xs else torch.zeros(0, dtype=torch.float32, device=device))

    return (_t_long(pin_mac_list),
            _t_long(pin_mac_net_list),
            _t_xy(fix_xy_list),
            _t_long(fix_net_list),
            _t_xy(pin_mac_offset_list),
            _t_long(pair_src_nodes),
            _t_long(pair_snk_nodes),
            _t_xy(pair_src_offsets),
            _t_xy(pair_snk_offsets),
            _t_f(pair_weights))

def _is_output_port_name(name: str) -> bool:
    raw = str(name)
    base = raw.split("[", 1)[0]
    return base.endswith("_o") or "_o[" in raw or base.endswith("_out")

def _empty_output_path_terms(device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "soft_nodes": torch.zeros(0, dtype=torch.long, device=device),
        "soft_targets": torch.zeros(0, 2, dtype=torch.float32, device=device),
        "soft_weights": torch.zeros(0, dtype=torch.float32, device=device),
        "hard_nodes": torch.zeros(0, dtype=torch.long, device=device),
        "hard_targets": torch.zeros(0, 2, dtype=torch.float32, device=device),
        "hard_weights": torch.zeros(0, dtype=torch.float32, device=device),
    }

def _build_output_path_terms(benchmark: Benchmark, device: torch.device) -> dict[str, torch.Tensor]:
    port_names = list(getattr(benchmark, "port_names", []) or [])
    if not port_names:
        return _empty_output_path_terms(device)

    nm = int(benchmark.num_macros)
    n_hard = int(getattr(benchmark, "num_hard_macros", 0))
    port_pos = (
        benchmark.port_positions.detach().cpu().float()
        if hasattr(benchmark.port_positions, "detach")
        else torch.tensor(benchmark.port_positions, dtype=torch.float32)
    )
    nw_host = (
        benchmark.net_weights.detach().cpu().float().tolist()
        if hasattr(benchmark.net_weights, "detach")
        else list(benchmark.net_weights)
    )
    output_ports = {idx for idx, name in enumerate(port_names) if _is_output_port_name(str(name))}
    if not output_ports:
        return _empty_output_path_terms(device)

    soft_edges: list[tuple[int, list[float], float]] = []
    soft_target_sum: dict[int, torch.Tensor] = {}
    soft_target_weight: dict[int, float] = {}
    nets: list[tuple[float, list[int], list[int]]] = []
    for net_idx, net_pins in enumerate(benchmark.net_pin_nodes):
        net_pins_list = net_pins.tolist() if hasattr(net_pins, "tolist") else list(net_pins)
        if not net_pins_list:
            continue
        net_offs = benchmark.net_pin_offsets[net_idx]
        net_offs_list = net_offs.tolist() if hasattr(net_offs, "tolist") else list(net_offs)
        net_weight = float(nw_host[net_idx]) if net_idx < len(nw_host) else 1.0
        net_weight = max(net_weight, 0.0)
        if net_weight <= 0.0:
            continue

        output_targets: list[torch.Tensor] = []
        soft_nodes: list[int] = []
        hard_nodes: list[int] = []
        for pin_idx, owner_slot in enumerate(net_pins_list):
            owner = int(owner_slot[0])
            dx = float(net_offs_list[pin_idx][0]) if pin_idx < len(net_offs_list) else 0.0
            dy = float(net_offs_list[pin_idx][1]) if pin_idx < len(net_offs_list) else 0.0
            if owner >= nm:
                port_idx = owner - nm
                if port_idx in output_ports and 0 <= port_idx < int(port_pos.shape[0]):
                    output_targets.append(port_pos[port_idx] + torch.tensor([dx, dy], dtype=torch.float32))
            elif n_hard <= owner < nm:
                soft_nodes.append(owner)
            elif 0 <= owner < n_hard:
                hard_nodes.append(owner)
        if output_targets and soft_nodes:
            for soft in soft_nodes:
                for target in output_targets:
                    soft_edges.append((soft, [float(target[0]), float(target[1])], net_weight))
                    soft_target_sum[soft] = soft_target_sum.get(soft, torch.zeros(2, dtype=torch.float32)) + target * net_weight
                    soft_target_weight[soft] = soft_target_weight.get(soft, 0.0) + net_weight
        if hard_nodes and soft_nodes:
            nets.append((net_weight, hard_nodes, soft_nodes))

    hard_target_sum: dict[int, torch.Tensor] = {}
    hard_target_weight: dict[int, float] = {}
    for net_weight, hard_nodes, soft_nodes in nets:
        for soft in soft_nodes:
            soft_w = soft_target_weight.get(soft, 0.0)
            if soft_w <= 0.0:
                continue
            target = soft_target_sum[soft] / soft_w
            combined_weight = net_weight * soft_w
            for hard in hard_nodes:
                hard_target_sum[hard] = hard_target_sum.get(hard, torch.zeros(2, dtype=torch.float32)) + target * combined_weight
                hard_target_weight[hard] = hard_target_weight.get(hard, 0.0) + combined_weight

    terms = _empty_output_path_terms(device)
    if soft_edges:
        terms["soft_nodes"] = torch.tensor([item[0] for item in soft_edges], dtype=torch.long, device=device)
        terms["soft_targets"] = torch.tensor([item[1] for item in soft_edges], dtype=torch.float32, device=device)
        terms["soft_weights"] = torch.tensor([item[2] for item in soft_edges], dtype=torch.float32, device=device)
    if hard_target_weight:
        hard_items = sorted(hard_target_weight)
        terms["hard_nodes"] = torch.tensor(hard_items, dtype=torch.long, device=device)
        terms["hard_targets"] = torch.stack(
            [hard_target_sum[hard] / max(hard_target_weight[hard], 1.0e-12) for hard in hard_items]
        ).to(device=device, dtype=torch.float32)
        terms["hard_weights"] = torch.tensor(
            [hard_target_weight[hard] for hard in hard_items],
            dtype=torch.float32,
            device=device,
        )
    return terms

def _weighted_target_l1(
    px: torch.Tensor,
    py: torch.Tensor,
    nodes: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    if nodes.numel() == 0 or targets.numel() == 0 or weights.numel() == 0:
        return torch.zeros(px.shape[0], device=px.device, dtype=px.dtype)
    node_x = px[:, nodes]
    node_y = py[:, nodes]
    target_x = targets[:, 0].to(device=px.device, dtype=px.dtype).unsqueeze(0)
    target_y = targets[:, 1].to(device=py.device, dtype=py.dtype).unsqueeze(0)
    w = weights.to(device=px.device, dtype=px.dtype).unsqueeze(0)
    denom = w.sum().clamp(min=1.0e-12)
    dist = (node_x - target_x).abs() + (node_y - target_y).abs()
    return (dist * w).sum(dim=1) / denom / max(float(scale), 1.0)

def compute_output_path_penalty(
    p: torch.Tensor,
    N: int,
    terms: dict[str, torch.Tensor],
    *,
    soft_weight: float,
    hard_weight: float,
    scale: float,
) -> torch.Tensor:
    px, py = _xy(p, N)
    soft = _weighted_target_l1(
        px,
        py,
        terms["soft_nodes"],
        terms["soft_targets"],
        terms["soft_weights"],
        scale,
    )
    hard = _weighted_target_l1(
        px,
        py,
        terms["hard_nodes"],
        terms["hard_targets"],
        terms["hard_weights"],
        scale,
    )
    return max(0.0, float(soft_weight)) * soft + max(0.0, float(hard_weight)) * hard

def _legalize_batch(
    positions: torch.Tensor,      
    sizes: torch.Tensor,          
    cw: float, ch: float,
    fixed_mask: torch.Tensor,     
    max_iter: int = 1000,
    step_size: float = 0.9,

    iter_gap: float = 0.05,

    legal_eps: float = 0.0,
    verbose: bool = False,
):

    B, N, _ = positions.shape
    device = positions.device
    dtype  = positions.dtype

    hw = sizes[:, 0] / 2
    hh = sizes[:, 1] / 2
    x_min = hw.view(1, N)
    x_max = (cw - hw).view(1, N)
    y_min = hh.view(1, N)
    y_max = (ch - hh).view(1, N)

    sep_x_iter = hw.unsqueeze(1) + hw.unsqueeze(0) + iter_gap
    sep_y_iter = hh.unsqueeze(1) + hh.unsqueeze(0) + iter_gap
    sep_x      = hw.unsqueeze(1) + hw.unsqueeze(0)
    sep_y      = hh.unsqueeze(1) + hh.unsqueeze(0)
    eye = torch.eye(N, dtype=torch.bool, device=device)
    movable = (~fixed_mask).to(dtype).view(1, N, 1)

    pos = positions.clone()
    pos[..., 0] = pos[..., 0].clamp(x_min, x_max)
    pos[..., 1] = pos[..., 1].clamp(y_min, y_max)

    step = step_size
    it = 0
    for it in range(max_iter):
        dx = pos[:, :, None, 0] - pos[:, None, :, 0]
        dy = pos[:, :, None, 1] - pos[:, None, :, 1]
        ox = (sep_x_iter - dx.abs()).clamp(min=0)
        oy = (sep_y_iter - dy.abs()).clamp(min=0)
        overlap_mask = (ox > 0) & (oy > 0) & (~eye).unsqueeze(0)
        if not overlap_mask.any():
            break
        norm = (dx * dx + dy * dy).clamp(min=1e-12).sqrt()
        unit_dx = dx / norm
        unit_dy = dy / norm
        mag = torch.minimum(ox, oy)
        push_x = torch.where(overlap_mask, 0.5 * mag * unit_dx, torch.zeros_like(mag))
        push_y = torch.where(overlap_mask, 0.5 * mag * unit_dy, torch.zeros_like(mag))
        total_push = torch.stack([push_x.sum(dim=2), push_y.sum(dim=2)], dim=-1)
        pos = pos + step * total_push * movable
        pos[..., 0] = pos[..., 0].clamp(x_min, x_max)
        pos[..., 1] = pos[..., 1].clamp(y_min, y_max)
        if it > 50 and it % 50 == 0:
            step = max(step * 0.98, 0.3)

    dx = pos[:, :, None, 0] - pos[:, None, :, 0]
    dy = pos[:, :, None, 1] - pos[:, None, :, 1]
    ox = (sep_x - dx.abs()).clamp(min=0)
    oy = (sep_y - dy.abs()).clamp(min=0)
    final_overlap = (ox > legal_eps) & (oy > legal_eps) & (~eye).unsqueeze(0)
    seed_legal = ~final_overlap.any(dim=(1, 2))

    if verbose:
        n_legal = int(seed_legal.sum().item())
        print(f"  [legalize] iters={it+1}  legal={n_legal}/{B}")
    return pos, seed_legal

@torch.no_grad()
def compute_route_forces(
    pos: torch.Tensor,            
    N: int,
    n_hard: int,
    hw: torch.Tensor,             
    hh: torch.Tensor,
    pair_src, pair_snk, pair_src_off, pair_snk_off, pair_w,
    port_xy: torch.Tensor,
    bin_x_lo: torch.Tensor, bin_x_hi: torch.Tensor,
    bin_y_lo: torch.Tensor, bin_y_hi: torch.Tensor,
    gr: int, gc: int,
    bin_w: float, bin_h: float,
    fixed_fl: torch.Tensor,       
    hrouting_alloc: float = 0.0,
    vrouting_alloc: float = 0.0,
) -> torch.Tensor:

    import torch.nn.functional as F

    B = pos.shape[0]
    H, V = batched_route_demand(pos, N, pair_src, pair_snk,
                                 pair_src_off, pair_snk_off, pair_w,
                                 port_xy, gr, gc, bin_w, bin_h)

    px = pos[:, :N]
    py = pos[:, N:]
    xl = (px - hw).unsqueeze(2)                                
    xh = (px + hw).unsqueeze(2)
    yl = (py - hh).unsqueeze(2)
    yh = (py + hh).unsqueeze(2)
    xov = (xh.minimum(bin_x_hi.view(1, 1, -1)) -
           xl.maximum(bin_x_lo.view(1, 1, -1))).clamp(0)       
    yov = (yh.minimum(bin_y_hi.view(1, 1, -1)) -
           yl.maximum(bin_y_lo.view(1, 1, -1))).clamp(0)       

    if USE_MACRO_BLOCKAGE and (hrouting_alloc > 0 or vrouting_alloc > 0):

        blockage = torch.einsum('bmr,bmc->brc',
                                 yov[:, :n_hard, :], xov[:, :n_hard, :])
        H = H + blockage * hrouting_alloc
        V = V + blockage * vrouting_alloc

    sigma = ROUTE_FORCE_SIGMA_BINS
    half_k = max(1, int(round(3.0 * sigma)))                    
    coords = torch.arange(-half_k, half_k + 1,
                           device=pos.device, dtype=pos.dtype)
    g1d = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g1d = g1d / g1d.sum()
    g_horiz = g1d.view(1, 1, 1, -1)
    g_vert  = g1d.view(1, 1, -1, 1)

    score_field = (H + V).clamp(min=0.0).pow(ROUTE_FORCE_CONG_POWER)

    if ALIGNED_SMOOTHING:

        Hp = H.clamp(min=0.0).pow(ROUTE_FORCE_CONG_POWER)
        Vp = V.clamp(min=0.0).pow(ROUTE_FORCE_CONG_POWER)
        Hcong = F.conv2d(F.pad(Hp.unsqueeze(1), (0, 0, half_k, half_k), mode="replicate"),
                         g_vert).squeeze(1)
        Vcong = F.conv2d(F.pad(Vp.unsqueeze(1), (half_k, half_k, 0, 0), mode="replicate"),
                         g_horiz).squeeze(1)
    else:
        cong_4d = score_field.unsqueeze(1)                       
        Hcong = F.conv2d(F.pad(cong_4d, (half_k, half_k, 0, 0), mode="replicate"),
                         g_horiz).squeeze(1)
        Vcong = F.conv2d(F.pad(cong_4d, (0, 0, half_k, half_k), mode="replicate"),
                         g_vert).squeeze(1)

    grad_x = torch.zeros_like(Hcong)
    grad_x[:, :, 1:-1] = (Hcong[:, :, 2:] - Hcong[:, :, :-2]) / (2.0 * bin_w)
    grad_y = torch.zeros_like(Vcong)
    grad_y[:, 1:-1, :] = (Vcong[:, 2:, :] - Vcong[:, :-2, :]) / (2.0 * bin_h)
    force_x_field = -grad_x
    force_y_field = -grad_y

    if ATTRIBUTED_FORCE:

        macro_pos = torch.stack([px, py], dim=-1)                
        port_b = port_xy.unsqueeze(0).expand(B, -1, -1)
        all_pos = torch.cat([macro_pos, port_b], dim=1)          

        src_xy = all_pos[:, pair_src]                            
        snk_xy = all_pos[:, pair_snk]
        x_src = src_xy[..., 0] + pair_src_off[:, 0]
        y_src = src_xy[..., 1] + pair_src_off[:, 1]
        x_snk = snk_xy[..., 0] + pair_snk_off[:, 0]
        y_snk = snk_xy[..., 1] + pair_snk_off[:, 1]

        c_src = (x_src / bin_w).floor().long().clamp(0, gc - 1)
        r_src = (y_src / bin_h).floor().long().clamp(0, gr - 1)
        c_snk = (x_snk / bin_w).floor().long().clamp(0, gc - 1)
        r_snk = (y_snk / bin_h).floor().long().clamp(0, gr - 1)

        P = pair_src.shape[0]
        b_idx = torch.arange(B, device=pos.device).view(B, 1).expand(-1, P)

        src_score = score_field[b_idx, r_src, c_src]             
        snk_score = score_field[b_idx, r_snk, c_snk]
        pair_score = (src_score + snk_score) * pair_w.view(1, -1)

        src_fx = pair_score * force_x_field[b_idx, r_src, c_src]
        src_fy = pair_score * force_y_field[b_idx, r_src, c_src]
        snk_fx = pair_score * force_x_field[b_idx, r_snk, c_snk]
        snk_fy = pair_score * force_y_field[b_idx, r_snk, c_snk]

        src_macro = (pair_src < N).to(pos.dtype).unsqueeze(0)
        snk_macro = (pair_snk < N).to(pos.dtype).unsqueeze(0)
        src_fx = src_fx * src_macro
        src_fy = src_fy * src_macro
        snk_fx = snk_fx * snk_macro
        snk_fy = snk_fy * snk_macro

        pair_src_idx = pair_src.clamp(max=N - 1).unsqueeze(0).expand(B, -1)
        pair_snk_idx = pair_snk.clamp(max=N - 1).unsqueeze(0).expand(B, -1)
        fx = torch.zeros(B, N, device=pos.device, dtype=pos.dtype)
        fy = torch.zeros(B, N, device=pos.device, dtype=pos.dtype)
        fx.scatter_add_(1, pair_src_idx, src_fx)
        fy.scatter_add_(1, pair_src_idx, src_fy)
        fx.scatter_add_(1, pair_snk_idx, snk_fx)
        fy.scatter_add_(1, pair_snk_idx, snk_fy)
    else:
        fx = (yov * torch.bmm(xov, force_x_field.transpose(-2, -1))).sum(-1)
        fy = (yov * torch.bmm(xov, force_y_field.transpose(-2, -1))).sum(-1)

    force_flat = torch.cat([fx, fy], dim=1)                    
    force_flat[:, fixed_fl] = 0.0
    return force_flat

@torch.no_grad()
def compute_pdn_channel_forces(
    pos: torch.Tensor,
    N: int,
    n_hard: int,
    hw: torch.Tensor,
    hh: torch.Tensor,
    fixed_fl: torch.Tensor,
    core_w: float,
    core_h: float,
) -> torch.Tensor:
    gap_min = float(os.environ.get("KWISATZ_PDN_CHANNEL_GAP_MIN_UM", "8.0"))
    gap_max = max(gap_min, float(os.environ.get("KWISATZ_PDN_CHANNEL_GAP_MAX_UM", "64.0")))
    overlap_min = max(0.0, float(os.environ.get("KWISATZ_PDN_CHANNEL_OVERLAP_MIN_UM", "8.0")))
    h_weight = max(0.0, float(os.environ.get("KWISATZ_PDN_CHANNEL_H_WEIGHT", "1.0")))
    v_weight = max(0.0, float(os.environ.get("KWISATZ_PDN_CHANNEL_V_WEIGHT", "1.0")))
    if n_hard <= 1 or gap_max <= gap_min:
        out = torch.zeros_like(pos)
        out[:, fixed_fl] = 0.0
        return out

    px = pos[:, :N][:, :n_hard]
    py = pos[:, N:][:, :n_hard]
    hard_hw = hw[:n_hard].view(1, 1, -1)
    hard_hh = hh[:n_hard].view(1, 1, -1)
    xl = px - hard_hw.squeeze(1)
    xh = px + hard_hw.squeeze(1)
    yl = py - hard_hh.squeeze(1)
    yh = py + hard_hh.squeeze(1)

    eye = torch.eye(n_hard, dtype=torch.bool, device=pos.device).unsqueeze(0)
    band = max(gap_max - gap_min, 1.0)

    y_gap = yl.unsqueeze(1) - yh.unsqueeze(2)
    x_overlap = (
        torch.minimum(xh.unsqueeze(1), xh.unsqueeze(2))
        - torch.maximum(xl.unsqueeze(1), xl.unsqueeze(2))
    ).clamp(min=0.0)
    h_mask = (y_gap >= gap_min) & (y_gap <= gap_max) & (x_overlap >= overlap_min) & (~eye)
    h_mag = torch.where(
        h_mask,
        ((gap_max - y_gap) / band).clamp(min=0.0, max=1.0)
        * (x_overlap / max(float(core_w), 1.0)).clamp(max=1.0),
        torch.zeros_like(y_gap),
    )

    x_gap = xl.unsqueeze(1) - xh.unsqueeze(2)
    y_overlap = (
        torch.minimum(yh.unsqueeze(1), yh.unsqueeze(2))
        - torch.maximum(yl.unsqueeze(1), yl.unsqueeze(2))
    ).clamp(min=0.0)
    v_mask = (x_gap >= gap_min) & (x_gap <= gap_max) & (y_overlap >= overlap_min) & (~eye)
    v_mag = torch.where(
        v_mask,
        ((gap_max - x_gap) / band).clamp(min=0.0, max=1.0)
        * (y_overlap / max(float(core_h), 1.0)).clamp(max=1.0),
        torch.zeros_like(x_gap),
    )

    fx_hard = v_weight * (-v_mag.sum(dim=2) + v_mag.sum(dim=1))
    fy_hard = h_weight * (-h_mag.sum(dim=2) + h_mag.sum(dim=1))
    fx = torch.zeros(pos.shape[0], N, device=pos.device, dtype=pos.dtype)
    fy = torch.zeros(pos.shape[0], N, device=pos.device, dtype=pos.dtype)
    fx[:, :n_hard] = fx_hard
    fy[:, :n_hard] = fy_hard
    force_flat = torch.cat([fx, fy], dim=1)
    force_flat[:, fixed_fl] = 0.0
    return force_flat

@torch.no_grad()
def compute_pdn_opposing_h_forces(
    pos: torch.Tensor,
    N: int,
    n_hard: int,
    hw: torch.Tensor,
    hh: torch.Tensor,
    fixed_fl: torch.Tensor,
    core_w: float,
) -> torch.Tensor:
    gap_min = _env_float("KWISATZ_OPPOSING_H_FORCE_GAP_MIN_UM", 8.0)
    gap_max = max(gap_min, _env_float("KWISATZ_OPPOSING_H_FORCE_GAP_MAX_UM", 24.0))
    overlap_min = max(0.0, _env_float("KWISATZ_OPPOSING_H_FORCE_OVERLAP_MIN_UM", 8.0))
    target_gap = max(gap_max, _env_float("KWISATZ_OPPOSING_H_FORCE_TARGET_GAP_UM", 28.0))
    mode = os.environ.get("KWISATZ_OPPOSING_H_FORCE_MODE", "x_break").strip().lower()
    if mode not in {"x_break", "y_widen", "xy"}:
        mode = "x_break"
    x_weight = max(0.0, _env_float("KWISATZ_OPPOSING_H_FORCE_X_WEIGHT", 1.0))
    y_weight = max(0.0, _env_float("KWISATZ_OPPOSING_H_FORCE_Y_WEIGHT", 1.0))
    if mode == "x_break":
        y_weight = 0.0
    elif mode == "y_widen":
        x_weight = 0.0
    if n_hard <= 1 or gap_max <= gap_min or (x_weight <= 0.0 and y_weight <= 0.0):
        out = torch.zeros_like(pos)
        out[:, fixed_fl] = 0.0
        return out

    px = pos[:, :N][:, :n_hard]
    py = pos[:, N:][:, :n_hard]
    hard_hw = hw[:n_hard].view(1, 1, -1)
    hard_hh = hh[:n_hard].view(1, 1, -1)
    xl = px - hard_hw.squeeze(1)
    xh = px + hard_hw.squeeze(1)
    yl = py - hard_hh.squeeze(1)
    yh = py + hard_hh.squeeze(1)

    eye = torch.eye(n_hard, dtype=torch.bool, device=pos.device).unsqueeze(0)
    y_gap = yl.unsqueeze(1) - yh.unsqueeze(2)
    x_overlap = (
        torch.minimum(xh.unsqueeze(1), xh.unsqueeze(2))
        - torch.maximum(xl.unsqueeze(1), xl.unsqueeze(2))
    ).clamp(min=0.0)
    h_mask = (y_gap >= gap_min) & (y_gap <= gap_max) & (x_overlap >= overlap_min) & (~eye)
    if not bool(h_mask.any()):
        out = torch.zeros_like(pos)
        out[:, fixed_fl] = 0.0
        return out

    band = max(gap_max - gap_min, 1.0)
    gap_pressure = ((gap_max - y_gap) / band).clamp(min=0.0, max=1.0)
    overlap_pressure = (x_overlap / max(float(core_w), 1.0)).clamp(max=1.0)
    pair_pressure = torch.where(h_mask, gap_pressure * overlap_pressure, torch.zeros_like(y_gap))

    dx = px.unsqueeze(2) - px.unsqueeze(1)
    x_sign = torch.where(dx >= 0.0, torch.ones_like(dx), -torch.ones_like(dx))
    x_pair = x_sign * pair_pressure
    fx_hard = x_weight * (x_pair.sum(dim=2) - x_pair.sum(dim=1))

    y_deficit = (target_gap - y_gap).clamp(min=0.0) / max(target_gap - gap_min, 1.0)
    y_pair = torch.where(h_mask, y_deficit * overlap_pressure, torch.zeros_like(y_gap))
    fy_hard = y_weight * (y_pair.sum(dim=2) - y_pair.sum(dim=1))

    fx = torch.zeros(pos.shape[0], N, device=pos.device, dtype=pos.dtype)
    fy = torch.zeros(pos.shape[0], N, device=pos.device, dtype=pos.dtype)
    fx[:, :n_hard] = fx_hard
    fy[:, :n_hard] = fy_hard
    force_flat = torch.cat([fx, fy], dim=1)
    force_flat[:, fixed_fl] = 0.0
    return force_flat

@torch.no_grad()
def project_pdn_opposing_h_topology(
    pos: torch.Tensor,
    N: int,
    n_hard: int,
    hw: torch.Tensor,
    hh: torch.Tensor,
    fixed_fl: torch.Tensor,
    lo_x: torch.Tensor,
    hi_x: torch.Tensor,
    lo_y: torch.Tensor,
    hi_y: torch.Tensor,
    core_w: float,
    core_h: float,
    output_path_terms: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    global _LAST_OPPOSING_H_PROJECT_DETAIL
    gap_min = _env_float("KWISATZ_OPPOSING_H_PROJECT_GAP_MIN_UM", 8.0)
    gap_max = max(gap_min, _env_float("KWISATZ_OPPOSING_H_PROJECT_GAP_MAX_UM", 24.0))
    overlap_min = max(0.0, _env_float("KWISATZ_OPPOSING_H_PROJECT_OVERLAP_MIN_UM", 8.0))
    delta_um = max(0.0, _env_float("KWISATZ_OPPOSING_H_PROJECT_DELTA_UM", 24.0))
    max_macros = max(1, _env_int("KWISATZ_OPPOSING_H_PROJECT_MAX_MACROS", 12))
    strength = min(1.0, max(0.0, _env_float("KWISATZ_OPPOSING_H_PROJECT_FRACTION", 1.0)))
    mode = os.environ.get("KWISATZ_OPPOSING_H_PROJECT_MODE", "x_spread").strip().lower().replace("-", "_")
    if mode in {"pair_x_break", "cluster_x_break"}:
        mode = "x_break"
    if mode not in {"x_spread", "x_push", "x_break", "y_widen", "xy"}:
        mode = "x_spread"
    source = os.environ.get("KWISATZ_OPPOSING_H_PROJECT_SOURCE", "postpush").strip().lower()
    clustered = _env_bool("KWISATZ_OPPOSING_H_PROJECT_CLUSTERED", False)
    cluster_join_gap = max(0.0, _env_float("KWISATZ_OPPOSING_H_PROJECT_CLUSTER_JOIN_GAP_UM", 12.0))
    cluster_top_k = max(1, _env_int("KWISATZ_OPPOSING_H_PROJECT_CLUSTER_TOP_K", 2))
    cluster_max_pairs = max(1, _env_int("KWISATZ_OPPOSING_H_PROJECT_CLUSTER_MAX_PAIRS", 64))
    legalize_projected = _env_bool("KWISATZ_OPPOSING_H_PROJECT_LEGALIZE", False)
    legalize_require_legal = _env_bool("KWISATZ_OPPOSING_H_PROJECT_LEGALIZE_REQUIRE_LEGAL", True)
    legalize_max_iters = max(1, _env_int("KWISATZ_OPPOSING_H_PROJECT_LEGALIZE_MAX_ITERS", 200))
    legalize_step = max(0.05, _env_float("KWISATZ_OPPOSING_H_PROJECT_LEGALIZE_STEP", 0.9))
    legalize_iter_gap = max(0.0, _env_float("KWISATZ_OPPOSING_H_PROJECT_LEGALIZE_ITER_GAP_UM", 0.05))
    collision_guard = _env_bool("KWISATZ_OPPOSING_H_PROJECT_COLLISION_GUARD", False)
    collision_gap = max(0.0, _env_float("KWISATZ_OPPOSING_H_PROJECT_COLLISION_GAP_UM", 0.05))
    target_tokens = [
        token.strip().lower()
        for token in os.environ.get("KWISATZ_OPPOSING_H_PROJECT_TARGETS", "configured").split(",")
        if token.strip()
    ]
    if not target_tokens:
        target_tokens = ["configured"]
    detail: dict[str, object] = {
        "rows": int(pos.shape[0]),
        "n_hard": int(n_hard),
        "mode": mode,
        "source": source,
        "targets": ",".join(target_tokens),
        "pair_pressure_rows": 0,
        "pair_pressure_entries": 0,
        "clustered_pair_entries": 0,
        "active_rows": 0,
        "selected_macro_total": 0,
        "xbreak_pair_rows": 0,
        "xbreak_rows_with_pairs": 0,
        "xbreak_scan_trials": 0,
        "xbreak_scan_zero_move_trials": 0,
        "xbreak_scan_nonzero_trials": 0,
        "xbreak_scan_accept_trials": 0,
        "xbreak_scan_score_improve_trials": 0,
        "xbreak_rows_with_best_improve": 0,
        "project_output_changed_rows": 0,
        "project_output_max_move_um": 0.0,
        "early_exit_reason": "",
    }
    _LAST_OPPOSING_H_PROJECT_DETAIL = detail
    if n_hard <= 1 or delta_um <= 0.0 or strength <= 0.0:
        detail["early_exit_reason"] = "disabled_or_too_few_hard"
        return pos

    out = pos.clone()
    fixed_nd = fixed_fl[:N].to(device=pos.device, dtype=torch.bool)
    movable_hard = ~fixed_nd[:n_hard]
    if not bool(movable_hard.any()):
        detail["early_exit_reason"] = "no_movable_hard"
        return out

    if source in {"postpush", "post_push", "postpush_rule", "post_push_rule", "rule"}:
        eval_pos, eval_w, eval_h = _component_eval_geometry(out, N, float(core_w), float(core_h))
        px, py = _approx_postpush_hard_centers(eval_pos, N, n_hard, hw, hh, eval_w, eval_h)
        core_w = eval_w
        core_h = eval_h
    else:
        px = out[:, :N][:, :n_hard]
        py = out[:, N:][:, :n_hard]
    hard_hw = hw[:n_hard].to(device=pos.device, dtype=pos.dtype).view(1, -1)
    hard_hh = hh[:n_hard].to(device=pos.device, dtype=pos.dtype).view(1, -1)
    hard_hw_1d = hard_hw.squeeze(0)
    hard_hh_1d = hard_hh.squeeze(0)
    xl = px - hard_hw
    xh = px + hard_hw
    yl = py - hard_hh
    yh = py + hard_hh
    eye = torch.eye(n_hard, dtype=torch.bool, device=pos.device).unsqueeze(0)
    y_gap = yl.unsqueeze(1) - yh.unsqueeze(2)
    x_overlap = (
        torch.minimum(xh.unsqueeze(1), xh.unsqueeze(2))
        - torch.maximum(xl.unsqueeze(1), xl.unsqueeze(2))
    ).clamp(min=0.0)
    def h_band_pressure(
        band_min: float,
        band_max: float,
        weight: float,
    ) -> torch.Tensor:
        if weight <= 0.0 or band_max <= band_min:
            return torch.zeros_like(y_gap)
        band_mask = (y_gap >= band_min) & (y_gap <= band_max) & (x_overlap >= overlap_min) & (~eye)
        if not bool(band_mask.any()):
            return torch.zeros_like(y_gap)
        band = max(float(band_max - band_min), 1.0)
        pressure = ((band_max - y_gap) / band).clamp(min=0.0, max=1.0)
        return torch.where(band_mask, weight * x_overlap * pressure, torch.zeros_like(y_gap))

    pair_pressure = torch.zeros_like(x_overlap)
    for target in target_tokens:
        target = target.replace("-", "_")
        if target in {"configured", "default", "opposing"}:
            configured_mask = (
                (y_gap >= gap_min)
                & (y_gap <= gap_max)
                & (x_overlap >= overlap_min)
                & (~eye)
            )
            pair_pressure = pair_pressure + torch.where(
                configured_mask,
                x_overlap,
                torch.zeros_like(x_overlap),
            )
        elif target in {"deadband", "deadband_h"}:
            band_min = _env_float("KWISATZ_COMPONENT_RULE_DEADBAND_H_GAP_MIN_UM", 3.0)
            band_max = max(band_min, _env_float("KWISATZ_COMPONENT_RULE_DEADBAND_H_GAP_MAX_UM", 10.0))
            pair_pressure = pair_pressure + h_band_pressure(band_min, band_max, 1.0)
        elif target in {"opposing_h", "opposing_h_margin"}:
            band_min = _env_float("KWISATZ_COMPONENT_RULE_OPPOSING_H_GAP_MIN_UM", 8.0)
            band_max = max(band_min, _env_float("KWISATZ_COMPONENT_RULE_OPPOSING_H_GAP_MAX_UM", 24.0))
            pair_pressure = pair_pressure + h_band_pressure(band_min, band_max, 1.0)
        elif target in {"segmented", "segmented_h", "segmented_h_sparse"}:
            band_min = _env_float("KWISATZ_COMPONENT_RULE_SEGMENTED_H_GAP_MIN_UM", 10.0)
            band_max = max(band_min, _env_float("KWISATZ_COMPONENT_RULE_SEGMENTED_H_GAP_MAX_UM", 16.0))
            pair_pressure = pair_pressure + h_band_pressure(band_min, band_max, 1.0)
        elif target in {"gap10_16", "gap10_16_h", "h_gap10_16"}:
            pair_pressure = pair_pressure + h_band_pressure(10.0, 16.0, 1.0)
        elif target in {"gap24_64", "gap24_64_h", "h_gap24_64"}:
            pair_pressure = pair_pressure + h_band_pressure(24.0, 64.0, 1.0)
    pair_mask = pair_pressure > 0.0
    if not bool(pair_mask.any()):
        detail["early_exit_reason"] = "no_pair_pressure"
        return out
    detail["pair_pressure_rows"] = int(pair_mask.any(dim=(1, 2)).sum().item())
    detail["pair_pressure_entries"] = int(pair_mask.sum().item())

    movable_hard_f = movable_hard.to(dtype=pos.dtype)
    lo_x_h = lo_x[:n_hard].to(device=pos.device, dtype=pos.dtype)
    hi_x_h = hi_x[:n_hard].to(device=pos.device, dtype=pos.dtype)
    lo_y_h = lo_y[:n_hard].to(device=pos.device, dtype=pos.dtype)
    hi_y_h = hi_y[:n_hard].to(device=pos.device, dtype=pos.dtype)
    legalize_core_w = float((hi_x_h + hard_hw_1d).max().item())
    legalize_core_h = float((hi_y_h + hard_hh_1d).max().item())
    hard_sizes = torch.stack(
        [2.0 * hard_hw_1d, 2.0 * hard_hh_1d],
        dim=1,
    )

    def hard_overlap_count(flat: torch.Tensor) -> torch.Tensor:
        qx = flat[:, :N][:, :n_hard]
        qy = flat[:, N:][:, :n_hard]
        dx = (qx.unsqueeze(2) - qx.unsqueeze(1)).abs()
        dy = (qy.unsqueeze(2) - qy.unsqueeze(1)).abs()
        ox = (hard_hw_1d.view(1, -1, 1) + hard_hw_1d.view(1, 1, -1) - dx).clamp(min=0.0)
        oy = (hard_hh_1d.view(1, -1, 1) + hard_hh_1d.view(1, 1, -1) - dy).clamp(min=0.0)
        overlap = (ox > 0.0) & (oy > 0.0) & (~eye)
        return overlap.to(dtype=flat.dtype).sum(dim=(1, 2))

    def collision_limited_delta_for(flat_b: torch.Tensor, idx: int, delta: torch.Tensor, axis: str) -> torch.Tensor:
        if not collision_guard:
            return delta
        if abs(float(delta.item())) <= 1.0e-12:
            return delta
        qx = flat_b[:n_hard]
        qy = flat_b[N : N + n_hard]
        other = torch.arange(n_hard, device=pos.device) != int(idx)
        if axis == "y":
            orth_overlap = (qx - qx[idx]).abs() < (hard_hw_1d + hard_hw_1d[idx] + collision_gap)
            candidates = other & orth_overlap
            if float(delta.item()) > 0.0:
                candidates = candidates & (qy > qy[idx])
                clearance = qy[candidates] - hard_hh_1d[candidates] - hard_hh_1d[idx] - collision_gap - qy[idx]
            else:
                candidates = candidates & (qy < qy[idx])
                clearance = qy[idx] - qy[candidates] - hard_hh_1d[candidates] - hard_hh_1d[idx] - collision_gap
        else:
            orth_overlap = (qy - qy[idx]).abs() < (hard_hh_1d + hard_hh_1d[idx] + collision_gap)
            candidates = other & orth_overlap
            if float(delta.item()) > 0.0:
                candidates = candidates & (qx > qx[idx])
                clearance = qx[candidates] - hard_hw_1d[candidates] - hard_hw_1d[idx] - collision_gap - qx[idx]
            else:
                candidates = candidates & (qx < qx[idx])
                clearance = qx[idx] - qx[candidates] - hard_hw_1d[candidates] - hard_hw_1d[idx] - collision_gap
        if clearance.numel() == 0:
            return delta
        allowed = clearance.min().clamp(min=0.0)
        limited = torch.minimum(delta.abs(), allowed)
        return torch.sign(delta) * limited

    def collision_limited_delta(b: int, idx: int, delta: torch.Tensor, axis: str) -> torch.Tensor:
        return collision_limited_delta_for(out[b], idx, delta, axis)

    def clustered_pressure_for_batch(b: int, pressure_b: torch.Tensor) -> torch.Tensor:
        if not clustered:
            return pressure_b
        pair_idx = torch.nonzero(pressure_b > 0.0, as_tuple=False)
        if pair_idx.numel() == 0:
            return pressure_b
        pairs: list[tuple[float, float, float, int, int]] = []
        for raw_i, raw_j in pair_idx.tolist():
            i = int(raw_i)
            j = int(raw_j)
            if not (bool(movable_hard[i].item()) or bool(movable_hard[j].item())):
                continue
            lo = float(torch.maximum(xl[b, i], xl[b, j]).item())
            hi = float(torch.minimum(xh[b, i], xh[b, j]).item())
            if hi < lo:
                continue
            score = float(pressure_b[i, j].item())
            if score <= 0.0:
                continue
            pairs.append((lo, hi, score, i, j))
        if not pairs:
            return torch.zeros_like(pressure_b)

        pairs.sort(key=lambda item: (item[0], item[1]))
        clusters: list[dict[str, object]] = []
        for lo, hi, score, i, j in pairs:
            if clusters and lo <= float(clusters[-1]["hi"]) + cluster_join_gap:
                clusters[-1]["hi"] = max(float(clusters[-1]["hi"]), hi)
                clusters[-1]["score"] = float(clusters[-1]["score"]) + score
                clusters[-1]["pairs"].append((score, i, j))  # type: ignore[index, union-attr]
            else:
                clusters.append({"lo": lo, "hi": hi, "score": score, "pairs": [(score, i, j)]})

        clusters.sort(
            key=lambda item: (
                len(item["pairs"]),  # type: ignore[arg-type]
                float(item["score"]),
                float(item["hi"]) - float(item["lo"]),
            ),
            reverse=True,
        )
        keep = torch.zeros_like(pressure_b)
        kept_pairs = 0
        for cluster in clusters[:cluster_top_k]:
            cluster_pairs = sorted(
                cluster["pairs"],  # type: ignore[arg-type]
                key=lambda item: item[0],
                reverse=True,
            )
            for score, i, j in cluster_pairs:
                if kept_pairs >= cluster_max_pairs:
                    return keep
                keep[i, j] = pressure_b[i, j]
                kept_pairs += 1
        return keep

    for b in range(out.shape[0]):
        pressure_b = clustered_pressure_for_batch(b, pair_pressure[b])
        if not bool((pressure_b > 0.0).any()):
            continue
        detail["clustered_pair_entries"] = int(detail["clustered_pair_entries"]) + int(
            (pressure_b > 0.0).sum().item()
        )
        participation = (pressure_b.sum(dim=0) + pressure_b.sum(dim=1)) * movable_hard_f
        active = torch.nonzero(participation > 0.0, as_tuple=False).flatten()
        if active.numel() == 0:
            continue
        detail["active_rows"] = int(detail["active_rows"]) + 1
        k = min(max_macros, int(active.numel()))
        values, selected = torch.topk(participation, k=k)
        selected = selected[values > 0.0]
        if selected.numel() == 0:
            continue
        detail["selected_macro_total"] = int(detail["selected_macro_total"]) + int(selected.numel())

        mids = 0.5 * (
            torch.maximum(xl[b].unsqueeze(1), xl[b].unsqueeze(0))
            + torch.minimum(xh[b].unsqueeze(1), xh[b].unsqueeze(0))
        )
        cluster_mid = torch.median(mids[pressure_b > 0.0])
        top_participation = participation[selected].max().clamp(min=1.0)

        if mode in {"x_spread", "xy"}:
            order = torch.argsort(px[b, selected])
            ordered = selected[order]
            if ordered.numel() == 1:
                direction = torch.where(
                    px[b, ordered] >= cluster_mid,
                    torch.ones_like(px[b, ordered]),
                    -torch.ones_like(px[b, ordered]),
                )
                x_delta = direction * delta_um
            else:
                offsets = torch.linspace(
                    -delta_um,
                    delta_um,
                    int(ordered.numel()),
                    device=pos.device,
                    dtype=pos.dtype,
                )
                target_x = cluster_mid + offsets
                x_delta = (target_x - px[b, ordered]).clamp(min=-delta_um, max=delta_um)
            x_move = strength * x_delta
            if collision_guard:
                for idx, raw_delta in zip(ordered.tolist(), x_move):
                    limited = collision_limited_delta(b, int(idx), raw_delta, "x")
                    out[b, idx] = (out[b, idx] + limited).clamp(lo_x_h[idx], hi_x_h[idx])
            else:
                out[b, ordered] = (out[b, ordered] + x_move).clamp(lo_x_h[ordered], hi_x_h[ordered])

        if mode in {"x_push"}:
            direction = torch.where(
                px[b, selected] >= cluster_mid,
                torch.ones_like(px[b, selected]),
                -torch.ones_like(px[b, selected]),
            )
            alt = torch.where((selected % 2) == 0, torch.ones_like(direction), -torch.ones_like(direction))
            direction = torch.where(direction == 0.0, alt, direction)
            scale = (participation[selected] / top_participation).clamp(min=0.25, max=1.0)
            x_move = strength * direction * delta_um * scale
            if collision_guard:
                for idx, raw_delta in zip(selected.tolist(), x_move):
                    limited = collision_limited_delta(b, int(idx), raw_delta, "x")
                    out[b, idx] = (out[b, idx] + limited).clamp(lo_x_h[idx], hi_x_h[idx])
            else:
                out[b, selected] = (out[b, selected] + x_move).clamp(lo_x_h[selected], hi_x_h[selected])

        if mode in {"x_break"}:
            selected_mask = torch.zeros(n_hard, dtype=torch.bool, device=pos.device)
            selected_mask[selected] = True
            pair_idx = torch.nonzero(pressure_b > 0.0, as_tuple=False)
            pair_rows: list[tuple[float, int, int]] = []
            for raw_upper, raw_lower in pair_idx.tolist():
                upper = int(raw_upper)
                lower = int(raw_lower)
                if not (bool(selected_mask[upper].item()) or bool(selected_mask[lower].item())):
                    continue
                pair_rows.append((float(pressure_b[upper, lower].item()), upper, lower))
            pair_rows.sort(reverse=True)
            detail["xbreak_pair_rows"] = int(detail["xbreak_pair_rows"]) + int(len(pair_rows))
            if pair_rows:
                detail["xbreak_rows_with_pairs"] = int(detail["xbreak_rows_with_pairs"]) + 1

            def x_break_trial(rows: list[tuple[float, int, int]], step_um: float) -> torch.Tensor:
                trial_b = out[b].clone()
                x_votes = torch.zeros(n_hard, dtype=pos.dtype, device=pos.device)
                for _score, upper, lower in rows:
                    weight = pressure_b[upper, lower].to(dtype=pos.dtype)
                    lower_left = bool((out[b, lower] <= out[b, upper]).item())
                    if bool(selected_mask[lower].item()):
                        x_votes[lower] = x_votes[lower] + (-weight if lower_left else weight)
                    if bool(selected_mask[upper].item()):
                        x_votes[upper] = x_votes[upper] + (weight if lower_left else -weight)
                active_break = selected[x_votes[selected].abs() > 0.0]
                if active_break.numel() == 0:
                    return trial_b
                max_vote = x_votes[active_break].abs().max().clamp(min=1.0)
                scale = (x_votes[active_break].abs() / max_vote).clamp(min=0.25, max=1.0)
                x_move = strength * torch.sign(x_votes[active_break]) * float(step_um) * scale
                if collision_guard:
                    for idx, raw_delta in zip(active_break.tolist(), x_move):
                        limited = collision_limited_delta_for(trial_b, int(idx), raw_delta, "x")
                        trial_b[idx] = (trial_b[idx] + limited).clamp(lo_x_h[idx], hi_x_h[idx])
                else:
                    trial_b[active_break] = (trial_b[active_break] + x_move).clamp(
                        lo_x_h[active_break],
                        hi_x_h[active_break],
                    )
                return trial_b

            if pair_rows:
                if _env_bool("KWISATZ_OPPOSING_H_PROJECT_X_BREAK_SCAN", True):
                    scan_limit = max(1, _env_int("KWISATZ_OPPOSING_H_PROJECT_X_BREAK_SCAN_PAIRS", 16))
                    min_scan_gain = max(0.0, _env_float("KWISATZ_OPPOSING_H_PROJECT_X_BREAK_SCAN_MIN_GAIN", 0.0))
                    scan_accept_mode = os.environ.get(
                        "KWISATZ_OPPOSING_H_PROJECT_X_BREAK_SCAN_ACCEPT_MODE",
                        "no_worsen",
                    )
                    scan_slack = max(0.0, _env_float("KWISATZ_OPPOSING_H_PROJECT_X_BREAK_SCAN_SLACK", 0.0))
                    scan_scales: list[float] = []
                    for token in os.environ.get(
                        "KWISATZ_OPPOSING_H_PROJECT_X_BREAK_SCAN_SCALES",
                        "1.0,0.5,1.5",
                    ).replace(";", ",").split(","):
                        try:
                            scale_value = float(token.strip())
                        except ValueError:
                            continue
                        if scale_value > 0.0:
                            scan_scales.append(scale_value)
                    if not scan_scales:
                        scan_scales = [1.0]
                    weights = _rule_component_weight_tensor(
                        pos.device,
                        pos.dtype,
                        "KWISATZ_OPPOSING_H_PROJECT_RULE",
                    )
                    agg = _rule_excess_agg("KWISATZ_OPPOSING_H_PROJECT_RULE")
                    scan_hold_weight = max(
                        0.0,
                        _env_float("KWISATZ_OPPOSING_H_PROJECT_HOLD_WEIGHT", 0.0),
                    )
                    scan_output_soft_weight = max(
                        0.0,
                        _env_float("KWISATZ_OPPOSING_H_PROJECT_OUTPUT_SOFT_WEIGHT", 0.0),
                    )
                    scan_output_hard_weight = max(
                        0.0,
                        _env_float("KWISATZ_OPPOSING_H_PROJECT_OUTPUT_HARD_WEIGHT", 0.0),
                    )
                    scan_output_scale = max(
                        1.0,
                        _env_float("KWISATZ_OPPOSING_H_PROJECT_OUTPUT_SCALE", max(float(core_w), float(core_h))),
                    )
                    scan_extra_weights = []
                    if scan_hold_weight > 0.0:
                        scan_extra_weights.append(float(scan_hold_weight))
                    include_output_scan = (
                        output_path_terms is not None
                        and (scan_output_soft_weight > 0.0 or scan_output_hard_weight > 0.0)
                    )
                    if include_output_scan:
                        scan_extra_weights.append(1.0)
                    full_weights = weights
                    if scan_extra_weights:
                        full_weights = torch.cat(
                            [
                                weights,
                                torch.tensor(scan_extra_weights, device=pos.device, dtype=pos.dtype),
                            ],
                            dim=0,
                        )

                    def x_break_components(row_b: torch.Tensor) -> torch.Tensor:
                        candidate = out[b : b + 1].clone()
                        candidate[0] = row_b
                        components = [
                            compute_pdn_rule_component_vectors(
                                candidate,
                                N,
                                n_hard,
                                hw,
                                hh,
                                float(core_w),
                                float(core_h),
                            )
                        ]
                        if scan_hold_weight > 0.0:
                            components.append(
                                1.0
                                + compute_smooth_hold_risk_margin_penalty(
                                    candidate,
                                    N,
                                    n_hard,
                                    hw,
                                    hh,
                                    float(core_w),
                                    float(core_h),
                                ).unsqueeze(1)
                            )
                        if include_output_scan:
                            components.append(
                                1.0
                                + compute_output_path_penalty(
                                    candidate,
                                    N,
                                    output_path_terms,
                                    soft_weight=scan_output_soft_weight,
                                    hard_weight=scan_output_hard_weight,
                                    scale=scan_output_scale,
                                ).unsqueeze(1)
                            )
                        if len(components) == 1:
                            return components[0]
                        return torch.cat(components, dim=1)

                    def x_break_score(components: torch.Tensor) -> torch.Tensor:
                        return _weighted_rule_excess(components, full_weights, agg)[0]

                    base_components = x_break_components(out[b])
                    base_score = x_break_score(base_components)
                    best_score = base_score
                    best_row = out[b].clone()
                    prefix_sizes = {min(len(pair_rows), scan_limit)}
                    for prefix in (1, 2, 4, 8, 16):
                        if prefix <= min(len(pair_rows), scan_limit):
                            prefix_sizes.add(prefix)
                    for prefix_size in sorted(prefix_sizes):
                        rows = pair_rows[:prefix_size]
                        for scale_value in scan_scales:
                            detail["xbreak_scan_trials"] = int(detail["xbreak_scan_trials"]) + 1
                            trial_b = x_break_trial(rows, delta_um * scale_value)
                            if torch.max(torch.abs(trial_b - out[b])).item() <= 1.0e-9:
                                detail["xbreak_scan_zero_move_trials"] = int(
                                    detail["xbreak_scan_zero_move_trials"]
                                ) + 1
                                continue
                            detail["xbreak_scan_nonzero_trials"] = int(
                                detail["xbreak_scan_nonzero_trials"]
                            ) + 1
                            trial_components = x_break_components(trial_b)
                            trial_accept = _rule_component_step_accept(
                                base_components,
                                trial_components,
                                full_weights,
                                mode=scan_accept_mode,
                                slack=scan_slack,
                                min_gain=min_scan_gain,
                                agg=agg,
                            )
                            if not bool(trial_accept[0].item()):
                                continue
                            detail["xbreak_scan_accept_trials"] = int(
                                detail["xbreak_scan_accept_trials"]
                            ) + 1
                            trial_score = x_break_score(trial_components)
                            if bool(trial_score < best_score - min_scan_gain):
                                detail["xbreak_scan_score_improve_trials"] = int(
                                    detail["xbreak_scan_score_improve_trials"]
                                ) + 1
                                best_score = trial_score
                                best_row = trial_b
                    if bool(best_score < base_score - min_scan_gain):
                        detail["xbreak_rows_with_best_improve"] = int(
                            detail["xbreak_rows_with_best_improve"]
                        ) + 1
                        out[b] = best_row
                else:
                    out[b] = x_break_trial(pair_rows, delta_um)

        if mode in {"y_widen", "xy"}:
            signed_y = (pressure_b.sum(dim=1) - pressure_b.sum(dim=0))[selected]
            direction_y = torch.where(
                signed_y >= 0.0,
                torch.ones_like(signed_y),
                -torch.ones_like(signed_y),
            )
            scale = (participation[selected] / top_participation).clamp(min=0.25, max=1.0)
            y_move = strength * direction_y * delta_um * scale
            if collision_guard:
                for idx, raw_delta in zip(selected.tolist(), y_move):
                    limited = collision_limited_delta(b, int(idx), raw_delta, "y")
                    out[b, N + idx] = (out[b, N + idx] + limited).clamp(lo_y_h[idx], hi_y_h[idx])
            else:
                out[b, N + selected] = (out[b, N + selected] + y_move).clamp(lo_y_h[selected], hi_y_h[selected])

    if legalize_projected:
        base_overlap = hard_overlap_count(pos)
        hard_pos = torch.stack([out[:, :N][:, :n_hard], out[:, N:][:, :n_hard]], dim=-1)
        legal_hard, legal_mask = _legalize_batch(
            hard_pos,
            hard_sizes,
            legalize_core_w,
            legalize_core_h,
            movable_hard.logical_not(),
            max_iter=legalize_max_iters,
            step_size=legalize_step,
            iter_gap=legalize_iter_gap,
            verbose=False,
        )
        legalized = out.clone()
        legalized[:, :n_hard] = legal_hard[:, :, 0]
        legalized[:, N : N + n_hard] = legal_hard[:, :, 1]
        legal_overlap = hard_overlap_count(legalized)
        keep = legal_mask if legalize_require_legal else (legal_overlap <= base_overlap)
        if bool(keep.any()):
            out[keep] = legalized[keep]
        if bool((~keep).any()):
            out[~keep] = pos[~keep]

    out[:, fixed_fl] = pos[:, fixed_fl]
    hard_dx = (out[:, :N][:, :n_hard] - pos[:, :N][:, :n_hard]).abs()
    hard_dy = (out[:, N:][:, :n_hard] - pos[:, N:][:, :n_hard]).abs()
    hard_move = torch.maximum(hard_dx, hard_dy).amax(dim=1) if n_hard > 0 else torch.zeros(0, device=pos.device)
    detail["project_output_changed_rows"] = int((hard_move > 1.0e-9).sum().item()) if hard_move.numel() else 0
    detail["project_output_max_move_um"] = float(hard_move.max().item()) if hard_move.numel() else 0.0
    return out

@torch.no_grad()
def compute_pdn_rule_component_forces(
    pos: torch.Tensor,
    N: int,
    n_hard: int,
    hw: torch.Tensor,
    hh: torch.Tensor,
    fixed_fl: torch.Tensor,
    core_w: float,
    core_h: float,
) -> torch.Tensor:
    if n_hard <= 1:
        out = torch.zeros_like(pos)
        out[:, fixed_fl] = 0.0
        return out

    h_mode = os.environ.get("KWISATZ_RULE_COMPONENT_FORCE_H_MODE", "x_break").strip().lower()
    v_mode = os.environ.get("KWISATZ_RULE_COMPONENT_FORCE_V_MODE", "y_break").strip().lower()
    if h_mode not in {"x_break", "y_widen", "xy"}:
        h_mode = "x_break"
    if v_mode not in {"y_break", "x_widen", "xy"}:
        v_mode = "y_break"
    h_x_weight = max(0.0, _env_float("KWISATZ_RULE_COMPONENT_FORCE_H_X_WEIGHT", 1.0))
    h_y_weight = max(0.0, _env_float("KWISATZ_RULE_COMPONENT_FORCE_H_Y_WEIGHT", 1.0))
    v_x_weight = max(0.0, _env_float("KWISATZ_RULE_COMPONENT_FORCE_V_X_WEIGHT", 1.0))
    v_y_weight = max(0.0, _env_float("KWISATZ_RULE_COMPONENT_FORCE_V_Y_WEIGHT", 1.0))
    if h_mode == "x_break":
        h_y_weight = 0.0
    elif h_mode == "y_widen":
        h_x_weight = 0.0
    if v_mode == "y_break":
        v_x_weight = 0.0
    elif v_mode == "x_widen":
        v_y_weight = 0.0

    deadband_weight = max(0.0, _env_float("KWISATZ_RULE_COMPONENT_FORCE_DEADBAND_H_WEIGHT", 1.0))
    deadband_v_weight = max(0.0, _env_float("KWISATZ_RULE_COMPONENT_FORCE_DEADBAND_V_WEIGHT", 0.0))
    opposing_weight = max(0.0, _env_float("KWISATZ_RULE_COMPONENT_FORCE_OPPOSING_H_WEIGHT", 1.0))
    local_h_weight = max(0.0, _env_float("KWISATZ_RULE_COMPONENT_FORCE_LOCAL_H_WEIGHT", 0.0))
    segmented_weight = max(0.0, _env_float("KWISATZ_RULE_COMPONENT_FORCE_SEGMENTED_H_WEIGHT", 1.0))
    gap10_h_weight = max(0.0, _env_float("KWISATZ_RULE_COMPONENT_FORCE_GAP10_16_H_WEIGHT", 0.0))
    gap10_weight = max(0.0, _env_float("KWISATZ_RULE_COMPONENT_FORCE_GAP10_16_V_WEIGHT", 1.0))
    gap24_h_weight = max(0.0, _env_float("KWISATZ_RULE_COMPONENT_FORCE_GAP24_64_H_WEIGHT", 0.0))
    gap24_weight = max(0.0, _env_float("KWISATZ_RULE_COMPONENT_FORCE_GAP24_64_V_WEIGHT", 1.0))
    if max(deadband_weight, deadband_v_weight, opposing_weight, local_h_weight, segmented_weight, gap10_h_weight, gap10_weight, gap24_h_weight, gap24_weight) <= 0.0:
        out = torch.zeros_like(pos)
        out[:, fixed_fl] = 0.0
        return out

    force_source = os.environ.get(
        "KWISATZ_RULE_COMPONENT_FORCE_SOURCE",
        os.environ.get("KWISATZ_COMPONENT_SOURCE", "raw"),
    ).strip().lower()
    use_postpush = force_source in {
        "postpush",
        "post_push",
        "postpush_rule",
        "post_push_rule",
        "rule",
    }
    if use_postpush:
        eval_pos, eval_w, eval_h = _component_eval_geometry(pos, N, float(core_w), float(core_h))
        px, py = _approx_postpush_hard_centers(eval_pos, N, n_hard, hw, hh, eval_w, eval_h)
        core_w = eval_w
        core_h = eval_h
    else:
        px = pos[:, :N][:, :n_hard]
        py = pos[:, N:][:, :n_hard]
    hard_hw = hw[:n_hard].view(1, 1, -1)
    hard_hh = hh[:n_hard].view(1, 1, -1)
    xl = px - hard_hw.squeeze(1)
    xh = px + hard_hw.squeeze(1)
    yl = py - hard_hh.squeeze(1)
    yh = py + hard_hh.squeeze(1)
    eye = torch.eye(n_hard, dtype=torch.bool, device=pos.device).unsqueeze(0)
    overlap_min = max(0.0, _env_float("KWISATZ_COMPONENT_RULE_OVERLAP_MIN_UM", 8.0))

    fx_hard = torch.zeros_like(px)
    fy_hard = torch.zeros_like(py)

    def add_h_band(gap_min: float, gap_max: float, weight: float) -> None:
        nonlocal fx_hard, fy_hard
        if weight <= 0.0 or gap_max <= gap_min:
            return
        y_gap = yl.unsqueeze(1) - yh.unsqueeze(2)
        x_overlap = (
            torch.minimum(xh.unsqueeze(1), xh.unsqueeze(2))
            - torch.maximum(xl.unsqueeze(1), xl.unsqueeze(2))
        ).clamp(min=0.0)
        mask = (y_gap >= gap_min) & (y_gap <= gap_max) & (x_overlap >= overlap_min) & (~eye)
        if not bool(mask.any()):
            return
        band = max(gap_max - gap_min, 1.0)
        pressure = torch.where(
            mask,
            ((gap_max - y_gap) / band).clamp(min=0.0, max=1.0)
            * (x_overlap / max(float(core_w), 1.0)).clamp(max=1.0)
            * weight,
            torch.zeros_like(y_gap),
        )
        if h_x_weight > 0.0:
            dx = px.unsqueeze(2) - px.unsqueeze(1)
            x_sign = torch.where(dx >= 0.0, torch.ones_like(dx), -torch.ones_like(dx))
            x_pair = x_sign * pressure
            fx_hard = fx_hard + h_x_weight * (x_pair.sum(dim=2) - x_pair.sum(dim=1))
        if h_y_weight > 0.0:
            y_pair = pressure
            fy_hard = fy_hard + h_y_weight * (y_pair.sum(dim=2) - y_pair.sum(dim=1))

    def add_local_h_edges(weight: float) -> None:
        nonlocal fx_hard, fy_hard
        if weight <= 0.0 or (h_x_weight <= 0.0 and h_y_weight <= 0.0):
            return
        local_band = max(1.0e-6, _env_float("KWISATZ_COMPONENT_RULE_LOCAL_EDGE_BAND_UM", 12.0))
        local_overlap_min = max(0.0, _env_float("KWISATZ_COMPONENT_RULE_LOCAL_EDGE_OVERLAP_MIN_UM", overlap_min))
        edge_y = torch.cat([yl, yh], dim=1)
        edge_l = torch.cat([xl, xl], dim=1)
        edge_u = torch.cat([xh, xh], dim=1)
        edge_count = int(edge_y.shape[1])
        if edge_count <= 1:
            return
        owner = torch.arange(n_hard, device=pos.device)
        edge_owner = torch.cat([owner, owner], dim=0)
        edge_eye = torch.eye(edge_count, dtype=torch.bool, device=pos.device).unsqueeze(0)
        same_owner = edge_owner.view(1, -1, 1) == edge_owner.view(1, 1, -1)
        edge_delta = edge_y.unsqueeze(2) - edge_y.unsqueeze(1)
        edge_abs_delta = edge_delta.abs()
        edge_overlap = (
            torch.minimum(edge_u.unsqueeze(2), edge_u.unsqueeze(1))
            - torch.maximum(edge_l.unsqueeze(2), edge_l.unsqueeze(1))
        ).clamp(min=0.0)
        mask = (
            (edge_abs_delta <= local_band)
            & (edge_overlap >= local_overlap_min)
            & (~edge_eye)
            & (~same_owner)
        )
        if not bool(mask.any()):
            return
        owner_y = py[:, edge_owner]
        owner_delta = owner_y.unsqueeze(2) - owner_y.unsqueeze(1)
        owner_tie = torch.where(
            edge_owner.view(1, -1, 1) >= edge_owner.view(1, 1, -1),
            torch.ones_like(edge_delta),
            -torch.ones_like(edge_delta),
        )
        raw_sign = torch.where(edge_abs_delta > 1.0e-6, edge_delta, owner_delta)
        raw_sign = torch.where(raw_sign.abs() > 1.0e-6, raw_sign, owner_tie)
        y_sign = torch.where(raw_sign >= 0.0, torch.ones_like(raw_sign), -torch.ones_like(raw_sign))
        pressure = torch.where(
            mask,
            ((local_band - edge_abs_delta) / local_band).clamp(min=0.0, max=1.0)
            * (edge_overlap / max(float(core_w), 1.0)).clamp(max=1.0)
            * weight,
            torch.zeros_like(edge_delta),
        )
        y_pair = y_sign * pressure
        owner_index = edge_owner.view(1, -1).expand(pos.shape[0], -1)
        if h_x_weight > 0.0:
            owner_x = px[:, edge_owner]
            owner_x_delta = owner_x.unsqueeze(2) - owner_x.unsqueeze(1)
            raw_x_sign = torch.where(owner_x_delta.abs() > 1.0e-6, owner_x_delta, owner_tie)
            x_sign = torch.where(raw_x_sign >= 0.0, torch.ones_like(raw_x_sign), -torch.ones_like(raw_x_sign))
            x_pair = x_sign * pressure
            edge_x_force = x_pair.sum(dim=2) - x_pair.sum(dim=1)
            fx_hard.scatter_add_(1, owner_index, h_x_weight * edge_x_force)
        if h_y_weight > 0.0:
            edge_y_force = y_pair.sum(dim=2) - y_pair.sum(dim=1)
            fy_hard.scatter_add_(1, owner_index, h_y_weight * edge_y_force)

    def add_v_band(gap_min: float, gap_max: float, weight: float) -> None:
        nonlocal fx_hard, fy_hard
        if weight <= 0.0 or gap_max <= gap_min:
            return
        x_gap = xl.unsqueeze(1) - xh.unsqueeze(2)
        y_overlap = (
            torch.minimum(yh.unsqueeze(1), yh.unsqueeze(2))
            - torch.maximum(yl.unsqueeze(1), yl.unsqueeze(2))
        ).clamp(min=0.0)
        mask = (x_gap >= gap_min) & (x_gap <= gap_max) & (y_overlap >= overlap_min) & (~eye)
        if not bool(mask.any()):
            return
        band = max(gap_max - gap_min, 1.0)
        pressure = torch.where(
            mask,
            ((gap_max - x_gap) / band).clamp(min=0.0, max=1.0)
            * (y_overlap / max(float(core_h), 1.0)).clamp(max=1.0)
            * weight,
            torch.zeros_like(x_gap),
        )
        if v_x_weight > 0.0:
            x_pair = pressure
            fx_hard = fx_hard + v_x_weight * (-x_pair.sum(dim=2) + x_pair.sum(dim=1))
        if v_y_weight > 0.0:
            dy = py.unsqueeze(2) - py.unsqueeze(1)
            y_sign = torch.where(dy >= 0.0, torch.ones_like(dy), -torch.ones_like(dy))
            y_pair = y_sign * pressure
            fy_hard = fy_hard + v_y_weight * (y_pair.sum(dim=2) - y_pair.sum(dim=1))

    deadband_min = _env_float("KWISATZ_COMPONENT_RULE_DEADBAND_H_GAP_MIN_UM", 3.0)
    deadband_max = max(deadband_min, _env_float("KWISATZ_COMPONENT_RULE_DEADBAND_H_GAP_MAX_UM", 10.0))
    deadband_v_min = _env_float("KWISATZ_COMPONENT_RULE_DEADBAND_V_GAP_MIN_UM", deadband_min)
    deadband_v_max = max(deadband_v_min, _env_float("KWISATZ_COMPONENT_RULE_DEADBAND_V_GAP_MAX_UM", deadband_max))
    opposing_min = _env_float("KWISATZ_COMPONENT_RULE_OPPOSING_H_GAP_MIN_UM", 8.0)
    opposing_max = max(opposing_min, _env_float("KWISATZ_COMPONENT_RULE_OPPOSING_H_GAP_MAX_UM", 24.0))
    segmented_min = _env_float("KWISATZ_COMPONENT_RULE_SEGMENTED_H_GAP_MIN_UM", 10.0)
    segmented_max = max(segmented_min, _env_float("KWISATZ_COMPONENT_RULE_SEGMENTED_H_GAP_MAX_UM", 16.0))
    add_h_band(deadband_min, deadband_max, deadband_weight)
    add_local_h_edges(local_h_weight)
    add_h_band(opposing_min, opposing_max, opposing_weight)
    add_h_band(segmented_min, segmented_max, segmented_weight)
    add_h_band(10.0, 16.0, gap10_h_weight)
    add_h_band(24.0, 64.0, gap24_h_weight)
    add_v_band(deadband_v_min, deadband_v_max, deadband_v_weight)
    add_v_band(10.0, 16.0, gap10_weight)
    add_v_band(24.0, 64.0, gap24_weight)

    fx = torch.zeros(pos.shape[0], N, device=pos.device, dtype=pos.dtype)
    fy = torch.zeros(pos.shape[0], N, device=pos.device, dtype=pos.dtype)
    fx[:, :n_hard] = fx_hard
    fy[:, :n_hard] = fy_hard
    force_flat = torch.cat([fx, fy], dim=1)
    force_flat[:, fixed_fl] = 0.0
    return force_flat

def _kwisatz_source_uses_postpush(source: str) -> bool:
    return source.strip().lower() in {
        "postpush",
        "post_push",
        "postpush_rule",
        "post_push_rule",
        "postlegal",
        "post_legal",
        "postlegal_rule",
        "post_legal_rule",
        "rule",
    }


def _component_eval_geometry(
    pos: torch.Tensor,
    N: int,
    core_w: float,
    core_h: float,
) -> tuple[torch.Tensor, float, float]:
    eval_w = max(1.0, _env_float("KWISATZ_COMPONENT_CORE_WIDTH_UM", float(core_w)))
    eval_h = max(1.0, _env_float("KWISATZ_COMPONENT_CORE_HEIGHT_UM", float(core_h)))
    dx = 0.5 * (eval_w - float(core_w))
    dy = 0.5 * (eval_h - float(core_h))
    if abs(dx) <= 1.0e-9 and abs(dy) <= 1.0e-9:
        return pos, float(core_w), float(core_h)
    shifted = pos.clone()
    shifted[:, :N] = shifted[:, :N] + dx
    shifted[:, N:] = shifted[:, N:] + dy
    return shifted, eval_w, eval_h


def _smooth_pdn_source_centers(
    pos: torch.Tensor,
    N: int,
    n_hard: int,
    hw: torch.Tensor,
    hh: torch.Tensor,
    core_w: float | None,
    core_h: float | None,
    source_env: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    source = os.environ.get(
        source_env,
        os.environ.get("KWISATZ_COMPONENT_SOURCE", "raw"),
    )
    if (
        core_w is not None
        and core_h is not None
        and _kwisatz_source_uses_postpush(source)
    ):
        pos, core_w, core_h = _component_eval_geometry(pos, N, float(core_w), float(core_h))
        return _approx_postpush_hard_centers(
            pos,
            N,
            n_hard,
            hw,
            hh,
            float(core_w),
            float(core_h),
        )
    return pos[:, :N][:, :n_hard], pos[:, N:][:, :n_hard]

def compute_smooth_pdn_rule_penalty(
    pos: torch.Tensor,
    N: int,
    n_hard: int,
    hw: torch.Tensor,
    hh: torch.Tensor,
    core_w: float | None = None,
    core_h: float | None = None,
) -> torch.Tensor:
    if n_hard <= 1:
        return torch.zeros(pos.shape[0], device=pos.device, dtype=pos.dtype)

    temp = max(0.25, _env_float("KWISATZ_SMOOTH_RULE_PENALTY_TEMP_UM", 4.0))
    slack = max(0.0, _env_float("KWISATZ_SMOOTH_RULE_PENALTY_SLACK", 0.0))
    overlap_min = max(0.0, _env_float("KWISATZ_COMPONENT_RULE_OVERLAP_MIN_UM", 8.0))
    deadband_weight = max(0.0, _env_float("KWISATZ_SMOOTH_RULE_PENALTY_DEADBAND_H_WEIGHT", 1.0))
    deadband_v_weight = max(0.0, _env_float("KWISATZ_SMOOTH_RULE_PENALTY_DEADBAND_V_WEIGHT", 0.0))
    opposing_weight = max(0.0, _env_float("KWISATZ_SMOOTH_RULE_PENALTY_OPPOSING_H_WEIGHT", 1.0))
    local_h_weight = max(0.0, _env_float("KWISATZ_SMOOTH_RULE_PENALTY_LOCAL_H_WEIGHT", 0.0))
    segmented_weight = max(0.0, _env_float("KWISATZ_SMOOTH_RULE_PENALTY_SEGMENTED_H_WEIGHT", 1.0))
    gap10_h_weight = max(0.0, _env_float("KWISATZ_SMOOTH_RULE_PENALTY_GAP10_16_H_WEIGHT", 0.0))
    gap10_weight = max(0.0, _env_float("KWISATZ_SMOOTH_RULE_PENALTY_GAP10_16_V_WEIGHT", 1.0))
    gap24_h_weight = max(0.0, _env_float("KWISATZ_SMOOTH_RULE_PENALTY_GAP24_64_H_WEIGHT", 0.0))
    gap24_weight = max(0.0, _env_float("KWISATZ_SMOOTH_RULE_PENALTY_GAP24_64_V_WEIGHT", 1.0))
    if max(deadband_weight, deadband_v_weight, opposing_weight, local_h_weight, segmented_weight, gap10_h_weight, gap10_weight, gap24_h_weight, gap24_weight) <= 0.0:
        return torch.zeros(pos.shape[0], device=pos.device, dtype=pos.dtype)

    px, py = _smooth_pdn_source_centers(
        pos,
        N,
        n_hard,
        hw,
        hh,
        core_w,
        core_h,
        "KWISATZ_SMOOTH_RULE_PENALTY_SOURCE",
    )
    hard_hw = hw[:n_hard].view(1, 1, -1)
    hard_hh = hh[:n_hard].view(1, 1, -1)
    xl = px - hard_hw.squeeze(1)
    xh = px + hard_hw.squeeze(1)
    yl = py - hard_hh.squeeze(1)
    yh = py + hard_hh.squeeze(1)
    eye_mask = (~torch.eye(n_hard, dtype=torch.bool, device=pos.device)).to(pos.dtype).unsqueeze(0)

    def smooth_window(values: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
        return torch.sigmoid((values - lo) / temp) * torch.sigmoid((hi - values) / temp)

    def smooth_excess(ratio: torch.Tensor) -> torch.Tensor:
        return (ratio - (1.0 + slack)).clamp(min=0.0)

    y_gap = yl.unsqueeze(1) - yh.unsqueeze(2)
    x_overlap = (
        torch.minimum(xh.unsqueeze(1), xh.unsqueeze(2))
        - torch.maximum(xl.unsqueeze(1), xl.unsqueeze(2))
    ).clamp(min=0.0)
    h_overlap_gate = torch.sigmoid((x_overlap - overlap_min) / temp)
    deadband_min = _env_float("KWISATZ_COMPONENT_RULE_DEADBAND_H_GAP_MIN_UM", 3.0)
    deadband_max = max(deadband_min, _env_float("KWISATZ_COMPONENT_RULE_DEADBAND_H_GAP_MAX_UM", 10.0))
    deadband_v_min = _env_float("KWISATZ_COMPONENT_RULE_DEADBAND_V_GAP_MIN_UM", deadband_min)
    deadband_v_max = max(deadband_v_min, _env_float("KWISATZ_COMPONENT_RULE_DEADBAND_V_GAP_MAX_UM", deadband_max))
    opposing_min = _env_float("KWISATZ_COMPONENT_RULE_OPPOSING_H_GAP_MIN_UM", 8.0)
    opposing_max = max(opposing_min, _env_float("KWISATZ_COMPONENT_RULE_OPPOSING_H_GAP_MAX_UM", 24.0))
    segmented_min = _env_float("KWISATZ_COMPONENT_RULE_SEGMENTED_H_GAP_MIN_UM", 10.0)
    segmented_max = max(segmented_min, _env_float("KWISATZ_COMPONENT_RULE_SEGMENTED_H_GAP_MAX_UM", 16.0))

    deadband_h = (smooth_window(y_gap, deadband_min, deadband_max) * h_overlap_gate * eye_mask).sum(dim=(1, 2))
    opposing_h = (smooth_window(y_gap, opposing_min, opposing_max) * h_overlap_gate * eye_mask).sum(dim=(1, 2))
    segmented_h = (smooth_window(y_gap, segmented_min, segmented_max) * h_overlap_gate * eye_mask).sum(dim=(1, 2))
    gap10_h = (smooth_window(y_gap, 10.0, 16.0) * h_overlap_gate * eye_mask).sum(dim=(1, 2))
    gap24_h = (smooth_window(y_gap, 24.0, 64.0) * h_overlap_gate * eye_mask).sum(dim=(1, 2))

    edge_y = torch.cat([yl, yh], dim=1)
    edge_l = torch.cat([xl, xl], dim=1)
    edge_u = torch.cat([xh, xh], dim=1)
    edge_count = int(edge_y.shape[1])
    edge_eye = (~torch.eye(edge_count, dtype=torch.bool, device=pos.device)).to(pos.dtype).unsqueeze(0)
    local_band = max(1.0e-6, _env_float("KWISATZ_COMPONENT_RULE_LOCAL_EDGE_BAND_UM", 12.0))
    local_overlap_min = max(0.0, _env_float("KWISATZ_COMPONENT_RULE_LOCAL_EDGE_OVERLAP_MIN_UM", overlap_min))
    edge_delta = (edge_y.unsqueeze(1) - edge_y.unsqueeze(2)).abs()
    edge_overlap = (
        torch.minimum(edge_u.unsqueeze(1), edge_u.unsqueeze(2))
        - torch.maximum(edge_l.unsqueeze(1), edge_l.unsqueeze(2))
    ).clamp(min=0.0)
    local_band_gate = torch.sigmoid((local_band - edge_delta) / temp)
    local_overlap_gate = torch.sigmoid((edge_overlap - local_overlap_min) / temp)
    local_h_count = (local_band_gate * local_overlap_gate * edge_eye).sum(dim=2).max(dim=1).values + 1.0

    x_gap = xl.unsqueeze(1) - xh.unsqueeze(2)
    y_overlap = (
        torch.minimum(yh.unsqueeze(1), yh.unsqueeze(2))
        - torch.maximum(yl.unsqueeze(1), yl.unsqueeze(2))
    ).clamp(min=0.0)
    v_overlap_gate = torch.sigmoid((y_overlap - overlap_min) / temp)
    deadband_v = (smooth_window(x_gap, deadband_v_min, deadband_v_max) * v_overlap_gate * eye_mask).sum(dim=(1, 2))
    gap10_v = (smooth_window(x_gap, 10.0, 16.0) * v_overlap_gate * eye_mask).sum(dim=(1, 2))
    gap24_v = (smooth_window(x_gap, 24.0, 64.0) * v_overlap_gate * eye_mask).sum(dim=(1, 2))

    deadband_limit = max(1.0e-6, _env_float("KWISATZ_COMPONENT_RULE_DEADBAND_H_LIMIT", 1.0))
    deadband_v_limit = max(1.0e-6, _env_float("KWISATZ_COMPONENT_RULE_DEADBAND_V_LIMIT", 1.0))
    opposing_limit = max(1.0e-6, _env_float("KWISATZ_COMPONENT_RULE_OPPOSING_H_LIMIT", 74.0))
    local_h_limit = max(1.0e-6, _env_float("KWISATZ_COMPONENT_RULE_LOCAL_H_LIMIT", 14.0))
    segmented_limit = max(1.0e-6, _env_float("KWISATZ_COMPONENT_RULE_SEGMENTED_H_LIMIT", 4.0))
    segmented_scale = max(1.0e-6, _env_float("KWISATZ_COMPONENT_RULE_SEGMENTED_H_RAW_SCALE", 5.0))
    gap10_h_limit = max(1.0e-6, _env_float("KWISATZ_COMPONENT_RULE_GAP10_16_H_LIMIT", 40.0))
    gap10_v_limit = max(1.0e-6, _env_float("KWISATZ_COMPONENT_RULE_GAP10_16_V_LIMIT", 40.0))
    gap24_h_limit = max(1.0e-6, _env_float("KWISATZ_COMPONENT_RULE_GAP24_64_H_LIMIT", 40.0))
    gap24_v_limit = max(1.0e-6, _env_float("KWISATZ_COMPONENT_RULE_GAP24_64_V_LIMIT", 40.0))

    components = [
        deadband_weight * smooth_excess(deadband_h / deadband_limit),
        opposing_weight * smooth_excess(opposing_h / opposing_limit),
        local_h_weight * smooth_excess(local_h_count / local_h_limit),
        segmented_weight * smooth_excess((segmented_h / segmented_scale) / segmented_limit),
        gap10_h_weight * smooth_excess(gap10_h / gap10_h_limit),
        gap24_h_weight * smooth_excess(gap24_h / gap24_h_limit),
        deadband_v_weight * smooth_excess(deadband_v / deadband_v_limit),
        gap10_weight * smooth_excess(gap10_v / gap10_v_limit),
        gap24_weight * smooth_excess(gap24_v / gap24_v_limit),
    ]
    agg = os.environ.get("KWISATZ_SMOOTH_RULE_PENALTY_AGG", "sum").strip().lower().replace("-", "_")
    if agg in {"max", "worst", "worst_component"}:
        return torch.stack(components, dim=0).max(dim=0).values
    if agg in {"quadratic", "squared", "sum_square", "sum_squares"}:
        total = torch.zeros_like(components[0])
        for component in components:
            total = total + component * component
        return total
    return sum(components)

def compute_smooth_hold_risk_margin_penalty(
    pos: torch.Tensor,
    N: int,
    n_hard: int,
    hw: torch.Tensor,
    hh: torch.Tensor,
    core_w: float | None = None,
    core_h: float | None = None,
) -> torch.Tensor:
    if n_hard <= 1:
        return torch.zeros(pos.shape[0], device=pos.device, dtype=pos.dtype)

    temp = max(0.25, _env_float("KWISATZ_HOLD_RISK_MARGIN_TEMP_UM", _env_float("KWISATZ_SMOOTH_RULE_PENALTY_TEMP_UM", 4.0)))
    start_fraction = min(max(_env_float("KWISATZ_HOLD_RISK_MARGIN_START_FRACTION", 0.95), 0.0), 0.999999)
    overlap_min = max(0.0, _env_float("KWISATZ_COMPONENT_RULE_OVERLAP_MIN_UM", 8.0))
    deadband_weight = max(0.0, _env_float("KWISATZ_HOLD_RISK_MARGIN_DEADBAND_H_WEIGHT", 1.0))
    deadband_v_weight = max(0.0, _env_float("KWISATZ_HOLD_RISK_MARGIN_DEADBAND_V_WEIGHT", 0.0))
    opposing_weight = max(0.0, _env_float("KWISATZ_HOLD_RISK_MARGIN_OPPOSING_H_WEIGHT", 1.0))
    local_h_weight = max(0.0, _env_float("KWISATZ_HOLD_RISK_MARGIN_LOCAL_H_WEIGHT", 0.0))
    segmented_weight = max(0.0, _env_float("KWISATZ_HOLD_RISK_MARGIN_SEGMENTED_H_WEIGHT", 1.0))
    gap10_h_weight = max(0.0, _env_float("KWISATZ_HOLD_RISK_MARGIN_GAP10_16_H_WEIGHT", 0.0))
    gap10_weight = max(0.0, _env_float("KWISATZ_HOLD_RISK_MARGIN_GAP10_16_V_WEIGHT", 1.0))
    gap24_h_weight = max(0.0, _env_float("KWISATZ_HOLD_RISK_MARGIN_GAP24_64_H_WEIGHT", 0.0))
    gap24_weight = max(0.0, _env_float("KWISATZ_HOLD_RISK_MARGIN_GAP24_64_V_WEIGHT", 1.0))
    if max(deadband_weight, deadband_v_weight, opposing_weight, local_h_weight, segmented_weight, gap10_h_weight, gap10_weight, gap24_h_weight, gap24_weight) <= 0.0:
        return torch.zeros(pos.shape[0], device=pos.device, dtype=pos.dtype)

    px, py = _smooth_pdn_source_centers(
        pos,
        N,
        n_hard,
        hw,
        hh,
        core_w,
        core_h,
        "KWISATZ_HOLD_RISK_MARGIN_SOURCE",
    )
    hard_hw = hw[:n_hard].view(1, 1, -1)
    hard_hh = hh[:n_hard].view(1, 1, -1)
    xl = px - hard_hw.squeeze(1)
    xh = px + hard_hw.squeeze(1)
    yl = py - hard_hh.squeeze(1)
    yh = py + hard_hh.squeeze(1)
    eye_mask = (~torch.eye(n_hard, dtype=torch.bool, device=pos.device)).to(pos.dtype).unsqueeze(0)

    def smooth_window(values: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
        return torch.sigmoid((values - lo) / temp) * torch.sigmoid((hi - values) / temp)

    def margin_excess(ratio: torch.Tensor) -> torch.Tensor:
        return ((ratio - start_fraction) / max(1.0 - start_fraction, 1.0e-6)).clamp(min=0.0)

    y_gap = yl.unsqueeze(1) - yh.unsqueeze(2)
    x_overlap = (
        torch.minimum(xh.unsqueeze(1), xh.unsqueeze(2))
        - torch.maximum(xl.unsqueeze(1), xl.unsqueeze(2))
    ).clamp(min=0.0)
    h_overlap_gate = torch.sigmoid((x_overlap - overlap_min) / temp)
    deadband_min = _env_float("KWISATZ_COMPONENT_RULE_DEADBAND_H_GAP_MIN_UM", 3.0)
    deadband_max = max(deadband_min, _env_float("KWISATZ_COMPONENT_RULE_DEADBAND_H_GAP_MAX_UM", 10.0))
    deadband_v_min = _env_float("KWISATZ_COMPONENT_RULE_DEADBAND_V_GAP_MIN_UM", deadband_min)
    deadband_v_max = max(deadband_v_min, _env_float("KWISATZ_COMPONENT_RULE_DEADBAND_V_GAP_MAX_UM", deadband_max))
    opposing_min = _env_float("KWISATZ_COMPONENT_RULE_OPPOSING_H_GAP_MIN_UM", 8.0)
    opposing_max = max(opposing_min, _env_float("KWISATZ_COMPONENT_RULE_OPPOSING_H_GAP_MAX_UM", 24.0))
    segmented_min = _env_float("KWISATZ_COMPONENT_RULE_SEGMENTED_H_GAP_MIN_UM", 10.0)
    segmented_max = max(segmented_min, _env_float("KWISATZ_COMPONENT_RULE_SEGMENTED_H_GAP_MAX_UM", 16.0))

    deadband_h = (smooth_window(y_gap, deadband_min, deadband_max) * h_overlap_gate * eye_mask).sum(dim=(1, 2))
    opposing_h = (smooth_window(y_gap, opposing_min, opposing_max) * h_overlap_gate * eye_mask).sum(dim=(1, 2))
    segmented_h = (smooth_window(y_gap, segmented_min, segmented_max) * h_overlap_gate * eye_mask).sum(dim=(1, 2))
    gap10_h = (smooth_window(y_gap, 10.0, 16.0) * h_overlap_gate * eye_mask).sum(dim=(1, 2))
    gap24_h = (smooth_window(y_gap, 24.0, 64.0) * h_overlap_gate * eye_mask).sum(dim=(1, 2))

    edge_y = torch.cat([yl, yh], dim=1)
    edge_l = torch.cat([xl, xl], dim=1)
    edge_u = torch.cat([xh, xh], dim=1)
    edge_count = int(edge_y.shape[1])
    edge_eye = (~torch.eye(edge_count, dtype=torch.bool, device=pos.device)).to(pos.dtype).unsqueeze(0)
    local_band = max(1.0e-6, _env_float("KWISATZ_COMPONENT_RULE_LOCAL_EDGE_BAND_UM", 12.0))
    local_overlap_min = max(0.0, _env_float("KWISATZ_COMPONENT_RULE_LOCAL_EDGE_OVERLAP_MIN_UM", overlap_min))
    edge_delta = (edge_y.unsqueeze(1) - edge_y.unsqueeze(2)).abs()
    edge_overlap = (
        torch.minimum(edge_u.unsqueeze(1), edge_u.unsqueeze(2))
        - torch.maximum(edge_l.unsqueeze(1), edge_l.unsqueeze(2))
    ).clamp(min=0.0)
    local_band_gate = torch.sigmoid((local_band - edge_delta) / temp)
    local_overlap_gate = torch.sigmoid((edge_overlap - local_overlap_min) / temp)
    local_h_count = (local_band_gate * local_overlap_gate * edge_eye).sum(dim=2).max(dim=1).values + 1.0

    x_gap = xl.unsqueeze(1) - xh.unsqueeze(2)
    y_overlap = (
        torch.minimum(yh.unsqueeze(1), yh.unsqueeze(2))
        - torch.maximum(yl.unsqueeze(1), yl.unsqueeze(2))
    ).clamp(min=0.0)
    v_overlap_gate = torch.sigmoid((y_overlap - overlap_min) / temp)
    deadband_v = (smooth_window(x_gap, deadband_v_min, deadband_v_max) * v_overlap_gate * eye_mask).sum(dim=(1, 2))
    gap10_v = (smooth_window(x_gap, 10.0, 16.0) * v_overlap_gate * eye_mask).sum(dim=(1, 2))
    gap24_v = (smooth_window(x_gap, 24.0, 64.0) * v_overlap_gate * eye_mask).sum(dim=(1, 2))

    deadband_limit = max(1.0e-6, _env_float("KWISATZ_COMPONENT_RULE_DEADBAND_H_LIMIT", 1.0))
    deadband_v_limit = max(1.0e-6, _env_float("KWISATZ_COMPONENT_RULE_DEADBAND_V_LIMIT", 1.0))
    opposing_limit = max(1.0e-6, _env_float("KWISATZ_COMPONENT_RULE_OPPOSING_H_LIMIT", 74.0))
    local_h_limit = max(1.0e-6, _env_float("KWISATZ_COMPONENT_RULE_LOCAL_H_LIMIT", 14.0))
    segmented_limit = max(1.0e-6, _env_float("KWISATZ_COMPONENT_RULE_SEGMENTED_H_LIMIT", 4.0))
    segmented_scale = max(1.0e-6, _env_float("KWISATZ_COMPONENT_RULE_SEGMENTED_H_RAW_SCALE", 5.0))
    gap10_h_limit = max(1.0e-6, _env_float("KWISATZ_COMPONENT_RULE_GAP10_16_H_LIMIT", 40.0))
    gap10_v_limit = max(1.0e-6, _env_float("KWISATZ_COMPONENT_RULE_GAP10_16_V_LIMIT", 40.0))
    gap24_h_limit = max(1.0e-6, _env_float("KWISATZ_COMPONENT_RULE_GAP24_64_H_LIMIT", 40.0))
    gap24_v_limit = max(1.0e-6, _env_float("KWISATZ_COMPONENT_RULE_GAP24_64_V_LIMIT", 40.0))

    components = [
        deadband_weight * margin_excess(deadband_h / deadband_limit),
        opposing_weight * margin_excess(opposing_h / opposing_limit),
        local_h_weight * margin_excess(local_h_count / local_h_limit),
        segmented_weight * margin_excess((segmented_h / segmented_scale) / segmented_limit),
        gap10_h_weight * margin_excess(gap10_h / gap10_h_limit),
        gap24_h_weight * margin_excess(gap24_h / gap24_h_limit),
        deadband_v_weight * margin_excess(deadband_v / deadband_v_limit),
        gap10_weight * margin_excess(gap10_v / gap10_v_limit),
        gap24_weight * margin_excess(gap24_v / gap24_v_limit),
    ]
    agg = os.environ.get("KWISATZ_HOLD_RISK_MARGIN_AGG", "sum").strip().lower().replace("-", "_")
    if agg in {"max", "worst", "worst_component"}:
        return torch.stack(components, dim=0).max(dim=0).values
    if agg in {"quadratic", "squared", "sum_square", "sum_squares"}:
        total = torch.zeros_like(components[0])
        for component in components:
            total = total + component * component
        return total
    return sum(components)

@torch.no_grad()
def compute_pdn_channel_scores(
    pos: torch.Tensor,
    N: int,
    n_hard: int,
    hw: torch.Tensor,
    hh: torch.Tensor,
    core_w: float,
    core_h: float,
) -> torch.Tensor:
    gap_min = float(os.environ.get("KWISATZ_PDN_CHANNEL_GAP_MIN_UM", "8.0"))
    gap_max = max(gap_min, float(os.environ.get("KWISATZ_PDN_CHANNEL_GAP_MAX_UM", "64.0")))
    overlap_min = max(0.0, float(os.environ.get("KWISATZ_PDN_CHANNEL_OVERLAP_MIN_UM", "8.0")))
    h_weight = max(0.0, float(os.environ.get("KWISATZ_PDN_CHANNEL_H_WEIGHT", "1.0")))
    v_weight = max(0.0, float(os.environ.get("KWISATZ_PDN_CHANNEL_V_WEIGHT", "1.0")))
    count_weight = max(0.0, _env_float("KWISATZ_PDN_CHANNEL_COUNT_WEIGHT", 0.0))
    if n_hard <= 1 or gap_max <= gap_min:
        return torch.zeros(pos.shape[0], device=pos.device, dtype=pos.dtype)

    px = pos[:, :N][:, :n_hard]
    py = pos[:, N:][:, :n_hard]
    hard_hw = hw[:n_hard].view(1, 1, -1)
    hard_hh = hh[:n_hard].view(1, 1, -1)
    xl = px - hard_hw.squeeze(1)
    xh = px + hard_hw.squeeze(1)
    yl = py - hard_hh.squeeze(1)
    yh = py + hard_hh.squeeze(1)

    eye = torch.eye(n_hard, dtype=torch.bool, device=pos.device).unsqueeze(0)
    band = max(gap_max - gap_min, 1.0)

    y_gap = yl.unsqueeze(1) - yh.unsqueeze(2)
    x_overlap = (
        torch.minimum(xh.unsqueeze(1), xh.unsqueeze(2))
        - torch.maximum(xl.unsqueeze(1), xl.unsqueeze(2))
    ).clamp(min=0.0)
    h_mask = (y_gap >= gap_min) & (y_gap <= gap_max) & (x_overlap >= overlap_min) & (~eye)
    h_mag = torch.where(
        h_mask,
        ((gap_max - y_gap) / band).clamp(min=0.0, max=1.0)
        * (x_overlap / max(float(core_w), 1.0)).clamp(max=1.0),
        torch.zeros_like(y_gap),
    )

    x_gap = xl.unsqueeze(1) - xh.unsqueeze(2)
    y_overlap = (
        torch.minimum(yh.unsqueeze(1), yh.unsqueeze(2))
        - torch.maximum(yl.unsqueeze(1), yl.unsqueeze(2))
    ).clamp(min=0.0)
    v_mask = (x_gap >= gap_min) & (x_gap <= gap_max) & (y_overlap >= overlap_min) & (~eye)
    v_mag = torch.where(
        v_mask,
        ((gap_max - x_gap) / band).clamp(min=0.0, max=1.0)
        * (y_overlap / max(float(core_h), 1.0)).clamp(max=1.0),
        torch.zeros_like(x_gap),
    )

    norm = max(float(n_hard), 1.0)
    mag_score = (h_weight * h_mag.sum(dim=(1, 2)) + v_weight * v_mag.sum(dim=(1, 2))) / norm
    count_score = (
        h_weight * h_mask.to(pos.dtype).sum(dim=(1, 2))
        + v_weight * v_mask.to(pos.dtype).sum(dim=(1, 2))
    ) / norm
    return mag_score + count_weight * count_score

def _approx_postpush_hard_centers_with_stats(
    pos: torch.Tensor,
    N: int,
    n_hard: int,
    hw: torch.Tensor,
    hh: torch.Tensor,
    core_w: float,
    core_h: float,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    zero = torch.zeros(pos.shape[0], device=pos.device, dtype=pos.dtype)
    zero_stats = {
        "orfs_gap_mean_push_norm": zero,
        "orfs_gap_max_push_norm": zero,
    }
    iterations = max(0, _env_int("KWISATZ_COMPONENT_POSTPUSH_ITERS", 4))
    if n_hard <= 1 or iterations <= 0:
        return pos[:, :N][:, :n_hard], pos[:, N:][:, :n_hard], zero_stats

    min_gap = max(0.0, _env_float("KWISATZ_COMPONENT_POSTPUSH_MIN_GAP_UM", 12.0))
    margin = max(0.0, _env_float("KWISATZ_COMPONENT_POSTPUSH_MARGIN_UM", 2.0))
    step_scale = max(0.0, _env_float("KWISATZ_COMPONENT_POSTPUSH_STEP_SCALE", 1.0))
    if step_scale <= 0.0:
        return pos[:, :N][:, :n_hard], pos[:, N:][:, :n_hard], zero_stats

    px = pos[:, :N][:, :n_hard]
    py = pos[:, N:][:, :n_hard]
    hard_hw = hw[:n_hard].view(1, -1)
    hard_hh = hh[:n_hard].view(1, -1)
    hard_w = hard_hw * 2.0
    hard_h = hard_hh * 2.0
    lo_x = torch.full_like(hard_w, margin)
    lo_y = torch.full_like(hard_h, margin)
    hi_x = torch.maximum(
        torch.as_tensor(float(core_w), device=pos.device, dtype=pos.dtype) - hard_w - margin,
        lo_x,
    )
    hi_y = torch.maximum(
        torch.as_tensor(float(core_h), device=pos.device, dtype=pos.dtype) - hard_h - margin,
        lo_y,
    )
    lower_x = torch.maximum(torch.minimum(px - hard_hw, hi_x), lo_x).clone()
    lower_y = torch.maximum(torch.minimum(py - hard_hh, hi_y), lo_y).clone()
    before_x = lower_x.clone()
    before_y = lower_y.clone()

    pair_i, pair_j = torch.triu_indices(n_hard, n_hard, offset=1, device=pos.device)
    if pair_i.numel() == 0:
        return lower_x + hard_hw, lower_y + hard_hh, zero_stats
    pair_i_b = pair_i.unsqueeze(0).expand(pos.shape[0], -1)
    pair_j_b = pair_j.unsqueeze(0).expand(pos.shape[0], -1)
    wi = hard_w[:, pair_i]
    wj = hard_w[:, pair_j]
    hi = hard_h[:, pair_i]
    hj = hard_h[:, pair_j]
    zeros_template = torch.zeros(pos.shape[0], pair_i.numel(), device=pos.device, dtype=pos.dtype)

    for _ in range(iterations):
        xi = lower_x[:, pair_i]
        xj = lower_x[:, pair_j]
        yi = lower_y[:, pair_i]
        yj = lower_y[:, pair_j]
        ox = torch.minimum(xi + wi, xj + wj) - torch.maximum(xi, xj)
        oy = torch.minimum(yi + hi, yj + hj) - torch.maximum(yi, yj)
        violation = (ox > -min_gap) & (oy > -min_gap) & ((ox > 0.0) | (oy > 0.0))
        if not bool(violation.any()):
            break

        cxi = xi + wi * 0.5
        cxj = xj + wj * 0.5
        cyi = yi + hi * 0.5
        cyj = yj + hj * 0.5
        dx = cxi - cxj
        dy = cyi - cyj
        abs_dx = dx.abs()
        abs_dy = dy.abs()
        x_axis = abs_dx >= abs_dy

        x_short = ((wi + wj) * 0.5 + min_gap - abs_dx).clamp(min=0.0)
        y_short = ((hi + hj) * 0.5 + min_gap - abs_dy).clamp(min=0.0)
        x_sign = torch.where(dx >= 0.0, torch.ones_like(dx), -torch.ones_like(dx))
        y_sign = torch.where(dy >= 0.0, torch.ones_like(dy), -torch.ones_like(dy))
        x_move_pair = torch.where(
            violation & x_axis & (x_short > 0.0),
            ((x_short * 0.5) + 0.1) * x_sign,
            zeros_template,
        )
        y_move_pair = torch.where(
            violation & (~x_axis) & (y_short > 0.0),
            ((y_short * 0.5) + 0.1) * y_sign,
            zeros_template,
        )

        move_x = torch.zeros_like(lower_x)
        move_y = torch.zeros_like(lower_y)
        move_x.scatter_add_(1, pair_i_b, x_move_pair)
        move_x.scatter_add_(1, pair_j_b, -x_move_pair)
        move_y.scatter_add_(1, pair_i_b, y_move_pair)
        move_y.scatter_add_(1, pair_j_b, -y_move_pair)
        lower_x = torch.maximum(torch.minimum(lower_x + step_scale * move_x, hi_x), lo_x)
        lower_y = torch.maximum(torch.minimum(lower_y + step_scale * move_y, hi_y), lo_y)

    push = torch.sqrt((lower_x - before_x).pow(2) + (lower_y - before_y).pow(2))
    norm = max(min(float(core_w), float(core_h)), 1.0)
    stats = {
        "orfs_gap_mean_push_norm": push.mean(dim=1) / norm,
        "orfs_gap_max_push_norm": push.max(dim=1).values / norm,
    }
    return lower_x + hard_hw, lower_y + hard_hh, stats


def _approx_postpush_hard_centers(
    pos: torch.Tensor,
    N: int,
    n_hard: int,
    hw: torch.Tensor,
    hh: torch.Tensor,
    core_w: float,
    core_h: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    px, py, _stats = _approx_postpush_hard_centers_with_stats(
        pos,
        N,
        n_hard,
        hw,
        hh,
        core_w,
        core_h,
    )
    return px, py

@torch.no_grad()
def _rulelike_postpush_component_vector(
    px: torch.Tensor,
    py: torch.Tensor,
    n_hard: int,
    hw: torch.Tensor,
    hh: torch.Tensor,
    orfs_gap_max_push_ratio: torch.Tensor | None = None,
) -> torch.Tensor:
    hard_hw = hw[:n_hard].view(1, 1, -1)
    hard_hh = hh[:n_hard].view(1, 1, -1)
    xl = px - hard_hw.squeeze(1)
    xh = px + hard_hw.squeeze(1)
    yl = py - hard_hh.squeeze(1)
    yh = py + hard_hh.squeeze(1)
    eye = torch.eye(n_hard, dtype=torch.bool, device=px.device).unsqueeze(0)

    overlap_min = max(0.0, _env_float("KWISATZ_COMPONENT_RULE_OVERLAP_MIN_UM", 8.0))
    y_gap = yl.unsqueeze(1) - yh.unsqueeze(2)
    x_overlap = (
        torch.minimum(xh.unsqueeze(1), xh.unsqueeze(2))
        - torch.maximum(xl.unsqueeze(1), xl.unsqueeze(2))
    ).clamp(min=0.0)
    deadband_min = _env_float("KWISATZ_COMPONENT_RULE_DEADBAND_H_GAP_MIN_UM", 3.0)
    deadband_max = max(deadband_min, _env_float("KWISATZ_COMPONENT_RULE_DEADBAND_H_GAP_MAX_UM", 10.0))
    deadband_v_min = _env_float("KWISATZ_COMPONENT_RULE_DEADBAND_V_GAP_MIN_UM", deadband_min)
    deadband_v_max = max(deadband_v_min, _env_float("KWISATZ_COMPONENT_RULE_DEADBAND_V_GAP_MAX_UM", deadband_max))
    opposing_min = _env_float("KWISATZ_COMPONENT_RULE_OPPOSING_H_GAP_MIN_UM", 8.0)
    opposing_max = max(opposing_min, _env_float("KWISATZ_COMPONENT_RULE_OPPOSING_H_GAP_MAX_UM", 24.0))
    segmented_min = _env_float("KWISATZ_COMPONENT_RULE_SEGMENTED_H_GAP_MIN_UM", 10.0)
    segmented_max = max(segmented_min, _env_float("KWISATZ_COMPONENT_RULE_SEGMENTED_H_GAP_MAX_UM", 16.0))

    deadband_h = (
        (y_gap >= deadband_min)
        & (y_gap <= deadband_max)
        & (x_overlap >= overlap_min)
        & (~eye)
    ).to(px.dtype).sum(dim=(1, 2))
    opposing_h = (
        (y_gap >= opposing_min)
        & (y_gap <= opposing_max)
        & (x_overlap >= overlap_min)
        & (~eye)
    ).to(px.dtype).sum(dim=(1, 2))
    segmented_h_raw = (
        (y_gap >= segmented_min)
        & (y_gap <= segmented_max)
        & (x_overlap >= overlap_min)
        & (~eye)
    ).to(px.dtype).sum(dim=(1, 2))
    gap10_h = (
        (y_gap >= 10.0)
        & (y_gap <= 16.0)
        & (x_overlap >= overlap_min)
        & (~eye)
    ).to(px.dtype).sum(dim=(1, 2))
    gap24_h = (
        (y_gap >= 24.0)
        & (y_gap <= 64.0)
        & (x_overlap >= overlap_min)
        & (~eye)
    ).to(px.dtype).sum(dim=(1, 2))

    x_gap = xl.unsqueeze(1) - xh.unsqueeze(2)
    y_overlap = (
        torch.minimum(yh.unsqueeze(1), yh.unsqueeze(2))
        - torch.maximum(yl.unsqueeze(1), yl.unsqueeze(2))
    ).clamp(min=0.0)
    deadband_v = (
        (x_gap >= deadband_v_min)
        & (x_gap <= deadband_v_max)
        & (y_overlap >= overlap_min)
        & (~eye)
    ).to(px.dtype).sum(dim=(1, 2))
    gap10_v = (
        (x_gap >= 10.0)
        & (x_gap <= 16.0)
        & (y_overlap >= overlap_min)
        & (~eye)
    ).to(px.dtype).sum(dim=(1, 2))
    gap24_v = (
        (x_gap >= 24.0)
        & (x_gap <= 64.0)
        & (y_overlap >= overlap_min)
        & (~eye)
    ).to(px.dtype).sum(dim=(1, 2))

    edge_y = torch.cat([yl, yh], dim=1)
    edge_l = torch.cat([xl, xl], dim=1)
    edge_u = torch.cat([xh, xh], dim=1)
    edge_count = int(edge_y.shape[1])
    if edge_count > 1:
        edge_eye = torch.eye(edge_count, dtype=torch.bool, device=px.device).unsqueeze(0)
        local_band = max(1.0e-6, _env_float("KWISATZ_COMPONENT_RULE_LOCAL_EDGE_BAND_UM", 12.0))
        local_overlap_min = max(0.0, _env_float("KWISATZ_COMPONENT_RULE_LOCAL_EDGE_OVERLAP_MIN_UM", 8.0))
        edge_delta = (edge_y.unsqueeze(1) - edge_y.unsqueeze(2)).abs()
        edge_overlap = (
            torch.minimum(edge_u.unsqueeze(1), edge_u.unsqueeze(2))
            - torch.maximum(edge_l.unsqueeze(1), edge_l.unsqueeze(2))
        ).clamp(min=0.0)
        local_mask = (edge_delta <= local_band) & (edge_overlap >= local_overlap_min) & (~edge_eye)
        local_h_count = local_mask.to(px.dtype).sum(dim=2).max(dim=1).values + 1.0
    else:
        local_h_count = torch.zeros(px.shape[0], device=px.device, dtype=px.dtype)

    deadband_limit = max(1.0e-6, _env_float("KWISATZ_COMPONENT_RULE_DEADBAND_H_LIMIT", 1.0))
    opposing_limit = max(1.0e-6, _env_float("KWISATZ_COMPONENT_RULE_OPPOSING_H_LIMIT", 74.0))
    local_h_limit = max(1.0e-6, _env_float("KWISATZ_COMPONENT_RULE_LOCAL_H_LIMIT", 14.0))
    segmented_limit = max(1.0e-6, _env_float("KWISATZ_COMPONENT_RULE_SEGMENTED_H_LIMIT", 4.0))
    segmented_scale = max(1.0e-6, _env_float("KWISATZ_COMPONENT_RULE_SEGMENTED_H_RAW_SCALE", 5.0))
    deadband_v_limit = max(1.0e-6, _env_float("KWISATZ_COMPONENT_RULE_DEADBAND_V_LIMIT", 1.0))
    gap10_h_limit = max(1.0e-6, _env_float("KWISATZ_COMPONENT_RULE_GAP10_16_H_LIMIT", 40.0))
    gap24_h_limit = max(1.0e-6, _env_float("KWISATZ_COMPONENT_RULE_GAP24_64_H_LIMIT", 40.0))
    gap10_v_limit = max(1.0e-6, _env_float("KWISATZ_COMPONENT_RULE_GAP10_16_V_LIMIT", 40.0))
    gap24_v_limit = max(1.0e-6, _env_float("KWISATZ_COMPONENT_RULE_GAP24_64_V_LIMIT", 40.0))

    components = [
        deadband_h / deadband_limit,
        opposing_h / opposing_limit,
        local_h_count / local_h_limit,
        (segmented_h_raw / segmented_scale) / segmented_limit,
        gap10_h / gap10_h_limit,
        gap24_h / gap24_h_limit,
        deadband_v / deadband_v_limit,
        gap10_v / gap10_v_limit,
        gap24_v / gap24_v_limit,
    ]
    if orfs_gap_max_push_ratio is not None:
        components.append(orfs_gap_max_push_ratio.to(device=px.device, dtype=px.dtype))
    return torch.stack(components, dim=1)

@torch.no_grad()
def _rulelike_postpush_component_scores(
    px: torch.Tensor,
    py: torch.Tensor,
    n_hard: int,
    hw: torch.Tensor,
    hh: torch.Tensor,
) -> torch.Tensor:
    component_vector = _rulelike_postpush_component_vector(px, py, n_hard, hw, hh)
    h_rule = component_vector[:, :6].max(dim=1).values
    v_rule = component_vector[:, 6:].max(dim=1).values
    return torch.stack([h_rule, v_rule], dim=1)

@torch.no_grad()
def compute_pdn_downstream_component_scores(
    pos: torch.Tensor,
    N: int,
    n_hard: int,
    hw: torch.Tensor,
    hh: torch.Tensor,
    core_w: float | None = None,
    core_h: float | None = None,
) -> torch.Tensor:
    base_gap_min = _env_float("KWISATZ_PDN_CHANNEL_GAP_MIN_UM", 8.0)
    base_gap_max = max(base_gap_min, _env_float("KWISATZ_PDN_CHANNEL_GAP_MAX_UM", 64.0))
    h_gap_min = _env_float("KWISATZ_BEST_SELECT_H_GAP_MIN_UM", base_gap_min)
    h_gap_max = max(h_gap_min, _env_float("KWISATZ_BEST_SELECT_H_GAP_MAX_UM", base_gap_max))
    v_gap_min = _env_float("KWISATZ_BEST_SELECT_V_GAP_MIN_UM", 10.0)
    v_gap_max = max(v_gap_min, _env_float("KWISATZ_BEST_SELECT_V_GAP_MAX_UM", 16.0))
    overlap_min = max(0.0, _env_float("KWISATZ_PDN_CHANNEL_OVERLAP_MIN_UM", 8.0))
    h_limit = max(1.0, _env_float("KWISATZ_BEST_SELECT_H_COUNT_LIMIT", 74.0))
    v_limit = max(1.0, _env_float("KWISATZ_BEST_SELECT_V_COUNT_LIMIT", 40.0))
    if n_hard <= 1:
        return torch.zeros(pos.shape[0], 2, device=pos.device, dtype=pos.dtype)

    component_source = os.environ.get("KWISATZ_COMPONENT_SOURCE", "raw").strip().lower()
    use_postpush = (
        component_source in {"postpush", "post_push", "postpush_rule", "post_push_rule", "rule"}
        and core_w is not None
        and core_h is not None
    )
    if use_postpush:
        eval_pos, eval_w, eval_h = _component_eval_geometry(pos, N, float(core_w), float(core_h))
        px, py = _approx_postpush_hard_centers(eval_pos, N, n_hard, hw, hh, eval_w, eval_h)
    else:
        px = pos[:, :N][:, :n_hard]
        py = pos[:, N:][:, :n_hard]
    if component_source in {"postpush_rule", "post_push_rule", "rule"} and core_w is not None and core_h is not None:
        return _rulelike_postpush_component_scores(px, py, n_hard, hw, hh)
    hard_hw = hw[:n_hard].view(1, 1, -1)
    hard_hh = hh[:n_hard].view(1, 1, -1)
    xl = px - hard_hw.squeeze(1)
    xh = px + hard_hw.squeeze(1)
    yl = py - hard_hh.squeeze(1)
    yh = py + hard_hh.squeeze(1)
    eye = torch.eye(n_hard, dtype=torch.bool, device=pos.device).unsqueeze(0)

    y_gap = yl.unsqueeze(1) - yh.unsqueeze(2)
    x_overlap = (
        torch.minimum(xh.unsqueeze(1), xh.unsqueeze(2))
        - torch.maximum(xl.unsqueeze(1), xl.unsqueeze(2))
    ).clamp(min=0.0)
    h_mask = (y_gap >= h_gap_min) & (y_gap <= h_gap_max) & (x_overlap >= overlap_min) & (~eye)

    x_gap = xl.unsqueeze(1) - xh.unsqueeze(2)
    y_overlap = (
        torch.minimum(yh.unsqueeze(1), yh.unsqueeze(2))
        - torch.maximum(yl.unsqueeze(1), yl.unsqueeze(2))
    ).clamp(min=0.0)
    v_mask = (x_gap >= v_gap_min) & (x_gap <= v_gap_max) & (y_overlap >= overlap_min) & (~eye)

    h_ratio = h_mask.to(pos.dtype).sum(dim=(1, 2)) / h_limit
    v_ratio = v_mask.to(pos.dtype).sum(dim=(1, 2)) / v_limit
    return torch.stack([h_ratio, v_ratio], dim=1)

@torch.no_grad()
def compute_pdn_rule_component_vectors(
    pos: torch.Tensor,
    N: int,
    n_hard: int,
    hw: torch.Tensor,
    hh: torch.Tensor,
    core_w: float | None = None,
    core_h: float | None = None,
) -> torch.Tensor:
    include_orfs_push = _env_bool("KWISATZ_COMPONENT_RULE_INCLUDE_ORFS_GAP_PUSH", False)
    if n_hard <= 1:
        width = 9 if include_orfs_push else 8
        return torch.zeros(pos.shape[0], width, device=pos.device, dtype=pos.dtype)

    component_source = os.environ.get("KWISATZ_COMPONENT_SOURCE", "raw").strip().lower()
    use_postpush = (
        component_source in {"postpush", "post_push", "postpush_rule", "post_push_rule", "rule"}
        and core_w is not None
        and core_h is not None
    )
    push_ratio = None
    if use_postpush:
        eval_pos, eval_w, eval_h = _component_eval_geometry(pos, N, float(core_w), float(core_h))
        px, py, push_stats = _approx_postpush_hard_centers_with_stats(
            eval_pos,
            N,
            n_hard,
            hw,
            hh,
            eval_w,
            eval_h,
        )
        if include_orfs_push:
            limit = max(1.0e-6, _env_float("KWISATZ_COMPONENT_RULE_ORFS_GAP_MAX_PUSH_LIMIT", 0.045))
            push_ratio = push_stats["orfs_gap_max_push_norm"] / limit
    else:
        px = pos[:, :N][:, :n_hard]
        py = pos[:, N:][:, :n_hard]
        if include_orfs_push and core_w is not None and core_h is not None:
            eval_pos, eval_w, eval_h = _component_eval_geometry(pos, N, float(core_w), float(core_h))
            _ppx, _ppy, push_stats = _approx_postpush_hard_centers_with_stats(
                eval_pos,
                N,
                n_hard,
                hw,
                hh,
                eval_w,
                eval_h,
            )
            limit = max(1.0e-6, _env_float("KWISATZ_COMPONENT_RULE_ORFS_GAP_MAX_PUSH_LIMIT", 0.045))
            push_ratio = push_stats["orfs_gap_max_push_norm"] / limit
        elif include_orfs_push:
            push_ratio = torch.zeros(pos.shape[0], device=pos.device, dtype=pos.dtype)
    return _rulelike_postpush_component_vector(px, py, n_hard, hw, hh, push_ratio)

def _rule_component_weight_tensor(device: torch.device, dtype: torch.dtype, prefix: str) -> torch.Tensor:
    weights = [
        max(0.0, _env_float(f"{prefix}_DEADBAND_H_WEIGHT", 1.0)),
        max(0.0, _env_float(f"{prefix}_OPPOSING_H_WEIGHT", 1.0)),
        max(0.0, _env_float(f"{prefix}_LOCAL_H_WEIGHT", 1.0)),
        max(0.0, _env_float(f"{prefix}_SEGMENTED_H_WEIGHT", 1.0)),
        max(0.0, _env_float(f"{prefix}_GAP10_16_H_WEIGHT", 1.0)),
        max(0.0, _env_float(f"{prefix}_GAP24_64_H_WEIGHT", 1.0)),
        max(0.0, _env_float(f"{prefix}_DEADBAND_V_WEIGHT", 0.0)),
        max(0.0, _env_float(f"{prefix}_GAP10_16_V_WEIGHT", 1.0)),
        max(0.0, _env_float(f"{prefix}_GAP24_64_V_WEIGHT", 1.0)),
    ]
    if _env_bool("KWISATZ_COMPONENT_RULE_INCLUDE_ORFS_GAP_PUSH", False):
        weights.append(max(0.0, _env_float(f"{prefix}_ORFS_GAP_MAX_PUSH_WEIGHT", 1.0)))
    return torch.tensor(weights, device=device, dtype=dtype)

RULE_EXCESS_AGG_ENV_NAMES = (
    "KWISATZ_RULE_EXCESS_AGG",
    "KWISATZ_BEST_SELECT_RULE_AGG",
    "KWISATZ_RULE_COMPONENT_STEP_GUARD_AGG",
    "KWISATZ_OPPOSING_H_PROJECT_RULE_AGG",
    "KWISATZ_PARETO_ARCHIVE_RULE_AGG",
    "KWISATZ_POSTLEGAL_FRONTIER_RULE_AGG",
)

def _rule_excess_agg(prefix: str, default: str = "sum") -> str:
    agg = os.environ.get(f"{prefix}_AGG", "").strip()
    if not agg:
        agg = os.environ.get("KWISATZ_RULE_EXCESS_AGG", default).strip()
    agg = agg.lower().replace("-", "_")
    if agg in {
        "max",
        "worst",
        "worst_component",
        "quadratic",
        "squared",
        "sum_square",
        "sum_squares",
        "lex",
        "lexicographic",
        "max_sum",
    }:
        return agg
    return "sum"

def _weighted_rule_excess(
    components: torch.Tensor,
    weights: torch.Tensor,
    agg: str = "sum",
) -> torch.Tensor:
    if components.numel() == 0:
        return torch.zeros(components.shape[0], device=components.device, dtype=components.dtype)
    excess = (components - 1.0).clamp(min=0.0) * weights.to(
        device=components.device,
        dtype=components.dtype,
    ).unsqueeze(0)
    agg = agg.strip().lower().replace("-", "_")
    if agg in {"max", "worst", "worst_component"}:
        return excess.max(dim=1).values
    if agg in {"quadratic", "squared", "sum_square", "sum_squares"}:
        return (excess * excess).sum(dim=1)
    if agg in {"lex", "lexicographic", "max_sum"}:
        return excess.max(dim=1).values + 1.0e-3 * excess.sum(dim=1)
    return excess.sum(dim=1)

def _rule_component_step_accept(
    prev_components: torch.Tensor,
    next_components: torch.Tensor,
    weights: torch.Tensor,
    *,
    mode: str = "no_worsen",
    slack: float = 0.0,
    min_gain: float = 0.0,
    agg: str = "sum",
) -> torch.Tensor:
    if prev_components.numel() == 0:
        return torch.ones(prev_components.shape[0], device=prev_components.device, dtype=torch.bool)
    mode = mode.strip().lower().replace("-", "_")
    if mode not in {"no_worsen", "clean_guard", "score"}:
        mode = "no_worsen"
    slack = max(0.0, float(slack))
    min_gain = max(0.0, float(min_gain))
    prev_dirty = _weighted_rule_excess(prev_components, weights, agg)
    next_dirty = _weighted_rule_excess(next_components, weights, agg)
    if mode == "score":
        return next_dirty <= (prev_dirty - min_gain).clamp(min=0.0)

    clean_limit = torch.ones_like(prev_components) + slack
    dirty_limit = prev_components + slack
    component_limit = torch.where(prev_components <= 1.0, clean_limit, dirty_limit)
    if mode == "clean_guard":
        clean_ok = (next_components <= torch.where(prev_components <= 1.0, clean_limit, torch.full_like(prev_components, float("inf")))).all(dim=1)
        return clean_ok & (next_dirty <= (prev_dirty - min_gain).clamp(min=0.0))

    no_component_worsen = (next_components <= component_limit).all(dim=1)
    dirty_improved = next_dirty <= (prev_dirty - min_gain).clamp(min=0.0)
    already_clean = prev_dirty <= 1.0e-12
    return no_component_worsen & (dirty_improved | already_clean)

def _rule_dominance_best_select_accept(
    select_score: torch.Tensor,
    best_score: torch.Tensor,
    overflow: torch.Tensor,
    overflow_limit: torch.Tensor,
    component_ok: torch.Tensor,
    dirty_gain: torch.Tensor,
    clean_best: torch.Tensor,
    *,
    min_gain: float,
    lexicographic_accept: bool = False,
    lexicographic_score_slack: float = 0.0,
) -> torch.Tensor:
    score_improved = (
        (select_score < best_score)
        & (overflow <= overflow_limit)
        & component_ok
        & ((dirty_gain >= min_gain) | clean_best)
    )
    if not lexicographic_accept:
        return score_improved
    score_slack = max(0.0, float(lexicographic_score_slack))
    dirty_improved = (
        (dirty_gain >= min_gain)
        & (overflow <= overflow_limit)
        & component_ok
        & (select_score <= best_score + score_slack)
    )
    return score_improved | dirty_improved

class KwisatzV2Placer:

    PATIENCE_SEC    = 20
    PATIENCE_DROP   = 0.001
    MAX_RUNTIME_SEC = 20 * 60
    SEEDS_MAX       = 256

    def __init__(
        self,
        num_seeds: Optional[int] = None,
        lr: float = 0.01,
        seed: int = 0,
        verbose: bool = True,
    ):
        self.num_seeds = num_seeds
        self.lr = lr
        self.seed = seed
        self.verbose = verbose

    def place(self, benchmark: Benchmark) -> torch.Tensor:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        device = (torch.device("cuda") if torch.cuda.is_available()
                  else torch.device("mps") if torch.backends.mps.is_available()
                  else torch.device("cpu"))

        self._winner_orientations = None
        self._legal_hard_cpu = None
        self._seed_legal_cpu = None
        self._seed_proxies   = None
        self._trajectory_archive = []
        self._postlegal_seed_positions = None
        self._postlegal_frontier_rows = []
        self._postlegal_frontier_payload = {}
        self._postlegal_frontier_restart_payload = {}
        self._opposing_project_stats = {}

        ctx = self._setup(benchmark, device)
        if self.verbose:
            print(f"  [KwisatzV2]  B={ctx['B']}  N={ctx['N']}  "
                  f"(n_hard={ctx['n_hard']} n_soft={ctx['n_soft']})  "
                  f"grid={ctx['gc']}×{ctx['gr']}  device={device}")

        u_k = self._global_place(ctx, u_init=ctx["pos_init"],
                                  budget_sec=self.MAX_RUNTIME_SEC,
                                  phase_label="GP")

        best_legal_pos, best_proxy, best_seed_idx = self._legalize_and_rank(
            u_k, ctx, benchmark,
        )

        if _env_bool("KWISATZ_POSTLEGAL_FRONTIER_RESTART", False):
            restart_init = self._postlegal_frontier_restart_init(ctx, benchmark)
            if restart_init is not None:
                restart_fraction = min(
                    1.0,
                    max(0.01, _env_float("KWISATZ_POSTLEGAL_FRONTIER_RESTART_BUDGET_FRACTION", 0.35)),
                )
                restart_fixed = max(0, _env_int("KWISATZ_POSTLEGAL_FRONTIER_RESTART_FIXED_ITERS", 0))
                if restart_fixed <= 0:
                    base_fixed_raw = os.environ.get("KWISATZ_FIXED_ITERS", "").strip()
                    if base_fixed_raw:
                        try:
                            restart_fixed = max(1, int(float(base_fixed_raw) * restart_fraction))
                        except ValueError:
                            restart_fixed = 0
                restart_min_iters = max(1, _env_int("KWISATZ_POSTLEGAL_FRONTIER_RESTART_MIN_ITERS", 10))
                self._trajectory_archive = []
                if self.verbose:
                    print(
                        "  [frontier-restart]  "
                        f"seeds={restart_init.shape[0]}  fixed_iters={restart_fixed or 'time'}"
                    )
                u_k = self._global_place(
                    ctx,
                    u_init=restart_init,
                    budget_sec=max(1.0, self.MAX_RUNTIME_SEC * restart_fraction),
                    phase_label="GP-frontier",
                    min_iters=restart_min_iters,
                    fixed_iters_override=restart_fixed if restart_fixed > 0 else None,
                )
                best_legal_pos, best_proxy, best_seed_idx = self._legalize_and_rank(
                    u_k, ctx, benchmark,
                )

        if not DISABLE_NUDGE and best_legal_pos is not None:
            # Pass u_k via a single-slot container so _polish can null this
            # frame's reference too — letting Python actually free the
            # [B, 2N] GP tensor before the worker pool spawns. Otherwise
            # the parent's GP state inflates the per-worker RAM budget and
            # the OS reaps workers (BrokenProcessPool).
            u_k_box = [u_k]
            u_k = None
            best_legal_pos, best_proxy, best_seed_idx = self._polish(
                u_k_box, ctx, benchmark, best_legal_pos, best_proxy, best_seed_idx,
            )

        if self._winner_orientations is not None:
            self._apply_orientations_to_plc(benchmark, self._winner_orientations)

            self._write_orientations_sidecar(benchmark, self._winner_orientations)

        self._write_placement_sidecar(benchmark, best_legal_pos)

        if self.verbose:
            print(f"  [KwisatzV2]  DONE  best_seed={best_seed_idx}  proxy={best_proxy:.4f}")

        return best_legal_pos

    OUTPUT_DIR = "submissions/output"

    def _write_orientations_sidecar(self, benchmark, orientations):

        try:
            import os, torch
            os.makedirs(self.OUTPUT_DIR, exist_ok=True)
            name = getattr(benchmark, "name", "bench") or "bench"
            n_hard = int(benchmark.num_hard_macros)
            macro_names = list(getattr(benchmark, "macro_names", []) or [])
            hard_indices = list(benchmark.hard_macro_indices)
            orient_by_idx = orientations[:n_hard]
            orient_by_name = {
                macro_names[m]: o
                for m, o in enumerate(orient_by_idx)
                if m < len(macro_names)
            }
            payload = {
                "name":               name,
                "orientations":       orient_by_idx,        
                "macro_orientations": orient_by_name,       
                "plc_indices":        hard_indices[:n_hard],  
            }
            per_bench_path  = os.path.join(self.OUTPUT_DIR, f"orientations_{name}.pt")
            canonical_path  = os.path.join(self.OUTPUT_DIR, "orientations.pt")
            torch.save(payload, per_bench_path)
            torch.save(payload, canonical_path)
            if self.verbose:
                non_n = sum(1 for o in orient_by_idx if o != "N")
                print(f"  [KwisatzV2]  sidecar: {per_bench_path} "
                      f"({non_n}/{n_hard} non-N orientations)")
        except Exception as e:                                            
            if self.verbose:
                print(f"  [KwisatzV2]  WARN  sidecar write failed: "
                      f"{type(e).__name__}: {e}")

    def _write_placement_sidecar(self, benchmark, placement):

        try:
            import os, torch
            os.makedirs(self.OUTPUT_DIR, exist_ok=True)
            name = getattr(benchmark, "name", "bench") or "bench"
            payload = {
                "name":      name,
                "positions": placement.detach().cpu()
                              if hasattr(placement, "detach") else placement,
            }
            per_bench_path = os.path.join(self.OUTPUT_DIR, f"placement_{name}.pt")
            canonical_path = os.path.join(self.OUTPUT_DIR, "placement.pt")
            torch.save(payload, per_bench_path)
            torch.save(payload, canonical_path)
            if self.verbose:
                print(f"  [KwisatzV2]  sidecar: {per_bench_path}")
        except Exception as e:                                            
            if self.verbose:
                print(f"  [KwisatzV2]  WARN  placement sidecar write failed: "
                      f"{type(e).__name__}: {e}")

    def _apply_orientations_to_plc(self, benchmark, orientations):

        import sys as _sys
        frame = _sys._getframe()
        plc = None
        while frame is not None:
            cand = frame.f_locals.get("plc")
            if cand is not None and hasattr(cand, "update_macro_orientation"):
                plc = cand
                break
            frame = frame.f_back
        if plc is None:
            if self.verbose:
                print("  [KwisatzV2]  WARN  no caller-frame plc found; "
                      "orientations not applied")
            return

        hard_indices = list(benchmark.hard_macro_indices)
        n_applied = 0
        for m, orient in enumerate(orientations):
            if orient == "N" or m >= len(hard_indices):
                continue
            plc.update_macro_orientation(int(hard_indices[m]), orient)
            n_applied += 1
        if self.verbose:
            print(f"  [KwisatzV2]  applied {n_applied} non-N orientations to plc")

    def _setup(self, benchmark: Benchmark, device: torch.device) -> dict:

        n_hard = benchmark.num_hard_macros
        n_soft = benchmark.num_soft_macros
        n_mac  = n_hard + n_soft
        N = n_mac   
        cw = float(benchmark.canvas_width)
        ch = float(benchmark.canvas_height)

        macro_sizes = benchmark.macro_sizes.float().to(device)             
        fixed_nd = torch.zeros(N, dtype=torch.bool, device=device)
        fixed_nd[:n_hard] = benchmark.macro_fixed[:n_hard].to(device)
        sizes = macro_sizes.clone()

        gc, gr = benchmark.grid_cols, benchmark.grid_rows
        bw, bh = cw / gc, ch / gr
        bin_x_lo = torch.linspace(0, cw - bw, gc, device=device)
        bin_x_hi = bin_x_lo + bw
        bin_y_lo = torch.linspace(0, ch - bh, gr, device=device)
        bin_y_hi = bin_y_lo + bh
        cell_area = bw * bh

        ky = torch.fft.fftfreq(2 * gr, d=bh, device=device) * (2 * math.pi)
        kx = torch.fft.rfftfreq(2 * gc, d=bw, device=device) * (2 * math.pi)
        k_sq = kx.view(1, -1) ** 2 + ky.view(-1, 1) ** 2
        k_sq_safe = k_sq.clone()
        k_sq_safe[0, 0] = 1.0
        k_dc_mask = torch.ones_like(k_sq_safe)
        k_dc_mask[0, 0] = 0.0

        base_g = GAMMA_COEF * (bw + bh)

        (pin_mac, pin_net, fix_xy, fix_net, pin_offset,
         pair_src, pair_snk, pair_src_off, pair_snk_off, pair_w
        ) = _build_nets(benchmark, device)
        output_path_terms = _build_output_path_terms(benchmark, device)

        port_xy_dev = benchmark.port_positions.float().to(device)
        nw = benchmark.net_weights.float().to(device)
        if nw.sum() == 0:
            nw = torch.ones_like(nw)
        num_nets = int(benchmark.num_nets)

        pin_weights_per_node = torch.zeros(N, device=device)
        pin_weights_per_node.scatter_add_(0, pin_mac, nw[pin_net])

        if device.type == "cuda":
            total_bytes = torch.cuda.get_device_properties(device).total_memory
            budget_bytes = int(total_bytes * CUDA_MEM_PCT / 100.0)
        else:
            budget_bytes = int(NONCUDA_GB * (1024 ** 3))
        target_elems = budget_bytes // 4
        B = self.num_seeds
        if B is None:
            B = max(1, target_elems // max(N * gr * gc, 1))
            B = min(B, self.SEEDS_MAX)
        if SEEDS is not None:
            B = int(SEEDS)

        base_pos = benchmark.macro_positions.float().to(device)            
        pos_init = torch.zeros(B, 2 * N, device=device)
        init_mode = os.environ.get("KWISATZ_INIT_MODE", "center_noise").strip().lower().replace("-", "_")
        noise_std = min(cw, ch) * max(0.0, _env_float("KWISATZ_INIT_CENTER_NOISE_FRAC", 0.01))
        grid_jitter = max(0.0, _env_float("KWISATZ_INIT_GRID_JITTER_FRAC", 0.50))
        init_blend = min(1.0, max(0.0, _env_float("KWISATZ_INIT_BLEND_FRAC", 1.0)))
        h_stagger_enabled = _env_bool("KWISATZ_INIT_H_OPPOSING_STAGGER", False)
        h_stagger_amp = max(0.0, _env_float("KWISATZ_INIT_H_OPPOSING_STAGGER_AMP_UM", min(cw, ch) * 0.04))
        h_stagger_y_amp = max(0.0, _env_float("KWISATZ_INIT_H_OPPOSING_STAGGER_Y_AMP_UM", 0.0))
        h_stagger_lanes = max(2, _env_int("KWISATZ_INIT_H_OPPOSING_STAGGER_LANES", 4))
        h_stagger_x_rank_weight = max(0.0, _env_float("KWISATZ_INIT_H_OPPOSING_STAGGER_X_RANK_WEIGHT", 0.25))
        h_stagger_anchor_weight = max(0.0, _env_float("KWISATZ_INIT_H_OPPOSING_STAGGER_ANCHOR_WEIGHT", 0.0))
        macro_ids = torch.arange(N, device=device)
        lo_x = sizes[:, 0] / 2
        hi_x = cw - sizes[:, 0] / 2
        lo_y = sizes[:, 1] / 2
        hi_y = ch - sizes[:, 1] / 2
        h_stagger_anchor_mask = torch.zeros(B, 2 * N, device=device, dtype=torch.bool)
        for b in range(B):
            torch.manual_seed(self.seed + b)
            p = base_pos.clone()
            if b > 0:
                mov = ~fixed_nd
                nm = int(mov.sum().item())
                if init_mode in {"grid", "grid_jitter", "spread", "spread_grid", "canvas_grid"} and nm > 0:
                    idx = torch.nonzero(mov, as_tuple=False).flatten()
                    aspect = max(cw / max(ch, 1.0e-6), 1.0e-6)
                    cols = max(1, int(math.ceil(math.sqrt(nm * aspect))))
                    rows = max(1, int(math.ceil(nm / cols)))
                    slots = torch.randperm(rows * cols, device=device)[:nm]
                    col = (slots % cols).to(dtype=p.dtype)
                    row = torch.div(slots, cols, rounding_mode="floor").to(dtype=p.dtype)
                    if grid_jitter > 0.0:
                        col = col + (torch.rand(nm, device=device, dtype=p.dtype) - 0.5) * grid_jitter
                        row = row + (torch.rand(nm, device=device, dtype=p.dtype) - 0.5) * grid_jitter
                    fx = ((col + 0.5) / max(cols, 1)).clamp(0.02, 0.98)
                    fy = ((row + 0.5) / max(rows, 1)).clamp(0.02, 0.98)
                    p[idx, 0] = lo_x[idx] + fx * (hi_x[idx] - lo_x[idx]).clamp(min=0.0)
                    p[idx, 1] = lo_y[idx] + fy * (hi_y[idx] - lo_y[idx]).clamp(min=0.0)
                elif init_mode in {"uniform", "random", "canvas_random"} and nm > 0:
                    idx = torch.nonzero(mov, as_tuple=False).flatten()
                    fx = torch.rand(nm, device=device, dtype=p.dtype)
                    fy = torch.rand(nm, device=device, dtype=p.dtype)
                    p[idx, 0] = lo_x[idx] + fx * (hi_x[idx] - lo_x[idx]).clamp(min=0.0)
                    p[idx, 1] = lo_y[idx] + fy * (hi_y[idx] - lo_y[idx]).clamp(min=0.0)
                else:
                    p[mov, 0] = cw / 2 + torch.randn(nm, device=device) * noise_std
                    p[mov, 1] = ch / 2 + torch.randn(nm, device=device) * noise_std
                if h_stagger_enabled and (h_stagger_amp > 0.0 or h_stagger_y_amp > 0.0):
                    hard_mov = mov & (macro_ids < n_hard)
                    nh = int(hard_mov.sum().item())
                    if nh > 1:
                        hidx = torch.nonzero(hard_mov, as_tuple=False).flatten()
                        sort_key = p[hidx, 1] * (max(cw, 1.0) + 1.0) + p[hidx, 0] / max(cw, 1.0)
                        ordered = hidx[torch.argsort(sort_key)]
                        ranks = torch.arange(nh, device=device)
                        lanes = torch.div(ranks * h_stagger_lanes, max(nh, 1), rounding_mode="floor")
                        lanes = lanes.clamp(max=h_stagger_lanes - 1)
                        dx = torch.zeros(nh, device=device, dtype=p.dtype)
                        dy = torch.zeros(nh, device=device, dtype=p.dtype)
                        for lane_i in range(h_stagger_lanes):
                            lane_mask = lanes == lane_i
                            if not bool(lane_mask.any()):
                                continue
                            lane_pos = torch.nonzero(lane_mask, as_tuple=False).flatten()
                            lane_idx = ordered[lane_pos]
                            local_order = torch.argsort(p[lane_idx, 0])
                            local_pos = lane_pos[local_order]
                            local_rank = torch.arange(local_pos.numel(), device=device)
                            lane_dir = -1.0 if ((lane_i + b) % 2 == 0) else 1.0
                            alt_dir = torch.where(
                                (local_rank % 2) == 0,
                                torch.full_like(local_rank, -1.0, dtype=p.dtype),
                                torch.full_like(local_rank, 1.0, dtype=p.dtype),
                            )
                            dx[local_pos] = lane_dir * h_stagger_amp + alt_dir * h_stagger_amp * h_stagger_x_rank_weight
                            if h_stagger_y_amp > 0.0:
                                dy_sign = -1.0 if ((lane_i + b) % 2 == 0) else 1.0
                                dy[local_pos] = dy_sign * h_stagger_y_amp
                        p[ordered, 0] = (p[ordered, 0] + dx).clamp(lo_x[ordered], hi_x[ordered])
                        p[ordered, 1] = (p[ordered, 1] + dy).clamp(lo_y[ordered], hi_y[ordered])
                        if h_stagger_anchor_weight > 0.0:
                            h_stagger_anchor_mask[b, ordered] = True
                            h_stagger_anchor_mask[b, N + ordered] = True
                if init_blend < 1.0 and nm > 0:
                    p[mov] = base_pos[mov] + init_blend * (p[mov] - base_pos[mov])
                    p[mov, 0] = p[mov, 0].clamp(lo_x[mov], hi_x[mov])
                    p[mov, 1] = p[mov, 1].clamp(lo_y[mov], hi_y[mov])
            pos_init[b] = torch.cat([p[:, 0], p[:, 1]])
        h_stagger_anchor_pos = pos_init.clone()
        if h_stagger_anchor_weight <= 0.0 or not bool(h_stagger_anchor_mask.any()):
            h_stagger_anchor_mask.zero_()

        return {
            "N": N, "n_hard": n_hard, "n_soft": n_soft, "n_mac": n_mac, "B": B,
            "cw": cw, "ch": ch, "gc": gc, "gr": gr, "bw": bw, "bh": bh,
            "bin_x_lo": bin_x_lo, "bin_x_hi": bin_x_hi,
            "bin_y_lo": bin_y_lo, "bin_y_hi": bin_y_hi,
            "cell_area": cell_area,
            "k_sq_safe": k_sq_safe, "k_dc_mask": k_dc_mask,
            "base_g": base_g,
            "base_sizes": macro_sizes,
            "sizes": sizes,
            "hw": sizes[:, 0] / 2,
            "hh": sizes[:, 1] / 2,
            "areas": sizes[:, 0] * sizes[:, 1],
            "tgt_dens": float((sizes[:, 0] * sizes[:, 1]).sum().item()) / (cw * ch),
            "lo_x": sizes[:, 0] / 2,
            "hi_x": cw - sizes[:, 0] / 2,
            "lo_y": sizes[:, 1] / 2,
            "hi_y": ch - sizes[:, 1] / 2,
            "pin_mac": pin_mac, "pin_net": pin_net,
            "fix_xy": fix_xy, "fix_net": fix_net, "pin_offset": pin_offset,
            "pair_src": pair_src, "pair_snk": pair_snk,
            "pair_src_off": pair_src_off, "pair_snk_off": pair_snk_off,
            "pair_w": pair_w,
            "port_xy_dev": port_xy_dev,
            "output_path_terms": output_path_terms,
            "nw": nw, "num_nets": num_nets,
            "pin_weights_per_node": pin_weights_per_node,
            "fixed_nd": fixed_nd,
            "fixed_fl": torch.cat([fixed_nd, fixed_nd]),
            "pos_init": pos_init,
            "h_stagger_anchor_pos": h_stagger_anchor_pos,
            "h_stagger_anchor_mask": h_stagger_anchor_mask,
            "device": device,
            "hrouting_alloc": float(getattr(benchmark, "hrouting_alloc", 0.0) or 0.0),
            "vrouting_alloc": float(getattr(benchmark, "vrouting_alloc", 0.0) or 0.0),
        }

    def _global_place(self, ctx: dict, u_init: torch.Tensor,
                      budget_sec: float, phase_label: str,
                      patience_sec: float | None = None,
                      min_iters: int = WARMUP_ITERS,
                      fixed_iters_override: int | None = None) -> torch.Tensor:

        device = ctx["device"]
        N = ctx["N"]
        B = ctx["B"]
        cw, ch = ctx["cw"], ctx["ch"]
        base_g = ctx["base_g"]

        def clamp_b(p):
            return _clamp_batch(p, ctx["lo_x"], ctx["hi_x"],
                                  ctx["lo_y"], ctx["hi_y"], N)

        wl_args = dict(
            N=N, pin_mac=ctx["pin_mac"], pin_net=ctx["pin_net"],
            pin_offset=ctx["pin_offset"], fix_xy=ctx["fix_xy"],
            fix_net=ctx["fix_net"], num_nets=ctx["num_nets"],
            net_weight=ctx["nw"],
        )
        dn_args = dict(
            N=N, hw=ctx["hw"], hh=ctx["hh"],
            bin_x_lo=ctx["bin_x_lo"], bin_x_hi=ctx["bin_x_hi"],
            bin_y_lo=ctx["bin_y_lo"], bin_y_hi=ctx["bin_y_hi"],
        )

        base_pos = u_init[0:1].clone()
        p_base = base_pos.detach().requires_grad_(True)
        c_base = clamp_b(p_base)
        gamma_base = torch.full((1,), GAMMA_INIT_MUL * base_g, device=device)
        wl_base = batched_wa_wirelength(c_base, gamma=gamma_base, **wl_args)
        wl_base.sum().backward()
        wl_norm = p_base.grad.norm(p=1).item()

        p_base.grad.zero_()
        c_base = clamp_b(p_base)
        dmap = batched_density_scatter(c_base, **dn_args)
        rho = dmap / ctx["cell_area"] - ctx["tgt_dens"]
        rho = rho - rho.mean(dim=[1, 2], keepdim=True)
        rho_x  = torch.cat([rho,   rho.flip(-1)],  dim=-1)
        rho_xy = torch.cat([rho_x, rho_x.flip(-2)], dim=-2)
        rho_hat = torch.fft.rfft2(rho_xy)
        phi_hat = (rho_hat / ctx["k_sq_safe"].unsqueeze(0)) * ctx["k_dc_mask"].unsqueeze(0)
        phi_full = torch.fft.irfft2(phi_hat, s=rho_xy.shape[-2:])
        phi = phi_full[:, :rho.shape[1], :rho.shape[2]]
        dn_base = 0.5 * (rho * phi).sum(dim=[1, 2]) * ctx["cell_area"]
        dn_base.sum().backward()
        dn_norm = p_base.grad.norm(p=1).item()

        lam0 = LAM_FLOOR
        if dn_norm > 1e-12:
            lam0 = max(LAM_FLOOR, 0.8 * wl_norm / dn_norm)
        _lam   = torch.full((B,), lam0, device=device)
        _gamma = torch.full((B,), GAMMA_INIT_MUL * base_g, device=device)
        smooth_rule_enabled = _env_bool("KWISATZ_SMOOTH_RULE_PENALTY", False)
        smooth_rule_weight = max(0.0, _env_float("KWISATZ_SMOOTH_RULE_PENALTY_WEIGHT", 0.0))
        smooth_rule_scale = max(1.0, _env_float("KWISATZ_SMOOTH_RULE_PENALTY_SCALE", max(cw, ch)))
        hold_margin_weight = max(0.0, _env_float("KWISATZ_HOLD_RISK_MARGIN_WEIGHT", 0.0))
        hold_margin_enabled = _env_bool("KWISATZ_HOLD_RISK_MARGIN_PENALTY", False) or hold_margin_weight > 0.0
        hold_margin_scale = max(1.0, _env_float("KWISATZ_HOLD_RISK_MARGIN_SCALE", max(cw, ch)))
        output_soft_weight = max(0.0, _env_float("KWISATZ_OUTPUT_SOFT_WEIGHT", 0.0))
        output_hard_weight = max(0.0, _env_float("KWISATZ_OUTPUT_HARD_WEIGHT", 0.0))
        output_path_enabled = (
            _env_bool("KWISATZ_OUTPUT_PATH_PENALTY", False)
            or output_soft_weight > 0.0
            or output_hard_weight > 0.0
        )
        output_path_scale = max(1.0, _env_float("KWISATZ_OUTPUT_PATH_SCALE", max(cw, ch)))
        h_stagger_anchor_weight = max(0.0, _env_float("KWISATZ_INIT_H_OPPOSING_STAGGER_ANCHOR_WEIGHT", 0.0))
        h_stagger_anchor_scale = max(
            1.0,
            _env_float("KWISATZ_INIT_H_OPPOSING_STAGGER_ANCHOR_SCALE", max(cw, ch)),
        )
        h_stagger_anchor_mask = ctx.get("h_stagger_anchor_mask")
        h_stagger_anchor_pos = ctx.get("h_stagger_anchor_pos")
        h_stagger_anchor_enabled = (
            h_stagger_anchor_weight > 0.0
            and isinstance(h_stagger_anchor_mask, torch.Tensor)
            and isinstance(h_stagger_anchor_pos, torch.Tensor)
            and bool(h_stagger_anchor_mask.any())
        )
        h_stagger_anchor_project_frac = min(
            1.0,
            max(0.0, _env_float("KWISATZ_INIT_H_OPPOSING_STAGGER_ANCHOR_PROJECT_FRAC", 0.0)),
        )
        h_stagger_anchor_project_enabled = (
            h_stagger_anchor_project_frac > 0.0
            and isinstance(h_stagger_anchor_mask, torch.Tensor)
            and isinstance(h_stagger_anchor_pos, torch.Tensor)
            and bool(h_stagger_anchor_mask.any())
        )
        h_stagger_anchor_project_mask = None
        h_stagger_anchor_project_pos = None
        if h_stagger_anchor_project_enabled:
            h_stagger_anchor_project_mask = h_stagger_anchor_mask.to(device=device, dtype=torch.bool)
            h_stagger_anchor_project_pos = h_stagger_anchor_pos.to(device=device, dtype=u_init.dtype)

        def project_h_stagger_anchor(p_data: torch.Tensor) -> torch.Tensor:
            if (
                not h_stagger_anchor_project_enabled
                or h_stagger_anchor_project_mask is None
                or h_stagger_anchor_project_pos is None
            ):
                return p_data
            projected = torch.where(
                h_stagger_anchor_project_mask,
                h_stagger_anchor_project_pos
                + (1.0 - h_stagger_anchor_project_frac) * (p_data - h_stagger_anchor_project_pos),
                p_data,
            )
            return clamp_b(projected)

        def get_grad(p_data, route_force=None, route_target_ratio=0.0):

            p = p_data.detach().requires_grad_(True)
            c = clamp_b(p)
            wl = batched_wa_wirelength(c, gamma=_gamma, **wl_args)
            dmap = batched_density_scatter(c, **dn_args)
            rho = dmap / ctx["cell_area"] - ctx["tgt_dens"]
            rho = rho - rho.mean(dim=[1, 2], keepdim=True)
            rho_x  = torch.cat([rho,   rho.flip(-1)],  dim=-1)
            rho_xy = torch.cat([rho_x, rho_x.flip(-2)], dim=-2)
            rho_hat = torch.fft.rfft2(rho_xy)
            phi_hat = (rho_hat / ctx["k_sq_safe"].unsqueeze(0)) * ctx["k_dc_mask"].unsqueeze(0)
            phi_full = torch.fft.irfft2(phi_hat, s=rho_xy.shape[-2:])
            phi = phi_full[:, :rho.shape[1], :rho.shape[2]]
            dn = 0.5 * (rho * phi).sum(dim=[1, 2]) * ctx["cell_area"]
            obj = wl + _lam * dn
            if smooth_rule_enabled and smooth_rule_weight > 0.0:
                rule_penalty = compute_smooth_pdn_rule_penalty(
                    c, N, ctx["n_hard"], ctx["hw"], ctx["hh"], cw, ch,
                )
                obj = obj + smooth_rule_weight * smooth_rule_scale * rule_penalty
            if hold_margin_enabled and hold_margin_weight > 0.0:
                hold_margin_penalty = compute_smooth_hold_risk_margin_penalty(
                    c, N, ctx["n_hard"], ctx["hw"], ctx["hh"], cw, ch,
                )
                obj = obj + hold_margin_weight * hold_margin_scale * hold_margin_penalty
            if output_path_enabled:
                output_penalty = compute_output_path_penalty(
                    c,
                    N,
                    ctx["output_path_terms"],
                    soft_weight=output_soft_weight,
                    hard_weight=output_hard_weight,
                    scale=output_path_scale,
                )
                obj = obj + output_path_scale * output_penalty
            if h_stagger_anchor_enabled:
                mask = h_stagger_anchor_mask.to(device=c.device, dtype=c.dtype)
                anchor = h_stagger_anchor_pos.to(device=c.device, dtype=c.dtype)
                denom = mask.sum(dim=1).clamp(min=1.0)
                anchor_delta = ((c - anchor) / h_stagger_anchor_scale) * mask
                anchor_penalty = anchor_delta.pow(2).sum(dim=1) / denom
                obj = obj + h_stagger_anchor_weight * h_stagger_anchor_scale * anchor_penalty
            obj.sum().backward()
            g = p.grad.detach().clone()
            g[:, ctx["fixed_fl"]] = 0.0
            precond = (ctx["pin_weights_per_node"].unsqueeze(0)
                       + _lam.unsqueeze(1) * ctx["areas"].unsqueeze(0))
            precond = precond.clamp(min=1.0)
            precond_flat = torch.cat([precond, precond], dim=1)
            g = g / precond_flat
            g.clamp_(-1e2, 1e2)
            if route_force is not None and route_target_ratio > 0:
                force_norm = route_force.norm()
                g_norm = g.norm()
                if force_norm > 1e-12 and g_norm > 1e-12:
                    alpha = route_target_ratio * g_norm / force_norm
                    g = g - alpha * route_force
                    g[:, ctx["fixed_fl"]] = 0.0
            return obj.detach(), g

        with torch.no_grad():
            u_k = clamp_b(u_init.clone())
        _, g_k = get_grad(u_k)
        v_k = u_k.clone()
        a_k = torch.ones(B, 1, device=device)
        with torch.no_grad():
            v_k_1 = clamp_b(v_k - self.lr * g_k)
            v_k_1[:, ctx["fixed_fl"]] = u_k[:, ctx["fixed_fl"]]
        _, g_k_1 = get_grad(v_k_1)

        with torch.no_grad():
            c_init = clamp_b(u_k)
            init_of = _overflow_batch(c_init, N, ctx["hw"], ctx["hh"],
                                       ctx["bin_x_lo"], ctx["bin_x_hi"],
                                       ctx["bin_y_lo"], ctx["bin_y_hi"],
                                       ctx["cell_area"], ctx["tgt_dens"],
                                       ctx["areas"])
            init_hpwl = _hpwl_batch(c_init, N, ctx["pin_mac"], ctx["pin_net"],
                                     ctx["fix_xy"], ctx["fix_net"],
                                     ctx["num_nets"], ctx["nw"], ctx["pin_offset"])
        ref_hpwl  = float(init_hpwl.mean().clamp(min=1.0))
        best_u    = u_k.clone()
        best_of_b = init_of.clone()
        best_of_floor_b = init_of.clone()
        prev_hpwl = init_hpwl.clone()

        best_select_mode = os.environ.get("KWISATZ_BEST_SELECT", "overflow").strip().lower().replace("-", "_")
        if best_select_mode not in {"overflow", "pdn_channel", "downstream_combo", "rule_dominance"}:
            best_select_mode = "overflow"
        best_select_overflow_weight = max(0.0, _env_float("KWISATZ_BEST_SELECT_OVERFLOW_WEIGHT", 1.0))
        best_select_pdn_weight = max(0.0, _env_float("KWISATZ_BEST_SELECT_PDN_WEIGHT", 0.05))
        best_select_hpwl_weight = max(0.0, _env_float("KWISATZ_BEST_SELECT_HPWL_WEIGHT", 0.0))
        best_select_overflow_abs = max(0.0, _env_float("KWISATZ_BEST_SELECT_OVERFLOW_RELAX_ABS", 0.010))
        best_select_overflow_rel = max(0.0, _env_float("KWISATZ_BEST_SELECT_OVERFLOW_RELAX_REL", 0.050))
        best_select_component_slack = max(0.0, _env_float("KWISATZ_BEST_SELECT_COMPONENT_SLACK", 0.0))
        best_select_h_component_weight = max(0.0, _env_float("KWISATZ_BEST_SELECT_H_COMPONENT_WEIGHT", 1.0))
        best_select_v_component_weight = max(0.0, _env_float("KWISATZ_BEST_SELECT_V_COMPONENT_WEIGHT", 1.0))
        best_select_rule_min_gain = max(0.0, _env_float("KWISATZ_BEST_SELECT_RULE_DOMINANCE_MIN_GAIN", 0.02))
        best_select_rule_lex_accept = _env_bool("KWISATZ_BEST_SELECT_RULE_LEXICOGRAPHIC_ACCEPT", False)
        best_select_rule_lex_score_slack = max(
            0.0,
            _env_float("KWISATZ_BEST_SELECT_RULE_LEXICOGRAPHIC_SCORE_SLACK", 0.0),
        )
        best_select_rule_weights = _rule_component_weight_tensor(
            device,
            init_of.dtype,
            "KWISATZ_BEST_SELECT_RULE",
        )
        best_select_rule_agg = _rule_excess_agg("KWISATZ_BEST_SELECT_RULE")
        step_guard_enabled = _env_bool("KWISATZ_RULE_COMPONENT_STEP_GUARD", False)
        step_guard_mode = os.environ.get("KWISATZ_RULE_COMPONENT_STEP_GUARD_MODE", "no_worsen")
        step_guard_slack = max(0.0, _env_float("KWISATZ_RULE_COMPONENT_STEP_GUARD_SLACK", 0.0))
        step_guard_min_gain = max(0.0, _env_float("KWISATZ_RULE_COMPONENT_STEP_GUARD_MIN_GAIN", 0.0))
        step_guard_agg = _rule_excess_agg("KWISATZ_RULE_COMPONENT_STEP_GUARD")
        step_guard_backtracks = max(0, _env_int("KWISATZ_RULE_COMPONENT_STEP_GUARD_BACKTRACKS", 0))
        step_guard_backtrack_factor = min(
            0.95,
            max(0.05, _env_float("KWISATZ_RULE_COMPONENT_STEP_GUARD_BACKTRACK_FACTOR", 0.5)),
        )
        step_guard_weights = _rule_component_weight_tensor(
            device,
            init_of.dtype,
            "KWISATZ_RULE_COMPONENT_STEP_GUARD",
        )
        step_guard_hold_weight = max(0.0, _env_float("KWISATZ_RULE_COMPONENT_STEP_GUARD_HOLD_WEIGHT", 0.0))
        step_guard_output_soft_weight = max(
            0.0,
            _env_float("KWISATZ_RULE_COMPONENT_STEP_GUARD_OUTPUT_SOFT_WEIGHT", 0.0),
        )
        step_guard_output_hard_weight = max(
            0.0,
            _env_float("KWISATZ_RULE_COMPONENT_STEP_GUARD_OUTPUT_HARD_WEIGHT", 0.0),
        )
        step_guard_output_scale = max(
            1.0,
            _env_float("KWISATZ_RULE_COMPONENT_STEP_GUARD_OUTPUT_SCALE", output_path_scale),
        )
        step_guard_extra_weights = []
        if step_guard_hold_weight > 0.0:
            step_guard_extra_weights.append(float(step_guard_hold_weight))
        if step_guard_output_soft_weight > 0.0 or step_guard_output_hard_weight > 0.0:
            step_guard_extra_weights.append(1.0)
        step_guard_full_weights = step_guard_weights
        if step_guard_extra_weights:
            step_guard_full_weights = torch.cat(
                [
                    step_guard_weights,
                    torch.tensor(step_guard_extra_weights, device=device, dtype=init_of.dtype),
                ],
                dim=0,
            )
        opposing_project_enabled = _env_bool("KWISATZ_OPPOSING_H_PROJECT", False)
        opposing_project_start_iter = max(0, _env_int("KWISATZ_OPPOSING_H_PROJECT_START_ITER", 0))
        opposing_project_stride = max(1, _env_int("KWISATZ_OPPOSING_H_PROJECT_STRIDE", 8))
        opposing_project_accept_mode = os.environ.get(
            "KWISATZ_OPPOSING_H_PROJECT_ACCEPT_MODE",
            "no_worsen",
        )
        opposing_project_slack = max(0.0, _env_float("KWISATZ_OPPOSING_H_PROJECT_SLACK", 0.0))
        opposing_project_min_gain = max(0.0, _env_float("KWISATZ_OPPOSING_H_PROJECT_MIN_GAIN", 0.01))
        opposing_project_archive_enabled = _env_bool("KWISATZ_OPPOSING_H_PROJECT_ARCHIVE", False)
        opposing_project_archive_max = max(0, _env_int("KWISATZ_OPPOSING_H_PROJECT_ARCHIVE_MAX", 4))
        opposing_project_archive_count = 0
        opposing_project_require_material = _env_bool("KWISATZ_OPPOSING_H_PROJECT_REQUIRE_MATERIAL_MOVE", False)
        opposing_project_material_move_um = max(
            0.0,
            _env_float("KWISATZ_OPPOSING_H_PROJECT_MATERIAL_MOVE_UM", 1.0),
        )
        opposing_project_stats = None
        if opposing_project_enabled:
            stats_key = str(phase_label or "global")
            opposing_project_stats = self._opposing_project_stats.setdefault(
                stats_key,
                {
                    "attempt_iters": 0,
                    "raw_accept_rows": 0,
                    "material_rows": 0,
                    "zero_move_accept_rows": 0,
                    "accepted_rows": 0,
                    "archived_rows": 0,
                    "max_move_um": 0.0,
                    "require_material_move": bool(opposing_project_require_material),
                    "material_move_um": float(opposing_project_material_move_um),
                    "source": os.environ.get("KWISATZ_OPPOSING_H_PROJECT_SOURCE", "postpush").strip(),
                    "mode": os.environ.get("KWISATZ_OPPOSING_H_PROJECT_MODE", "x_spread").strip(),
                    "targets": os.environ.get("KWISATZ_OPPOSING_H_PROJECT_TARGETS", "configured").strip(),
                },
            )
        opposing_project_weights = _rule_component_weight_tensor(
            device,
            init_of.dtype,
            "KWISATZ_OPPOSING_H_PROJECT_RULE",
        )
        opposing_project_agg = _rule_excess_agg("KWISATZ_OPPOSING_H_PROJECT_RULE")
        opposing_project_hold_weight = max(
            0.0,
            _env_float("KWISATZ_OPPOSING_H_PROJECT_HOLD_WEIGHT", 0.0),
        )
        opposing_project_output_soft_weight = max(
            0.0,
            _env_float("KWISATZ_OPPOSING_H_PROJECT_OUTPUT_SOFT_WEIGHT", 0.0),
        )
        opposing_project_output_hard_weight = max(
            0.0,
            _env_float("KWISATZ_OPPOSING_H_PROJECT_OUTPUT_HARD_WEIGHT", 0.0),
        )
        opposing_project_output_scale = max(
            1.0,
            _env_float("KWISATZ_OPPOSING_H_PROJECT_OUTPUT_SCALE", output_path_scale),
        )
        opposing_project_extra_weights = []
        if opposing_project_hold_weight > 0.0:
            opposing_project_extra_weights.append(float(opposing_project_hold_weight))
        if opposing_project_output_soft_weight > 0.0 or opposing_project_output_hard_weight > 0.0:
            opposing_project_extra_weights.append(1.0)
        opposing_project_full_weights = opposing_project_weights
        if opposing_project_extra_weights:
            opposing_project_full_weights = torch.cat(
                [
                    opposing_project_weights,
                    torch.tensor(opposing_project_extra_weights, device=device, dtype=init_of.dtype),
                ],
                dim=0,
            )

        def step_guard_component_vector(candidate: torch.Tensor) -> torch.Tensor:
            clamped = clamp_b(candidate)
            components = [
                compute_pdn_rule_component_vectors(
                    clamped, N, ctx["n_hard"], ctx["hw"], ctx["hh"], cw, ch,
                )
            ]
            if step_guard_hold_weight > 0.0:
                components.append(
                    1.0
                    + compute_smooth_hold_risk_margin_penalty(
                        clamped, N, ctx["n_hard"], ctx["hw"], ctx["hh"], cw, ch,
                    ).unsqueeze(1)
                )
            if step_guard_output_soft_weight > 0.0 or step_guard_output_hard_weight > 0.0:
                components.append(
                    1.0
                    + compute_output_path_penalty(
                        clamped,
                        N,
                        ctx["output_path_terms"],
                        soft_weight=step_guard_output_soft_weight,
                        hard_weight=step_guard_output_hard_weight,
                        scale=step_guard_output_scale,
                    ).unsqueeze(1)
                )
            if len(components) == 1:
                return components[0]
            return torch.cat(components, dim=1)

        def opposing_project_component_vector(candidate: torch.Tensor) -> torch.Tensor:
            clamped = clamp_b(candidate)
            components = [
                compute_pdn_rule_component_vectors(
                    clamped, N, ctx["n_hard"], ctx["hw"], ctx["hh"], cw, ch,
                )
            ]
            if opposing_project_hold_weight > 0.0:
                components.append(
                    1.0
                    + compute_smooth_hold_risk_margin_penalty(
                        clamped, N, ctx["n_hard"], ctx["hw"], ctx["hh"], cw, ch,
                    ).unsqueeze(1)
                )
            if opposing_project_output_soft_weight > 0.0 or opposing_project_output_hard_weight > 0.0:
                components.append(
                    1.0
                    + compute_output_path_penalty(
                        clamped,
                        N,
                        ctx["output_path_terms"],
                        soft_weight=opposing_project_output_soft_weight,
                        hard_weight=opposing_project_output_hard_weight,
                        scale=opposing_project_output_scale,
                    ).unsqueeze(1)
                )
            if len(components) == 1:
                return components[0]
            return torch.cat(components, dim=1)
        best_score_b = best_select_overflow_weight * init_of
        best_components_b = None
        best_rule_components_b = None
        best_rule_dirty_b = None
        if best_select_mode == "pdn_channel":
            init_channel_score = compute_pdn_channel_scores(
                c_init, N, ctx["n_hard"], ctx["hw"], ctx["hh"], cw, ch,
            )
            best_score_b = (
                best_score_b
                + best_select_pdn_weight * init_channel_score
                + best_select_hpwl_weight * (init_hpwl / max(ref_hpwl, 1.0))
            )
        elif best_select_mode == "downstream_combo":
            best_components_b = compute_pdn_downstream_component_scores(
                c_init, N, ctx["n_hard"], ctx["hw"], ctx["hh"], cw, ch,
            )
            component_excess = torch.stack(
                [
                    best_select_h_component_weight * (best_components_b[:, 0] - 1.0).clamp(min=0.0),
                    best_select_v_component_weight * (best_components_b[:, 1] - 1.0).clamp(min=0.0),
                ],
                dim=1,
            ).sum(dim=1)
            best_score_b = (
                best_score_b
                + best_select_pdn_weight * component_excess
                + best_select_hpwl_weight * (init_hpwl / max(ref_hpwl, 1.0))
            )
        elif best_select_mode == "rule_dominance":
            best_rule_components_b = compute_pdn_rule_component_vectors(
                c_init, N, ctx["n_hard"], ctx["hw"], ctx["hh"], cw, ch,
            )
            best_rule_dirty_b = _weighted_rule_excess(
                best_rule_components_b,
                best_select_rule_weights,
                best_select_rule_agg,
            )
            best_score_b = (
                best_score_b
                + best_select_pdn_weight * best_rule_dirty_b
                + best_select_hpwl_weight * (init_hpwl / max(ref_hpwl, 1.0))
            )

        if self.verbose:
            print(f"  [{phase_label}]  init  hpwl={init_hpwl.mean():.0f}  "
                  f"of={init_of.mean():.4f}  lam={lam0:.2e}  budget={budget_sec:.0f}s")

        t0 = time.time()
        t_end = t0 + budget_sec
        fixed_iters_raw = os.environ.get("KWISATZ_FIXED_ITERS", "").strip()
        fixed_iters = int(fixed_iters_raw) if fixed_iters_raw else 0
        if fixed_iters_override is not None:
            fixed_iters = max(0, int(fixed_iters_override))
        of_window: deque = deque()
        it = 0
        route_force_active = False
        route_force_start_iter = -1
        pdn_force_enabled = _env_bool("KWISATZ_PDN_CHANNEL_FORCE", False)
        pdn_force_weight = max(0.0, float(os.environ.get("KWISATZ_PDN_CHANNEL_FORCE_WEIGHT", "0.05")))
        opposing_h_force_enabled = _env_bool("KWISATZ_OPPOSING_H_FORCE", False)
        opposing_h_force_weight = max(0.0, _env_float("KWISATZ_OPPOSING_H_FORCE_WEIGHT", 0.05))
        rule_force_enabled = _env_bool("KWISATZ_RULE_COMPONENT_FORCE", False)
        rule_force_weight = max(0.0, _env_float("KWISATZ_RULE_COMPONENT_FORCE_WEIGHT", 0.05))
        archive_enabled = _env_bool("KWISATZ_TRAJECTORY_ARCHIVE", False)
        archive_stride = max(0, _env_int("KWISATZ_TRAJECTORY_ARCHIVE_STRIDE", 0))
        archive_iters = _env_int_set("KWISATZ_TRAJECTORY_ARCHIVE_ITERS")
        archive_max = max(0, _env_int("KWISATZ_TRAJECTORY_ARCHIVE_MAX_SNAPSHOTS", 8))
        archive_source = os.environ.get("KWISATZ_TRAJECTORY_ARCHIVE_SOURCE", "best").strip().lower()
        if archive_source not in {"best", "current"}:
            archive_source = "best"
        archive_seen: set[int] = set()
        pareto_enabled = _env_bool("KWISATZ_PARETO_ARCHIVE", False)
        pareto_allowed_targets = {"h", "v", "combo", "balanced", "dominance"}
        pareto_targets = [
            token.strip().lower()
            for token in os.environ.get("KWISATZ_PARETO_ARCHIVE_TARGETS", "h,v,combo").split(",")
            if token.strip().lower() in pareto_allowed_targets
        ]
        pareto_max = max(0, _env_int("KWISATZ_PARETO_ARCHIVE_MAX_SNAPSHOTS", 3))
        pareto_overflow_weight = max(0.0, _env_float("KWISATZ_PARETO_ARCHIVE_OVERFLOW_WEIGHT", 0.10))
        pareto_pdn_weight = max(0.0, _env_float("KWISATZ_PARETO_ARCHIVE_PDN_WEIGHT", 1.0))
        pareto_overflow_abs = max(0.0, _env_float("KWISATZ_PARETO_ARCHIVE_OVERFLOW_RELAX_ABS", 0.030))
        pareto_overflow_rel = max(0.0, _env_float("KWISATZ_PARETO_ARCHIVE_OVERFLOW_RELAX_REL", 0.150))
        pareto_h_component_weight = max(0.0, _env_float("KWISATZ_PARETO_ARCHIVE_H_COMPONENT_WEIGHT", 1.0))
        pareto_v_component_weight = max(0.0, _env_float("KWISATZ_PARETO_ARCHIVE_V_COMPONENT_WEIGHT", 1.0))
        pareto_dominance_slack = max(0.0, _env_float("KWISATZ_PARETO_ARCHIVE_DOMINANCE_SLACK", 0.0))
        pareto_dominance_min_gain = max(0.0, _env_float("KWISATZ_PARETO_ARCHIVE_DOMINANCE_MIN_GAIN", 0.02))
        pareto_rule_weights = _rule_component_weight_tensor(
            device,
            init_of.dtype,
            "KWISATZ_PARETO_ARCHIVE_RULE",
        )
        pareto_rule_agg = _rule_excess_agg("KWISATZ_PARETO_ARCHIVE_RULE")
        pareto_enabled = pareto_enabled and pareto_max > 0 and bool(pareto_targets)
        pareto_of_floor_b = init_of.clone()
        pareto_u: dict[str, torch.Tensor] = {}
        pareto_score: dict[str, torch.Tensor] = {}
        pareto_rule_components: dict[str, torch.Tensor] = {}
        if pareto_enabled:
            init_components = compute_pdn_downstream_component_scores(
                c_init, N, ctx["n_hard"], ctx["hw"], ctx["hh"], cw, ch,
            )
            init_rule_components = compute_pdn_rule_component_vectors(
                c_init, N, ctx["n_hard"], ctx["hw"], ctx["hh"], cw, ch,
            )
            init_component_excess = torch.stack(
                [
                    pareto_h_component_weight * (init_components[:, 0] - 1.0).clamp(min=0.0),
                    pareto_v_component_weight * (init_components[:, 1] - 1.0).clamp(min=0.0),
                ],
                dim=1,
            ).sum(dim=1)
            init_rule_excess = _weighted_rule_excess(
                init_rule_components,
                pareto_rule_weights,
                pareto_rule_agg,
            )
            init_scores = {
                "h": pareto_overflow_weight * init_of + pareto_pdn_weight * init_components[:, 0],
                "v": pareto_overflow_weight * init_of + pareto_pdn_weight * init_components[:, 1],
                "combo": pareto_overflow_weight * init_of + pareto_pdn_weight * init_component_excess,
                "balanced": (
                    pareto_overflow_weight * init_of
                    + pareto_pdn_weight
                    * (
                        pareto_h_component_weight * init_components[:, 0]
                        + pareto_v_component_weight * init_components[:, 1]
                    )
                ),
                "dominance": pareto_overflow_weight * init_of + pareto_pdn_weight * init_rule_excess,
            }
            for target in pareto_targets:
                pareto_u[target] = u_k.clone()
                pareto_score[target] = init_scores[target].clone()
                if target == "dominance":
                    pareto_rule_components[target] = init_rule_components.clone()

        def maybe_archive(iter_id: int) -> None:
            if not archive_enabled or archive_max <= 0:
                return
            if len(self._trajectory_archive) >= archive_max or iter_id in archive_seen:
                return
            if iter_id not in archive_iters and not (archive_stride > 0 and iter_id % archive_stride == 0):
                return
            source = best_u if archive_source == "best" else u_k
            self._trajectory_archive.append(
                {
                    "iter": int(iter_id),
                    "source": archive_source,
                    "u": source.detach().cpu().clone(),
                }
            )
            archive_seen.add(iter_id)

        while it < fixed_iters if fixed_iters > 0 else time.time() < t_end:
            with torch.no_grad():
                u_prev = u_k.clone() if step_guard_enabled else None
                s_k = v_k - v_k_1
                y_k = g_k - g_k_1
                sy  = (s_k * y_k).sum(1, keepdim=True)
                ss  = (s_k * s_k).sum(1, keepdim=True)
                yy  = (y_k * y_k).sum(1, keepdim=True)
                step = torch.where(sy > 1e-12, sy / yy.clamp(1e-12),
                                    ss.sqrt() / yy.sqrt().clamp(1e-12))
                step = step.clamp(self.lr * 1e-6, self.lr * 1e4)
                a_kp1 = (1.0 + (4.0 * a_k ** 2 + 1.0).sqrt()) / 2.0
                coef = (a_k - 1.0) / a_kp1
                a_k = a_kp1
                u_kp1 = clamp_b(v_k - step * g_k)
                u_kp1[:, ctx["fixed_fl"]] = u_k[:, ctx["fixed_fl"]]
                u_kp1 = project_h_stagger_anchor(u_kp1)
                u_kp1[:, ctx["fixed_fl"]] = u_k[:, ctx["fixed_fl"]]
                v_kp1 = clamp_b(u_kp1 + coef * (u_kp1 - u_k))
                v_kp1[:, ctx["fixed_fl"]] = u_k[:, ctx["fixed_fl"]]
                v_kp1 = project_h_stagger_anchor(v_kp1)
                v_kp1[:, ctx["fixed_fl"]] = u_k[:, ctx["fixed_fl"]]
                if step_guard_enabled and u_prev is not None:
                    prev_components = step_guard_component_vector(u_prev)

                    def step_accept(candidate: torch.Tensor) -> torch.Tensor:
                        next_components = step_guard_component_vector(candidate)
                        return _rule_component_step_accept(
                            prev_components,
                            next_components,
                            step_guard_full_weights,
                            mode=step_guard_mode,
                            slack=step_guard_slack,
                            min_gain=step_guard_min_gain,
                            agg=step_guard_agg,
                        )

                    accepted = step_accept(u_kp1)
                    reset_momentum = torch.zeros(B, device=device, dtype=torch.bool)
                    if step_guard_backtracks > 0 and not bool(accepted.all()):
                        step_delta = u_kp1 - u_prev
                        pending = ~accepted
                        for backtrack_idx in range(step_guard_backtracks):
                            scale = step_guard_backtrack_factor ** float(backtrack_idx + 1)
                            trial = clamp_b(u_prev + scale * step_delta)
                            trial[:, ctx["fixed_fl"]] = u_prev[:, ctx["fixed_fl"]]
                            trial_accept = step_accept(trial) & pending
                            if bool(trial_accept.any()):
                                u_kp1[trial_accept] = trial[trial_accept]
                                accepted[trial_accept] = True
                                reset_momentum[trial_accept] = True
                                pending = ~accepted
                            if not bool(pending.any()):
                                break
                    rejected = ~accepted
                    if bool(rejected.any()):
                        u_kp1[rejected] = u_prev[rejected]
                        reset_momentum[rejected] = True
                    if bool(reset_momentum.any()):
                        v_kp1[reset_momentum] = u_kp1[reset_momentum]
                if (
                    opposing_project_enabled
                    and it >= opposing_project_start_iter
                    and ((it - opposing_project_start_iter) % opposing_project_stride == 0)
                ):
                    project_prev = u_kp1.clone()
                    project_trial = clamp_b(
                        project_pdn_opposing_h_topology(
                            project_prev,
                            N,
                            ctx["n_hard"],
                            ctx["hw"],
                            ctx["hh"],
                            ctx["fixed_fl"],
                            ctx["lo_x"],
                            ctx["hi_x"],
                            ctx["lo_y"],
                            ctx["hi_y"],
                            cw,
                            ch,
                            ctx["output_path_terms"],
                        )
                    )
                    project_detail = dict(_LAST_OPPOSING_H_PROJECT_DETAIL)
                    project_trial[:, ctx["fixed_fl"]] = project_prev[:, ctx["fixed_fl"]]
                    project_trial = project_h_stagger_anchor(project_trial)
                    project_trial[:, ctx["fixed_fl"]] = project_prev[:, ctx["fixed_fl"]]
                    prev_project_components = opposing_project_component_vector(project_prev)
                    next_project_components = opposing_project_component_vector(project_trial)
                    project_accept = _rule_component_step_accept(
                        prev_project_components,
                        next_project_components,
                        opposing_project_full_weights,
                        mode=opposing_project_accept_mode,
                        slack=opposing_project_slack,
                        min_gain=opposing_project_min_gain,
                        agg=opposing_project_agg,
                    )
                    raw_project_accept = project_accept.clone()
                    hard_dx = (
                        project_trial[:, : ctx["n_hard"]]
                        - project_prev[:, : ctx["n_hard"]]
                    ).abs()
                    hard_dy = (
                        project_trial[:, N : N + ctx["n_hard"]]
                        - project_prev[:, N : N + ctx["n_hard"]]
                    ).abs()
                    hard_move = torch.maximum(hard_dx, hard_dy).amax(dim=1)
                    material_project = hard_move >= opposing_project_material_move_um
                    if opposing_project_require_material:
                        project_accept = project_accept & material_project
                    if opposing_project_stats is not None:
                        opposing_project_stats["attempt_iters"] += 1
                        for key in (
                            "pair_pressure_rows",
                            "pair_pressure_entries",
                            "clustered_pair_entries",
                            "active_rows",
                            "selected_macro_total",
                            "xbreak_pair_rows",
                            "xbreak_rows_with_pairs",
                            "xbreak_scan_trials",
                            "xbreak_scan_zero_move_trials",
                            "xbreak_scan_nonzero_trials",
                            "xbreak_scan_accept_trials",
                            "xbreak_scan_score_improve_trials",
                            "xbreak_rows_with_best_improve",
                            "project_output_changed_rows",
                        ):
                            opposing_project_stats[key] = int(opposing_project_stats.get(key, 0)) + int(
                                project_detail.get(key, 0) or 0
                            )
                        detail_reason = str(project_detail.get("early_exit_reason", ""))
                        if detail_reason:
                            reason_key = f"early_{detail_reason}_count"
                            opposing_project_stats[reason_key] = int(
                                opposing_project_stats.get(reason_key, 0)
                            ) + 1
                            opposing_project_stats["last_early_exit_reason"] = detail_reason
                        opposing_project_stats["project_output_max_move_um"] = max(
                            float(opposing_project_stats.get("project_output_max_move_um", 0.0)),
                            float(project_detail.get("project_output_max_move_um", 0.0) or 0.0),
                        )
                        opposing_project_stats["raw_accept_rows"] += int(raw_project_accept.sum().item())
                        opposing_project_stats["material_rows"] += int(material_project.sum().item())
                        opposing_project_stats["zero_move_accept_rows"] += int(
                            (raw_project_accept & ~material_project).sum().item()
                        )
                        opposing_project_stats["accepted_rows"] += int(project_accept.sum().item())
                        opposing_project_stats["max_move_um"] = max(
                            float(opposing_project_stats.get("max_move_um", 0.0)),
                            float(hard_move.max().item()) if hard_move.numel() else 0.0,
                        )
                    if bool(project_accept.any()):
                        u_kp1[project_accept] = project_trial[project_accept]
                        v_kp1[project_accept] = project_trial[project_accept]
                        if (
                            opposing_project_archive_enabled
                            and opposing_project_archive_count < opposing_project_archive_max
                        ):
                            archive_rows = project_trial[project_accept].detach().cpu().clone()
                            if archive_rows.ndim == 2 and archive_rows.shape[0] > 0:
                                project_source = "opposing_h_project"
                                if os.environ.get("KWISATZ_OPPOSING_H_PROJECT_CLUSTERED", "").strip().lower() in {"1", "true", "yes", "y", "on"}:
                                    project_source += "_clustered"
                                project_source += f"_{os.environ.get('KWISATZ_OPPOSING_H_PROJECT_MODE', 'x_spread').strip().lower().replace('-', '_')}"
                                self._trajectory_archive.append(
                                    {
                                        "iter": int(it),
                                        "source": project_source,
                                        "u": archive_rows,
                                    }
                                )
                                opposing_project_archive_count += 1
                                if opposing_project_stats is not None:
                                    opposing_project_stats["archived_rows"] += int(archive_rows.shape[0])
                v_k_1.copy_(v_k); g_k_1 = g_k
                u_k.copy_(u_kp1); v_k.copy_(v_kp1)

            route_force_v = None
            route_ratio = 0.0
            if ENABLE_ROUTE_FORCE and route_force_active:
                with torch.no_grad():
                    c_v = clamp_b(v_k)
                    route_force_v = compute_route_forces(
                        c_v, N, ctx["n_hard"], ctx["hw"], ctx["hh"],
                        ctx["pair_src"], ctx["pair_snk"],
                        ctx["pair_src_off"], ctx["pair_snk_off"], ctx["pair_w"],
                        ctx["port_xy_dev"],
                        ctx["bin_x_lo"], ctx["bin_x_hi"],
                        ctx["bin_y_lo"], ctx["bin_y_hi"],
                        ctx["gr"], ctx["gc"], ctx["bw"], ctx["bh"],
                        fixed_fl=ctx["fixed_fl"],
                        hrouting_alloc=ctx["hrouting_alloc"],
                        vrouting_alloc=ctx["vrouting_alloc"],
                    )
                ramp_iter = it - route_force_start_iter
                ramp_factor = min(ramp_iter / max(ROUTE_FORCE_RAMP_ITERS, 1), 1.0)
                route_ratio = CONGEST_WEIGHT * ramp_factor
            if pdn_force_enabled and pdn_force_weight > 0.0:
                with torch.no_grad():
                    c_v = clamp_b(v_k)
                    pdn_force_v = compute_pdn_channel_forces(
                        c_v, N, ctx["n_hard"], ctx["hw"], ctx["hh"],
                        ctx["fixed_fl"], cw, ch,
                    )
                route_force_v = pdn_force_v if route_force_v is None else route_force_v + pdn_force_v
                route_ratio += pdn_force_weight
            if opposing_h_force_enabled and opposing_h_force_weight > 0.0:
                with torch.no_grad():
                    c_v = clamp_b(v_k)
                    opposing_h_force_v = compute_pdn_opposing_h_forces(
                        c_v, N, ctx["n_hard"], ctx["hw"], ctx["hh"],
                        ctx["fixed_fl"], cw,
                    )
                route_force_v = (
                    opposing_h_force_v
                    if route_force_v is None
                    else route_force_v + opposing_h_force_v
                )
                route_ratio += opposing_h_force_weight
            if rule_force_enabled and rule_force_weight > 0.0:
                with torch.no_grad():
                    c_v = clamp_b(v_k)
                    rule_force_v = compute_pdn_rule_component_forces(
                        c_v, N, ctx["n_hard"], ctx["hw"], ctx["hh"],
                        ctx["fixed_fl"], cw, ch,
                    )
                route_force_v = rule_force_v if route_force_v is None else route_force_v + rule_force_v
                route_ratio += rule_force_weight

            obj_val, g_k = get_grad(v_k, route_force=route_force_v,
                                     route_target_ratio=route_ratio)

            with torch.no_grad():
                c = clamp_b(u_k)
                of = _overflow_batch(c, N, ctx["hw"], ctx["hh"],
                                      ctx["bin_x_lo"], ctx["bin_x_hi"],
                                      ctx["bin_y_lo"], ctx["bin_y_hi"],
                                      ctx["cell_area"], ctx["tgt_dens"],
                                      ctx["areas"])
                hpwl = _hpwl_batch(c, N, ctx["pin_mac"], ctx["pin_net"],
                                    ctx["fix_xy"], ctx["fix_net"],
                                    ctx["num_nets"], ctx["nw"], ctx["pin_offset"])
                if pareto_enabled:
                    pareto_of_floor_b = torch.minimum(pareto_of_floor_b, of)
                    pareto_components = compute_pdn_downstream_component_scores(
                        c, N, ctx["n_hard"], ctx["hw"], ctx["hh"], cw, ch,
                    )
                    pareto_rule_now = None
                    if "dominance" in pareto_targets:
                        pareto_rule_now = compute_pdn_rule_component_vectors(
                            c, N, ctx["n_hard"], ctx["hw"], ctx["hh"], cw, ch,
                        )
                    pareto_component_excess = torch.stack(
                        [
                            pareto_h_component_weight * (pareto_components[:, 0] - 1.0).clamp(min=0.0),
                            pareto_v_component_weight * (pareto_components[:, 1] - 1.0).clamp(min=0.0),
                        ],
                        dim=1,
                    ).sum(dim=1)
                    if pareto_rule_now is not None:
                        pareto_rule_excess = _weighted_rule_excess(
                            pareto_rule_now,
                            pareto_rule_weights,
                            pareto_rule_agg,
                        )
                    else:
                        pareto_rule_excess = torch.zeros_like(of)
                    pareto_overflow_limit = torch.minimum(
                        pareto_of_floor_b + pareto_overflow_abs,
                        pareto_of_floor_b * (1.0 + pareto_overflow_rel),
                    )
                    pareto_scores_now = {
                        "h": pareto_overflow_weight * of + pareto_pdn_weight * pareto_components[:, 0],
                        "v": pareto_overflow_weight * of + pareto_pdn_weight * pareto_components[:, 1],
                        "combo": pareto_overflow_weight * of + pareto_pdn_weight * pareto_component_excess,
                        "balanced": (
                            pareto_overflow_weight * of
                            + pareto_pdn_weight
                            * (
                                pareto_h_component_weight * pareto_components[:, 0]
                                + pareto_v_component_weight * pareto_components[:, 1]
                            )
                        ),
                        "dominance": pareto_overflow_weight * of + pareto_pdn_weight * pareto_rule_excess,
                    }
                    for target in pareto_targets:
                        pareto_improved = (
                            (pareto_scores_now[target] < pareto_score[target])
                            & (of <= pareto_overflow_limit)
                        )
                        if target == "dominance" and pareto_rule_now is not None:
                            prev_rule = pareto_rule_components[target]
                            component_limit = torch.where(
                                prev_rule <= 1.0,
                                torch.ones_like(prev_rule) + pareto_dominance_slack,
                                prev_rule + pareto_dominance_slack,
                            )
                            no_component_regress = (pareto_rule_now <= component_limit).all(dim=1)
                            prev_dirty = _weighted_rule_excess(
                                prev_rule,
                                pareto_rule_weights,
                                pareto_rule_agg,
                            )
                            now_dirty = _weighted_rule_excess(
                                pareto_rule_now,
                                pareto_rule_weights,
                                pareto_rule_agg,
                            )
                            dirty_gain = (prev_dirty - now_dirty).clamp(min=0.0)
                            pareto_improved = (
                                pareto_improved
                                & no_component_regress
                                & (dirty_gain >= pareto_dominance_min_gain)
                            )
                        pareto_score[target] = torch.where(
                            pareto_improved,
                            pareto_scores_now[target],
                            pareto_score[target],
                        )
                        pareto_u[target][pareto_improved] = u_k[pareto_improved]
                        if target == "dominance" and pareto_rule_now is not None:
                            pareto_rule_components[target][pareto_improved] = pareto_rule_now[pareto_improved]

                if best_select_mode == "overflow":
                    improved = of < best_of_b
                    best_of_b = torch.where(improved, of, best_of_b)
                    best_score_b = torch.where(improved, of, best_score_b)
                elif best_select_mode == "pdn_channel":
                    best_of_floor_b = torch.minimum(best_of_floor_b, of)
                    channel_score = compute_pdn_channel_scores(
                        c, N, ctx["n_hard"], ctx["hw"], ctx["hh"], cw, ch,
                    )
                    select_score = (
                        best_select_overflow_weight * of
                        + best_select_pdn_weight * channel_score
                        + best_select_hpwl_weight * (hpwl / max(ref_hpwl, 1.0))
                    )
                    overflow_limit = torch.minimum(
                        best_of_floor_b + best_select_overflow_abs,
                        best_of_floor_b * (1.0 + best_select_overflow_rel),
                    )
                    improved = (select_score < best_score_b) & (of <= overflow_limit)
                    best_of_b = torch.where(improved, of, best_of_b)
                    best_score_b = torch.where(improved, select_score, best_score_b)
                elif best_select_mode == "downstream_combo":
                    best_of_floor_b = torch.minimum(best_of_floor_b, of)
                    components = compute_pdn_downstream_component_scores(
                        c, N, ctx["n_hard"], ctx["hw"], ctx["hh"], cw, ch,
                    )
                    component_excess = torch.stack(
                        [
                            best_select_h_component_weight * (components[:, 0] - 1.0).clamp(min=0.0),
                            best_select_v_component_weight * (components[:, 1] - 1.0).clamp(min=0.0),
                        ],
                        dim=1,
                    ).sum(dim=1)
                    select_score = (
                        best_select_overflow_weight * of
                        + best_select_pdn_weight * component_excess
                        + best_select_hpwl_weight * (hpwl / max(ref_hpwl, 1.0))
                    )
                    overflow_limit = torch.minimum(
                        best_of_floor_b + best_select_overflow_abs,
                        best_of_floor_b * (1.0 + best_select_overflow_rel),
                    )
                    component_limit = torch.where(
                        best_components_b <= 1.0,
                        torch.ones_like(best_components_b) + best_select_component_slack,
                        best_components_b + best_select_component_slack,
                    )
                    component_ok = (components <= component_limit).all(dim=1)
                    improved = (select_score < best_score_b) & (of <= overflow_limit) & component_ok
                    best_of_b = torch.where(improved, of, best_of_b)
                    best_score_b = torch.where(improved, select_score, best_score_b)
                    best_components_b[improved] = components[improved]
                else:
                    best_of_floor_b = torch.minimum(best_of_floor_b, of)
                    rule_components = compute_pdn_rule_component_vectors(
                        c, N, ctx["n_hard"], ctx["hw"], ctx["hh"], cw, ch,
                    )
                    rule_dirty = _weighted_rule_excess(
                        rule_components,
                        best_select_rule_weights,
                        best_select_rule_agg,
                    )
                    select_score = (
                        best_select_overflow_weight * of
                        + best_select_pdn_weight * rule_dirty
                        + best_select_hpwl_weight * (hpwl / max(ref_hpwl, 1.0))
                    )
                    overflow_limit = torch.minimum(
                        best_of_floor_b + best_select_overflow_abs,
                        best_of_floor_b * (1.0 + best_select_overflow_rel),
                    )
                    component_limit = torch.where(
                        best_rule_components_b <= 1.0,
                        torch.ones_like(best_rule_components_b) + best_select_component_slack,
                        best_rule_components_b + best_select_component_slack,
                    )
                    component_ok = (rule_components <= component_limit).all(dim=1)
                    dirty_gain = (best_rule_dirty_b - rule_dirty).clamp(min=0.0)
                    clean_best = best_rule_dirty_b <= 1.0e-12
                    improved = _rule_dominance_best_select_accept(
                        select_score,
                        best_score_b,
                        of,
                        overflow_limit,
                        component_ok,
                        dirty_gain,
                        clean_best,
                        min_gain=best_select_rule_min_gain,
                        lexicographic_accept=best_select_rule_lex_accept,
                        lexicographic_score_slack=best_select_rule_lex_score_slack,
                    )
                    best_of_b = torch.where(improved, of, best_of_b)
                    best_score_b = torch.where(improved, select_score, best_score_b)
                    best_rule_dirty_b = torch.where(improved, rule_dirty, best_rule_dirty_b)
                    best_rule_components_b[improved] = rule_components[improved]
                best_u[improved] = u_k[improved]
                of_window.append((time.time(), float(of.mean())))

                if (ENABLE_ROUTE_FORCE and not route_force_active
                        and float(of.mean()) < ROUTE_FORCE_OVERFLOW_THRESHOLD):
                    route_force_active = True
                    route_force_start_iter = it
                    if self.verbose:
                        print(f"  [{phase_label}]  route-force ON at iter={it}  "
                              f"of={float(of.mean()):.4f}  weight ramps over "
                              f"{ROUTE_FORCE_RAMP_ITERS} iters")

                coef_g = torch.pow(torch.tensor(10.0, device=device),
                                    (of - 0.1) * (20.0 / 9.0) - 1.0)
                _gamma = (base_g * coef_g).clamp(min=base_g * 0.001)

            if it % LAM_UPDATE_N == 0 and it > 0:
                _lam = _update_lam_batch(_lam, hpwl - prev_hpwl, it,
                                          ref_hpwl=ref_hpwl, upper_pcof=UPPER_PCOF)
                prev_hpwl = hpwl.clone()

            it += 1
            maybe_archive(it)

            ps = patience_sec if patience_sec is not None else self.PATIENCE_SEC
            in_route_force_grace = (
                route_force_active
                and (it - route_force_start_iter) <
                    (ROUTE_FORCE_RAMP_ITERS + ROUTE_FORCE_GRACE_ITERS)
            )
            if fixed_iters <= 0 and it > min_iters and not in_route_force_grace and len(of_window) >= 2:
                now = time.time()
                while len(of_window) > 2 and now - of_window[1][0] > ps:
                    of_window.popleft()
                if now - of_window[0][0] >= ps:
                    drop = of_window[0][1] - of_window[-1][1]
                    if abs(drop) < self.PATIENCE_DROP:
                        if self.verbose:
                            print(f"  [{phase_label}]  early-stop iter={it}  "
                                  f"|drop|={abs(drop):.4f} in {now-of_window[0][0]:.0f}s")
                        break

        if self.verbose:
            print(f"  [{phase_label}]  done iters={it}  t={time.time()-t0:.0f}s  "
                  f"best_of={float(best_of_b.min()):.4f}")
        if pareto_enabled:
            for target in pareto_targets[:pareto_max]:
                self._trajectory_archive.append(
                    {
                        "iter": int(it),
                        "source": f"pareto_{target}",
                        "u": pareto_u[target].detach().cpu().clone(),
                    }
                )
        return best_u

    def _postlegal_frontier_score_rows(
        self,
        ctx: dict,
        benchmark: Benchmark,
        all_pos_seeds,
        seed_legal_cpu,
        proxies_seeds,
    ) -> list[dict]:
        legal_indices = [
            idx
            for idx, (is_legal, proxy) in enumerate(zip(seed_legal_cpu, proxies_seeds))
            if bool(is_legal) and math.isfinite(float(proxy))
        ]
        if not legal_indices:
            return []

        device = ctx["device"]
        dtype = ctx["pos_init"].dtype
        N = ctx["N"]
        n_mac = ctx["n_mac"]
        flat_rows = []
        for idx in legal_indices:
            pos = all_pos_seeds[idx].detach().to(device=device, dtype=dtype)
            flat_rows.append(torch.cat([pos[:n_mac, 0], pos[:n_mac, 1]], dim=0))
        flat = torch.stack(flat_rows, dim=0)
        proxy_tensor = torch.tensor(
            [float(proxies_seeds[idx]) for idx in legal_indices],
            device=device,
            dtype=dtype,
        )
        best_proxy = float(proxy_tensor.min().item())
        proxy_order = torch.argsort(proxy_tensor)
        proxy_rank = torch.empty_like(proxy_order)
        proxy_rank[proxy_order] = torch.arange(proxy_order.numel(), device=device, dtype=proxy_order.dtype)

        rule_weights = _rule_component_weight_tensor(device, dtype, "KWISATZ_POSTLEGAL_FRONTIER_RULE")
        rule_agg = _rule_excess_agg("KWISATZ_POSTLEGAL_FRONTIER_RULE")
        rule_components = compute_pdn_rule_component_vectors(
            flat, N, ctx["n_hard"], ctx["hw"], ctx["hh"], ctx["cw"], ctx["ch"],
        )
        rule_dirty = _weighted_rule_excess(rule_components, rule_weights, rule_agg)
        hold_margin = compute_smooth_hold_risk_margin_penalty(
            flat, N, ctx["n_hard"], ctx["hw"], ctx["hh"], ctx["cw"], ctx["ch"],
        )
        output_soft_weight = max(
            0.0,
            _env_float("KWISATZ_POSTLEGAL_FRONTIER_OUTPUT_SOFT_WEIGHT", _env_float("KWISATZ_OUTPUT_SOFT_WEIGHT", 0.0)),
        )
        output_hard_weight = max(
            0.0,
            _env_float("KWISATZ_POSTLEGAL_FRONTIER_OUTPUT_HARD_WEIGHT", _env_float("KWISATZ_OUTPUT_HARD_WEIGHT", 0.0)),
        )
        output_scale = max(1.0, _env_float("KWISATZ_POSTLEGAL_FRONTIER_OUTPUT_SCALE", max(ctx["cw"], ctx["ch"])))
        output_penalty = compute_output_path_penalty(
            flat,
            N,
            ctx["output_path_terms"],
            soft_weight=output_soft_weight,
            hard_weight=output_hard_weight,
            scale=output_scale,
        )

        proxy_excess_weight = max(0.0, _env_float("KWISATZ_POSTLEGAL_FRONTIER_PROXY_EXCESS_WEIGHT", 1.50))
        rule_weight = max(0.0, _env_float("KWISATZ_POSTLEGAL_FRONTIER_RULE_WEIGHT", 0.05))
        hold_weight = max(
            0.0,
            _env_float("KWISATZ_POSTLEGAL_FRONTIER_HOLD_WEIGHT", _env_float("KWISATZ_HOLD_RISK_MARGIN_WEIGHT", 0.0)),
        )
        output_weight = max(0.0, _env_float("KWISATZ_POSTLEGAL_FRONTIER_OUTPUT_WEIGHT", 1.0))
        proxy_excess = (proxy_tensor - best_proxy).clamp(min=0.0)
        objective = (
            proxy_tensor
            + proxy_excess_weight * proxy_excess
            + rule_weight * rule_dirty
            + hold_weight * hold_margin
            + output_weight * output_penalty
        )

        proxy_relax_abs = max(0.0, _env_float("KWISATZ_POSTLEGAL_FRONTIER_PROXY_RELAX_ABS", 0.012))
        proxy_relax_rel = max(0.0, _env_float("KWISATZ_POSTLEGAL_FRONTIER_PROXY_RELAX_REL", 0.020))
        proxy_caps = []
        if proxy_relax_abs > 0.0:
            proxy_caps.append(best_proxy + proxy_relax_abs)
        if proxy_relax_rel > 0.0:
            proxy_caps.append(best_proxy * (1.0 + proxy_relax_rel))
        max_proxy = min(proxy_caps) if proxy_caps else best_proxy
        always_top_k = max(1, _env_int("KWISATZ_POSTLEGAL_FRONTIER_ALWAYS_INCLUDE_TOP_K", 1))
        proxy_eligible = (proxy_tensor <= max_proxy) | (proxy_rank < always_top_k)

        best_proxy_local = int(proxy_order[0].item())
        base_components = rule_components[best_proxy_local]
        base_dirty = rule_dirty[best_proxy_local]
        component_slack = max(0.0, _env_float("KWISATZ_POSTLEGAL_FRONTIER_COMPONENT_SLACK", 0.0))
        component_limit = torch.where(
            base_components <= 1.0,
            torch.ones_like(base_components) + component_slack,
            base_components + component_slack,
        )
        component_ok = (rule_components <= component_limit.unsqueeze(0)).all(dim=1)
        dirty_gain = (base_dirty - rule_dirty).clamp(min=0.0)
        min_gain = max(0.0, _env_float("KWISATZ_POSTLEGAL_FRONTIER_DIRTY_MIN_GAIN", 0.0))
        dominance_ok = component_ok & ((dirty_gain >= min_gain) | (rule_dirty <= base_dirty))
        if not _env_bool("KWISATZ_POSTLEGAL_FRONTIER_REQUIRE_DOMINANCE", True):
            dominance_ok = torch.ones_like(proxy_eligible, dtype=torch.bool)

        quality_tol = max(0.0, _env_float("KWISATZ_POSTLEGAL_FRONTIER_QUALITY_TOL", 1.0e-6))
        rule_dirty_max = max(0.0, _env_float("KWISATZ_POSTLEGAL_FRONTIER_RULE_DIRTY_MAX", 0.0))
        hold_margin_max = max(0.0, _env_float("KWISATZ_POSTLEGAL_FRONTIER_HOLD_MARGIN_MAX", math.inf))
        output_penalty_max = max(0.0, _env_float("KWISATZ_POSTLEGAL_FRONTIER_OUTPUT_PENALTY_MAX", math.inf))
        rule_clean = rule_dirty <= rule_dirty_max + quality_tol
        hold_clean = hold_margin <= hold_margin_max + quality_tol
        output_clean = output_penalty <= output_penalty_max + quality_tol
        quality_ok = rule_clean & hold_clean & output_clean
        selection_eligible = proxy_eligible & dominance_ok & quality_ok

        rows: list[dict] = []
        for local_idx, seed_idx in enumerate(legal_indices):
            rows.append(
                {
                    "seed_index": int(seed_idx),
                    "proxy": float(proxy_tensor[local_idx].item()),
                    "proxy_rank": int(proxy_rank[local_idx].item()) + 1,
                    "proxy_eligible": bool(proxy_eligible[local_idx].item()),
                    "objective": float(objective[local_idx].item()),
                    "rule_dirty": float(rule_dirty[local_idx].item()),
                    "hold_margin": float(hold_margin[local_idx].item()),
                    "output_penalty": float(output_penalty[local_idx].item()),
                    "dominance_ok": bool(dominance_ok[local_idx].item()),
                    "quality_ok": bool(quality_ok[local_idx].item()),
                    "rule_clean": bool(rule_clean[local_idx].item()),
                    "hold_clean": bool(hold_clean[local_idx].item()),
                    "output_clean": bool(output_clean[local_idx].item()),
                    "rule_dirty_max": float(rule_dirty_max),
                    "hold_margin_max": float(hold_margin_max),
                    "output_penalty_max": float(output_penalty_max),
                    "selection_eligible": bool(selection_eligible[local_idx].item()),
                    "dirty_gain": float(dirty_gain[local_idx].item()),
                    "components": [
                        float(value)
                        for value in rule_components[local_idx].detach().cpu().tolist()
                    ],
                }
            )
        rows.sort(
            key=lambda row: (
                0 if bool(row["selection_eligible"]) else 1,
                float(row["objective"]),
                float(row["rule_dirty"]),
                float(row["proxy"]),
                int(row["seed_index"]),
            )
        )
        return rows

    def _postlegal_frontier_restart_init(self, ctx: dict, benchmark: Benchmark) -> torch.Tensor | None:
        rows = list(getattr(self, "_postlegal_frontier_rows", []) or [])
        positions = getattr(self, "_postlegal_seed_positions", None)
        if not rows or positions is None:
            self._postlegal_frontier_restart_payload = {
                "enabled": True,
                "source_count": 0,
                "eligible_source_count": 0,
                "top_seed_indices": [],
                "top_objectives": [],
                "used_fallback": False,
                "reason": "missing_frontier_rows" if not rows else "missing_seed_positions",
            }
            return None
        allow_fallback = _env_bool("KWISATZ_POSTLEGAL_FRONTIER_ALLOW_RESTART_FALLBACK", False)
        eligible_rows = [row for row in rows if bool(row.get("selection_eligible"))]
        source_rows = eligible_rows if eligible_rows else (rows if allow_fallback else [])
        if not source_rows:
            self._postlegal_frontier_restart_payload = {
                "enabled": True,
                "source_count": 0,
                "eligible_source_count": int(len(eligible_rows)),
                "top_seed_indices": [],
                "top_objectives": [],
                "used_fallback": False,
                "reason": "no_selection_eligible_rows",
            }
            return None
        top_k = max(1, _env_int("KWISATZ_POSTLEGAL_FRONTIER_RESTART_TOP_K", 4))
        source_rows = source_rows[:top_k]
        N = ctx["N"]
        n_mac = ctx["n_mac"]
        B = ctx["B"]
        device = ctx["device"]
        dtype = ctx["pos_init"].dtype
        init = torch.empty(B, 2 * N, device=device, dtype=dtype)
        for b in range(B):
            seed_idx = int(source_rows[b % len(source_rows)]["seed_index"])
            pos = positions[seed_idx].detach().to(device=device, dtype=dtype)
            init[b] = torch.cat([pos[:n_mac, 0], pos[:n_mac, 1]], dim=0)
        self._postlegal_frontier_restart_payload = {
            "enabled": True,
            "source_count": int(len(source_rows)),
            "eligible_source_count": int(len(eligible_rows)),
            "top_seed_indices": [int(row["seed_index"]) for row in source_rows],
            "top_objectives": [float(row["objective"]) for row in source_rows],
            "used_fallback": bool(not eligible_rows),
        }
        return init

    def _legalize_and_rank(self, u_k: torch.Tensor, ctx: dict,
                            benchmark: Benchmark):

        from incremental_proxy import IncrementalProxy

        n_hard, n_mac, N = ctx["n_hard"], ctx["n_mac"], ctx["N"]
        B = ctx["B"]
        bx_all = u_k[:, :N][:, :n_hard]
        by_all = u_k[:, N:][:, :n_hard]
        hard_all = torch.stack([bx_all, by_all], dim=-1)

        legal_hard, seed_legal = _legalize_batch(
            hard_all, ctx["base_sizes"][:n_hard], ctx["cw"], ctx["ch"],
            ctx["fixed_nd"][:n_hard], verbose=self.verbose,
        )
        legal_hard_cpu = legal_hard.cpu()
        seed_legal_cpu = seed_legal.cpu().tolist()

        # One IPC pays the expensive CSR setup once; reset_to_positions
        # then recomputes the full proxy per seed in numba (~50ms vs ~3s
        # for the pure-Python compute_proxy_cost). Saves ~10 min per large
        # benchmark on the per-seed ranking loop.
        ipc = IncrementalProxy(benchmark.macro_positions, benchmark)

        all_pos_seeds = []
        proxies_seeds = [float("inf")] * B
        best_proxy = float("inf")
        best_seed = 0
        best_pos = None
        for sidx in range(B):
            full_pos = benchmark.macro_positions.clone()
            bx = u_k[sidx, :N].cpu()
            by = u_k[sidx, N:].cpu()
            full_pos[:n_mac] = torch.stack([bx[:n_mac], by[:n_mac]], dim=1)
            full_pos[:n_hard] = legal_hard_cpu[sidx]
            all_pos_seeds.append(full_pos.clone())
            if not seed_legal_cpu[sidx]:
                continue
            proxy = float(ipc.reset_to_positions(full_pos))
            proxies_seeds[sidx] = proxy
            if proxy < best_proxy:
                best_proxy = proxy
                best_seed = sidx
                best_pos = full_pos

        if best_pos is None:
            if self.verbose:
                print("  [legalize]  WARNING: no legal seeds; falling back to seed 0")
            best_seed = 0
            best_pos = all_pos_seeds[0]
            best_proxy = float(ipc.reset_to_positions(best_pos))
            proxies_seeds[0] = best_proxy

        self._postlegal_seed_positions = list(all_pos_seeds)
        self._postlegal_frontier_rows = self._postlegal_frontier_score_rows(
            ctx,
            benchmark,
            all_pos_seeds,
            seed_legal_cpu,
            proxies_seeds,
        )
        self._postlegal_frontier_payload = {
            "enabled": bool(_env_bool("KWISATZ_POSTLEGAL_FRONTIER_SELECT", False)),
            "row_count": int(len(self._postlegal_frontier_rows)),
            "selected": False,
        }
        if _env_bool("KWISATZ_POSTLEGAL_FRONTIER_SELECT", False) and self._postlegal_frontier_rows:
            selected_row = self._postlegal_frontier_rows[0]
            allow_fallback = _env_bool("KWISATZ_POSTLEGAL_FRONTIER_ALLOW_INELIGIBLE_FALLBACK", False)
            if bool(selected_row.get("selection_eligible")) or allow_fallback:
                best_seed = int(selected_row["seed_index"])
                best_pos = all_pos_seeds[best_seed]
                best_proxy = float(proxies_seeds[best_seed])
                self._postlegal_frontier_payload.update(
                    {
                        "selected": True,
                        "selected_seed_index": int(best_seed),
                        "selected_proxy": float(best_proxy),
                        "selected_objective": float(selected_row["objective"]),
                        "selected_rule_dirty": float(selected_row["rule_dirty"]),
                        "selected_hold_margin": float(selected_row["hold_margin"]),
                        "selected_output_penalty": float(selected_row["output_penalty"]),
                        "selected_selection_eligible": bool(selected_row["selection_eligible"]),
                        "replacement_selected": int(best_seed) != int(min(
                            range(len(proxies_seeds)),
                            key=lambda idx: float(proxies_seeds[idx]) if math.isfinite(float(proxies_seeds[idx])) else math.inf,
                        )),
                    }
                )
            else:
                self._postlegal_frontier_payload.update(
                    {
                        "selected": False,
                        "reason": "no_selection_eligible_rows",
                    }
                )

        if self.verbose:
            print(f"  [legalize]  best_seed={best_seed}  proxy={best_proxy:.4f}")
            if self._postlegal_frontier_payload.get("enabled"):
                if self._postlegal_frontier_payload.get("selected"):
                    print(
                        "  [frontier-select]  "
                        f"seed={best_seed}  "
                        f"objective={self._postlegal_frontier_payload.get('selected_objective', 0.0):.4f}  "
                        f"dirty={self._postlegal_frontier_payload.get('selected_rule_dirty', 0.0):.4f}"
                    )
                else:
                    print(
                        "  [frontier-select]  no eligible frontier row; "
                        f"rows={len(self._postlegal_frontier_rows)}"
                    )

        if SAVE_POSTLEGAL_PATH is not None:
            snapshot_pos = list(all_pos_seeds)
            snapshot_legal = list(seed_legal_cpu)
            snapshot_proxies = list(proxies_seeds)
            snapshot_labels = [f"final_seed{sidx}" for sidx in range(B)]
            for archive_item in getattr(self, "_trajectory_archive", []):
                arch_u = archive_item.get("u")
                if not isinstance(arch_u, torch.Tensor) or arch_u.ndim != 2:
                    continue
                arch_u = arch_u.to(device=u_k.device, dtype=u_k.dtype)
                arch_b = int(arch_u.shape[0])
                arch_bx = arch_u[:, :N][:, :n_hard]
                arch_by = arch_u[:, N:][:, :n_hard]
                arch_hard = torch.stack([arch_bx, arch_by], dim=-1)
                arch_legal_hard, arch_seed_legal = _legalize_batch(
                    arch_hard, ctx["base_sizes"][:n_hard], ctx["cw"], ctx["ch"],
                    ctx["fixed_nd"][:n_hard], verbose=False,
                )
                arch_legal_hard_cpu = arch_legal_hard.cpu()
                arch_seed_legal_cpu = arch_seed_legal.cpu().tolist()
                arch_iter = int(archive_item.get("iter", -1))
                arch_source = str(archive_item.get("source", "archive"))
                for sidx in range(arch_b):
                    full_pos = benchmark.macro_positions.clone()
                    bx = arch_u[sidx, :N].cpu()
                    by = arch_u[sidx, N:].cpu()
                    full_pos[:n_mac] = torch.stack([bx[:n_mac], by[:n_mac]], dim=1)
                    full_pos[:n_hard] = arch_legal_hard_cpu[sidx]
                    proxy = float("inf")
                    if arch_seed_legal_cpu[sidx]:
                        proxy = float(ipc.reset_to_positions(full_pos))
                    snapshot_pos.append(full_pos.clone())
                    snapshot_legal.append(bool(arch_seed_legal_cpu[sidx]))
                    snapshot_proxies.append(proxy)
                    snapshot_labels.append(f"archive_{arch_source}_iter{arch_iter}_seed{sidx}")
            if self.verbose and len(snapshot_pos) != len(all_pos_seeds):
                print(
                    f"  [snapshot] trajectory archive added "
                    f"{len(snapshot_pos) - len(all_pos_seeds)} candidates"
                )
            self._save_postlegal_snapshot(
                benchmark, ctx, snapshot_pos, snapshot_legal, snapshot_proxies, snapshot_labels,
            )

        # Cache for _polish — avoids re-running _legalize_batch on the GPU
        # and re-computing compute_proxy_cost for all B seeds (the second
        # call alone is ~10 min of pure-Python proxy on the biggest IBMs).
        self._legal_hard_cpu = legal_hard_cpu
        self._seed_legal_cpu = seed_legal_cpu
        self._seed_proxies   = proxies_seeds

        return best_pos, best_proxy, best_seed

    def _save_postlegal_snapshot(self, benchmark, ctx, all_pos_seeds,
                                   seed_legal_cpu, proxies_seeds, candidate_labels=None):

        n_hard = ctx["n_hard"]
        n_soft = ctx["n_soft"]
        B = len(all_pos_seeds)

        n_mac = n_hard + n_soft
        all_pos = torch.stack([p[:n_mac] for p in all_pos_seeds], dim=0)
        labels = list(candidate_labels) if candidate_labels is not None else [f"seed{sidx}" for sidx in range(B)]

        payload = {
            "name":       benchmark.name,
            "all_pos":    all_pos,                                         
            "sizes":      benchmark.macro_sizes.cpu(),                     
            "fixed_mask": benchmark.macro_fixed.cpu(),                     
            "legal":      torch.tensor(seed_legal_cpu, dtype=torch.bool),  
            "proxies":    torch.tensor(proxies_seeds, dtype=torch.float32),
            "labels":     labels,
            "n_hard":     int(n_hard),
            "n_soft":     int(n_soft),
            "cw":         float(ctx["cw"]),
            "ch":         float(ctx["ch"]),
            "gr":         int(ctx["gr"]),
            "gc":         int(ctx["gc"]),
        }
        frontier_payload = getattr(self, "_postlegal_frontier_payload", None)
        if isinstance(frontier_payload, dict) and frontier_payload:
            payload["postlegal_frontier"] = dict(frontier_payload)
        restart_payload = getattr(self, "_postlegal_frontier_restart_payload", None)
        if isinstance(restart_payload, dict) and restart_payload:
            payload["postlegal_frontier_restart"] = dict(restart_payload)
        opposing_project_stats = getattr(self, "_opposing_project_stats", None)
        if isinstance(opposing_project_stats, dict) and opposing_project_stats:
            payload["opposing_project_stats"] = {
                str(key): dict(value)
                for key, value in opposing_project_stats.items()
                if isinstance(value, dict)
            }
        frontier_rows = getattr(self, "_postlegal_frontier_rows", None)
        if isinstance(frontier_rows, list) and frontier_rows:
            payload["postlegal_frontier_rows"] = [
                {
                    key: value
                    for key, value in row.items()
                    if isinstance(value, (str, int, float, bool, list))
                }
                for row in frontier_rows[:16]
            ]
        torch.save(payload, SAVE_POSTLEGAL_PATH)
        if self.verbose:
            print(f"  [snapshot] post-legal state → {SAVE_POSTLEGAL_PATH}  "
                  f"(B={B} seeds, "
                  f"{sum(seed_legal_cpu)}/{B} legal)")

    def _polish(self, u_k_box, ctx: dict, benchmark: Benchmark,
                 best_legal_pos: torch.Tensor, best_proxy: float, best_seed: int):
        # u_k_box is a 1-slot list: caller passes [u_k] then drops its own
        # reference, and we null u_k_box[0] once we've finished consuming u_k.

        from nudge_soft import parallel_nudge
        u_k = u_k_box[0]

        n_hard, n_mac, N = ctx["n_hard"], ctx["n_mac"], ctx["N"]
        B = ctx["B"]
        cpu = torch.device("cpu")
        (_pin_mac_c, _pin_net_c, _fix_xy_c, _fix_net_c, _pin_offset_c,
         pair_src_c, pair_snk_c, pair_src_off_c, pair_snk_off_c, pair_w_c
        ) = _build_nets(benchmark, cpu)
        pair_tensors = (pair_src_c, pair_snk_c, pair_src_off_c,
                        pair_snk_off_c, pair_w_c,
                        benchmark.port_positions.float())

        try:
            import resource
            soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
            target = min(hard, 65536)
            if soft < target:
                resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
        except (ImportError, ValueError, OSError):
            pass

        n_cores = min(os.cpu_count() or 1, NUDGE_MAX_WORKERS)

        # _legalize_and_rank already produced these — reuse instead of
        # re-running _legalize_batch + 256 compute_proxy_cost calls.
        # Saves ~5-10 min per benchmark on the largest IBM cases.
        legal_hard_cpu = self._legal_hard_cpu
        seed_legal_cpu = self._seed_legal_cpu
        cached_proxies = self._seed_proxies
        seed_proxies = [
            (sidx, cached_proxies[sidx])
            for sidx in range(B)
            if seed_legal_cpu[sidx] and cached_proxies[sidx] != float("inf")
        ]
        seed_proxies.sort(key=lambda x: x[1])
        top = seed_proxies[:n_cores]
        if not top:
            return best_legal_pos, best_proxy, best_seed

        jobs = []
        for sidx, _ in top:
            seed_pos = torch.zeros(n_mac, 2, dtype=torch.float32)
            seed_pos[:, 0] = u_k[sidx, :N].cpu()[:n_mac]
            seed_pos[:, 1] = u_k[sidx, N:].cpu()[:n_mac]
            seed_pos[:n_hard] = legal_hard_cpu[sidx]
            jobs.append({
                "seed_idx": sidx,
                "positions": seed_pos.numpy().astype(np.float64),
                "live_dump_path": None,
            })

        # Materialize the last few ctx-derived inputs for parallel_nudge.
        sizes_np = ctx["base_sizes"].cpu().numpy()[:n_mac]
        fixed_np = ctx["fixed_nd"].cpu().numpy()[:n_mac]
        gr_v = int(ctx["gr"]); gc_v = int(ctx["gc"])
        cw_v = float(ctx["cw"]); ch_v = float(ctx["ch"])

        # Free GP state before spawning workers. Each `spawn`ed worker
        # re-imports torch/numba/numpy from scratch (~700 MB just for
        # imports), so 8 workers easily push past 8 GB of resident RAM on
        # top of the parent. If the parent is still holding the [B, 2N]
        # position tensors + per-bin density grids + per-pair routing
        # tensors, the OS reaps workers with SIGKILL → `BrokenProcessPool`.
        try:
            del legal_hard, legal_hard_cpu, seed_legal, seed_legal_cpu
            del seed_proxies, hard_all, bx_all, by_all
        except (NameError, UnboundLocalError):
            pass
        for k in list(ctx.keys()):
            if isinstance(ctx[k], torch.Tensor):
                ctx[k] = None
        ctx.clear()
        # Drop both our local u_k and the caller's slot before spawn.
        u_k_box[0] = None
        u_k = None
        import gc as _gc
        _gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if self.verbose:
            print(f"  [polish]  {len(jobs)} workers, {NUDGE_BUDGET_SEC:.0f}s each")

        results = parallel_nudge(
            jobs=jobs, benchmark=benchmark, pair_tensors=pair_tensors,
            sizes=sizes_np, fixed=fixed_np,
            n_hard=n_hard, gr=gr_v, gc=gc_v, cw=cw_v, ch=ch_v,
            n_workers=len(jobs), time_budget_sec=NUDGE_BUDGET_SEC,
        )

        if not results:
            return best_legal_pos, best_proxy, best_seed

        winner = min(results, key=lambda r: r["proxy"])
        if winner["proxy"] < best_proxy - 1e-6:
            new_full = benchmark.macro_positions.clone()
            new_pos = torch.tensor(winner["positions"], dtype=torch.float32)
            new_full[: new_pos.shape[0]] = new_pos

            self._winner_orientations = list(winner["orientations"])
            if self.verbose:
                print(f"  [polish]  WIN  {best_proxy:.4f} → {winner['proxy']:.4f}  "
                      f"(flip_hits={winner.get('flip_hits', 0)})")
            return new_full, float(winner["proxy"]), int(winner["seed_idx"])
        if self.verbose:
            print(f"  [polish]  no improvement (best polish proxy={winner['proxy']:.4f})")
        return best_legal_pos, best_proxy, best_seed
