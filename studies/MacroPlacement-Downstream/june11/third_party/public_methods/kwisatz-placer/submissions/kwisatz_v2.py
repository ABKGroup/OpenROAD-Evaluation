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
        noise_std = min(cw, ch) * 0.01
        for b in range(B):
            torch.manual_seed(self.seed + b)
            p = base_pos.clone()
            if b > 0:
                mov = ~fixed_nd
                nm = int(mov.sum().item())
                p[mov, 0] = cw / 2 + torch.randn(nm, device=device) * noise_std
                p[mov, 1] = ch / 2 + torch.randn(nm, device=device) * noise_std
            pos_init[b] = torch.cat([p[:, 0], p[:, 1]])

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
            "nw": nw, "num_nets": num_nets,
            "pin_weights_per_node": pin_weights_per_node,
            "fixed_nd": fixed_nd,
            "fixed_fl": torch.cat([fixed_nd, fixed_nd]),
            "pos_init": pos_init,
            "device": device,
            "hrouting_alloc": float(getattr(benchmark, "hrouting_alloc", 0.0) or 0.0),
            "vrouting_alloc": float(getattr(benchmark, "vrouting_alloc", 0.0) or 0.0),
        }

    def _global_place(self, ctx: dict, u_init: torch.Tensor,
                      budget_sec: float, phase_label: str,
                      patience_sec: float | None = None,
                      min_iters: int = WARMUP_ITERS) -> torch.Tensor:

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
        prev_hpwl = init_hpwl.clone()

        if self.verbose:
            print(f"  [{phase_label}]  init  hpwl={init_hpwl.mean():.0f}  "
                  f"of={init_of.mean():.4f}  lam={lam0:.2e}  budget={budget_sec:.0f}s")

        t0 = time.time()
        t_end = t0 + budget_sec
        of_window: deque = deque()
        it = 0
        route_force_active = False
        route_force_start_iter = -1

        while time.time() < t_end:
            with torch.no_grad():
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
                v_kp1 = clamp_b(u_kp1 + coef * (u_kp1 - u_k))
                v_kp1[:, ctx["fixed_fl"]] = u_k[:, ctx["fixed_fl"]]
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

                improved = of < best_of_b
                best_of_b = torch.where(improved, of, best_of_b)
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

            ps = patience_sec if patience_sec is not None else self.PATIENCE_SEC
            in_route_force_grace = (
                route_force_active
                and (it - route_force_start_iter) <
                    (ROUTE_FORCE_RAMP_ITERS + ROUTE_FORCE_GRACE_ITERS)
            )
            if it > min_iters and not in_route_force_grace and len(of_window) >= 2:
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
        return best_u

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

        if self.verbose:
            print(f"  [legalize]  best_seed={best_seed}  proxy={best_proxy:.4f}")

        if SAVE_POSTLEGAL_PATH is not None:
            self._save_postlegal_snapshot(
                benchmark, ctx, all_pos_seeds, seed_legal_cpu, proxies_seeds,
            )

        # Cache for _polish — avoids re-running _legalize_batch on the GPU
        # and re-computing compute_proxy_cost for all B seeds (the second
        # call alone is ~10 min of pure-Python proxy on the biggest IBMs).
        self._legal_hard_cpu = legal_hard_cpu
        self._seed_legal_cpu = seed_legal_cpu
        self._seed_proxies   = proxies_seeds

        return best_pos, best_proxy, best_seed

    def _save_postlegal_snapshot(self, benchmark, ctx, all_pos_seeds,
                                   seed_legal_cpu, proxies_seeds):

        n_hard = ctx["n_hard"]
        n_soft = ctx["n_soft"]
        B = ctx["B"]

        n_mac = n_hard + n_soft
        all_pos = torch.stack([p[:n_mac] for p in all_pos_seeds], dim=0)

        torch.save({
            "name":       benchmark.name,
            "all_pos":    all_pos,                                         
            "sizes":      benchmark.macro_sizes.cpu(),                     
            "fixed_mask": benchmark.macro_fixed.cpu(),                     
            "legal":      torch.tensor(seed_legal_cpu, dtype=torch.bool),  
            "proxies":    torch.tensor(proxies_seeds, dtype=torch.float32),
            "n_hard":     int(n_hard),
            "n_soft":     int(n_soft),
            "cw":         float(ctx["cw"]),
            "ch":         float(ctx["ch"]),
            "gr":         int(ctx["gr"]),
            "gc":         int(ctx["gc"]),
        }, SAVE_POSTLEGAL_PATH)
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
