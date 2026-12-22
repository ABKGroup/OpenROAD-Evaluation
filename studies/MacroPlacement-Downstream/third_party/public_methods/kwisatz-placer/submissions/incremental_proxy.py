# June research snapshot and public release adaptation; see NOTICE and provenance.csv.


import math
import sys
import os
from typing import List, Sequence

import numpy as np
import numba as _nb

_HERE = os.path.dirname(os.path.abspath(__file__))          
_ROOT = os.path.dirname(_HERE)                              
for _p in (_HERE, _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from proxy_cost import compute_proxy_cost as _full_proxy   

@_nb.njit(cache=True, fastmath=True)
def _density_contrib_nb(grid, mx, my, mw, mh, gw, gh, gc, gr, sign):
    x_lo = mx - mw / 2.0; x_hi = mx + mw / 2.0
    y_lo = my - mh / 2.0; y_hi = my + mh / 2.0
    c_lo = max(0, min(int(x_lo / gw), gc - 1))
    c_hi = max(0, min(int(x_hi / gw), gc - 1))
    r_lo = max(0, min(int(y_lo / gh), gr - 1))
    r_hi = max(0, min(int(y_hi / gh), gr - 1))
    for r in range(r_lo, r_hi + 1):
        y_ov = min(y_hi, (r + 1) * gh) - max(y_lo, r * gh)
        if y_ov <= 0.0:
            continue
        for c in range(c_lo, c_hi + 1):
            x_ov = min(x_hi, (c + 1) * gw) - max(x_lo, c * gw)
            if x_ov <= 0.0:
                continue
            grid[r * gc + c] += sign * x_ov * y_ov

@_nb.njit(cache=True, fastmath=True)
def _net_hpwl_nb(pin_pos, s, e, weight):
    if e - s < 2:
        return 0.0
    xmin = pin_pos[s, 0]; xmax = pin_pos[s, 0]
    ymin = pin_pos[s, 1]; ymax = pin_pos[s, 1]
    for k in range(s + 1, e):
        x = pin_pos[k, 0]; y = pin_pos[k, 1]
        if x < xmin: xmin = x
        elif x > xmax: xmax = x
        if y < ymin: ymin = y
        elif y > ymax: ymax = y
    return weight * ((xmax - xmin) + (ymax - ymin))

@_nb.njit(cache=True, fastmath=True)
def _smooth_h_nb(grid_in, sr, gr, gc):

    out = np.zeros((gr, gc), dtype=np.float64)
    for r in range(gr):
        lp = max(0, r - sr); up = min(gr - 1, r + sr)
        cnt = float(up - lp + 1)
        for c in range(gc):
            v = grid_in[r, c] / cnt
            for r2 in range(lp, up + 1):
                out[r2, c] += v
    return out

@_nb.njit(cache=True, fastmath=True)
def _smooth_v_nb(grid_in, sr, gr, gc):

    out = np.zeros((gr, gc), dtype=np.float64)
    for c in range(gc):
        lp = max(0, c - sr); rp = min(gc - 1, c + sr)
        cnt = float(rp - lp + 1)
        for r in range(gr):
            v = grid_in[r, c] / cnt
            for c2 in range(lp, rp + 1):
                out[r, c2] += v
    return out

@_nb.njit(cache=True, fastmath=True)
def _cong_contrib_full_nb(H, V, pin_pos_x, pin_pos_y, s, e,
                           weight, gw, gh, gc, gr):

    n = e - s
    if n < 2:
        return
    seen_r = np.empty(n, np.int64); seen_c = np.empty(n, np.int64)
    n_seen = 0
    for k in range(s, e):

        px = np.float64(np.float32(pin_pos_x[k]))
        py = np.float64(np.float32(pin_pos_y[k]))
        rk = max(0, min(int(py / gh), gr - 1))
        ck = max(0, min(int(px / gw), gc - 1))
        dup = False
        for j in range(n_seen):
            if seen_r[j] == rk and seen_c[j] == ck:
                dup = True; break
        if dup:
            continue
        seen_r[n_seen] = rk; seen_c[n_seen] = ck
        n_seen += 1
    if n_seen == 1:
        return
    if n_seen == 2:
        r_src = seen_r[0]; c_src = seen_c[0]
        r_snk = seen_r[1]; c_snk = seen_c[1]
        c_lo = min(c_src, c_snk); c_hi = max(c_src, c_snk)
        r_lo = min(r_src, r_snk); r_hi = max(r_src, r_snk)
        for c in range(c_lo, c_hi):
            H[r_src * gc + c] += weight
        for r in range(r_lo, r_hi):
            V[r * gc + c_snk] += weight
        return
    if n_seen == 3:

        idx0 = 0; idx1 = 1; idx2 = 2

        if (seen_c[idx0] > seen_c[idx1]) or \
           (seen_c[idx0] == seen_c[idx1] and seen_r[idx0] > seen_r[idx1]):
            idx0, idx1 = idx1, idx0
        if (seen_c[idx1] > seen_c[idx2]) or \
           (seen_c[idx1] == seen_c[idx2] and seen_r[idx1] > seen_r[idx2]):
            idx1, idx2 = idx2, idx1
        if (seen_c[idx0] > seen_c[idx1]) or \
           (seen_c[idx0] == seen_c[idx1] and seen_r[idx0] > seen_r[idx1]):
            idx0, idx1 = idx1, idx0
        y1 = seen_r[idx0]; x1 = seen_c[idx0]
        y2 = seen_r[idx1]; x2 = seen_c[idx1]
        y3 = seen_r[idx2]; x3 = seen_c[idx2]
        if x1 < x2 < x3 and min(y1, y3) < y2 < max(y1, y3):

            for c in range(x1, x2):
                H[y1 * gc + c] += weight
            for c in range(x2, x3):
                H[y2 * gc + c] += weight
            for r in range(min(y1, y2), max(y1, y2)):
                V[r * gc + x2] += weight
            for r in range(min(y2, y3), max(y2, y3)):
                V[r * gc + x3] += weight
        elif x2 == x3 and x1 < x2 and y1 < min(y2, y3):
            for c in range(x1, x2):
                H[y1 * gc + c] += weight
            for r in range(y1, max(y2, y3)):
                V[r * gc + x2] += weight
        elif y2 == y3:
            for c in range(x1, x2):
                H[y1 * gc + c] += weight
            for c in range(x2, x3):
                H[y2 * gc + c] += weight
            for r in range(min(y1, y2), max(y1, y2)):
                V[r * gc + x2] += weight
        else:

            jdx0 = 0; jdx1 = 1; jdx2 = 2
            if (seen_r[jdx0] > seen_r[jdx1]) or \
               (seen_r[jdx0] == seen_r[jdx1] and seen_c[jdx0] > seen_c[jdx1]):
                jdx0, jdx1 = jdx1, jdx0
            if (seen_r[jdx1] > seen_r[jdx2]) or \
               (seen_r[jdx1] == seen_r[jdx2] and seen_c[jdx1] > seen_c[jdx2]):
                jdx1, jdx2 = jdx2, jdx1
            if (seen_r[jdx0] > seen_r[jdx1]) or \
               (seen_r[jdx0] == seen_r[jdx1] and seen_c[jdx0] > seen_c[jdx1]):
                jdx0, jdx1 = jdx1, jdx0
            ty1 = seen_r[jdx0]; tx1 = seen_c[jdx0]
            ty2 = seen_r[jdx1]; tx2 = seen_c[jdx1]
            ty3 = seen_r[jdx2]; tx3 = seen_c[jdx2]
            xmin = min(tx1, tx2, tx3); xmax = max(tx1, tx2, tx3)
            for c in range(xmin, xmax):
                H[ty2 * gc + c] += weight
            for r in range(min(ty1, ty2), max(ty1, ty2)):
                V[r * gc + tx1] += weight
            for r in range(min(ty2, ty3), max(ty2, ty3)):
                V[r * gc + tx3] += weight
        return

    src_r = seen_r[0]; src_c = seen_c[0]
    for k in range(1, n_seen):
        snk_r = seen_r[k]; snk_c = seen_c[k]
        c_lo = min(src_c, snk_c); c_hi = max(src_c, snk_c)
        r_lo = min(src_r, snk_r); r_hi = max(src_r, snk_r)
        for c in range(c_lo, c_hi):
            H[src_r * gc + c] += weight
        for r in range(r_lo, r_hi):
            V[r * gc + snk_c] += weight

@_nb.njit(cache=True, fastmath=True)
def _density_topk_mean_nb(density_grid, sm_buf, cell_area, N, top_n_dn):

    n_occ = 0
    inv_area = 1.0 / cell_area
    for k in range(N):
        v = density_grid[k] * inv_area
        if v > 0.0:
            sm_buf[n_occ] = v
            n_occ += 1
    if n_occ == 0:
        return 0.0
    if top_n_dn >= n_occ:
        s = 0.0
        for k in range(n_occ):
            s += sm_buf[k]
        return s / n_occ
    part = np.partition(sm_buf[:n_occ], n_occ - top_n_dn)
    s = 0.0
    for k in range(n_occ - top_n_dn, n_occ):
        s += part[k]
    return s / top_n_dn

@_nb.njit(cache=True, fastmath=True)
def _cong_topk_mean_nb(H_cong, V_cong, H_mac_norm, V_mac_norm,
                       H_buf, V_buf, sm_h_buf, sm_v_buf,
                       g_h_routes, g_v_routes,
                       gr, gc, smooth_range, top_n_cg):

    N = gr * gc
    inv_gh = 1.0 / g_h_routes if g_h_routes > 0.0 else 1.0
    inv_gv = 1.0 / g_v_routes if g_v_routes > 0.0 else 1.0
    for k in range(N):
        H_buf[k] = H_cong[k] * inv_gh
        V_buf[k] = V_cong[k] * inv_gv

    if smooth_range > 0:
        for k in range(N):
            sm_h_buf[k] = 0.0
        for r in range(gr):
            lp = r - smooth_range
            if lp < 0: lp = 0
            up = r + smooth_range
            if up > gr - 1: up = gr - 1
            cnt = float(up - lp + 1)
            for c in range(gc):
                v = H_buf[r * gc + c] / cnt
                for r2 in range(lp, up + 1):
                    sm_h_buf[r2 * gc + c] += v
        for k in range(N):
            sm_v_buf[k] = 0.0
        for c in range(gc):
            lp = c - smooth_range
            if lp < 0: lp = 0
            rp = c + smooth_range
            if rp > gc - 1: rp = gc - 1
            cnt = float(rp - lp + 1)
            for r in range(gr):
                v = V_buf[r * gc + c] / cnt
                for c2 in range(lp, rp + 1):
                    sm_v_buf[r * gc + c2] += v
    else:
        for k in range(N):
            sm_h_buf[k] = H_buf[k]
            sm_v_buf[k] = V_buf[k]

    for k in range(N):
        sm_h_buf[k] += H_mac_norm[k]
        sm_v_buf[k] += V_mac_norm[k]

    for k in range(N):
        H_buf[k]     = sm_v_buf[k]
        H_buf[N + k] = sm_h_buf[k]
    M = 2 * N
    part = np.partition(H_buf[:M], M - top_n_cg)
    s = 0.0
    for k in range(M - top_n_cg, M):
        s += part[k]
    return s / top_n_cg

@_nb.njit(cache=True, fastmath=True)
def _refresh_proxy_nb(density_grid, H_cong, V_cong, H_mac_norm, V_mac_norm,
                       H_buf, V_buf, sm_h_buf, sm_v_buf,
                       cell_area, g_h_routes, g_v_routes,
                       gr, gc, smooth_range, top_n_dn, top_n_cg):

    N = gr * gc

    n_occ = 0
    inv_area = 1.0 / cell_area
    for k in range(N):
        v = density_grid[k] * inv_area
        if v > 0.0:
            sm_h_buf[n_occ] = v
            n_occ += 1
    if n_occ == 0:
        dn_mean = 0.0
    elif top_n_dn >= n_occ:
        s = 0.0
        for k in range(n_occ):
            s += sm_h_buf[k]
        dn_mean = s / n_occ
    else:
        part = np.partition(sm_h_buf[:n_occ], n_occ - top_n_dn)
        s = 0.0
        for k in range(n_occ - top_n_dn, n_occ):
            s += part[k]
        dn_mean = s / top_n_dn

    inv_gh = 1.0 / g_h_routes if g_h_routes > 0.0 else 1.0
    inv_gv = 1.0 / g_v_routes if g_v_routes > 0.0 else 1.0
    for k in range(N):
        H_buf[k] = H_cong[k] * inv_gh
        V_buf[k] = V_cong[k] * inv_gv

    if smooth_range > 0:

        for k in range(N):
            sm_h_buf[k] = 0.0
        for r in range(gr):
            lp = r - smooth_range
            if lp < 0: lp = 0
            up = r + smooth_range
            if up > gr - 1: up = gr - 1
            cnt = float(up - lp + 1)
            for c in range(gc):
                v = H_buf[r * gc + c] / cnt
                for r2 in range(lp, up + 1):
                    sm_h_buf[r2 * gc + c] += v

        for k in range(N):
            sm_v_buf[k] = 0.0
        for c in range(gc):
            lp = c - smooth_range
            if lp < 0: lp = 0
            rp = c + smooth_range
            if rp > gc - 1: rp = gc - 1
            cnt = float(rp - lp + 1)
            for r in range(gr):
                v = V_buf[r * gc + c] / cnt
                for c2 in range(lp, rp + 1):
                    sm_v_buf[r * gc + c2] += v
    else:
        for k in range(N):
            sm_h_buf[k] = H_buf[k]
            sm_v_buf[k] = V_buf[k]

    for k in range(N):
        sm_h_buf[k] += H_mac_norm[k]
        sm_v_buf[k] += V_mac_norm[k]

    for k in range(N):
        H_buf[k]     = sm_v_buf[k]
        H_buf[N + k] = sm_h_buf[k]
    M = 2 * N
    cnt = top_n_cg
    part = np.partition(H_buf[:M], M - cnt)
    s = 0.0
    for k in range(M - cnt, M):
        s += part[k]
    cg_mean = s / cnt

    return dn_mean, cg_mean

@_nb.njit(cache=True, fastmath=True)
def _commit_move_nb(m, x_new, y_new,
                    positions, sizes, density_grid,
                    H_cong, V_cong,
                    macro_nets_flat, macro_nets_start,
                    macro_pins_flat, macro_pins_start,
                    pin_pos, pin_off,
                    pin_start, nw, net_hpwl,
                    gw, gh, gc, gr):

    _density_contrib_nb(density_grid,
                        positions[m, 0], positions[m, 1],
                        sizes[m, 0], sizes[m, 1],
                        gw, gh, gc, gr, -1.0)

    delta_hpwl = 0.0
    ns = macro_nets_start[m]; ne = macro_nets_start[m + 1]
    for j in range(ns, ne):
        nid = macro_nets_flat[j]
        s = pin_start[nid]; e = pin_start[nid + 1]
        w = nw[nid]
        _cong_contrib_full_nb(H_cong, V_cong,
                              pin_pos[:, 0], pin_pos[:, 1],
                              s, e, -w, gw, gh, gc, gr)
        delta_hpwl -= net_hpwl[nid]

    positions[m, 0] = x_new
    positions[m, 1] = y_new

    ps = macro_pins_start[m]; pe = macro_pins_start[m + 1]
    for j in range(ps, pe):
        k = macro_pins_flat[j]
        pin_pos[k, 0] = x_new + pin_off[k, 0]
        pin_pos[k, 1] = y_new + pin_off[k, 1]

    _density_contrib_nb(density_grid, x_new, y_new,
                        sizes[m, 0], sizes[m, 1],
                        gw, gh, gc, gr, +1.0)

    for j in range(ns, ne):
        nid = macro_nets_flat[j]
        s = pin_start[nid]; e = pin_start[nid + 1]
        w = nw[nid]
        new_hpwl = _net_hpwl_nb(pin_pos, s, e, w)
        net_hpwl[nid] = new_hpwl
        delta_hpwl += new_hpwl
        _cong_contrib_full_nb(H_cong, V_cong,
                              pin_pos[:, 0], pin_pos[:, 1],
                              s, e, w, gw, gh, gc, gr)
    return delta_hpwl

@_nb.njit(cache=True, fastmath=True)
def _commit_flip_nb(m, sign_x, sign_y,
                    positions,
                    H_cong, V_cong,
                    macro_nets_flat, macro_nets_start,
                    macro_pins_flat, macro_pins_start,
                    pin_pos, pin_off,
                    pin_start, nw, net_hpwl,
                    gw, gh, gc, gr):

    delta_hpwl = 0.0
    ns = macro_nets_start[m]; ne = macro_nets_start[m + 1]

    for j in range(ns, ne):
        nid = macro_nets_flat[j]
        s = pin_start[nid]; e = pin_start[nid + 1]
        w = nw[nid]
        _cong_contrib_full_nb(H_cong, V_cong,
                              pin_pos[:, 0], pin_pos[:, 1],
                              s, e, -w, gw, gh, gc, gr)
        delta_hpwl -= net_hpwl[nid]

    x_macro = positions[m, 0]; y_macro = positions[m, 1]
    ps = macro_pins_start[m]; pe = macro_pins_start[m + 1]
    for j in range(ps, pe):
        k = macro_pins_flat[j]
        pin_off[k, 0] *= sign_x
        pin_off[k, 1] *= sign_y
        pin_pos[k, 0] = x_macro + pin_off[k, 0]
        pin_pos[k, 1] = y_macro + pin_off[k, 1]

    for j in range(ns, ne):
        nid = macro_nets_flat[j]
        s = pin_start[nid]; e = pin_start[nid + 1]
        w = nw[nid]
        new_hpwl = _net_hpwl_nb(pin_pos, s, e, w)
        net_hpwl[nid] = new_hpwl
        delta_hpwl += new_hpwl
        _cong_contrib_full_nb(H_cong, V_cong,
                              pin_pos[:, 0], pin_pos[:, 1],
                              s, e, w, gw, gh, gc, gr)
    return delta_hpwl

def _to_np(x):

    if hasattr(x, "cpu"):
        return x.detach().cpu().numpy()
    return np.asarray(x)

class IncrementalProxy:

    def __init__(self, positions, benchmark, smooth_range: int = 2):

        self.benchmark = benchmark
        self.nm        = int(benchmark.num_macros)
        self.n_hard    = int(benchmark.num_hard_macros)
        self.W         = float(benchmark.canvas_width)
        self.H         = float(benchmark.canvas_height)
        self.gc        = int(benchmark.grid_cols)
        self.gr        = int(benchmark.grid_rows)
        self.gw        = self.W / self.gc
        self.gh        = self.H / self.gr
        self.cell_area = self.gw * self.gh
        self.smooth_range = smooth_range
        self.h_alloc   = float(getattr(benchmark, "hrouting_alloc", 0.0))
        self.v_alloc   = float(getattr(benchmark, "vrouting_alloc", 0.0))
        self.g_h_routes = self.gh * float(benchmark.hroutes_per_micron)
        self.g_v_routes = self.gw * float(benchmark.vroutes_per_micron)

        node_idx_list  = []
        pin_off_list   = []
        pin_start_list = [0]
        net_pin_nodes_b = benchmark.net_pin_nodes
        net_pin_offsets_b = benchmark.net_pin_offsets
        for net_idx, net_pins in enumerate(net_pin_nodes_b):
            net_pins_np = (net_pins.cpu().numpy() if hasattr(net_pins, "cpu")
                           else np.asarray(net_pins)).astype(np.int64)
            net_offs_np = net_pin_offsets_b[net_idx]
            net_offs_np = (net_offs_np.cpu().numpy() if hasattr(net_offs_np, "cpu")
                           else np.asarray(net_offs_np)).astype(np.float64)
            for k in range(net_pins_np.shape[0]):
                node_idx_list.append(int(net_pins_np[k, 0]))
                pin_off_list.append((float(net_offs_np[k, 0]),
                                     float(net_offs_np[k, 1])))
            pin_start_list.append(len(node_idx_list))
        self.node_idx = np.asarray(node_idx_list, dtype=np.int64)
        self.pin_off  = (np.asarray(pin_off_list, dtype=np.float64)
                         if pin_off_list else np.zeros((0, 2), dtype=np.float64))
        self.pin_start = np.asarray(pin_start_list, dtype=np.int64)
        self.port_pos  = _to_np(benchmark.port_positions).astype(np.float64)
        self.nw        = _to_np(benchmark.net_weights).astype(np.float64)

        self.macro_orient = np.zeros(int(benchmark.num_hard_macros), dtype=np.uint8)

        plc_net_cnt = int(getattr(benchmark, "plc_net_cnt", 0)) or int(benchmark.num_nets)
        self.weight_sum = float(plc_net_cnt)
        self.num_nets  = int(benchmark.num_nets)
        self.sizes     = _to_np(benchmark.macro_sizes).astype(np.float64)

        pos = np.asarray(_to_np(positions), dtype=np.float64).copy()
        if pos.shape[0] < self.nm:
            full = np.zeros((self.nm, 2), dtype=np.float64)
            full[: pos.shape[0]] = pos
            pos = full
        self.positions = pos[: self.nm].copy()

        self.pin_pos = np.zeros((self.node_idx.shape[0], 2), dtype=np.float64)
        self._refresh_all_pin_positions()

        macro_pin_indices: List[List[int]] = [[] for _ in range(self.nm)]
        for k in range(self.node_idx.shape[0]):
            mac = int(self.node_idx[k])
            if mac < self.nm:
                macro_pin_indices[mac].append(k)

        net_counts = self.pin_start[1:] - self.pin_start[:-1]
        pin_net_id = np.repeat(np.arange(self.num_nets), net_counts).astype(np.int64)
        macro_nets: List[List[int]] = [
            sorted({int(pin_net_id[k]) for k in pins}) for pins in macro_pin_indices
        ]

        self.macro_pins_start = np.zeros(self.nm + 1, dtype=np.int64)
        for i in range(self.nm):
            self.macro_pins_start[i + 1] = self.macro_pins_start[i] + len(macro_pin_indices[i])
        self.macro_pins_flat = np.empty(int(self.macro_pins_start[-1]), dtype=np.int64)
        for i in range(self.nm):
            ps = self.macro_pins_start[i]
            for j, k in enumerate(macro_pin_indices[i]):
                self.macro_pins_flat[ps + j] = k

        self.macro_nets_start = np.zeros(self.nm + 1, dtype=np.int64)
        for i in range(self.nm):
            self.macro_nets_start[i + 1] = self.macro_nets_start[i] + len(macro_nets[i])
        self.macro_nets_flat = np.empty(int(self.macro_nets_start[-1]), dtype=np.int64)
        for i in range(self.nm):
            ns = self.macro_nets_start[i]
            for j, nid in enumerate(macro_nets[i]):
                self.macro_nets_flat[ns + j] = nid

        self.net_hpwl = np.zeros(self.num_nets, dtype=np.float64)
        for nid in range(self.num_nets):
            self.net_hpwl[nid] = self._net_hpwl(nid)
        self.total_hpwl = float(self.net_hpwl.sum())

        self.density_grid = np.zeros(self.gr * self.gc, dtype=np.float64)
        for i in range(self.nm):
            self._density_contrib(i, +1.0)

        self.H_cong = np.zeros(self.gr * self.gc, dtype=np.float64)
        self.V_cong = np.zeros(self.gr * self.gc, dtype=np.float64)
        for nid in range(self.num_nets):
            self._cong_contrib(nid, +1.0)

        self.H_mac_norm = np.zeros(self.gr * self.gc, dtype=np.float64)
        self.V_mac_norm = np.zeros(self.gr * self.gc, dtype=np.float64)
        if self.h_alloc > 0 or self.v_alloc > 0:
            H_raw = np.zeros(self.gr * self.gc, dtype=np.float64)
            V_raw = np.zeros(self.gr * self.gc, dtype=np.float64)
            for i in range(self.n_hard):
                self._macro_blockage_into(H_raw, V_raw, i)
            if self.g_h_routes > 0:
                self.H_mac_norm = H_raw / self.g_h_routes
            if self.g_v_routes > 0:
                self.V_mac_norm = V_raw / self.g_v_routes

        N = self.gr * self.gc
        self._H_buf    = np.zeros(2 * N, dtype=np.float64)  
        self._V_buf    = np.zeros(N, dtype=np.float64)
        self._sm_h_buf = np.zeros(N, dtype=np.float64)
        self._sm_v_buf = np.zeros(N, dtype=np.float64)
        self._top_n_dn = max(1, math.floor(N * 0.1)) if N >= 10 else N
        self._top_n_cg = max(1, math.floor(2 * N * 0.05))
        self._wl_denom = (self.W + self.H) * self.weight_sum
        self._dn_dirty = True   
        self._dn_cached = 0.0

        self._refresh_proxy()

    @property
    def proxy(self): return self._proxy
    @property
    def wirelength(self): return self._wl
    @property
    def density(self): return self._dn
    @property
    def congestion(self): return self._cg

    def position(self, m: int):
        return float(self.positions[m, 0]), float(self.positions[m, 1])

    def commit_move(self, m: int, x_new: float, y_new: float) -> float:

        self.total_hpwl += _commit_move_nb(
            m, float(x_new), float(y_new),
            self.positions, self.sizes, self.density_grid,
            self.H_cong, self.V_cong,
            self.macro_nets_flat, self.macro_nets_start,
            self.macro_pins_flat, self.macro_pins_start,
            self.pin_pos, self.pin_off,
            self.pin_start, self.nw, self.net_hpwl,
            self.gw, self.gh, self.gc, self.gr,
        )
        self._dn_dirty = True
        self._refresh_proxy()
        return self._proxy

    def try_proxy(self, m: int, x_new: float, y_new: float) -> float:

        x_old = float(self.positions[m, 0])
        y_old = float(self.positions[m, 1])

        proxy0 = self._proxy; wl0 = self._wl; dn0 = self._dn; cg0 = self._cg
        dn_cached0 = self._dn_cached; dn_dirty0 = self._dn_dirty
        new = self.commit_move(m, x_new, y_new)

        self.total_hpwl += _commit_move_nb(
            m, x_old, y_old,
            self.positions, self.sizes, self.density_grid,
            self.H_cong, self.V_cong,
            self.macro_nets_flat, self.macro_nets_start,
            self.macro_pins_flat, self.macro_pins_start,
            self.pin_pos, self.pin_off,
            self.pin_start, self.nw, self.net_hpwl,
            self.gw, self.gh, self.gc, self.gr,
        )
        self._proxy = proxy0; self._wl = wl0; self._dn = dn0; self._cg = cg0
        self._dn_cached = dn_cached0; self._dn_dirty = dn_dirty0
        return new

    def commit_flip(self, m: int, axis: str = "x") -> float:

        if axis == "x":
            sign_x, sign_y = -1.0, 1.0
        elif axis == "y":
            sign_x, sign_y = 1.0, -1.0
        else:
            raise ValueError(f"axis must be 'x' or 'y', got {axis!r}")
        self.total_hpwl += _commit_flip_nb(
            m, sign_x, sign_y,
            self.positions,
            self.H_cong, self.V_cong,
            self.macro_nets_flat, self.macro_nets_start,
            self.macro_pins_flat, self.macro_pins_start,
            self.pin_pos, self.pin_off,
            self.pin_start, self.nw, self.net_hpwl,
            self.gw, self.gh, self.gc, self.gr,
        )

        if m < self.macro_orient.shape[0]:
            self.macro_orient[m] ^= 0b10 if axis == "x" else 0b01
        self._refresh_proxy()
        return self._proxy

    def orientation_strings(self):

        names = ("N", "FS", "FN", "S")
        return [names[int(v)] for v in self.macro_orient]

    def try_flip(self, m: int, axis: str = "x") -> float:

        if axis == "x":
            sign_x, sign_y = -1.0, 1.0
        elif axis == "y":
            sign_x, sign_y = 1.0, -1.0
        else:
            raise ValueError(f"axis must be 'x' or 'y', got {axis!r}")
        proxy0 = self._proxy; wl0 = self._wl; dn0 = self._dn; cg0 = self._cg
        new = self.commit_flip(m, axis)
        self.total_hpwl += _commit_flip_nb(
            m, sign_x, sign_y,
            self.positions,
            self.H_cong, self.V_cong,
            self.macro_nets_flat, self.macro_nets_start,
            self.macro_pins_flat, self.macro_pins_start,
            self.pin_pos, self.pin_off,
            self.pin_start, self.nw, self.net_hpwl,
            self.gw, self.gh, self.gc, self.gr,
        )

        if m < self.macro_orient.shape[0]:
            self.macro_orient[m] ^= 0b10 if axis == "x" else 0b01
        self._proxy = proxy0; self._wl = wl0; self._dn = dn0; self._cg = cg0
        return new

    def all_positions(self) -> np.ndarray:

        return self.positions.copy()

    def reset_to_positions(self, positions) -> float:
        # Replace macro positions and recompute the full proxy from scratch,
        # reusing the CSR / pin-index arrays built once in __init__. The
        # one-time setup (CSR build, macro→nets/pins maps) is the expensive
        # part; this rebuild is just O(n_macros + n_pins) numba calls.
        # Used by _legalize_and_rank to rank all B seeds without paying the
        # full IPC instantiation cost per seed.
        pos = np.asarray(_to_np(positions), dtype=np.float64).copy()
        if pos.shape[0] < self.nm:
            full = np.zeros((self.nm, 2), dtype=np.float64)
            full[: pos.shape[0]] = pos
            pos = full
        self.positions = pos[: self.nm].copy()

        self.macro_orient.fill(0)
        self._refresh_all_pin_positions()

        self.density_grid.fill(0.0)
        for i in range(self.nm):
            self._density_contrib(i, +1.0)

        self.H_cong.fill(0.0)
        self.V_cong.fill(0.0)
        for nid in range(self.num_nets):
            self._cong_contrib(nid, +1.0)

        for nid in range(self.num_nets):
            self.net_hpwl[nid] = self._net_hpwl(nid)
        self.total_hpwl = float(self.net_hpwl.sum())

        if self.h_alloc > 0 or self.v_alloc > 0:
            N = self.gr * self.gc
            H_raw = np.zeros(N, dtype=np.float64)
            V_raw = np.zeros(N, dtype=np.float64)
            for i in range(self.n_hard):
                self._macro_blockage_into(H_raw, V_raw, i)
            self.H_mac_norm = (H_raw / self.g_h_routes) if self.g_h_routes > 0 else np.zeros(N, dtype=np.float64)
            self.V_mac_norm = (V_raw / self.g_v_routes) if self.g_v_routes > 0 else np.zeros(N, dtype=np.float64)

        self._dn_dirty = True
        self._refresh_proxy()
        return self._proxy

    def _refresh_all_pin_positions(self):
        is_macro = self.node_idx < self.nm
        self.pin_pos[is_macro] = (
            self.positions[self.node_idx[is_macro]] + self.pin_off[is_macro]
        )
        port_idx = self.node_idx[~is_macro] - self.nm
        self.pin_pos[~is_macro] = self.port_pos[port_idx] + self.pin_off[~is_macro]

    def _net_hpwl(self, nid: int) -> float:
        s = int(self.pin_start[nid]); e = int(self.pin_start[nid + 1])
        return _net_hpwl_nb(self.pin_pos, s, e, float(self.nw[nid]))

    def _density_contrib(self, i: int, sign: float):
        _density_contrib_nb(
            self.density_grid,
            float(self.positions[i, 0]), float(self.positions[i, 1]),
            float(self.sizes[i, 0]),     float(self.sizes[i, 1]),
            self.gw, self.gh, self.gc, self.gr, sign,
        )

    def _cong_contrib(self, nid: int, sign: float):
        s = int(self.pin_start[nid]); e = int(self.pin_start[nid + 1])
        if e - s < 2:
            return
        _cong_contrib_full_nb(
            self.H_cong, self.V_cong,
            self.pin_pos[:, 0], self.pin_pos[:, 1],
            s, e, sign * float(self.nw[nid]),
            self.gw, self.gh, self.gc, self.gr,
        )

    def _macro_blockage_into(self, H_raw, V_raw, i: int):

        mx = float(self.positions[i, 0]); my = float(self.positions[i, 1])
        mw = float(self.sizes[i, 0]);     mh = float(self.sizes[i, 1])
        x_lo, x_hi = mx - mw / 2, mx + mw / 2
        y_lo, y_hi = my - mh / 2, my + mh / 2
        gw, gh, gc, gr = self.gw, self.gh, self.gc, self.gr
        _f32 = lambda v: float(np.float32(v))
        bl_row = max(0, min(int(_f32(y_lo) / gh), gr - 1))
        bl_col = max(0, min(int(_f32(x_lo) / gw), gc - 1))
        ur_row = max(0, min(int(_f32(y_hi) / gh), gr - 1))
        ur_col = max(0, min(int(_f32(x_hi) / gw), gc - 1))
        partial_v = False; partial_h = False
        for r in range(bl_row, ur_row + 1):
            cy_lo, cy_hi = r * gh, (r + 1) * gh
            for c in range(bl_col, ur_col + 1):
                cx_lo, cx_hi = c * gw, (c + 1) * gw
                x_ov = max(0.0, min(x_hi, cx_hi) - max(x_lo, cx_lo))
                y_ov = max(0.0, min(y_hi, cy_hi) - max(y_lo, cy_lo))
                if ur_row != bl_row:
                    if (r == bl_row or r == ur_row) and abs(y_ov - gh) > 1e-5:
                        partial_v = True
                if ur_col != bl_col:
                    if (c == bl_col or c == ur_col) and abs(x_ov - gw) > 1e-5:
                        partial_h = True

                if x_ov > 0.0 and y_ov > 0.0:
                    V_raw[r * gc + c] += x_ov * self.v_alloc
                    H_raw[r * gc + c] += y_ov * self.h_alloc

        if partial_v:
            cy_lo_ur, cy_hi_ur = ur_row * gh, (ur_row + 1) * gh
            y_ov_ur = max(0.0, min(y_hi, cy_hi_ur) - max(y_lo, cy_lo_ur))
            for c in range(bl_col, ur_col + 1):
                cx_lo, cx_hi = c * gw, (c + 1) * gw
                x_ov = max(0.0, min(x_hi, cx_hi) - max(x_lo, cx_lo))
                if x_ov > 0.0 and y_ov_ur > 0.0:
                    V_raw[ur_row * gc + c] -= x_ov * self.v_alloc
        if partial_h:
            cx_lo_ur, cx_hi_ur = ur_col * gw, (ur_col + 1) * gw
            x_ov_ur = max(0.0, min(x_hi, cx_hi_ur) - max(x_lo, cx_lo_ur))
            for r in range(bl_row, ur_row + 1):
                cy_lo, cy_hi = r * gh, (r + 1) * gh
                y_ov = max(0.0, min(y_hi, cy_hi) - max(y_lo, cy_lo))
                if x_ov_ur > 0.0 and y_ov > 0.0:
                    H_raw[r * gc + ur_col] -= y_ov * self.h_alloc

    def _smooth_h(self, cong_flat):
        grid = cong_flat.reshape(self.gr, self.gc)
        return _smooth_h_nb(grid, self.smooth_range, self.gr, self.gc).reshape(-1)

    def _smooth_v(self, cong_flat):
        grid = cong_flat.reshape(self.gr, self.gc)
        return _smooth_v_nb(grid, self.smooth_range, self.gr, self.gc).reshape(-1)

    def _refresh_proxy(self):
        wl = self.total_hpwl / self._wl_denom
        if self._dn_dirty:
            N = self.gr * self.gc
            self._dn_cached = _density_topk_mean_nb(
                self.density_grid, self._sm_h_buf, self.cell_area,
                N, self._top_n_dn)
            self._dn_dirty = False
        cg_mean = _cong_topk_mean_nb(
            self.H_cong, self.V_cong, self.H_mac_norm, self.V_mac_norm,
            self._H_buf, self._V_buf, self._sm_h_buf, self._sm_v_buf,
            self.g_h_routes, self.g_v_routes,
            self.gr, self.gc, self.smooth_range, self._top_n_cg,
        )
        self._wl = wl
        self._dn = 0.5 * self._dn_cached  
        self._cg = cg_mean                
        self._proxy = wl + 0.5 * self._dn + 0.5 * self._cg

def _selfcheck(snapshot_path: str, n_random_moves: int = 20):
    import torch, time, random
    from macro_place.loader import load_benchmark_from_dir

    snap = torch.load(snapshot_path, weights_only=True)
    name = snap["name"]
    seed_idx = int(snap["proxies"].argmin().item())
    positions = snap["all_pos"][seed_idx].numpy().astype(np.float64)
    n_hard = int(snap["n_hard"])
    cw, ch = float(snap["cw"]), float(snap["ch"])
    gr, gc = int(snap["gr"]), int(snap["gc"])
    bw, bh = cw / gc, ch / gr

    bench_dir = f"external/MacroPlacement/Testcases/ICCAD04/{name}"
    benchmark, _ = load_benchmark_from_dir(bench_dir)

    full_pos = benchmark.macro_positions.numpy().astype(np.float64).copy()
    full_pos[: positions.shape[0]] = positions

    t0 = time.time()
    ref = _full_proxy(full_pos, benchmark)
    t_ref_init = time.time() - t0
    t0 = time.time()
    ipc = IncrementalProxy(full_pos, benchmark)
    t_inc_init = time.time() - t0
    print(f"init    full={t_ref_init*1000:7.1f}ms  inc={t_inc_init*1000:7.1f}ms")
    print(f"  ref proxy = {ref['proxy']:.6f}  (wl={ref['wirelength']:.6f} dn={ref['density']:.6f} cg={ref['congestion']:.6f})")
    print(f"  inc proxy = {ipc.proxy:.6f}  (wl={ipc.wirelength:.6f} dn={ipc.density:.6f} cg={ipc.congestion:.6f})")
    assert abs(ipc.proxy - ref['proxy']) < 1e-6, "initial proxy mismatch"

    rng = random.Random(0)
    t_full = 0.0; t_inc = 0.0
    for it in range(n_random_moves):
        m = rng.randint(n_hard, ipc.nm - 1)
        x = rng.uniform(ipc.sizes[m, 0]/2, cw - ipc.sizes[m, 0]/2)
        y = rng.uniform(ipc.sizes[m, 1]/2, ch - ipc.sizes[m, 1]/2)

        t0 = time.time(); new_proxy = ipc.commit_move(m, x, y); t_inc += time.time() - t0

        full_pos[m, 0] = x; full_pos[m, 1] = y
        t0 = time.time(); ref = _full_proxy(full_pos, benchmark); t_full += time.time() - t0
        if abs(new_proxy - ref['proxy']) > 1e-5:
            print(f"  MISMATCH at it {it}: inc={new_proxy:.6f} ref={ref['proxy']:.6f} m={m}")
            print(f"    wl: inc={ipc.wirelength:.6f} ref={ref['wirelength']:.6f}")
            print(f"    dn: inc={ipc.density:.6f}    ref={ref['density']:.6f}")
            print(f"    cg: inc={ipc.congestion:.6f} ref={ref['congestion']:.6f}")
            return
    print(f"\n{n_random_moves} random commits all match (max abs ε < 1e-5).")
    print(f"  per-move cost  full={t_full/n_random_moves*1000:6.2f}ms   inc={t_inc/n_random_moves*1000:6.2f}ms   "
          f"speedup={t_full/max(t_inc,1e-9):.1f}×")

if __name__ == "__main__":
    import sys
    _selfcheck(sys.argv[1] if len(sys.argv) > 1 else "postlegal_ibm01.pt")
