# June research snapshot and public release adaptation; see NOTICE and provenance.csv.


import math
import numpy as np

def compute_proxy_cost(positions, benchmark,
                       hrouting_alloc: float = None,
                       vrouting_alloc: float = None,
                       smooth_range: int = 2) -> dict:

    if hrouting_alloc is None:
        hrouting_alloc = float(getattr(benchmark, "hrouting_alloc", 0.0))
    if vrouting_alloc is None:
        vrouting_alloc = float(getattr(benchmark, "vrouting_alloc", 0.0))
    pos = _to_np(positions)
    wl  = _wirelength_cost(pos, benchmark)
    dn  = _density_cost(pos, benchmark)
    cg  = _congestion_cost(pos, benchmark, hrouting_alloc, vrouting_alloc, smooth_range)
    return {
        'proxy':       wl + 0.5 * dn + 0.5 * cg,
        'wirelength':  wl,
        'density':     dn,
        'congestion':  cg,
    }

def _to_np(x):

    if hasattr(x, 'cpu'):
        return x.detach().cpu().numpy()
    return np.asarray(x)

def _pin_positions(pos, benchmark):

    nm = int(benchmark.num_macros)
    port_pos = _to_np(benchmark.port_positions).astype(np.float32)

    pin_pos_list = []
    pin_start_list = [0]
    for net_idx, net_pins in enumerate(benchmark.net_pin_nodes):
        net_pins_np = (net_pins.cpu().numpy() if hasattr(net_pins, "cpu")
                       else np.asarray(net_pins)).astype(np.int64)
        net_offs = benchmark.net_pin_offsets[net_idx]
        net_offs_np = (net_offs.cpu().numpy() if hasattr(net_offs, "cpu")
                       else np.asarray(net_offs)).astype(np.float32)
        for k in range(net_pins_np.shape[0]):
            o = int(net_pins_np[k, 0])
            dx, dy = float(net_offs_np[k, 0]), float(net_offs_np[k, 1])
            if o < nm:
                pin_pos_list.append((pos[o, 0] + dx, pos[o, 1] + dy))
            else:
                pp = port_pos[o - nm]
                pin_pos_list.append((pp[0] + dx, pp[1] + dy))
        pin_start_list.append(len(pin_pos_list))

    pin_pos = (np.asarray(pin_pos_list, dtype=np.float32)
               if pin_pos_list else np.zeros((0, 2), dtype=np.float32))
    pin_start = np.asarray(pin_start_list, dtype=np.int64)
    return pin_pos, pin_start

def _wirelength_cost(pos, benchmark) -> float:

    num_nets = int(benchmark.num_nets)
    if num_nets == 0:
        return 0.0

    W, H = float(benchmark.canvas_width), float(benchmark.canvas_height)
    pin_pos, pin_start = _pin_positions(pos, benchmark)
    nw = _to_np(benchmark.net_weights)

    if pin_pos.shape[0] == 0:
        return 0.0

    total_hpwl = 0.0
    for nid in range(num_nets):
        s, e = int(pin_start[nid]), int(pin_start[nid + 1])
        if e - s < 2:
            continue
        xs = pin_pos[s:e, 0]
        ys = pin_pos[s:e, 1]
        total_hpwl += float(nw[nid]) * (
            (xs.max() - xs.min()) + (ys.max() - ys.min())
        )

    plc_net_cnt = int(getattr(benchmark, "plc_net_cnt", 0)) or num_nets
    return total_hpwl / ((W + H) * float(plc_net_cnt))

def _density_cost(pos, benchmark) -> float:

    nm    = int(benchmark.num_macros)
    W, H  = float(benchmark.canvas_width), float(benchmark.canvas_height)
    gc, gr = int(benchmark.grid_cols), int(benchmark.grid_rows)
    gw, gh = W / gc, H / gr
    cell_area = gw * gh

    sizes = _to_np(benchmark.macro_sizes)
    grid  = np.zeros(gr * gc, dtype=np.float64)

    for i in range(nm):
        mx, my = float(pos[i, 0]), float(pos[i, 1])
        mw, mh = float(sizes[i, 0]), float(sizes[i, 1])
        x_lo, x_hi = mx - mw / 2, mx + mw / 2
        y_lo, y_hi = my - mh / 2, my + mh / 2

        c_lo = max(0, min(int(x_lo / gw), gc - 1))
        c_hi = max(0, min(int(x_hi / gw), gc - 1))
        r_lo = max(0, min(int(y_lo / gh), gr - 1))
        r_hi = max(0, min(int(y_hi / gh), gr - 1))

        for r in range(r_lo, r_hi + 1):
            y_ov = min(y_hi, (r + 1) * gh) - max(y_lo, r * gh)
            if y_ov <= 0:
                continue
            for c in range(c_lo, c_hi + 1):
                x_ov = min(x_hi, (c + 1) * gw) - max(x_lo, c * gw)
                if x_ov <= 0:
                    continue
                grid[r * gc + c] += x_ov * y_ov

    grid /= cell_area
    occupied = np.sort(grid[grid > 0])[::-1]
    if len(occupied) == 0:
        return 0.0
    if gr * gc < 10:
        return 0.5 * float(occupied.mean())
    top_n = max(1, math.floor(gr * gc * 0.1))
    return 0.5 * float(occupied[:top_n].mean())

def _gcell(x, y, gw, gh, gc, gr):

    x32 = float(np.float32(x)); y32 = float(np.float32(y))
    row = max(0, min(math.floor(y32 / gh), gr - 1))
    col = max(0, min(math.floor(x32 / gw), gc - 1))
    return row, col

def _congestion_cost(pos, benchmark,
                     hrouting_alloc: float,
                     vrouting_alloc: float,
                     smooth_range: int) -> float:

    nm     = int(benchmark.num_macros)
    n_hard = int(benchmark.num_hard_macros)
    W, H   = float(benchmark.canvas_width), float(benchmark.canvas_height)
    gc, gr = int(benchmark.grid_cols), int(benchmark.grid_rows)
    gw, gh = W / gc, H / gr

    g_h_routes = gh * float(benchmark.hroutes_per_micron)
    g_v_routes = gw * float(benchmark.vroutes_per_micron)

    H_cong = np.zeros(gr * gc, dtype=np.float64)
    V_cong = np.zeros(gr * gc, dtype=np.float64)
    H_mac  = np.zeros(gr * gc, dtype=np.float64)
    V_mac  = np.zeros(gr * gc, dtype=np.float64)

    nw      = _to_np(benchmark.net_weights)
    sizes   = _to_np(benchmark.macro_sizes)
    pin_pos, pin_start = _pin_positions(pos, benchmark)

    for nid in range(int(benchmark.num_nets)):
        s, e = int(pin_start[nid]), int(pin_start[nid + 1])
        if e - s < 2:
            continue
        weight = float(nw[nid])

        gcells = []
        for k in range(s, e):
            r, c = _gcell(float(pin_pos[k, 0]), float(pin_pos[k, 1]), gw, gh, gc, gr)
            gcells.append((r, c))
        unique = list(dict.fromkeys(gcells))
        if len(unique) == 1:
            continue
        source = unique[0]
        if len(unique) == 2:
            _route_two_pin(H_cong, V_cong, gc, source, unique[1], weight)
        elif len(unique) == 3:
            _route_three_pin(H_cong, V_cong, gc, set(unique), weight)
        else:
            for sink in unique[1:]:
                _route_two_pin(H_cong, V_cong, gc, source, sink, weight)

    if hrouting_alloc > 0 or vrouting_alloc > 0:
        for i in range(n_hard):
            mx, my = float(pos[i, 0]), float(pos[i, 1])
            mw, mh = float(sizes[i, 0]), float(sizes[i, 1])
            _macro_route_over_grid(H_mac, V_mac, gc, gr, gw, gh,
                                   mx, my, mw, mh,
                                   hrouting_alloc, vrouting_alloc)

    if g_h_routes > 0:
        H_cong /= g_h_routes
        H_mac  /= g_h_routes
    if g_v_routes > 0:
        V_cong /= g_v_routes
        V_mac  /= g_v_routes

    if smooth_range > 0:
        H_cong = _smooth_h(H_cong, gc, gr, smooth_range)
        V_cong = _smooth_v(V_cong, gc, gr, smooth_range)

    H_total = H_cong + H_mac
    V_total = V_cong + V_mac

    return _abu(np.concatenate([V_total, H_total]), 0.05)

def _route_two_pin(H, V, gc, src, snk, weight):
    r_src, c_src = src
    r_snk, c_snk = snk
    c_lo, c_hi = min(c_src, c_snk), max(c_src, c_snk)
    r_lo, r_hi = min(r_src, r_snk), max(r_src, r_snk)
    for c in range(c_lo, c_hi):
        H[r_src * gc + c] += weight
    for r in range(r_lo, r_hi):
        V[r * gc + c_snk] += weight

def _route_three_pin(H, V, gc, gcells_set, weight):
    gcells = sorted(gcells_set, key=lambda x: (x[1], x[0]))
    y1, x1 = gcells[0]
    y2, x2 = gcells[1]
    y3, x3 = gcells[2]

    if x1 < x2 < x3 and min(y1, y3) < y2 < max(y1, y3):
        _l_routing(H, V, gc, gcells, weight)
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
        _t_routing(H, V, gc, gcells, weight)

def _l_routing(H, V, gc, gcells, weight):
    y1, x1 = gcells[0]; y2, x2 = gcells[1]; y3, x3 = gcells[2]
    for c in range(x1, x2):
        H[y1 * gc + c] += weight
    for c in range(x2, x3):
        H[y2 * gc + c] += weight
    for r in range(min(y1, y2), max(y1, y2)):
        V[r * gc + x2] += weight
    for r in range(min(y2, y3), max(y2, y3)):
        V[r * gc + x3] += weight

def _t_routing(H, V, gc, gcells, weight):
    gcells_s = sorted(gcells)
    y1, x1 = gcells_s[0]; y2, x2 = gcells_s[1]; y3, x3 = gcells_s[2]
    xmin, xmax = min(x1, x2, x3), max(x1, x2, x3)
    for c in range(xmin, xmax):
        H[y2 * gc + c] += weight
    for r in range(min(y1, y2), max(y1, y2)):
        V[r * gc + x1] += weight
    for r in range(min(y2, y3), max(y2, y3)):
        V[r * gc + x3] += weight

def _macro_route_over_grid(H_mac, V_mac, gc, gr, gw, gh,
                            mod_x, mod_y, mod_w, mod_h,
                            hrouting_alloc, vrouting_alloc):
    x_lo, x_hi = mod_x - mod_w / 2, mod_x + mod_w / 2
    y_lo, y_hi = mod_y - mod_h / 2, mod_y + mod_h / 2

    _f32 = lambda v: float(np.float32(v))
    bl_row = max(0, min(math.floor(_f32(y_lo) / gh), gr - 1))
    bl_col = max(0, min(math.floor(_f32(x_lo) / gw), gc - 1))
    ur_row = max(0, min(math.floor(_f32(y_hi) / gh), gr - 1))
    ur_col = max(0, min(math.floor(_f32(x_hi) / gw), gc - 1))

    partial_v = False
    partial_h = False

    for r in range(bl_row, ur_row + 1):
        cy_lo, cy_hi = r * gh, (r + 1) * gh
        for c in range(bl_col, ur_col + 1):
            cx_lo, cx_hi = c * gw, (c + 1) * gw
            x_ov = max(0.0, min(x_hi, cx_hi) - max(x_lo, cx_lo))
            y_ov = max(0.0, min(y_hi, cy_hi) - max(y_lo, cy_lo))
            if ur_row != bl_row:
                if ((r == bl_row or r == ur_row) and abs(y_ov - gh) > 1e-5):
                    partial_v = True
            if ur_col != bl_col:
                if ((c == bl_col or c == ur_col) and abs(x_ov - gw) > 1e-5):
                    partial_h = True

            if x_ov > 0.0 and y_ov > 0.0:
                V_mac[r * gc + c] += x_ov * vrouting_alloc
                H_mac[r * gc + c] += y_ov * hrouting_alloc

    if partial_v:
        cy_lo_ur, cy_hi_ur = ur_row * gh, (ur_row + 1) * gh
        y_ov_ur = max(0.0, min(y_hi, cy_hi_ur) - max(y_lo, cy_lo_ur))
        for c in range(bl_col, ur_col + 1):
            cx_lo, cx_hi = c * gw, (c + 1) * gw
            x_ov = max(0.0, min(x_hi, cx_hi) - max(x_lo, cx_lo))
            if x_ov > 0.0 and y_ov_ur > 0.0:
                V_mac[ur_row * gc + c] -= x_ov * vrouting_alloc

    if partial_h:
        cx_lo_ur, cx_hi_ur = ur_col * gw, (ur_col + 1) * gw
        x_ov_ur = max(0.0, min(x_hi, cx_hi_ur) - max(x_lo, cx_lo_ur))
        for r in range(bl_row, ur_row + 1):
            cy_lo, cy_hi = r * gh, (r + 1) * gh
            y_ov = max(0.0, min(y_hi, cy_hi) - max(y_lo, cy_lo))
            if x_ov_ur > 0.0 and y_ov > 0.0:
                H_mac[r * gc + ur_col] -= y_ov * hrouting_alloc

def _smooth_v(cong, gc, gr, sr):
    out = np.zeros_like(cong)
    for row in range(gr):
        for col in range(gc):
            lp = max(0, col - sr)
            rp = min(gc - 1, col + sr)
            cnt = rp - lp + 1
            val = cong[row * gc + col] / cnt
            out[row * gc + lp: row * gc + rp + 1] += val
    return out

def _smooth_h(cong, gc, gr, sr):
    out = np.zeros_like(cong)
    for row in range(gr):
        for col in range(gc):
            lp = max(0, row - sr)
            up = min(gr - 1, row + sr)
            cnt = up - lp + 1
            val = cong[row * gc + col] / cnt
            for r in range(lp, up + 1):
                out[r * gc + col] += val
    return out

def _abu(arr, frac):
    s = np.sort(arr)[::-1]
    cnt = math.floor(len(s) * frac)
    if cnt == 0:
        return float(s[0]) if len(s) > 0 else 0.0
    return float(s[:cnt].mean())
