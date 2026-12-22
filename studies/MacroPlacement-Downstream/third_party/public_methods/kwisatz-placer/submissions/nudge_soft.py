# June research snapshot and public release adaptation; see NOTICE and provenance.csv.


import argparse
import json
import os
import random
import sys
import tempfile
import time
import multiprocessing as _mp
from concurrent.futures import ProcessPoolExecutor, as_completed

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numba as _nb
import numpy as np
import torch

@_nb.njit(cache=True, fastmath=True)
def _cong_bins_nb(pos_x, pos_y, port_x, port_y, N,
                  pair_src, pair_snk,
                  pair_src_ox, pair_src_oy, pair_snk_ox, pair_snk_oy,
                  pair_w, gr, gc, bin_w, bin_h):

    P = pair_src.shape[0]
    H = np.zeros(gr * gc, dtype=np.float64)
    V = np.zeros(gr * gc, dtype=np.float64)
    for k in range(P):
        si = pair_src[k]; ti = pair_snk[k]
        if si < N:
            sx = pos_x[si] + pair_src_ox[k]; sy = pos_y[si] + pair_src_oy[k]
        else:
            sx = port_x[si - N] + pair_src_ox[k]; sy = port_y[si - N] + pair_src_oy[k]
        if ti < N:
            tx = pos_x[ti] + pair_snk_ox[k]; ty = pos_y[ti] + pair_snk_oy[k]
        else:
            tx = port_x[ti - N] + pair_snk_ox[k]; ty = port_y[ti - N] + pair_snk_oy[k]
        c_src = max(0, min(int(sx / bin_w), gc - 1))
        r_src = max(0, min(int(sy / bin_h), gr - 1))
        c_snk = max(0, min(int(tx / bin_w), gc - 1))
        r_snk = max(0, min(int(ty / bin_h), gr - 1))
        c_lo = min(c_src, c_snk); c_hi = max(c_src, c_snk)
        r_lo = min(r_src, r_snk); r_hi = max(r_src, r_snk)
        w = pair_w[k]
        for c in range(c_lo, c_hi):
            H[r_src * gc + c] += w
        for r in range(r_lo, r_hi):
            V[r * gc + c_snk] += w
    return H + V

_HERE = os.path.dirname(os.path.abspath(__file__))          
_ROOT = os.path.dirname(_HERE)                              
for _p in (_HERE, _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from proxy_cost import compute_proxy_cost
from macro_place.loader import load_benchmark_from_dir

from kwisatz_v2 import _build_nets
from incremental_proxy import IncrementalProxy

LIVE_DUMP_EVERY_S  = 1.0
ENABLE_FLIP        = os.environ.get("KWISATZ_ENABLE_FLIP", "1").strip().lower() not in {"0", "false", "no"}
PATIENCE_SECS      = float(os.environ.get("KWISATZ_NUDGE_PATIENCE_SECS", "20.0"))
PATIENCE_DELTA     = 0.00001   
MOVE_SIGMA         = float(os.environ.get("KWISATZ_MOVE_SIGMA", "1.0"))
TRIALS_PER_MACRO   = int(os.environ.get("KWISATZ_TRIALS_PER_MACRO", "1"))

def _fixed_nudge_iters() -> int:
    raw = os.environ.get("KWISATZ_NUDGE_FIXED_ITERS", "").strip()
    return int(raw) if raw else 0

@torch.no_grad()
def _np(x):

    if isinstance(x, np.ndarray):
        return x
    return x.detach().cpu().numpy()

def cong_bins(positions, N: int, gr: int, gc: int,
              bin_w: float, bin_h: float, pair_tensors) -> np.ndarray:

    pair_src, pair_snk, pair_src_off, pair_snk_off, pair_w, port_xy = pair_tensors
    pos_np = _np(positions)
    return _cong_bins_nb(
        np.ascontiguousarray(pos_np[:N, 0], dtype=np.float64),
        np.ascontiguousarray(pos_np[:N, 1], dtype=np.float64),
        np.ascontiguousarray(_np(port_xy)[:, 0], dtype=np.float64),
        np.ascontiguousarray(_np(port_xy)[:, 1], dtype=np.float64),
        N,
        _np(pair_src).astype(np.int64, copy=False),
        _np(pair_snk).astype(np.int64, copy=False),
        np.ascontiguousarray(_np(pair_src_off)[:, 0], dtype=np.float64),
        np.ascontiguousarray(_np(pair_src_off)[:, 1], dtype=np.float64),
        np.ascontiguousarray(_np(pair_snk_off)[:, 0], dtype=np.float64),
        np.ascontiguousarray(_np(pair_snk_off)[:, 1], dtype=np.float64),
        _np(pair_w).astype(np.float64, copy=False),
        gr, gc, float(bin_w), float(bin_h),
    )

def macro_bin(pos_xy: torch.Tensor, bin_w: float, bin_h: float,
              gr: int, gc: int) -> tuple[int, int]:
    c = int(np.clip(pos_xy[0].item() / bin_w, 0, gc - 1))
    r = int(np.clip(pos_xy[1].item() / bin_h, 0, gr - 1))
    return r, c

def _draw_panel(ax, bins, gr, gc, bw, bh, cw, ch, top_pct, vmax, title):

    grid = bins.reshape(gr, gc)
    thresh = float(np.partition(bins, -max(1, int(len(bins) * top_pct)))
                   [-max(1, int(len(bins) * top_pct))])

    ax.imshow(grid, origin="lower", extent=(0, cw, 0, ch),
              cmap="YlOrRd", vmin=0, vmax=vmax, aspect="auto")

    for r in range(gr):
        for c in range(gc):
            if grid[r, c] >= thresh and thresh > 0:
                ax.add_patch(Rectangle((c * bw, r * bh), bw, bh,
                                       fill=False, edgecolor="#5a0000",
                                       lw=0.7, alpha=0.95))

    ax.set_xlim(0, cw); ax.set_ylim(0, ch); ax.set_aspect("equal")
    ax.set_title(title, fontsize=10)
    ax.tick_params(labelsize=7)

def render_before_after(bins_before, bins_after, gr, gc, bw, bh, cw, ch,
                        top_pct, name, seed_idx, proxy_before, proxy_after,
                        out_path):

    vmax = max(float(bins_before.max()), float(bins_after.max()), 1.0)
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    _draw_panel(axes[0], bins_before, gr, gc, bw, bh, cw, ch, top_pct, vmax,
                f"BEFORE  proxy={proxy_before:.4f}  "
                f"top-{top_pct*100:.0f}% bins outlined")
    _draw_panel(axes[1], bins_after, gr, gc, bw, bh, cw, ch, top_pct, vmax,
                f"AFTER  proxy={proxy_after:.4f}  "
                f"Δ={proxy_before - proxy_after:+.4f}")
    plt.suptitle(f"{name} seed {seed_idx} — soft-macro greedy nudge "
                 f"(heatmap = proxy L-routing congestion)", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close(fig)

def nudge(snapshot_path: str, seed_idx: int | None = None,
          iters: int = 5, top_pct: float = 0.05,
          rng_seed: int = 0, verbose: bool = True,
          out_png: str | None = None,
          time_budget_sec: float | None = None,
          live_json_path: str | None = None,
          live_dump_every_sec: float = 1.0) -> dict:
    snap = torch.load(snapshot_path, weights_only=True)
    name      = snap["name"]
    all_pos   = snap["all_pos"]            
    sizes     = snap["sizes"]              
    fixed     = snap["fixed_mask"]         
    legal     = snap["legal"]              
    proxies   = snap["proxies"]            
    n_hard    = int(snap["n_hard"])
    cw, ch    = float(snap["cw"]), float(snap["ch"])
    gr, gc    = int(snap["gr"]), int(snap["gc"])
    bw, bh    = cw / gc, ch / gr
    N         = all_pos.shape[1]

    if seed_idx is None:

        masked = proxies.clone()
        masked[~legal] = float("inf")
        seed_idx = int(masked.argmin().item())

    if verbose:
        print(f"[nudge] benchmark={name}  seed={seed_idx}  "
              f"start_proxy={float(proxies[seed_idx]):.4f}  "
              f"grid={gr}x{gc}  bin={bw:.2f}x{bh:.2f}μm")

    bench_dir = f"external/MacroPlacement/Testcases/ICCAD04/{name}"
    benchmark, _ = load_benchmark_from_dir(bench_dir)

    cpu = torch.device("cpu")
    (_pin_mac, _pin_net, _fix_xy, _fix_net, _pin_offset,
     pair_src, pair_snk, pair_src_off, pair_snk_off, pair_w) = _build_nets(benchmark, cpu)
    port_xy = benchmark.port_positions.float()
    pair_tensors = (pair_src, pair_snk, pair_src_off, pair_snk_off, pair_w, port_xy)

    positions = all_pos[seed_idx].clone()                 

    full_pos = benchmark.macro_positions.clone()
    full_pos[:N] = positions
    ipc = IncrementalProxy(full_pos, benchmark)
    base_proxy = ipc.proxy
    if verbose:
        print(f"[nudge] re-evaluated start_proxy={base_proxy:.4f}  "
              f"(wl={ipc.wirelength:.3f} dn={ipc.density:.3f} cg={ipc.congestion:.3f})  "
              f"[incremental proxy]")

    rng = random.Random(rng_seed)

    moves = [(bw, 0.0), (-bw, 0.0), (0.0, bh), (0.0, -bh),
             (bw, bh),  (bw, -bh),  (-bw, bh), (-bw, -bh)]

    cur_proxy = base_proxy
    soft_idx_all = [i for i in range(n_hard, N) if not bool(fixed[i])]
    if verbose:
        print(f"[nudge] {len(soft_idx_all)} non-fixed soft macros eligible")

    bins_before = cong_bins(full_pos, N, gr, gc, bw, bh, pair_tensors)

    t_start = time.time()
    history: list[tuple[float, float]] = [(0.0, base_proxy)]   
    last_dump_t = 0.0
    fixed_iters = _fixed_nudge_iters()

    def _dump_live(force: bool = False):
        nonlocal last_dump_t
        if not live_json_path:
            return
        now = time.time()
        if not force and now - last_dump_t < live_dump_every_sec:
            return
        last_dump_t = now
        bins_now = cong_bins(full_pos, N, gr, gc, bw, bh, pair_tensors)
        payload = {
            "meta": {
                "name": name, "seed": seed_idx,
                "cw": cw, "ch": ch, "gr": gr, "gc": gc,
                "top_pct": top_pct,
                "n_eligible": len(soft_idx_all),
                "start_proxy": base_proxy,
                "time_budget_sec": time_budget_sec,
                "fixed_iters": fixed_iters,
            },
            "history":      history,
            "bins_initial": [int(round(v)) for v in bins_before.tolist()],
            "bins_now":     [int(round(v)) for v in bins_now.tolist()],
            "elapsed_sec":  now - t_start,
        }
        with tempfile.NamedTemporaryFile("w", dir=".", suffix=".tmp", delete=False) as f:
            json.dump(payload, f)
            tmp = f.name
        os.replace(tmp, live_json_path)

    _dump_live(force=True)

    if fixed_iters > 0:
        iters = fixed_iters
    elif time_budget_sec is not None:
        iters = 10**9   

    it = 0
    stop_now = False
    while it < iters and not stop_now:
        t0 = time.time()
        bins = cong_bins(full_pos, N, gr, gc, bw, bh, pair_tensors)

        candidates = list(soft_idx_all)
        rng.shuffle(candidates)

        if not candidates:
            if verbose:
                print(f"  [iter {it+1}] no eligible soft macros; stopping")
            break

        moved = 0
        evals = 0
        improvement = 0.0
        for i in candidates:
            x0, y0 = ipc.position(i)
            best_delta = 0.0
            best_choices: list[tuple[float, float]] = []
            for dx, dy in moves:
                nx = float(np.clip(x0 + dx, sizes[i, 0].item() / 2,
                                   cw - sizes[i, 0].item() / 2))
                ny = float(np.clip(y0 + dy, sizes[i, 1].item() / 2,
                                   ch - sizes[i, 1].item() / 2))
                if nx == x0 and ny == y0:
                    continue
                cand_proxy = ipc.try_proxy(i, nx, ny)
                evals += 1
                delta = cur_proxy - cand_proxy
                if delta > best_delta + 1e-9:
                    best_delta = delta
                    best_choices = [(nx, ny)]
                elif abs(delta - best_delta) < 1e-9 and best_delta > 0:
                    best_choices.append((nx, ny))
            if best_choices:
                nx, ny = rng.choice(best_choices)
                ipc.commit_move(i, nx, ny)
                full_pos[i, 0] = nx
                full_pos[i, 1] = ny
                cur_proxy -= best_delta
                improvement += best_delta
                moved += 1

            history.append((time.time() - t_start, cur_proxy))
            _dump_live()
            if fixed_iters <= 0 and time_budget_sec is not None and (time.time() - t_start) >= time_budget_sec:
                stop_now = True
                break

        dt = time.time() - t0
        if verbose:
            print(f"  [iter {it+1}]  cands={len(candidates):4d}  "
                  f"moved={moved:4d}  evals={evals:5d}  "
                  f"Δproxy={improvement:+.4f}  proxy={cur_proxy:.4f}  "
                  f"({dt:.1f}s, elapsed={time.time()-t_start:.0f}s)")
        it += 1
    _dump_live(force=True)

    if verbose:
        print(f"[nudge] FINAL  proxy={ipc.proxy:.4f}  "
              f"(wl={ipc.wirelength:.3f} dn={ipc.density:.3f} cg={ipc.congestion:.3f})  "
              f"Δ={base_proxy - ipc.proxy:+.4f}")

    final_cost = {"proxy": ipc.proxy, "wirelength": ipc.wirelength,
                  "density": ipc.density, "congestion": ipc.congestion}

    if out_png:
        bins_after = cong_bins(full_pos, N, gr, gc, bw, bh, pair_tensors)
        render_before_after(
            bins_before, bins_after, gr, gc, bw, bh, cw, ch,
            top_pct, name, seed_idx, base_proxy, float(final_cost["proxy"]),
            out_png,
        )
        if verbose:
            print(f"[nudge] wrote viz → {out_png}")

    return {
        "name": name, "seed": seed_idx,
        "start_proxy": base_proxy,
        "final_proxy": float(final_cost["proxy"]),
        "history": history,
        "final_pos": full_pos,
    }

def _set_single_threaded_blas():

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

def _to_numpy_safe(t):

    if hasattr(t, "detach"):
        return t.detach().cpu().numpy()
    return t

_BENCH_SCALAR_FIELDS = (
    "num_macros", "num_hard_macros", "num_nets", "plc_net_cnt",
    "canvas_width", "canvas_height",
    "grid_cols", "grid_rows",
    "hroutes_per_micron", "vroutes_per_micron",
    "hrouting_alloc", "vrouting_alloc",
    "name",
)
_BENCH_TENSOR_FIELDS = (
    "macro_positions", "macro_sizes", "macro_fixed",
    "port_positions", "net_weights",
)

_BENCH_LIST_OF_TENSOR_FIELDS = (
    "net_pin_nodes", "net_pin_offsets", "macro_pin_offsets",
)

def _benchmark_to_numpy(b):
    out = {}
    for f in _BENCH_SCALAR_FIELDS:
        out[f] = getattr(b, f, None)
    for f in _BENCH_TENSOR_FIELDS:
        out[f] = _to_numpy_safe(getattr(b, f))
    for f in _BENCH_LIST_OF_TENSOR_FIELDS:
        v = getattr(b, f, None) or []
        out[f] = [_to_numpy_safe(t) for t in v]
    return out

class _BenchmarkProxy:

    def __init__(self, d):
        for f in _BENCH_SCALAR_FIELDS:
            setattr(self, f, d.get(f))
        for f in _BENCH_TENSOR_FIELDS:
            v = d.get(f)
            setattr(self, f, torch.from_numpy(v) if isinstance(v, np.ndarray) else v)
        for f in _BENCH_LIST_OF_TENSOR_FIELDS:
            v = d.get(f) or []
            setattr(self, f, [torch.from_numpy(t) if isinstance(t, np.ndarray) else t
                              for t in v])

_SHARED_BEST_PROXY = None
_SHARED_BEST_TIME  = None
_SHARED_STOP_FLAG  = None
_SHARED_LOCK       = None

def _worker_init(best_proxy, best_time, stop_flag, lock):

    global _SHARED_BEST_PROXY, _SHARED_BEST_TIME, _SHARED_STOP_FLAG, _SHARED_LOCK
    _SHARED_BEST_PROXY = best_proxy
    _SHARED_BEST_TIME  = best_time
    _SHARED_STOP_FLAG  = stop_flag
    _SHARED_LOCK       = lock
    _set_single_threaded_blas()

def _nudge_worker(args: dict) -> dict:

    _set_single_threaded_blas()

    positions    = np.asarray(args["positions"], dtype=np.float64)
    benchmark    = args["benchmark"]
    if isinstance(benchmark, dict):
        benchmark = _BenchmarkProxy(benchmark)
    pair_tensors = tuple(
        torch.from_numpy(t) if isinstance(t, np.ndarray) else t
        for t in args["pair_tensors"]
    )
    sizes        = np.asarray(args["sizes"], dtype=np.float64)
    fixed_np     = np.asarray(args["fixed"], dtype=bool)
    fixed_t      = torch.from_numpy(fixed_np)
    n_hard       = int(args["n_hard"])
    gr, gc       = int(args["gr"]), int(args["gc"])
    cw, ch       = float(args["cw"]), float(args["ch"])
    bw, bh       = cw / gc, ch / gr
    time_budget  = float(args["time_budget_sec"])
    fixed_iters  = _fixed_nudge_iters()
    rng_seed     = int(args["rng_seed"])
    seed_idx     = int(args["seed_idx"])
    live_path    = args.get("live_dump_path")   

    full_pos = benchmark.macro_positions.numpy().astype(np.float64).copy()
    full_pos[: positions.shape[0]] = positions
    ipc = IncrementalProxy(full_pos, benchmark)
    full_pos_t = torch.from_numpy(full_pos)
    base_proxy = ipc.proxy
    flip_hits = 0    

    rng = random.Random(rng_seed)

    def _gen_moves():

        out = []
        for _ in range(TRIALS_PER_MACRO):
            dx_cells = rng.gauss(0.0, MOVE_SIGMA)
            dy_cells = rng.gauss(0.0, MOVE_SIGMA)
            out.append((dx_cells * bw, dy_cells * bh))
        return out

    iters_done = 0
    t_start    = time.time()
    last_live  = 0.0
    last_bins  = None

    history: list = [(0.0, float(base_proxy))]

    soft_idx_all = [i for i in range(n_hard, ipc.nm) if not bool(fixed_t[i])]

    def _maybe_dump_live(latest_bins=None):
        nonlocal last_live
        if not live_path: return
        now = time.time()
        if now - last_live < LIVE_DUMP_EVERY_S: return
        last_live = now
        N_full = ipc.positions.shape[0]
        payload = {
            "seed_idx":  seed_idx,
            "iter":      iters_done,
            "elapsed":   now - t_start,
            "proxy":     round(float(ipc.proxy), 4),
            "wl":        round(float(ipc.wirelength), 4),
            "dn":        round(float(ipc.density), 4),
            "cg":        round(float(ipc.congestion), 4),
            "history":   [(round(t, 2), round(p, 4)) for t, p in history],
            "flip_hits": flip_hits,
            "xs":        [round(float(p), 1) for p in ipc.positions[:N_full, 0]],
            "ys":        [round(float(p), 1) for p in ipc.positions[:N_full, 1]],
        }
        if latest_bins is not None:
            payload["cong_bins"] = [int(round(v)) for v in latest_bins.tolist()]
        try:
            with tempfile.NamedTemporaryFile("w", dir=os.path.dirname(live_path) or ".",
                                              suffix=".tmp", delete=False) as f:
                json.dump(payload, f); tmp = f.name
            os.replace(tmp, live_path)
        except Exception:
            pass

    _maybe_dump_live()

    while True:
        if fixed_iters > 0:
            if iters_done >= fixed_iters:
                break
        elif (time.time() - t_start) >= time_budget:
            break
        bins = cong_bins(full_pos_t, ipc.nm, gr, gc, bw, bh, pair_tensors)
        last_bins = bins
        candidates = list(soft_idx_all)
        rng.shuffle(candidates)
        if not candidates:
            break
        moved = 0
        for i in candidates:
            x0, y0 = ipc.position(i)
            base_p = ipc.proxy
            best_delta = 0.0
            best_choices: list[tuple[float, float]] = []
            for dx, dy in _gen_moves():
                nx = float(np.clip(x0 + dx, sizes[i, 0] / 2, cw - sizes[i, 0] / 2))
                ny = float(np.clip(y0 + dy, sizes[i, 1] / 2, ch - sizes[i, 1] / 2))
                if nx == x0 and ny == y0:
                    continue
                cand = ipc.try_proxy(i, nx, ny)
                delta = base_p - cand
                if delta > best_delta + 1e-9:
                    best_delta = delta
                    best_choices = [(nx, ny)]
                elif abs(delta - best_delta) < 1e-9 and best_delta > 0:
                    best_choices.append((nx, ny))
            if best_choices:
                nx, ny = rng.choice(best_choices)
                ipc.commit_move(i, nx, ny)
                full_pos_t[i, 0] = nx
                full_pos_t[i, 1] = ny
                moved += 1
                history.append((time.time() - t_start, float(ipc.proxy)))
            _maybe_dump_live(latest_bins=bins)
            if fixed_iters <= 0 and (time.time() - t_start) >= time_budget:
                break

        flipped = 0
        if ENABLE_FLIP:
            macro_fixed_t = benchmark.macro_fixed
            for m in range(n_hard):
                if bool(macro_fixed_t[m]):
                    continue
                base_p = ipc.proxy
                p_fn = ipc.try_flip(m, "x")
                p_fs = ipc.try_flip(m, "y")
                ipc.commit_flip(m, "x"); ipc.commit_flip(m, "y")
                p_s = ipc.proxy
                ipc.commit_flip(m, "y"); ipc.commit_flip(m, "x")
                best_orient = "N"
                best_p = base_p
                for orient, p in (("FN", p_fn), ("FS", p_fs), ("S", p_s)):
                    if p < best_p - 1e-9:
                        best_p = p
                        best_orient = orient
                if best_orient == "FN":
                    ipc.commit_flip(m, "x"); flipped += 1
                elif best_orient == "FS":
                    ipc.commit_flip(m, "y"); flipped += 1
                elif best_orient == "S":
                    ipc.commit_flip(m, "x"); ipc.commit_flip(m, "y"); flipped += 1
                if flipped > 0:
                    history.append((time.time() - t_start, float(ipc.proxy)))
            flip_hits += flipped

        iters_done += 1

        if fixed_iters <= 0 and _SHARED_BEST_PROXY is not None:
            now = time.time()
            stop_now = False
            with _SHARED_LOCK:
                if ipc.proxy < _SHARED_BEST_PROXY.value - PATIENCE_DELTA:
                    _SHARED_BEST_PROXY.value = float(ipc.proxy)
                    _SHARED_BEST_TIME.value  = now
                elif (now - _SHARED_BEST_TIME.value) >= PATIENCE_SECS:
                    if _SHARED_STOP_FLAG.value == 0:
                        _SHARED_STOP_FLAG.value = 1
                    stop_now = True
                elif _SHARED_STOP_FLAG.value:
                    stop_now = True
            if stop_now:
                break

    last_live = 0.0
    _maybe_dump_live(latest_bins=last_bins)

    return {
        "seed_idx":   seed_idx,
        "start_proxy": base_proxy,
        "proxy":       ipc.proxy,
        "wirelength":  ipc.wirelength,
        "density":     ipc.density,
        "congestion":  ipc.congestion,
        "iters":       iters_done,
        "elapsed":     time.time() - t_start,
        "history":     history,        
        "flip_hits":   flip_hits,
        "positions":   ipc.all_positions().tolist(),

        "orientations": ipc.orientation_strings(),
    }

def parallel_nudge(jobs, benchmark, pair_tensors, sizes, fixed, n_hard,
                   gr, gc, cw, ch, n_workers, time_budget_sec):

    try:
        torch.multiprocessing.set_sharing_strategy("file_system")
    except (RuntimeError, AttributeError):
        pass

    bench_np = _benchmark_to_numpy(benchmark)
    pair_np = tuple(_to_numpy_safe(t) for t in pair_tensors)

    payloads = [
        dict(
            positions=j["positions"],
            benchmark=bench_np,
            pair_tensors=pair_np,
            sizes=sizes,
            fixed=fixed,
            n_hard=n_hard,
            gr=gr, gc=gc, cw=cw, ch=ch,
            time_budget_sec=time_budget_sec,
            rng_seed=j["seed_idx"],
            seed_idx=j["seed_idx"],
            live_dump_path=j.get("live_dump_path"),
        )
        for j in jobs
    ]
    results: list[dict] = []

    ctx = _mp.get_context("spawn")

    shared_best_proxy = ctx.Value('d', float('inf'))
    shared_best_time  = ctx.Value('d', time.time())
    shared_stop_flag  = ctx.Value('i', 0)
    shared_lock       = ctx.Lock()
    with ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=ctx,
        initializer=_worker_init,
        initargs=(shared_best_proxy, shared_best_time,
                  shared_stop_flag, shared_lock),
    ) as ex:
        futures = [ex.submit(_nudge_worker, p) for p in payloads]
        for f in as_completed(futures):
            try:
                results.append(f.result())
            except Exception as e:
                print(f"  [nudge worker] failed: {type(e).__name__}: {e}")
    return results

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshot")
    ap.add_argument("--seed", type=int, default=None,
                    help="Seed index (default: best by proxy)")
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--top-pct", type=float, default=0.05)
    ap.add_argument("--rng-seed", type=int, default=0)
    ap.add_argument("--out", default=None,
                    help="PNG path for before/after viz (default: nudge_<name>_seed<idx>.png)")
    ap.add_argument("--time-budget", type=float, default=None,
                    help="Run for this many seconds (overrides --iters)")
    ap.add_argument("--live-json", default="nudge_metrics.json",
                    help="Path to write live metrics JSON for nudge_plot.html")
    ap.add_argument("--no-live", action="store_true",
                    help="Disable live JSON dumps")
    args = ap.parse_args()
    out_png = args.out
    if out_png is None:

        snap = torch.load(args.snapshot, weights_only=True)
        nm = snap["name"]
        sidx = args.seed
        if sidx is None:
            masked = snap["proxies"].clone()
            masked[~snap["legal"]] = float("inf")
            sidx = int(masked.argmin().item())
        out_png = f"nudge_{nm}_seed{sidx}.png"
    live_path = None if args.no_live else args.live_json
    nudge(args.snapshot, seed_idx=args.seed, iters=args.iters,
          top_pct=args.top_pct, rng_seed=args.rng_seed,
          out_png=out_png, time_budget_sec=args.time_budget,
          live_json_path=live_path)

if __name__ == "__main__":
    main()
