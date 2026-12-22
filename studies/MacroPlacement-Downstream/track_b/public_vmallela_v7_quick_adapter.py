from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
from typing import Any

import torch


REPO = Path(__file__).resolve().parents[1]
METHOD_DIR = REPO / "third_party/public_methods/vmallela-macro-place/submissions/vmallela_v7"
PUBLIC = METHOD_DIR / "placer.py"

_FIXED_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "PYTHONHASHSEED": "42",
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    "PLACER_BASE_SEED": "42",
    "PLACER_TOTAL_BUDGET": "900",
    "PLACER_V6_WORKERS": "1",
    "PLACER_V6_GPU_WORKERS": "0",
    "PLACER_V6_CONSENSUS": "0",
    "PLACER_SA_T0": "0.00005",
    "PLACER_ESC_HARD_DESTROY": "80",
    "PLACER_V7_LAPLACIAN": "1",
    "PLACER_V7_LAPLACIAN_PASSES": "2",
    "PLACER_V7_LAPLACIAN_BUDGET_FRAC": "0.04",
    "PLACER_V7_BASIN_HOPS": "0",
    "PLACER_V7_ADAM": "0",
    "PLACER_V7_EVICT": "0",
    "PLACER_V7_SINKHORN": "0",
    "PLACER_V7_HESSIAN": "0",
}


def _load_public_module() -> Any:
    for key, value in _FIXED_ENV.items():
        os.environ.setdefault(key, value)
    paths = [
        METHOD_DIR,
        METHOD_DIR.parent / "vmallela",
        METHOD_DIR.parent / "vmallela_v2",
        METHOD_DIR.parent / "vmallela_v6",
        REPO,
    ]
    for path in reversed(paths):
        raw = str(path)
        if raw not in sys.path:
            sys.path.insert(0, raw)
    spec = importlib.util.spec_from_file_location("track_b_public_vmallela_v7_quick", str(PUBLIC))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load {PUBLIC}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_VMALLELA = _load_public_module()


def _clamp_to_canvas(placement: torch.Tensor, benchmark: Any) -> torch.Tensor:
    out = placement.detach().cpu().to(torch.float32).clone()
    n_macros = min(int(getattr(benchmark, "num_macros", out.shape[0])), int(out.shape[0]))
    if n_macros <= 0:
        return out

    sizes = benchmark.macro_sizes.detach().cpu().to(torch.float32)[:n_macros]
    fixed = benchmark.macro_fixed.detach().cpu().to(torch.bool)[:n_macros]
    half = sizes * 0.5
    movable = ~fixed
    eps = torch.tensor(1.0e-4, dtype=out.dtype)
    if bool(movable.any()):
        coords = out[:n_macros]
        x = coords[:, 0]
        y = coords[:, 1]
        x[movable] = torch.maximum(x[movable], half[:, 0][movable] + eps)
        x[movable] = torch.minimum(
            x[movable],
            torch.tensor(float(benchmark.canvas_width), dtype=out.dtype) - half[:, 0][movable] - eps,
        )
        y[movable] = torch.maximum(y[movable], half[:, 1][movable] + eps)
        y[movable] = torch.minimum(
            y[movable],
            torch.tensor(float(benchmark.canvas_height), dtype=out.dtype) - half[:, 1][movable] - eps,
        )
    if bool(fixed.any()):
        out[:n_macros][fixed] = benchmark.macro_positions.detach().cpu().to(torch.float32)[:n_macros][fixed]
    return out


class PublicVmallelaV7QuickAdapter:
    def __init__(self) -> None:
        for key, value in _FIXED_ENV.items():
            os.environ.setdefault(key, value)
        self._placer = _VMALLELA.OptimalPlacer(seed=int(os.environ["PLACER_BASE_SEED"]))

    def place(self, benchmark: Any) -> torch.Tensor:
        return _clamp_to_canvas(self._placer.place(benchmark), benchmark)
