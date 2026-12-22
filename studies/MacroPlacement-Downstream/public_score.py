"""Optional bridge to the included challenge scorer. Supply a trusted BENCHMARK_DIR."""
import os
from pathlib import Path

import torch


def _same_inputs(loaded, benchmark):
    for field in ("macro_names","canvas_width","canvas_height","num_nets","grid_rows",
                  "grid_cols","hroutes_per_micron","vroutes_per_micron","num_hard_macros",
                  "num_soft_macros","hard_macro_indices","soft_macro_indices"):
        if getattr(loaded,field)!=getattr(benchmark,field):
            return False
    for field in ("macro_sizes","macro_fixed","net_weights","port_positions"):
        if not torch.equal(getattr(loaded,field),getattr(benchmark,field).detach().cpu()):
            return False
    for field in ("macro_pin_offsets","net_nodes","net_pin_nodes"):
        a,b=getattr(loaded,field),getattr(benchmark,field)
        if len(a)!=len(b) or any(not torch.equal(x,y.detach().cpu()) for x,y in zip(a,b)):
            return False
    fixed=loaded.macro_fixed
    return torch.equal(loaded.macro_positions[fixed],benchmark.macro_positions.detach().cpu()[fixed])


def _try_load_exact_context(benchmark):
    from macro_place.loader import load_benchmark_from_dir
    folder = os.environ.get("BENCHMARK_DIR")
    if not folder:
        return None, None, "BENCHMARK_DIR not set"
    loaded, plc = load_benchmark_from_dir(str(Path(folder).resolve()))
    if not _same_inputs(loaded,benchmark):
        return None, None, "benchmark mismatch"
    return loaded, plc, "public challenge loader"


def _exact_proxy(placement, benchmark, plc):
    from macro_place.objective import compute_proxy_cost
    from macro_place.utils import validate_placement
    if not validate_placement(placement, benchmark)[0]:
        return None
    result = compute_proxy_cost(placement, benchmark, plc)
    return None if result["overlap_count"] else float(result["proxy_cost"])
