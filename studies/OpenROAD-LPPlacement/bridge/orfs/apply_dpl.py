#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

BRIDGE_DIR = Path(__file__).resolve().parents[1]
if str(BRIDGE_DIR) not in sys.path:
    sys.path.insert(0, str(BRIDGE_DIR))

from orfs.common import load_design_from_odb, openroad_shas, write_json
from orfs.measure_dpl import DPL_MEASURE_SCHEMA, DPLMaps, load_manifest, load_maps


APPLY_SCHEMA = "gpu-boyd.dpl.apply.v0"
HOOK_SCHEMA = "gpu-boyd.m1.dpl.pre-detail-place-hook.v0"
DEFAULT_HOOK_REPORT_NAME = "gpu_boyd_m1dpl_pre_detail_place_hook.rpt"


@dataclass(frozen=True)
class PlacementArrays:
    cell_names: np.ndarray
    cell_left_site: np.ndarray
    cell_row: np.ndarray
    displacement_microns: np.ndarray


@dataclass(frozen=True)
class RowFragment:
    index: int
    name: str
    x0_site: int
    x1_site: int
    y_dbu: int
    orient: str


@dataclass(frozen=True)
class PlacementRecord:
    name: str
    left_site: int
    row_index: int
    width_sites: int
    x_dbu: int
    y_dbu: int
    orient: str
    source_index: int = -1
    displacement_microns: float | None = None


@dataclass(frozen=True)
class PlacementSelection:
    indices: np.ndarray
    summary: dict[str, Any]


def load_placements(path: Path) -> PlacementArrays:
    with np.load(path, allow_pickle=False) as data:
        schema = str(data["schema"])
        if schema != DPL_MEASURE_SCHEMA:
            raise ValueError(f"Unsupported placement schema {schema!r}")
        return PlacementArrays(
            cell_names=data["cell_names"].astype(str),
            cell_left_site=np.asarray(data["cell_left_site"], dtype=float),
            cell_row=np.asarray(data["cell_row"], dtype=np.int64),
            displacement_microns=np.asarray(data["displacement_microns"], dtype=float),
        )


def non_negative_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0.0:
        raise argparse.ArgumentTypeError(f"expected a non-negative finite number, got {value!r}")
    return parsed


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}")
    return parsed


def load_cell_name_set(path: Path) -> set[str]:
    names: set[str] = set()
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        names.add(line)
    return names


def displacement_stats(values: np.ndarray) -> dict[str, Any]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return {
        "count": int(finite.size),
        "total_microns": float(np.sum(finite)) if finite.size else 0.0,
        "max_microns": float(np.max(finite)) if finite.size else None,
        "mean_microns": float(np.mean(finite)) if finite.size else None,
    }


def select_placement_indices(
    placements: PlacementArrays,
    *,
    max_displacement_microns: float | None = None,
    min_displacement_microns: float | None = None,
    max_records: int | None = None,
    include_cell_names: set[str] | None = None,
    exclude_cell_names: set[str] | None = None,
) -> PlacementSelection:
    if max_displacement_microns is not None and max_displacement_microns < 0.0:
        raise ValueError("max displacement filter must be non-negative")
    if min_displacement_microns is not None and min_displacement_microns < 0.0:
        raise ValueError("min displacement filter must be non-negative")
    if (
        max_displacement_microns is not None
        and min_displacement_microns is not None
        and min_displacement_microns > max_displacement_microns
    ):
        raise ValueError("min displacement filter cannot exceed max displacement filter")
    if max_records is not None and max_records <= 0:
        raise ValueError("max record filter must be positive")

    total_count = len(placements.cell_names)
    mask = np.ones(total_count, dtype=bool)
    finite = np.isfinite(placements.displacement_microns)
    criteria: dict[str, Any] = {}
    cell_names = placements.cell_names.astype(str)

    if include_cell_names is not None:
        include_mask = np.isin(cell_names, list(include_cell_names))
        mask &= include_mask
        criteria["include_cell_list_count"] = len(include_cell_names)
        criteria["include_cell_list_matched_count"] = int(np.count_nonzero(include_mask))
    if exclude_cell_names is not None:
        exclude_mask = np.isin(cell_names, list(exclude_cell_names))
        mask &= ~exclude_mask
        criteria["exclude_cell_list_count"] = len(exclude_cell_names)
        criteria["exclude_cell_list_matched_count"] = int(np.count_nonzero(exclude_mask))

    if max_displacement_microns is not None:
        mask &= finite & (placements.displacement_microns <= max_displacement_microns + 1e-9)
        criteria["max_displacement_microns"] = max_displacement_microns
    if min_displacement_microns is not None:
        mask &= finite & (placements.displacement_microns >= min_displacement_microns - 1e-9)
        criteria["min_displacement_microns"] = min_displacement_microns

    indices = np.nonzero(mask)[0].astype(np.int64)
    pre_cap_count = int(indices.size)
    if max_records is not None and indices.size > max_records:
        ranked = np.argsort(placements.displacement_microns[indices], kind="stable")
        indices = np.sort(indices[ranked[:max_records]]).astype(np.int64)
        criteria["max_records"] = max_records

    mode = "all" if not criteria else "filtered"
    summary = {
        "mode": mode,
        "criteria": criteria,
        "input_count": int(total_count),
        "pre_cap_selected_count": pre_cap_count,
        "selected_count": int(indices.size),
        "skipped_by_selection": int(total_count - indices.size),
        "input_displacement": displacement_stats(placements.displacement_microns),
        "selected_displacement": displacement_stats(placements.displacement_microns[indices]),
    }
    return PlacementSelection(indices=indices, summary=summary)


def require_integral_site(value: float, *, label: str, tol: float = 1e-6) -> int:
    if not math.isfinite(float(value)):
        raise ValueError(f"{label} is not finite: {value!r}")
    rounded = int(round(float(value)))
    if abs(float(value) - rounded) > tol:
        raise ValueError(f"{label} is not site-aligned: {value!r}")
    return rounded


def build_row_fragments(block: Any, manifest: dict[str, Any]) -> list[RowFragment]:
    core = manifest["core"]
    site_width = int(manifest["site_width_dbu"])
    row_height = int(manifest["row_height_dbu"])

    logical_row_by_y: dict[int, int] = {}
    fragments: list[RowFragment] = []
    for row in sorted(block.getRows(), key=lambda item: (item.getBBox().yMin(), item.getBBox().xMin(), item.getName())):
        bbox = row.getBBox()
        y0 = int(bbox.yMin())
        if int(bbox.yMax() - bbox.yMin()) != row_height:
            continue
        if y0 not in logical_row_by_y:
            logical_row_by_y[y0] = len(logical_row_by_y)
        fragments.append(
            RowFragment(
                index=logical_row_by_y[y0],
                name=str(row.getName()),
                x0_site=(int(bbox.xMin()) - int(core["x0"])) // site_width,
                x1_site=(int(bbox.xMax()) - int(core["x0"])) // site_width,
                y_dbu=y0,
                orient=str(row.getOrient()),
            )
        )
    if not fragments:
        raise RuntimeError("No single-height row fragments found in ODB")
    return fragments


def row_fragment_for_cell(
    fragments: list[RowFragment],
    *,
    row_index: int,
    left_site: int,
    width_sites: int,
) -> RowFragment:
    same_row = [fragment for fragment in fragments if fragment.index == row_index]
    if not same_row:
        raise ValueError(f"Placement references unknown row index {row_index}")
    for fragment in same_row:
        if fragment.x0_site <= left_site and left_site + width_sites <= fragment.x1_site:
            return fragment
    for fragment in same_row:
        if fragment.x0_site <= left_site < fragment.x1_site:
            return fragment
    raise ValueError(
        f"Placement x range [{left_site}, {left_site + width_sites}) is outside row {row_index} fragments"
    )


def location_dbu(manifest: dict[str, Any], *, left_site: int, row_y_dbu: int) -> tuple[int, int]:
    core = manifest["core"]
    site_width = int(manifest["site_width_dbu"])
    return int(core["x0"]) + left_site * site_width, int(row_y_dbu)


def set_inst_placed(inst: Any) -> None:
    if hasattr(inst, "isPlaced") and inst.isPlaced():
        return
    inst.setPlacementStatus("PLACED")


def placement_records_for_block(
    block: Any,
    maps: DPLMaps,
    manifest: dict[str, Any],
    placements: PlacementArrays,
    *,
    selected_indices: np.ndarray | None = None,
) -> tuple[list[PlacementRecord], int]:
    if len(placements.cell_names) != len(maps.cell_names) or not np.array_equal(placements.cell_names, maps.cell_names):
        raise ValueError("Placement cell_names do not match DPL maps")

    fragments = build_row_fragments(block, manifest)
    inst_by_name = {str(inst.getName()): inst for inst in block.getInsts()}
    missing: list[str] = []
    records: list[PlacementRecord] = []
    skipped = 0

    indices = range(len(maps.cell_names)) if selected_indices is None else [int(item) for item in selected_indices]
    for cell_idx in indices:
        name = maps.cell_names[cell_idx]
        name_str = str(name)
        if name_str not in inst_by_name:
            missing.append(name_str)
            continue
        row_index = int(placements.cell_row[cell_idx])
        left_site_value = float(placements.cell_left_site[cell_idx])
        if row_index < 0 or not math.isfinite(left_site_value):
            skipped += 1
            continue
        left_site = require_integral_site(left_site_value, label=f"{name} left_site")
        width_sites = int(maps.cell_width_sites[cell_idx])
        fragment = row_fragment_for_cell(fragments, row_index=row_index, left_site=left_site, width_sites=width_sites)
        x_dbu, y_dbu = location_dbu(manifest, left_site=left_site, row_y_dbu=fragment.y_dbu)
        records.append(
            PlacementRecord(
                name=name_str,
                left_site=left_site,
                row_index=row_index,
                width_sites=width_sites,
                x_dbu=x_dbu,
                y_dbu=y_dbu,
                orient=fragment.orient,
                source_index=cell_idx,
                displacement_microns=float(placements.displacement_microns[cell_idx]),
            )
        )

    if missing:
        sample = ", ".join(missing[:10])
        raise RuntimeError(f"{len(missing)} mapped cells were not found in ODB; sample: {sample}")
    return records, skipped


def placement_summary(placements: PlacementArrays, records: list[PlacementRecord], skipped: int) -> dict[str, Any]:
    orientations: dict[str, int] = {}
    for record in records:
        orientations[record.orient] = orientations.get(record.orient, 0) + 1

    if all(record.source_index >= 0 for record in records):
        finite_disp = np.asarray([placements.displacement_microns[record.source_index] for record in records], dtype=float)
    else:
        finite_disp = placements.displacement_microns[np.isfinite(placements.displacement_microns)]
    return {
        "applied_cells": len(records),
        "skipped_unassigned_cells": skipped,
        "orientation_counts": orientations,
        "input_displacement": displacement_stats(finite_disp),
    }


def apply_placements_to_block(
    block: Any,
    maps: DPLMaps,
    manifest: dict[str, Any],
    placements: PlacementArrays,
    *,
    set_orient: bool,
    set_status: bool,
    selected_indices: np.ndarray | None = None,
) -> dict[str, Any]:
    inst_by_name = {str(inst.getName()): inst for inst in block.getInsts()}
    records, skipped = placement_records_for_block(block, maps, manifest, placements, selected_indices=selected_indices)
    for record in records:
        inst = inst_by_name[record.name]
        if set_orient:
            inst.setOrient(record.orient)
        inst.setLocation(int(record.x_dbu), int(record.y_dbu))
        if set_status:
            set_inst_placed(inst)
    return placement_summary(placements, records, skipped)


def dbu_to_microns(manifest: dict[str, Any], value_dbu: int) -> float:
    return float(value_dbu) / float(manifest["dbu_per_micron"])


def format_tcl_number(value: float) -> str:
    text = f"{value:.9f}".rstrip("0").rstrip(".")
    return "0" if text in {"", "-0"} else text


def tcl_double_quote(value: str) -> str:
    escaped = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("$", "\\$")
        .replace("[", "\\[")
        .replace("]", "\\]")
        .replace("\n", "\\n")
    )
    return f'"{escaped}"'


def tcl_brace(value: str | Path | int | bool | None) -> str:
    text = "" if value is None else str(value)
    return "{" + text.replace("\\", "\\\\").replace("}", "\\}") + "}"


def tcl_report_puts(handle: str, key: str, value: str | Path | int | bool | None) -> str:
    return f"puts ${handle} " + tcl_brace(f"{key}\t{'' if value is None else value}")


def write_placement_tcl(
    path: Path,
    records: list[PlacementRecord],
    manifest: dict[str, Any],
    *,
    set_orient: bool,
    set_status: bool,
    source_manifest: Path | None = None,
    source_maps: Path | None = None,
    source_placements: Path | None = None,
    report_name: str = DEFAULT_HOOK_REPORT_NAME,
    selection_summary: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Generated by gpu-boyd bridge/orfs/apply_dpl.py.",
        "# Source this as PRE_DETAIL_PLACE_TCL and run detailed_placement with -incremental.",
        f"# Schema: {HOOK_SCHEMA}",
        f"set ::gpu_boyd_m1dpl_expected_count {len(records)}",
        "set ::gpu_boyd_m1dpl_applied_count 0",
    ]
    status_args = " -status PLACED" if set_status else ""
    for record in records:
        x = format_tcl_number(dbu_to_microns(manifest, record.x_dbu))
        y = format_tcl_number(dbu_to_microns(manifest, record.y_dbu))
        orient_args = f" -orientation {record.orient}" if set_orient else ""
        lines.append(
            "place_inst"
            f" -name {tcl_double_quote(record.name)}"
            f" -location \"{x} {y}\""
            f"{orient_args}"
            f"{status_args}"
        )
        lines.append("incr ::gpu_boyd_m1dpl_applied_count")
    lines.extend(
        [
            'puts "gpu-boyd m1dpl: applied $::gpu_boyd_m1dpl_applied_count LP placement commands"',
            "if { $::gpu_boyd_m1dpl_applied_count != $::gpu_boyd_m1dpl_expected_count } {",
            '  error "gpu-boyd m1dpl applied-count mismatch"',
            "}",
            f"set gpu_boyd_m1dpl_report_path {tcl_brace(report_name)}",
            'if { [info exists ::env(REPORTS_DIR)] && $::env(REPORTS_DIR) ne "" } {',
            f"  set gpu_boyd_m1dpl_report_path \"$::env(REPORTS_DIR)/{report_name}\"",
            "}",
            'if { [info exists ::env(GPU_BOYD_M1DPL_HOOK_REPORT)] && $::env(GPU_BOYD_M1DPL_HOOK_REPORT) ne "" } {',
            "  set gpu_boyd_m1dpl_report_path $::env(GPU_BOYD_M1DPL_HOOK_REPORT)",
            "}",
            "file mkdir [file dirname $gpu_boyd_m1dpl_report_path]",
            "set gpu_boyd_m1dpl_report [open $gpu_boyd_m1dpl_report_path w]",
            tcl_report_puts("gpu_boyd_m1dpl_report", "schema", HOOK_SCHEMA),
            tcl_report_puts("gpu_boyd_m1dpl_report", "expected_count", len(records)),
            'puts $gpu_boyd_m1dpl_report "applied_count\t$::gpu_boyd_m1dpl_applied_count"',
            tcl_report_puts("gpu_boyd_m1dpl_report", "set_orient", not not set_orient),
            tcl_report_puts("gpu_boyd_m1dpl_report", "set_status", not not set_status),
            tcl_report_puts("gpu_boyd_m1dpl_report", "source_manifest", source_manifest.resolve() if source_manifest else None),
            tcl_report_puts("gpu_boyd_m1dpl_report", "source_maps", source_maps.resolve() if source_maps else None),
            tcl_report_puts(
                "gpu_boyd_m1dpl_report",
                "source_placements",
                source_placements.resolve() if source_placements else None,
            ),
            tcl_report_puts(
                "gpu_boyd_m1dpl_report",
                "selection_mode",
                selection_summary.get("mode") if selection_summary else "all",
            ),
            tcl_report_puts(
                "gpu_boyd_m1dpl_report",
                "selection_input_count",
                selection_summary.get("input_count") if selection_summary else len(records),
            ),
            tcl_report_puts(
                "gpu_boyd_m1dpl_report",
                "selection_selected_count",
                selection_summary.get("selected_count") if selection_summary else len(records),
            ),
            tcl_report_puts(
                "gpu_boyd_m1dpl_report",
                "selection_max_displacement_microns",
                (selection_summary.get("criteria") or {}).get("max_displacement_microns")
                if selection_summary
                else None,
            ),
            tcl_report_puts(
                "gpu_boyd_m1dpl_report",
                "selection_min_displacement_microns",
                (selection_summary.get("criteria") or {}).get("min_displacement_microns")
                if selection_summary
                else None,
            ),
            tcl_report_puts(
                "gpu_boyd_m1dpl_report",
                "selection_max_records",
                (selection_summary.get("criteria") or {}).get("max_records") if selection_summary else None,
            ),
            tcl_report_puts(
                "gpu_boyd_m1dpl_report",
                "selection_include_cell_list_path",
                (selection_summary.get("criteria") or {}).get("include_cell_list_path")
                if selection_summary
                else None,
            ),
            tcl_report_puts(
                "gpu_boyd_m1dpl_report",
                "selection_include_cell_list_count",
                (selection_summary.get("criteria") or {}).get("include_cell_list_count")
                if selection_summary
                else None,
            ),
            tcl_report_puts(
                "gpu_boyd_m1dpl_report",
                "selection_include_cell_list_matched_count",
                (selection_summary.get("criteria") or {}).get("include_cell_list_matched_count")
                if selection_summary
                else None,
            ),
            tcl_report_puts(
                "gpu_boyd_m1dpl_report",
                "selection_exclude_cell_list_path",
                (selection_summary.get("criteria") or {}).get("exclude_cell_list_path")
                if selection_summary
                else None,
            ),
            tcl_report_puts(
                "gpu_boyd_m1dpl_report",
                "selection_exclude_cell_list_count",
                (selection_summary.get("criteria") or {}).get("exclude_cell_list_count")
                if selection_summary
                else None,
            ),
            tcl_report_puts(
                "gpu_boyd_m1dpl_report",
                "selection_exclude_cell_list_matched_count",
                (selection_summary.get("criteria") or {}).get("exclude_cell_list_matched_count")
                if selection_summary
                else None,
            ),
            "close $gpu_boyd_m1dpl_report",
            'puts "gpu-boyd m1dpl: report $gpu_boyd_m1dpl_report_path"',
        ]
    )
    path.write_text("\n".join(lines) + "\n")



def run_tcl(design: Any, command: str) -> dict[str, Any]:
    start = time.perf_counter()
    try:
        result = design.evalTclString(command)
        return {
            "command": command,
            "ok": True,
            "result": result,
            "elapsed_seconds": time.perf_counter() - start,
        }
    except Exception as exc:
        return {
            "command": command,
            "ok": False,
            "error": str(exc),
            "elapsed_seconds": time.perf_counter() - start,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Apply M1 DPL rounded placements to an ODB and run native checks.")
    parser.add_argument("--odb", required=True, type=Path, help="Input pre/post-DPL ODB to mutate in memory")
    parser.add_argument("--maps", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--placements", required=True, type=Path, help="Placement .npz from measure_dpl.py")
    parser.add_argument("--out-odb", type=Path, help="Output ODB after in-memory apply/check")
    parser.add_argument("--out-tcl", type=Path, help="Emit a PRE_DETAIL_PLACE_TCL placement hook")
    parser.add_argument("--hook-report-name", default=DEFAULT_HOOK_REPORT_NAME)
    parser.add_argument("--report", required=True, type=Path, help="Output apply/check JSON")
    parser.add_argument(
        "--max-placement-displacement-microns",
        type=non_negative_float,
        help="Replay only placement records whose measured displacement is at or below this value",
    )
    parser.add_argument(
        "--min-placement-displacement-microns",
        type=non_negative_float,
        help="Replay only placement records whose measured displacement is at or above this value",
    )
    parser.add_argument(
        "--max-placement-records",
        type=positive_int,
        help="After displacement filters, keep only the lowest-displacement N records",
    )
    parser.add_argument(
        "--include-placement-cell-list",
        type=Path,
        help="Replay only cells named in this newline-delimited file; blank lines and # comments are ignored",
    )
    parser.add_argument(
        "--exclude-placement-cell-list",
        type=Path,
        help="Skip cells named in this newline-delimited file; blank lines and # comments are ignored",
    )
    parser.add_argument("--skip-orient", action="store_true", help="Do not set row-compatible orientations")
    parser.add_argument("--skip-status", action="store_true", help="Do not force mapped insts to PLACED")
    parser.add_argument("--run-incremental-dpl", action="store_true", help="Run detailed_placement -incremental after apply")
    parser.add_argument("--improve-placement", action="store_true", help="Run improve_placement after apply/incremental DPL")
    parser.add_argument(
        "--improve-max-displacement",
        help='Optional improve_placement -max_displacement argument, e.g. "5 1"',
    )
    parser.add_argument("--optimize-mirroring", action="store_true", help="Run optimize_mirroring")
    parser.add_argument("--estimate-parasitics", action="store_true", help="Run estimate_parasitics -placement")
    parser.add_argument("--skip-check-placement", action="store_true", help="Do not run check_placement -verbose")
    parser.add_argument("--allow-check-fail", action="store_true", help="Write artifacts and return 0 even if check fails")
    args = parser.parse_args(argv)
    if args.out_odb is None and args.out_tcl is None:
        parser.error("at least one of --out-odb or --out-tcl is required")

    start = time.perf_counter()
    maps = load_maps(args.maps)
    manifest = load_manifest(args.manifest)
    placements = load_placements(args.placements)
    include_cell_names = load_cell_name_set(args.include_placement_cell_list) if args.include_placement_cell_list else None
    exclude_cell_names = load_cell_name_set(args.exclude_placement_cell_list) if args.exclude_placement_cell_list else None
    selection = select_placement_indices(
        placements,
        max_displacement_microns=args.max_placement_displacement_microns,
        min_displacement_microns=args.min_placement_displacement_microns,
        max_records=args.max_placement_records,
        include_cell_names=include_cell_names,
        exclude_cell_names=exclude_cell_names,
    )
    if args.include_placement_cell_list:
        selection.summary["criteria"]["include_cell_list_path"] = str(args.include_placement_cell_list.resolve())
    if args.exclude_placement_cell_list:
        selection.summary["criteria"]["exclude_cell_list_path"] = str(args.exclude_placement_cell_list.resolve())
    design = load_design_from_odb(args.odb)
    block = design.getBlock()
    if block is None:
        raise RuntimeError("No block found after reading ODB")

    if args.out_tcl is not None:
        records, skipped = placement_records_for_block(
            block,
            maps,
            manifest,
            placements,
            selected_indices=selection.indices,
        )
        write_placement_tcl(
            args.out_tcl,
            records,
            manifest,
            set_orient=not args.skip_orient,
            set_status=not args.skip_status,
            source_manifest=args.manifest,
            source_maps=args.maps,
            source_placements=args.placements,
            report_name=args.hook_report_name,
            selection_summary=selection.summary,
        )

    apply_summary = apply_placements_to_block(
        block,
        maps,
        manifest,
        placements,
        set_orient=not args.skip_orient,
        set_status=not args.skip_status,
        selected_indices=selection.indices,
    )

    pad = manifest["padding"]
    commands: list[dict[str, Any]] = []
    commands.append(
        run_tcl(
            design,
            f"set_placement_padding -global -left {int(pad['left_sites'])} -right {int(pad['right_sites'])}",
        )
    )
    if args.run_incremental_dpl:
        commands.append(run_tcl(design, "detailed_placement -incremental"))
    if args.improve_placement:
        command = "improve_placement"
        if args.improve_max_displacement:
            command += f" -max_displacement {{{args.improve_max_displacement}}}"
        commands.append(run_tcl(design, command))
    if args.optimize_mirroring:
        commands.append(run_tcl(design, "optimize_mirroring"))

    check_result: dict[str, Any] | None = None
    if not args.skip_check_placement:
        check_result = run_tcl(design, "check_placement -verbose")
        commands.append(check_result)

    if args.estimate_parasitics:
        commands.append(run_tcl(design, "estimate_parasitics -placement"))

    if args.out_odb is not None:
        args.out_odb.parent.mkdir(parents=True, exist_ok=True)
        design.writeDb(str(args.out_odb.resolve()))

    command_failures = [item for item in commands if not item["ok"]]
    check_ok = True if check_result is None else bool(check_result["ok"])
    report = {
        "schema": APPLY_SCHEMA,
        "odb": str(args.odb.resolve()),
        "maps": str(args.maps.resolve()),
        "manifest": str(args.manifest.resolve()),
        "placements": str(args.placements.resolve()),
        "out_odb": str(args.out_odb.resolve()) if args.out_odb is not None else None,
        "out_tcl": str(args.out_tcl.resolve()) if args.out_tcl is not None else None,
        "selection": selection.summary,
        "apply": apply_summary,
        "commands": commands,
        "check_placement_ok": check_ok,
        "elapsed_seconds": time.perf_counter() - start,
        "git": openroad_shas(),
    }
    write_json(args.report, report)
    print(
        json.dumps(
            {
                "out_odb": str(args.out_odb) if args.out_odb is not None else None,
                "out_tcl": str(args.out_tcl) if args.out_tcl is not None else None,
                "report": str(args.report),
                "applied_cells": apply_summary["applied_cells"],
                "check_placement_ok": check_ok,
                "command_failures": len(command_failures),
            },
            sort_keys=True,
        )
    )
    if command_failures and not args.allow_check_fail:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
