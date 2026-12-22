from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import shlex
from typing import Any, Iterable

import numpy as np

from solvers.liberty import (
    LibraryUnits,
    NldmTable,
    extract_library_units,
    extract_nldm_tables,
    interpolate_table,
    local_log_affine_predict,
    parse_liberty_file,
)


DELAY_TABLE_KINDS = frozenset({"cell_rise", "cell_fall"})
SLEW_TABLE_KINDS = frozenset({"rise_transition", "fall_transition"})


@dataclass(frozen=True)
class TableWithUnits:
    table: NldmTable
    units: LibraryUnits


def analyze_operating_points(
    operating_points_payload: dict[str, Any],
    liberty_paths: Iterable[str | Path] | None = None,
    local_radius: int = 1,
    local_stencil: str = "bounding",
    include_records: bool = False,
) -> dict[str, Any]:
    points = list(operating_points_payload.get("operating_points", {}).get("points", []))
    if liberty_paths is None:
        liberty_paths = _payload_liberty_files(operating_points_payload)
    liberty_list = [Path(path) for path in liberty_paths]
    tables_by_arc = _load_tables_by_arc(liberty_list)

    delay_best_errors: list[float] = []
    delay_best_abs_errors: list[float] = []
    delay_envelope_errors: list[float] = []
    delay_local_errors: list[float] = []
    slew_best_errors: list[float] = []
    slew_envelope_errors: list[float] = []
    slew_local_errors: list[float] = []
    path_accum: dict[int, dict[str, float]] = {}
    missing_table_points = 0
    delay_points = 0
    slew_points = 0
    clamped_predictions = 0
    local_failures = 0
    transition_aware_points = 0
    point_records: list[dict[str, Any]] = []
    worst_delay_examples: list[dict[str, Any]] = []

    for point in points:
        key = (str(point.get("cell")), str(point.get("from_pin")), str(point.get("to_pin")))
        tables = tables_by_arc.get(key, [])
        if not tables:
            missing_table_points += 1
            continue
        transition = _normalize_transition(point.get("transition"))
        if transition is not None:
            transition_aware_points += 1
        delay_predictions: list[dict[str, Any]] = []
        slew_predictions: list[dict[str, Any]] = []
        for table_with_units in tables:
            table = table_with_units.table
            units = table_with_units.units
            if units.time_unit_seconds is None or units.capacitance_unit_farads is None:
                continue
            input_slew = _optional_float(point.get("input_slew"))
            load_cap = _optional_float(point.get("load_capacitance"))
            if input_slew is None or load_cap is None:
                continue
            x1 = input_slew / units.time_unit_seconds
            x2 = load_cap / units.capacitance_unit_farads
            try:
                interpolated = interpolate_table(table, x1, x2, clamp=True)
            except ValueError:
                continue
            prediction = {
                "table_id": table.table_id,
                "table_kind": table.table_kind,
                "interpolated_value": interpolated,
                "input_slew_library_units": x1,
                "load_capacitance_library_units": x2,
            }
            try:
                local = local_log_affine_predict(
                    table,
                    x1,
                    x2,
                    radius=local_radius,
                    clamp=True,
                    stencil=local_stencil,
                )
                prediction["local_log_affine_value"] = local.value
                prediction["local_log_affine_samples"] = local.samples
                prediction["local_vs_interpolated_relative_error"] = _relative_error(local.value, interpolated)
                if local.clamped_index_1 or local.clamped_index_2:
                    clamped_predictions += 1
            except ValueError as exc:
                prediction["local_log_affine_error"] = str(exc)
                local_failures += 1
            if table.table_kind in DELAY_TABLE_KINDS and _table_matches_transition(table.table_kind, transition):
                delay_predictions.append(prediction)
                err = prediction.get("local_vs_interpolated_relative_error")
                if err is not None:
                    delay_local_errors.append(float(err))
            elif table.table_kind in SLEW_TABLE_KINDS and _table_matches_transition(table.table_kind, transition):
                slew_predictions.append(prediction)
                err = prediction.get("local_vs_interpolated_relative_error")
                if err is not None:
                    slew_local_errors.append(float(err))

        actual_delay = _optional_float(point.get("arc_delay"))
        actual_slew = _optional_float(point.get("output_slew"))
        actual_delay_units = None
        actual_slew_units = None
        # All current ORFS platforms use one timing unit per Liberty file. For multi-lib mixed-unit
        # cases, use the first matching table's unit for this per-arc diagnostic.
        if tables and tables[0].units.time_unit_seconds is not None:
            unit = tables[0].units.time_unit_seconds
            actual_delay_units = None if actual_delay is None else actual_delay / unit
            actual_slew_units = None if actual_slew is None else actual_slew / unit

        point_record = {
            "check_index": point.get("check_index"),
            "instance": point.get("instance"),
            "cell": key[0],
            "from_pin": key[1],
            "to_pin": key[2],
            "actual_delay_library_units": actual_delay_units,
            "actual_output_slew_library_units": actual_slew_units,
            "delay_predictions": delay_predictions,
            "slew_predictions": slew_predictions,
        }

        if actual_delay_units is not None and delay_predictions:
            delay_points += 1
            delay_values = [float(pred["interpolated_value"]) for pred in delay_predictions]
            best_abs = min(abs(value - actual_delay_units) for value in delay_values)
            best_rel = best_abs / abs(actual_delay_units)
            envelope_rel = _envelope_relative_error(actual_delay_units, delay_values)
            delay_best_abs_errors.append(best_abs)
            delay_best_errors.append(best_rel)
            delay_envelope_errors.append(envelope_rel)
            check_index = int(point.get("check_index", -1))
            path = path_accum.setdefault(check_index, {"sta": 0.0, "interp_best": 0.0, "local_best": 0.0})
            path["sta"] += actual_delay_units
            best_pred = min(delay_predictions, key=lambda pred: abs(float(pred["interpolated_value"]) - actual_delay_units))
            path["interp_best"] += float(best_pred["interpolated_value"])
            if "local_log_affine_value" in best_pred:
                path["local_best"] += float(best_pred["local_log_affine_value"])
            else:
                path["local_best"] += float(best_pred["interpolated_value"])
            _push_worst(
                worst_delay_examples,
                {
                    "relative_error": best_rel,
                    "absolute_error_library_units": best_abs,
                    "actual_delay_library_units": actual_delay_units,
                    "best_interpolated_delay_library_units": float(best_pred["interpolated_value"]),
                    "cell": key[0],
                    "from_pin": key[1],
                    "to_pin": key[2],
                    "instance": point.get("instance"),
                    "check_index": point.get("check_index"),
                },
                limit=20,
            )

        if actual_slew_units is not None and slew_predictions:
            slew_points += 1
            slew_values = [float(pred["interpolated_value"]) for pred in slew_predictions]
            slew_best_errors.append(min(_relative_error(value, actual_slew_units) for value in slew_values))
            slew_envelope_errors.append(_envelope_relative_error(actual_slew_units, slew_values))

        if include_records:
            point_records.append(point_record)

    path_errors = []
    for check_index, accum in sorted(path_accum.items()):
        if accum["sta"] == 0:
            continue
        path_errors.append(
            {
                "check_index": check_index,
                "sta_same_cell_delay_sum": accum["sta"],
                "best_interpolated_delay_sum": accum["interp_best"],
                "best_local_delay_sum": accum["local_best"],
                "interpolated_relative_error": _relative_error(accum["interp_best"], accum["sta"]),
                "local_relative_error": _relative_error(accum["local_best"], accum["sta"]),
            }
        )

    result = {
        "schema": "gpu-boyd.rsz.model-error.v1",
        "source_operating_points": operating_points_payload.get("design", {}),
        "liberty_files": [str(path) for path in liberty_list],
        "local_radius": local_radius,
        "local_stencil": local_stencil,
        "transition_mode": "exact" if transition_aware_points == len(points) and points else "mixed_or_unknown",
        "transition_caveat": (
            "Points with a transition field use the matching rise/fall Liberty table. Points "
            "without transition still use best/envelope errors across rise/fall tables."
        ),
        "counts": {
            "operating_point_count": len(points),
            "missing_table_point_count": missing_table_points,
            "delay_point_count": delay_points,
            "slew_point_count": slew_points,
            "transition_aware_point_count": transition_aware_points,
            "local_prediction_failure_count": local_failures,
            "clamped_local_prediction_count": clamped_predictions,
            "path_count": len(path_errors),
        },
        "delay_vs_sta_best_transition": {
            "relative_error": _numeric_summary(delay_best_errors),
            "absolute_error_library_units": _numeric_summary(delay_best_abs_errors),
        },
        "delay_vs_sta_selected_transition": {
            "relative_error": _numeric_summary(delay_best_errors),
            "absolute_error_library_units": _numeric_summary(delay_best_abs_errors),
        },
        "delay_vs_sta_transition_envelope": {
            "relative_error": _numeric_summary(delay_envelope_errors),
        },
        "delay_local_log_affine_vs_liberty_interpolation": {
            "relative_error": _numeric_summary(delay_local_errors),
        },
        "output_slew_vs_sta_best_transition": {
            "relative_error": _numeric_summary(slew_best_errors),
        },
        "output_slew_vs_sta_selected_transition": {
            "relative_error": _numeric_summary(slew_best_errors),
        },
        "output_slew_vs_sta_transition_envelope": {
            "relative_error": _numeric_summary(slew_envelope_errors),
        },
        "output_slew_local_log_affine_vs_liberty_interpolation": {
            "relative_error": _numeric_summary(slew_local_errors),
        },
        "same_cell_path_delay_replay": {
            "interpolated_relative_error": _numeric_summary(
                path["interpolated_relative_error"] for path in path_errors
            ),
            "local_relative_error": _numeric_summary(path["local_relative_error"] for path in path_errors),
            "paths": path_errors,
        },
        "worst_delay_examples": worst_delay_examples,
    }
    if include_records:
        result["point_records"] = point_records
    return result


def load_operating_points(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Measure RSZ Liberty/local-model fidelity at extracted STA operating points.")
    parser.add_argument("--operating-points", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--liberty-files", default="")
    parser.add_argument("--local-radius", type=int, default=1)
    parser.add_argument("--local-stencil", choices=["bounding", "nearest"], default="bounding")
    parser.add_argument("--include-records", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    payload = load_operating_points(args.operating_points)
    liberty_paths = shlex.split(args.liberty_files) if args.liberty_files else None
    result = analyze_operating_points(
        payload,
        liberty_paths=liberty_paths,
        local_radius=args.local_radius,
        local_stencil=args.local_stencil,
        include_records=args.include_records,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "out": str(args.out),
                "delay_points": result["counts"]["delay_point_count"],
                "delay_best_median_relative_error": result["delay_vs_sta_best_transition"]["relative_error"].get("median"),
            },
            sort_keys=True,
        )
    )
    return 0


def _load_tables_by_arc(paths: Iterable[Path]) -> dict[tuple[str, str, str], list[TableWithUnits]]:
    tables_by_arc: dict[tuple[str, str, str], list[TableWithUnits]] = {}
    for path in paths:
        root = parse_liberty_file(path)
        units_by_library = extract_library_units(root)
        for table in extract_nldm_tables(root):
            if not _is_slew_cap_table(table):
                continue
            units = units_by_library.get(table.library)
            if units is None:
                continue
            key = (table.cell, table.related_pin or "", table.pin)
            tables_by_arc.setdefault(key, []).append(TableWithUnits(table=table, units=units))
    return tables_by_arc


def _payload_liberty_files(payload: dict[str, Any]) -> list[str]:
    coverage = payload.get("liberty_coverage")
    if isinstance(coverage, dict) and isinstance(coverage.get("liberty_files"), list):
        return [str(path) for path in coverage["liberty_files"]]
    return []


def _is_slew_cap_table(table: NldmTable) -> bool:
    return table.axis_1_variable == "input_net_transition" and table.axis_2_variable in {
        "total_output_net_capacitance",
        "related_out_total_output_net_capacitance",
    }


def _normalize_transition(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"rise", "rising", "true", "1"}:
        return "rise"
    if text in {"fall", "falling", "false", "0"}:
        return "fall"
    return None


def _table_matches_transition(table_kind: str, transition: str | None) -> bool:
    if transition is None:
        return True
    if transition == "rise":
        return table_kind in {"cell_rise", "rise_transition"}
    if transition == "fall":
        return table_kind in {"cell_fall", "fall_transition"}
    return True


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _relative_error(prediction: float, actual: float) -> float:
    denom = abs(actual)
    if denom == 0:
        return 0.0 if prediction == actual else float("inf")
    return abs(prediction - actual) / denom


def _envelope_relative_error(actual: float, values: Iterable[float]) -> float:
    vals = list(values)
    if not vals:
        return float("nan")
    lo = min(vals)
    hi = max(vals)
    if lo <= actual <= hi:
        return 0.0
    nearest = lo if actual < lo else hi
    return _relative_error(nearest, actual)


def _numeric_summary(values: Iterable[Any]) -> dict[str, Any]:
    nums = np.asarray([float(value) for value in values if value is not None], dtype=float)
    nums = nums[np.isfinite(nums)]
    if nums.size == 0:
        return {"count": 0}
    return {
        "count": int(nums.size),
        "min": float(np.min(nums)),
        "median": float(np.median(nums)),
        "p95": float(np.percentile(nums, 95)),
        "max": float(np.max(nums)),
    }


def _push_worst(items: list[dict[str, Any]], item: dict[str, Any], limit: int) -> None:
    items.append(item)
    items.sort(key=lambda value: float(value["relative_error"]), reverse=True)
    del items[limit:]


if __name__ == "__main__":
    raise SystemExit(main())
