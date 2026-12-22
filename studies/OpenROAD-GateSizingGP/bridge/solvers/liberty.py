from __future__ import annotations

from dataclasses import dataclass, field
import argparse
import gzip
import json
from pathlib import Path
import re
from typing import Any, Iterable

import numpy as np


TIMING_TABLE_KINDS = frozenset(
    {
        "cell_rise",
        "cell_fall",
        "rise_transition",
        "fall_transition",
    }
)


@dataclass
class LibertyGroup:
    group_type: str
    args: tuple[str, ...] = ()
    attrs: dict[str, Any] = field(default_factory=dict)
    children: list["LibertyGroup"] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.args[0] if self.args else ""

    def child_groups(self, group_type: str | None = None) -> Iterable["LibertyGroup"]:
        for child in self.children:
            if group_type is None or child.group_type == group_type:
                yield child


@dataclass(frozen=True)
class CellSummary:
    name: str
    area: float | None
    leakage_power: float | None
    pin_capacitance: dict[str, float]
    pin_max_transition: dict[str, float]
    pin_max_capacitance: dict[str, float]
    dont_use: bool
    cell_footprint: str | None


@dataclass(frozen=True)
class LibraryUnits:
    library: str
    time_unit_seconds: float | None
    capacitance_unit_farads: float | None


@dataclass(frozen=True)
class NldmTable:
    library: str
    cell: str
    pin: str
    related_pin: str | None
    timing_sense: str | None
    timing_type: str | None
    table_kind: str
    template: str | None
    index_1: np.ndarray
    index_2: np.ndarray
    values: np.ndarray
    axis_1_variable: str | None = None
    axis_2_variable: str | None = None

    @property
    def table_id(self) -> str:
        rel = self.related_pin if self.related_pin is not None else "?"
        return f"{self.library}/{self.cell}/{rel}->{self.pin}/{self.table_kind}"


@dataclass(frozen=True)
class LogAffineFit:
    table_id: str
    coefficients: tuple[float, float, float]
    samples: int
    max_relative_error: float
    p95_relative_error: float
    mean_relative_error: float
    rms_log_error: float

    def predict(self, index_1: np.ndarray, index_2: np.ndarray) -> np.ndarray:
        beta0, beta1, beta2 = self.coefficients
        return np.exp(beta0 + beta1 * np.log(index_1) + beta2 * np.log(index_2))

    def to_dict(self) -> dict[str, Any]:
        return {
            "table_id": self.table_id,
            "coefficients": list(self.coefficients),
            "samples": self.samples,
            "max_relative_error": self.max_relative_error,
            "p95_relative_error": self.p95_relative_error,
            "mean_relative_error": self.mean_relative_error,
            "rms_log_error": self.rms_log_error,
        }


@dataclass(frozen=True)
class LocalLogAffinePrediction:
    table_id: str
    value: float
    samples: int
    radius: int
    clamped_index_1: bool
    clamped_index_2: bool
    coefficients: tuple[float, float, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "table_id": self.table_id,
            "value": self.value,
            "samples": self.samples,
            "radius": self.radius,
            "clamped_index_1": self.clamped_index_1,
            "clamped_index_2": self.clamped_index_2,
            "coefficients": list(self.coefficients),
        }


@dataclass(frozen=True)
class LocalFitSummary:
    table_id: str
    radius: int
    evaluated_points: int
    skipped_points: int
    max_relative_error: float
    p95_relative_error: float
    mean_relative_error: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "table_id": self.table_id,
            "radius": self.radius,
            "evaluated_points": self.evaluated_points,
            "skipped_points": self.skipped_points,
            "max_relative_error": self.max_relative_error,
            "p95_relative_error": self.p95_relative_error,
            "mean_relative_error": self.mean_relative_error,
        }


class LibertyParseError(ValueError):
    pass


_TOKEN_RE = re.compile(
    r"""
    "(?:\\.|[^"\\])*"
    |[A-Za-z_][A-Za-z0-9_.$/\-\[\]]*
    |[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?
    |[{}();,:]
    |\\
    |.
    """,
    re.VERBOSE | re.DOTALL,
)
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.$/\-\[\]]*\Z")


def parse_liberty_file(path: str | Path) -> LibertyGroup:
    liberty_path = Path(path)
    if liberty_path.suffix == ".gz":
        with gzip.open(liberty_path, "rt") as file:
            return parse_liberty_text(file.read())
    return parse_liberty_text(liberty_path.read_text())


def parse_liberty_text(text: str) -> LibertyGroup:
    parser = _Parser(_tokenize(text))
    return parser.parse()


def extract_cell_summaries(root: LibertyGroup) -> list[CellSummary]:
    summaries: list[CellSummary] = []
    for library in _walk_groups(root, "library"):
        default_max_transition = _as_optional_float(library.attrs.get("default_max_transition"))
        default_max_capacitance = _as_optional_float(library.attrs.get("default_max_capacitance"))
        for cell in library.child_groups("cell"):
            pin_capacitance: dict[str, float] = {}
            pin_max_transition: dict[str, float] = {}
            pin_max_capacitance: dict[str, float] = {}
            for pin in cell.child_groups("pin"):
                cap = _as_optional_float(pin.attrs.get("capacitance"))
                if cap is not None:
                    pin_capacitance[pin.name] = cap
                max_transition = _as_optional_float(pin.attrs.get("max_transition"))
                if max_transition is None:
                    max_transition = default_max_transition
                if max_transition is not None:
                    pin_max_transition[pin.name] = max_transition
                max_capacitance = _as_optional_float(pin.attrs.get("max_capacitance"))
                if max_capacitance is None:
                    max_capacitance = default_max_capacitance
                if max_capacitance is not None:
                    pin_max_capacitance[pin.name] = max_capacitance
            summaries.append(
                CellSummary(
                    name=cell.name,
                    area=_as_optional_float(cell.attrs.get("area")),
                    leakage_power=_as_optional_float(cell.attrs.get("cell_leakage_power")),
                    pin_capacitance=pin_capacitance,
                    pin_max_transition=pin_max_transition,
                    pin_max_capacitance=pin_max_capacitance,
                    dont_use=bool(_as_optional_bool(cell.attrs.get("dont_use"))),
                    cell_footprint=_as_optional_str(cell.attrs.get("cell_footprint")),
                )
            )
    return summaries


def extract_library_units(root: LibertyGroup) -> dict[str, LibraryUnits]:
    units: dict[str, LibraryUnits] = {}
    for library in _walk_groups(root, "library"):
        units[library.name] = LibraryUnits(
            library=library.name,
            time_unit_seconds=_parse_scaled_unit(library.attrs.get("time_unit"), _TIME_UNIT_FACTORS),
            capacitance_unit_farads=_parse_scaled_unit(
                library.attrs.get("capacitive_load_unit"), _CAPACITANCE_UNIT_FACTORS
            ),
        )
    return units


def extract_nldm_tables(root: LibertyGroup) -> list[NldmTable]:
    tables: list[NldmTable] = []
    for library in _walk_groups(root, "library"):
        templates = _table_templates(library)
        for cell in library.child_groups("cell"):
            for pin in cell.child_groups("pin"):
                for timing in pin.child_groups("timing"):
                    for table_group in timing.children:
                        if table_group.group_type not in TIMING_TABLE_KINDS:
                            continue
                        template_name = table_group.name or None
                        template = templates.get(template_name or "")
                        index_1 = _numbers_from_attr(table_group.attrs.get("index_1"))
                        index_2 = _numbers_from_attr(table_group.attrs.get("index_2"))
                        axis_1_variable = None
                        axis_2_variable = None
                        if template is not None:
                            if index_1.size == 0:
                                index_1 = _numbers_from_attr(template.attrs.get("index_1"))
                            if index_2.size == 0:
                                index_2 = _numbers_from_attr(template.attrs.get("index_2"))
                            axis_1_variable = _as_optional_str(template.attrs.get("variable_1"))
                            axis_2_variable = _as_optional_str(template.attrs.get("variable_2"))
                        if index_1.size == 0 or index_2.size == 0:
                            # Three-state enable/disable and scalar checks often use 0D/1D
                            # Liberty tables. M3 v0 fits the 2D NLDM gate delay/slew tables.
                            continue
                        values = _values_matrix(table_group.attrs.get("values"))
                        if values.shape != (index_1.size, index_2.size):
                            raise LibertyParseError(
                                f"{cell.name}/{pin.name} {table_group.group_type} shape "
                                f"{values.shape} does not match {index_1.size}x{index_2.size}"
                            )
                        tables.append(
                            NldmTable(
                                library=library.name,
                                cell=cell.name,
                                pin=pin.name,
                                related_pin=_as_optional_str(timing.attrs.get("related_pin")),
                                timing_sense=_as_optional_str(timing.attrs.get("timing_sense")),
                                timing_type=_as_optional_str(timing.attrs.get("timing_type")),
                                table_kind=table_group.group_type,
                                template=template_name,
                                index_1=index_1,
                                index_2=index_2,
                                values=values,
                                axis_1_variable=axis_1_variable,
                                axis_2_variable=axis_2_variable,
                            )
                        )
    return tables


def fit_log_affine(table: NldmTable) -> LogAffineFit:
    if np.any(table.index_1 <= 0) or np.any(table.index_2 <= 0) or np.any(table.values <= 0):
        raise ValueError(f"{table.table_id} contains nonpositive values")

    x1 = np.repeat(table.index_1, table.index_2.size)
    x2 = np.tile(table.index_2, table.index_1.size)
    y = table.values.reshape(-1)
    design = np.column_stack([np.ones_like(x1), np.log(x1), np.log(x2)])
    coeffs, *_ = np.linalg.lstsq(design, np.log(y), rcond=None)
    prediction = np.exp(design @ coeffs)
    relative_error = np.abs(prediction - y) / y
    log_error = np.log(prediction) - np.log(y)
    return LogAffineFit(
        table_id=table.table_id,
        coefficients=tuple(float(v) for v in coeffs),
        samples=int(y.size),
        max_relative_error=float(np.max(relative_error)),
        p95_relative_error=float(np.percentile(relative_error, 95)),
        mean_relative_error=float(np.mean(relative_error)),
        rms_log_error=float(np.sqrt(np.mean(log_error * log_error))),
    )


def interpolate_table(table: NldmTable, index_1: float, index_2: float, clamp: bool = True) -> float:
    """Bilinearly interpolate a 2D NLDM table in Liberty units.

    OpenSTA's full delay calculator has more machinery around effective capacitance and threshold
    adjustment, but the raw NLDM table model is still the first fidelity checkpoint for M3.
    """

    x1 = _clamp_axis_value(float(index_1), table.index_1, clamp)
    x2 = _clamp_axis_value(float(index_2), table.index_2, clamp)
    i0, i1, t1 = _axis_bracket(table.index_1, x1)
    j0, j1, t2 = _axis_bracket(table.index_2, x2)
    v00 = float(table.values[i0, j0])
    v01 = float(table.values[i0, j1])
    v10 = float(table.values[i1, j0])
    v11 = float(table.values[i1, j1])
    v0 = v00 * (1.0 - t2) + v01 * t2
    v1 = v10 * (1.0 - t2) + v11 * t2
    return v0 * (1.0 - t1) + v1 * t1


def local_log_affine_predict(
    table: NldmTable,
    index_1: float,
    index_2: float,
    radius: int = 1,
    clamp: bool = True,
    stencil: str = "bounding",
) -> LocalLogAffinePrediction:
    """Fit a local log-affine model around an arbitrary operating point and predict it."""

    if radius < 1:
        raise ValueError("radius must be at least 1")
    if stencil not in {"bounding", "nearest"}:
        raise ValueError("stencil must be 'bounding' or 'nearest'")
    if np.any(table.index_1 <= 0) or np.any(table.index_2 <= 0):
        raise ValueError(f"{table.table_id} contains nonpositive axes")
    x1 = _clamp_axis_value(float(index_1), table.index_1, clamp)
    x2 = _clamp_axis_value(float(index_2), table.index_2, clamp)
    if x1 <= 0 or x2 <= 0:
        raise ValueError(f"{table.table_id} cannot be log-fitted at nonpositive operating point")
    if stencil == "bounding":
        base_i = _axis_bracket_indices(table.index_1, x1)
        base_j = _axis_bracket_indices(table.index_2, x2)
        lo_i = max(0, min(base_i) - radius + 1)
        hi_i = min(table.index_1.size, max(base_i) + radius)
        lo_j = max(0, min(base_j) - radius + 1)
        hi_j = min(table.index_2.size, max(base_j) + radius)
    else:
        center_i = _nearest_log_axis_index(table.index_1, x1)
        center_j = _nearest_log_axis_index(table.index_2, x2)
        lo_i = max(0, center_i - radius)
        hi_i = min(table.index_1.size, center_i + radius + 1)
        lo_j = max(0, center_j - radius)
        hi_j = min(table.index_2.size, center_j + radius + 1)
    rows: list[list[float]] = []
    rhs: list[float] = []
    for i in range(lo_i, hi_i):
        for j in range(lo_j, hi_j):
            value = float(table.values[i, j])
            if value <= 0:
                continue
            rows.append([1.0, float(np.log(table.index_1[i])), float(np.log(table.index_2[j]))])
            rhs.append(float(np.log(value)))
    if len(rows) < 3:
        raise ValueError(f"{table.table_id} has only {len(rows)} positive local samples")
    coeffs, *_ = np.linalg.lstsq(np.asarray(rows, dtype=float), np.asarray(rhs, dtype=float), rcond=None)
    pred = float(np.exp(coeffs[0] + coeffs[1] * np.log(x1) + coeffs[2] * np.log(x2)))
    return LocalLogAffinePrediction(
        table_id=table.table_id,
        value=pred,
        samples=len(rows),
        radius=radius,
        clamped_index_1=x1 != float(index_1),
        clamped_index_2=x2 != float(index_2),
        coefficients=tuple(float(v) for v in coeffs),
    )


def local_log_affine_leave_one_out(table: NldmTable, radius: int = 1) -> LocalFitSummary:
    """Fit a log-affine model on a local stencil and predict the held-out grid point.

    This is a proxy for M3 operating-region fits: for each positive table entry, fit a monomial
    model to the neighboring positive entries and predict that entry. A radius of 1 uses at most a
    3x3 stencil, excluding the target point.
    """

    if radius < 1:
        raise ValueError("radius must be at least 1")
    if np.any(table.index_1 <= 0) or np.any(table.index_2 <= 0):
        raise ValueError(f"{table.table_id} contains nonpositive axes")

    errors: list[float] = []
    skipped = 0
    n1, n2 = table.values.shape
    for i in range(n1):
        lo_i = max(0, i - radius)
        hi_i = min(n1, i + radius + 1)
        for j in range(n2):
            y_target = float(table.values[i, j])
            if y_target <= 0:
                skipped += 1
                continue
            lo_j = max(0, j - radius)
            hi_j = min(n2, j + radius + 1)
            rows: list[list[float]] = []
            rhs: list[float] = []
            for ii in range(lo_i, hi_i):
                for jj in range(lo_j, hi_j):
                    if ii == i and jj == j:
                        continue
                    value = float(table.values[ii, jj])
                    if value <= 0:
                        continue
                    rows.append([1.0, float(np.log(table.index_1[ii])), float(np.log(table.index_2[jj]))])
                    rhs.append(float(np.log(value)))
            if len(rows) < 3:
                skipped += 1
                continue
            coeffs, *_ = np.linalg.lstsq(np.asarray(rows, dtype=float), np.asarray(rhs, dtype=float), rcond=None)
            pred = float(
                np.exp(
                    coeffs[0]
                    + coeffs[1] * np.log(table.index_1[i])
                    + coeffs[2] * np.log(table.index_2[j])
                )
            )
            errors.append(abs(pred - y_target) / y_target)

    if not errors:
        return LocalFitSummary(
            table_id=table.table_id,
            radius=radius,
            evaluated_points=0,
            skipped_points=skipped,
            max_relative_error=float("nan"),
            p95_relative_error=float("nan"),
            mean_relative_error=float("nan"),
        )
    arr = np.asarray(errors, dtype=float)
    return LocalFitSummary(
        table_id=table.table_id,
        radius=radius,
        evaluated_points=int(arr.size),
        skipped_points=skipped,
        max_relative_error=float(np.max(arr)),
        p95_relative_error=float(np.percentile(arr, 95)),
        mean_relative_error=float(np.mean(arr)),
    )


def summarize_fit_errors(fits: Iterable[LogAffineFit]) -> dict[str, Any]:
    fit_list = list(fits)
    if not fit_list:
        return {"table_count": 0}
    max_errors = np.asarray([fit.max_relative_error for fit in fit_list], dtype=float)
    p95_errors = np.asarray([fit.p95_relative_error for fit in fit_list], dtype=float)
    mean_errors = np.asarray([fit.mean_relative_error for fit in fit_list], dtype=float)
    return {
        "table_count": len(fit_list),
        "max_relative_error_max": float(np.max(max_errors)),
        "max_relative_error_p95": float(np.percentile(max_errors, 95)),
        "p95_relative_error_p95": float(np.percentile(p95_errors, 95)),
        "mean_relative_error_median": float(np.median(mean_errors)),
    }


def summarize_local_fit_errors(summaries: Iterable[LocalFitSummary]) -> dict[str, Any]:
    summary_list = [summary for summary in summaries if summary.evaluated_points > 0]
    if not summary_list:
        return {"table_count": 0}
    max_errors = np.asarray([summary.max_relative_error for summary in summary_list], dtype=float)
    p95_errors = np.asarray([summary.p95_relative_error for summary in summary_list], dtype=float)
    mean_errors = np.asarray([summary.mean_relative_error for summary in summary_list], dtype=float)
    return {
        "table_count": len(summary_list),
        "evaluated_points": int(sum(summary.evaluated_points for summary in summary_list)),
        "skipped_points": int(sum(summary.skipped_points for summary in summary_list)),
        "max_relative_error_max": float(np.max(max_errors)),
        "max_relative_error_p95": float(np.percentile(max_errors, 95)),
        "p95_relative_error_p95": float(np.percentile(p95_errors, 95)),
        "mean_relative_error_median": float(np.median(mean_errors)),
    }


def summarize_liberty_path(path: str | Path, max_tables: int = 0, local_radius: int = 1) -> dict[str, Any]:
    liberty_path = Path(path)
    root = parse_liberty_file(liberty_path)
    tables = extract_nldm_tables(root)
    if max_tables:
        tables = tables[:max_tables]
    fits: list[LogAffineFit] = []
    skipped: list[str] = []
    for table in tables:
        try:
            fits.append(fit_log_affine(table))
        except ValueError as exc:
            skipped.append(str(exc))
    local_summaries: list[LocalFitSummary] = []
    local_skipped: list[str] = []
    for table in tables:
        try:
            local_summaries.append(local_log_affine_leave_one_out(table, radius=local_radius))
        except ValueError as exc:
            local_skipped.append(str(exc))
    return {
        "liberty": str(liberty_path),
        "cell_count": len(extract_cell_summaries(root)),
        "timing_table_count": len(tables),
        "fit_table_count": len(fits),
        "skipped_table_count": len(skipped),
        "skipped_examples": skipped[:10],
        "fit_summary": summarize_fit_errors(fits),
        "local_radius": local_radius,
        "local_skipped_table_count": len(local_skipped),
        "local_skipped_examples": local_skipped[:10],
        "local_fit_summary": summarize_local_fit_errors(local_summaries),
    }


def _table_templates(library: LibertyGroup) -> dict[str, LibertyGroup]:
    return {template.name: template for template in library.child_groups("lu_table_template")}


def _walk_groups(group: LibertyGroup, group_type: str) -> Iterable[LibertyGroup]:
    for child in group.children:
        if child.group_type == group_type:
            yield child
        yield from _walk_groups(child, group_type)


def _numbers_from_attr(value: Any) -> np.ndarray:
    if value is None:
        return np.asarray([], dtype=float)
    parts: list[str] = []
    if isinstance(value, list):
        for item in value:
            parts.extend(str(item).replace(",", " ").split())
    else:
        parts.extend(str(value).replace(",", " ").split())
    return np.asarray([float(part) for part in parts], dtype=float)


def _values_matrix(value: Any) -> np.ndarray:
    if value is None:
        raise LibertyParseError("missing values attribute")
    rows = value if isinstance(value, list) else [value]
    parsed_rows = [_numbers_from_attr(row) for row in rows]
    if not parsed_rows:
        raise LibertyParseError("empty values attribute")
    width = parsed_rows[0].size
    if width == 0 or any(row.size != width for row in parsed_rows):
        raise LibertyParseError("ragged values matrix")
    return np.vstack(parsed_rows)


def _clamp_axis_value(value: float, axis: np.ndarray, clamp: bool) -> float:
    lo = float(axis[0])
    hi = float(axis[-1])
    if lo <= value <= hi:
        return value
    if not clamp:
        raise ValueError(f"value {value} outside axis range [{lo}, {hi}]")
    return min(max(value, lo), hi)


def _axis_bracket(axis: np.ndarray, value: float) -> tuple[int, int, float]:
    if axis.size == 1:
        return 0, 0, 0.0
    hi = int(np.searchsorted(axis, value, side="left"))
    if hi <= 0:
        return 0, 0, 0.0
    if hi >= axis.size:
        return axis.size - 1, axis.size - 1, 0.0
    lo = hi - 1
    denom = float(axis[hi] - axis[lo])
    frac = 0.0 if denom == 0 else float((value - axis[lo]) / denom)
    return lo, hi, frac


def _axis_bracket_indices(axis: np.ndarray, value: float) -> list[int]:
    if axis.size == 1:
        return [0]
    hi = int(np.searchsorted(axis, value, side="left"))
    if hi <= 0:
        return [0, 1]
    if hi >= axis.size:
        return [axis.size - 2, axis.size - 1]
    return [hi - 1, hi]


def _nearest_log_axis_index(axis: np.ndarray, value: float) -> int:
    return int(np.argmin(np.abs(np.log(axis) - np.log(value))))


def _as_optional_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, list):
        if not value:
            return None
        value = value[0]
    try:
        return float(str(value))
    except ValueError:
        return None


def _as_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, list):
        if not value:
            return None
        value = value[0]
    return str(value)


def _as_optional_bool(value: Any) -> bool | None:
    text = _as_optional_str(value)
    if text is None:
        return None
    normalized = text.strip().lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    return None


_TIME_UNIT_FACTORS = {
    "fs": 1e-15,
    "ps": 1e-12,
    "ns": 1e-9,
    "us": 1e-6,
    "ms": 1e-3,
    "s": 1.0,
}
_CAPACITANCE_UNIT_FACTORS = {
    "af": 1e-18,
    "ff": 1e-15,
    "pf": 1e-12,
    "nf": 1e-9,
    "uf": 1e-6,
    "mf": 1e-3,
    "f": 1.0,
}
_SCALED_UNIT_RE = re.compile(r"\A\s*([-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?)\s*([A-Za-z]+)\s*\Z")


def _parse_scaled_unit(value: Any, factors: dict[str, float]) -> float | None:
    if value is None:
        return None
    if isinstance(value, list):
        if len(value) >= 2:
            try:
                magnitude = float(value[0])
            except (TypeError, ValueError):
                return None
            factor = factors.get(str(value[1]).lower())
            return None if factor is None else magnitude * factor
        if len(value) == 1:
            value = value[0]
        else:
            return None
    match = _SCALED_UNIT_RE.match(str(value))
    if match is None:
        return None
    factor = factors.get(match.group(2).lower())
    if factor is None:
        return None
    return float(match.group(1)) * factor


def _tokenize(text: str) -> list[str]:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    text = re.sub(r"//.*?$", "", text, flags=re.MULTILINE)
    text = re.sub(r"\\\s*\n", "", text)
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text):
        token = match.group(0)
        if token.isspace() or token == "\\":
            continue
        if token.startswith('"') and token.endswith('"'):
            token = _unquote(token)
        tokens.append(token)
    return tokens


def _unquote(token: str) -> str:
    body = token[1:-1]
    return body.replace(r"\"", '"').replace(r"\\", "\\")


class _Parser:
    def __init__(self, tokens: list[str]):
        self.tokens = tokens
        self.pos = 0

    def parse(self) -> LibertyGroup:
        root = LibertyGroup("root")
        while not self._eof():
            self._parse_statement(root)
        return root

    def _parse_statement(self, parent: LibertyGroup) -> None:
        name = self._take()
        if name in {"}", ";"}:
            return
        if self._peek() == ":":
            self._take()
            parent.attrs[name] = self._parse_simple_attr_value()
            return
        if self._peek() == "(":
            args = self._parse_arg_list()
            next_token = self._peek()
            if next_token == "{":
                self._take()
                child = LibertyGroup(name, tuple(args))
                while not self._eof() and self._peek() != "}":
                    self._parse_statement(child)
                self._expect("}")
                parent.children.append(child)
                return
            if next_token == ";":
                self._take()
                parent.attrs[name] = args
                return
            raise LibertyParseError(f"expected '{{' or ';' after {name}(...)")
        if self._peek() == "{":
            self._take()
            child = LibertyGroup(name)
            while not self._eof() and self._peek() != "}":
                self._parse_statement(child)
            self._expect("}")
            parent.children.append(child)
            return
        raise LibertyParseError(f"unexpected token after {name}: {self._peek()!r}")

    def _parse_simple_attr_value(self) -> Any:
        parts: list[str] = []
        while not self._eof() and self._peek() != ";":
            if parts and self._looks_like_statement_start():
                break
            token = self._take()
            if token != ",":
                parts.append(token)
        if self._peek() == ";":
            self._expect(";")
        if len(parts) == 1:
            return parts[0]
        return " ".join(parts)

    def _looks_like_statement_start(self) -> bool:
        token = self._peek()
        next_token = self.tokens[self.pos + 1] if self.pos + 1 < len(self.tokens) else None
        return bool(token and _IDENT_RE.match(token) and next_token in {":", "("})

    def _parse_arg_list(self) -> list[str]:
        self._expect("(")
        args: list[str] = []
        parts: list[str] = []
        depth = 0
        while not self._eof():
            token = self._take()
            if token == "(":
                depth += 1
                parts.append(token)
            elif token == ")":
                if depth == 0:
                    if parts:
                        args.append(" ".join(parts).strip())
                    return args
                depth -= 1
                parts.append(token)
            elif token == "," and depth == 0:
                args.append(" ".join(parts).strip())
                parts = []
            else:
                parts.append(token)
        raise LibertyParseError("unterminated argument list")

    def _peek(self) -> str | None:
        if self._eof():
            return None
        return self.tokens[self.pos]

    def _take(self) -> str:
        if self._eof():
            raise LibertyParseError("unexpected end of file")
        token = self.tokens[self.pos]
        self.pos += 1
        return token

    def _expect(self, expected: str) -> None:
        token = self._take()
        if token != expected:
            raise LibertyParseError(f"expected {expected!r}, got {token!r}")

    def _eof(self) -> bool:
        return self.pos >= len(self.tokens)


def _main() -> int:
    parser = argparse.ArgumentParser(description="Summarize Liberty NLDM log-affine fit errors")
    parser.add_argument("liberty", nargs="+", type=Path)
    parser.add_argument("--max-tables", type=int, default=0)
    parser.add_argument("--local-radius", type=int, default=1)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    reports = [summarize_liberty_path(path, max_tables=args.max_tables, local_radius=args.local_radius) for path in args.liberty]
    if len(reports) == 1:
        report = reports[0]
    else:
        report = {
            "library_count": len(reports),
            "liberty_files": [report["liberty"] for report in reports],
            "cell_count": sum(int(report["cell_count"]) for report in reports),
            "timing_table_count": sum(int(report["timing_table_count"]) for report in reports),
            "fit_table_count": sum(int(report["fit_table_count"]) for report in reports),
            "skipped_table_count": sum(int(report["skipped_table_count"]) for report in reports),
            "local_radius": args.local_radius,
            "local_evaluated_points": sum(
                int(report["local_fit_summary"].get("evaluated_points", 0)) for report in reports
            ),
            "local_skipped_points": sum(
                int(report["local_fit_summary"].get("skipped_points", 0)) for report in reports
            ),
            "libraries": reports,
        }
    payload = json.dumps(report, indent=2, sort_keys=True)
    if args.out is None:
        print(payload)
    else:
        args.out.write_text(payload + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
