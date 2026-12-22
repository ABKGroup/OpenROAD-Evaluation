#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


REQUIRED_INPUT_FILES = (
    "6_1_fill.odb",
    "6_1_fill.sdc",
    "5_route.sdc",
)

REQUIRED_SOURCE_HASHES = (
    "flow/scripts/final_report.tcl",
    "flow/scripts/pdnsim_single_net.tcl",
    "flow/scripts/report_metrics.tcl",
    "flow/scripts/util.tcl",
    "flow/scripts/variables.yaml",
    "flow/util/pdnsim_parallel.py",
    "flow/util/pdnsim_cache_manifest.py",
    "flow/util/report_checks_parallel.py",
    "flow/scripts/report_checks_parallel.tcl",
)

PORTABLE_EXACT_FIELDS = (
    "tool_versions",
    "command_key",
    "platform_files",
    "design_files",
    "hard_gates",
)

PORTABLE_EXACT_ALLOWED_FIELDS = frozenset(
    (
        "schema",
        "module",
        "platform",
        "design",
        "variant",
        "metrics_sha256",
        "input_files",
        "env",
        "source_hashes",
        *PORTABLE_EXACT_FIELDS,
    )
)

PORTABLE_EXACT_SCALAR_FIELDS = (
    "schema",
    "module",
    "platform",
    "design",
    "variant",
    "metrics_sha256",
)

PORTABLE_EXACT_IDENTITY_FIELDS = (
    "module",
    "platform",
    "design",
    "variant",
)

DEFAULT_ENV_KEYS = (
    "OPENROAD_PSM_USE_CUDA_CG",
    "OPENROAD_PSM_CUDA_CG_TOL",
    "OPENROAD_PSM_CUDA_CG_MAX_ITERS",
    "PDNSIM_PARALLEL_NETS",
    "PDNSIM_PARALLEL_THREADS",
    "PDNSIM_PARALLEL_MAX_PROCS",
    "PDNSIM_PARALLEL_EARLY_LAUNCH",
    "PDNSIM_PARALLEL_READ_SPEF",
    "PDNSIM_PARALLEL_ASYNC",
    "PDNSIM_EARLY_REQUIRE_MANIFEST",
    "PDNSIM_EARLY_REQUIRE_PORTABLE_EXACT",
    "REPORT_POWER_PARALLEL",
)

PORTABLE_EXACT_HARD_GATE_SETS = (
    ("artifact_equality", "native_portable_manifest", "source_default_metrics"),
    ("odb_exact", "json_exact", "rpt_exact", "spef_normalized"),
)

PORTABLE_EXACT_ALLOWED_HARD_GATES = frozenset(
    gate for gate_set in PORTABLE_EXACT_HARD_GATE_SETS for gate in gate_set
)

PORTABLE_EXACT_TOOL_VERSION_KEYS = frozenset(
    ("python", "orfs", "openroad", "manifest_utility")
)

PORTABLE_EXACT_TOOL_VERSION_FIELDS = {
    "python": frozenset(("executable", "version", "sha256")),
    "orfs": frozenset(("path", "git")),
    "openroad": frozenset(("path", "sha256", "exit_code", "version")),
    "manifest_utility": frozenset(("path", "sha256")),
}

PORTABLE_EXACT_COMMAND_KEY_FIELDS = frozenset(("cwd", "argv", "sha256"))
PORTABLE_PATH_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
PORTABLE_UNSIGNED_INT_RE = re.compile(r"^[0-9]+$")
PORTABLE_SIGNED_INT_RE = re.compile(r"^-?[0-9]+$")
PORTABLE_FLOAT_RE = re.compile(r"^(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$")

PORTABLE_BOOL_ENV_KEYS = frozenset(
    (
        "OPENROAD_PSM_USE_CUDA_CG",
        "PDNSIM_PARALLEL_READ_SPEF",
        "PDNSIM_EARLY_REQUIRE_MANIFEST",
        "PDNSIM_EARLY_REQUIRE_PORTABLE_EXACT",
    )
)
PORTABLE_MODE_INT_ENV_KEYS = frozenset(
    (
        "PDNSIM_PARALLEL_NETS",
        "PDNSIM_PARALLEL_EARLY_LAUNCH",
        "PDNSIM_PARALLEL_ASYNC",
        "REPORT_POWER_PARALLEL",
    )
)
PORTABLE_AUTO_POSITIVE_INT_ENV_KEYS = frozenset(("PDNSIM_PARALLEL_THREADS",))
PORTABLE_POSITIVE_INT_ENV_KEYS = frozenset(
    (
        "OPENROAD_PSM_CUDA_CG_MAX_ITERS",
        "PDNSIM_PARALLEL_MAX_PROCS",
    )
)
PORTABLE_POSITIVE_FLOAT_ENV_KEYS = frozenset(("OPENROAD_PSM_CUDA_CG_TOL",))

PLATFORM_FILE_SUFFIXES = (
    ".cfg",
    ".json",
    ".lef",
    ".lib",
    ".mk",
    ".rcx",
    ".rules",
    ".sdc",
    ".tcl",
    ".tf",
    ".tlef",
)

DESIGN_FILE_SUFFIXES = (
    ".cfg",
    ".def",
    ".json",
    ".lef",
    ".lib",
    ".mk",
    ".sdc",
    ".spef",
    ".sv",
    ".tcl",
    ".v",
)


def sha256(path: Path) -> str:
    if not path.exists():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fail(message: str) -> int:
    print(f"PDNSim cache manifest reject: {message}")
    return 2


def stable_json_hash(data: Any) -> str:
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


class DuplicateManifestKeyError(ValueError):
    pass


def reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise DuplicateManifestKeyError(key)
        out[key] = value
    return out


def load_manifest(path: Path) -> tuple[dict[str, Any] | None, str]:
    try:
        data = json.loads(
            path.read_text(),
            object_pairs_hook=reject_duplicate_json_keys,
        )
    except DuplicateManifestKeyError as exc:
        return None, f"manifest JSON duplicate key: {exc}"
    except json.JSONDecodeError as exc:
        return None, f"manifest JSON parse failed: {exc}"
    except OSError as exc:
        return None, f"manifest read failed: {exc}"
    if not isinstance(data, dict):
        return None, "manifest JSON root is not an object"
    return data, ""


def resolve_path(rel: str, base: Path) -> Path:
    path = Path(rel)
    if not path.is_absolute():
        path = base / path
    return path


def has_symlink_component(path: Path) -> bool:
    current = Path(path.anchor) if path.is_absolute() else Path()
    parts = path.parts[1:] if path.is_absolute() else path.parts
    for part in parts:
        current = current / part
        if current.is_symlink():
            return True
    return False


def is_portable_relative_key(rel: str) -> bool:
    if not rel or rel.startswith("/") or "\\" in rel:
        return False
    return all(part not in ("", ".", "..") for part in rel.split("/"))


def is_clean_identity_segment(value: str) -> bool:
    if not value or value != value.strip() or value in {".", ".."}:
        return False
    if any(
        char.isspace() or ord(char) < 32 or ord(char) == 127 or ord(char) > 126
        for char in value
    ):
        return False
    return PORTABLE_PATH_SEGMENT_RE.fullmatch(value) is not None


def is_valid_env_key(value: str) -> bool:
    if not value or "=" in value or "\x00" in value:
        return False
    return not any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in value)


def is_valid_env_value(value: str, require_portable_exact: bool = False) -> bool:
    if "\x00" in value:
        return False
    if require_portable_exact and any(
        char.isspace() or ord(char) < 32 or ord(char) == 127
        for char in value
    ):
        return False
    return True


def portable_env_shape_error(key: str, value: str) -> str:
    if value == "":
        return ""
    if key in PORTABLE_BOOL_ENV_KEYS and value not in {"0", "1"}:
        return f"env value must be 0 or 1 for portable exact: {key}={value}"
    if key in PORTABLE_MODE_INT_ENV_KEYS and value not in {"-1", "0", "1"}:
        return f"env value must be -1, 0, or 1 for portable exact: {key}={value}"
    if key in PORTABLE_AUTO_POSITIVE_INT_ENV_KEYS:
        if not PORTABLE_SIGNED_INT_RE.fullmatch(value):
            return f"env value must be -1 or a positive integer for portable exact: {key}={value}"
        numeric_value = int(value)
        if numeric_value < -1 or numeric_value == 0:
            return f"env value must be -1 or a positive integer for portable exact: {key}={value}"
    if key in PORTABLE_POSITIVE_INT_ENV_KEYS:
        if not PORTABLE_UNSIGNED_INT_RE.fullmatch(value):
            return f"env value must be a positive integer for portable exact: {key}={value}"
        numeric_value = int(value)
        if numeric_value <= 0:
            return f"env value must be a positive integer for portable exact: {key}={value}"
    if key in PORTABLE_POSITIVE_FLOAT_ENV_KEYS:
        if not PORTABLE_FLOAT_RE.fullmatch(value):
            return f"env value must be a positive float for portable exact: {key}={value}"
        numeric_value = float(value)
        if not math.isfinite(numeric_value) or numeric_value <= 0:
            return f"env value must be a positive finite float for portable exact: {key}={value}"
    return ""


def is_sha256_hex(value: str) -> bool:
    return len(value) == 64 and all(char in "0123456789abcdef" for char in value.lower())


def check_hash_map(
    name: str,
    values: Any,
    base: Path,
    require_relative_keys: bool = False,
    required_prefix: str = "",
) -> str:
    if values is None:
        return ""
    if not isinstance(values, dict):
        return f"{name} is present but not an object"
    for rel, expected in sorted(values.items()):
        if require_relative_keys and not is_portable_relative_key(str(rel)):
            return f"{name} path must be relative for portable exact: {rel}"
        if required_prefix and not str(rel).startswith(required_prefix.rstrip("/") + "/"):
            return f"{name} path escapes portable root: {rel}"
        if not isinstance(expected, str) or not expected:
            return f"{name} sha missing for {rel}"
        if require_relative_keys and not is_sha256_hex(expected):
            return f"{name} sha must be sha256 hex for {rel}"
        path = resolve_path(rel, base)
        if require_relative_keys:
            try:
                path.resolve().relative_to(base.resolve())
            except ValueError:
                return f"{name} path must resolve inside orfs-root: {rel}"
            if path.is_symlink():
                return f"{name} path must not be a symlink for portable exact: {rel}"
            if path.exists() and not path.is_file():
                return f"{name} path missing or not a regular file: {rel}"
        actual = sha256(path)
        if expected != actual:
            return f"{name} sha mismatch for {rel}: {expected} != {actual}"
    return ""


def check_hard_gates(values: Any, require_portable_exact: bool = False) -> str:
    if values is None:
        return ""
    if not isinstance(values, dict) or not values:
        return "hard_gates is present but not a non-empty object"
    if require_portable_exact:
        hard_gate_keys = set(values)
        extra_hard_gates = sorted(hard_gate_keys - PORTABLE_EXACT_ALLOWED_HARD_GATES)
        if extra_hard_gates:
            return f"hard gate key not allowed for portable exact: {','.join(extra_hard_gates)}"
        for gate, verdict in sorted(values.items()):
            if not isinstance(verdict, str):
                return f"hard gate value must be string for portable exact: {gate}"
            text = verdict.strip().lower()
            if text not in {"pass", "exact_match"}:
                return f"hard gate value must be pass or exact_match for portable exact: {gate}={verdict}"
        if not any(hard_gate_keys == set(gate_set) for gate_set in PORTABLE_EXACT_HARD_GATE_SETS):
            sets = " or ".join("+".join(gate_set) for gate_set in PORTABLE_EXACT_HARD_GATE_SETS)
            return f"hard_gates must match one portable exact gate set exactly: {sets}"
        return ""
    passing = {"pass", "true", "exact_match", "not_counted", "pass_expected_reject"}
    for name, value in sorted(values.items()):
        if not str(name).strip():
            return "hard_gates key is empty"
        if not isinstance(value, str):
            return f"hard gate value must be string for portable exact: {name}"
        text = str(value).strip().lower()
        if text not in passing:
            return f"hard_gates.{name} is not passing: {value}"
    return ""


def check_portable_fields(data: dict[str, Any], orfs_root: Path, require_portable_exact: bool = False) -> str:
    tool_versions = data.get("tool_versions")
    if tool_versions is not None and (not isinstance(tool_versions, dict) or not tool_versions):
        return "tool_versions is present but not a non-empty object"

    command_key = data.get("command_key")
    if command_key is not None:
        if isinstance(command_key, str):
            if not command_key:
                return "command_key is present but empty"
        elif isinstance(command_key, dict):
            digest = command_key.get("sha256")
            argv = command_key.get("argv")
            if not isinstance(digest, str) or not digest:
                return "command_key.sha256 missing"
            if not isinstance(argv, list) or not argv:
                return "command_key.argv missing"
        else:
            return "command_key is present but not a string or object"

    platform = str(data.get("platform", ""))
    design = str(data.get("design", ""))
    error = check_hash_map(
        "platform_files",
        data.get("platform_files"),
        orfs_root,
        require_portable_exact,
        f"flow/platforms/{platform}" if require_portable_exact else "",
    )
    if error:
        return error
    error = check_hash_map(
        "design_files",
        data.get("design_files"),
        orfs_root,
        require_portable_exact,
        f"flow/designs/{platform}/{design}" if require_portable_exact else "",
    )
    if error:
        return error
    return check_hard_gates(data.get("hard_gates"), require_portable_exact)


def portable_missing_fields(data: dict[str, Any]) -> list[str]:
    missing: list[str] = []
    for field in PORTABLE_EXACT_FIELDS:
        if data.get(field) in (None, "", {}, []):
            missing.append(field)
    return missing


def validate_portable_schema(data: dict[str, Any]) -> str:
    extra = sorted(set(data) - PORTABLE_EXACT_ALLOWED_FIELDS)
    if extra:
        return f"portable exact unknown fields: {','.join(extra)}"
    return ""


def validate_portable_scalars(data: dict[str, Any]) -> str:
    for field in PORTABLE_EXACT_SCALAR_FIELDS:
        if not isinstance(data.get(field), str):
            return f"portable exact field must be string: {field}"
    for field in PORTABLE_EXACT_IDENTITY_FIELDS:
        if not is_clean_identity_segment(data[field]):
            return f"portable exact identity field must be a clean portable path segment: {field}={data[field]}"
    if not is_sha256_hex(data["metrics_sha256"]):
        return "portable exact metrics_sha256 must be sha256 hex"
    return ""


def audit_manifest(data: dict[str, Any]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for field in (
        "schema",
        "module",
        "platform",
        "design",
        "variant",
        "metrics_sha256",
        "input_files",
        "source_hashes",
        "env",
        *PORTABLE_EXACT_FIELDS,
    ):
        value = data.get(field)
        if field in PORTABLE_EXACT_FIELDS:
            verdict = "pass" if value not in (None, "", {}, []) else "gap"
        else:
            verdict = "pass" if value not in (None, "", {}, []) else "fail"
        rows.append(
            {
                "field": field,
                "verdict": verdict,
                "detail": "present" if verdict == "pass" else "missing",
            }
        )
    input_files = data.get("input_files")
    for rel in REQUIRED_INPUT_FILES:
        present = isinstance(input_files, dict) and bool(input_files.get(rel))
        rows.append(
            {
                "field": f"input_files.{rel}",
                "verdict": "pass" if present else "fail",
                "detail": "present" if present else "missing",
            }
        )
    source_hashes = data.get("source_hashes")
    for rel in REQUIRED_SOURCE_HASHES:
        present = isinstance(source_hashes, dict) and bool(source_hashes.get(rel))
        rows.append(
            {
                "field": f"source_hashes.{rel}",
                "verdict": "pass" if present else "fail",
                "detail": "present" if present else "missing",
            }
        )
    return rows


def validate(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest)
    metrics_path = Path(args.metrics)
    results_dir = Path(args.results_dir)
    orfs_root = Path(args.orfs_root)

    if not manifest_path.exists():
        return fail(f"manifest missing: {manifest_path}")
    if not metrics_path.exists():
        return fail(f"metrics file missing: {metrics_path}")
    if args.require_portable_exact:
        if not manifest_path.is_absolute() or not manifest_path.is_file():
            return fail(f"manifest must be an absolute file for portable exact: {manifest_path}")
        if manifest_path.is_symlink():
            return fail(f"manifest must not be a symlink for portable exact: {manifest_path}")
        if has_symlink_component(manifest_path):
            return fail(f"manifest must not contain symlink components for portable exact: {manifest_path}")
        if not metrics_path.is_absolute() or not metrics_path.is_file():
            return fail(f"metrics file must be an absolute file for portable exact: {metrics_path}")
        if metrics_path.is_symlink():
            return fail(f"metrics file must not be a symlink for portable exact: {metrics_path}")
        if has_symlink_component(metrics_path):
            return fail(f"metrics file must not contain symlink components for portable exact: {metrics_path}")
        if not orfs_root.is_absolute() or not orfs_root.is_dir():
            return fail(f"orfs-root must be an absolute directory for portable exact: {orfs_root}")
        if orfs_root.is_symlink():
            return fail(f"orfs-root must not be a symlink for portable exact: {orfs_root}")
        if has_symlink_component(orfs_root):
            return fail(f"orfs-root must not contain symlink components for portable exact: {orfs_root}")
        if not results_dir.is_absolute() or not results_dir.is_dir():
            return fail(f"results-dir must be an absolute directory for portable exact: {results_dir}")
        if results_dir.is_symlink():
            return fail(f"results-dir must not be a symlink for portable exact: {results_dir}")
        if has_symlink_component(results_dir):
            return fail(f"results-dir must not contain symlink components for portable exact: {results_dir}")

    data, error = load_manifest(manifest_path)
    if data is None:
        return fail(error)
    if args.require_portable_exact:
        portable_error = validate_portable_scalars(data)
        if portable_error:
            return fail(portable_error)
    if data.get("schema") != "orfs-pdnsim-cache-v1":
        return fail("schema is not orfs-pdnsim-cache-v1")
    if data.get("module") != args.module:
        return fail(f"module mismatch: {data.get('module')} != {args.module}")
    if data.get("platform") != args.platform:
        return fail(f"platform mismatch: {data.get('platform')} != {args.platform}")
    if data.get("design") != args.design:
        return fail(f"design mismatch: {data.get('design')} != {args.design}")
    if args.require_portable_exact and args.variant is None:
        return fail("external variant expectation is required for portable exact")
    if args.variant is not None:
        if not is_clean_identity_segment(args.variant):
            return fail(f"variant argument must be a clean portable path segment: {args.variant}")
        if data.get("variant") != args.variant:
            return fail(f"variant mismatch: {data.get('variant')} != {args.variant}")

    expected_metrics = data.get("metrics_sha256", "")
    actual_metrics = sha256(metrics_path)
    if not expected_metrics or expected_metrics != actual_metrics:
        return fail(f"metrics sha mismatch: {expected_metrics} != {actual_metrics}")

    input_files = data.get("input_files")
    if not isinstance(input_files, dict):
        return fail("input_files missing or not an object")
    if args.require_portable_exact:
        extra_inputs = sorted(set(input_files) - set(REQUIRED_INPUT_FILES))
        if extra_inputs:
            return fail(f"input_files key not allowed for portable exact: {extra_inputs[0]}")
        for rel in input_files:
            if not is_portable_relative_key(str(rel)):
                return fail(f"input_files key is not portable relative: {rel}")
        for rel, expected in sorted(input_files.items()):
            if not isinstance(expected, str) or not is_sha256_hex(expected):
                return fail(f"input sha must be sha256 hex for {rel}")
    for rel in REQUIRED_INPUT_FILES:
        if not input_files.get(rel):
            return fail(f"input sha missing for {rel}")
    for rel, expected in sorted(input_files.items()):
        path = Path(rel)
        if not path.is_absolute():
            path = results_dir / rel
        if args.require_portable_exact:
            try:
                path.resolve().relative_to(results_dir.resolve())
            except ValueError:
                return fail(f"input_files path must resolve inside results-dir: {rel}")
            if path.is_symlink():
                return fail(f"input_files path must not be a symlink: {rel}")
            if has_symlink_component(path):
                return fail(f"input_files path must not contain symlink components: {rel}")
            if path.exists() and not path.is_file():
                return fail(f"input_files path missing or not a regular file: {rel}")
        actual = sha256(path)
        if expected != actual:
            return fail(f"input sha mismatch for {rel}: {expected} != {actual}")

    source_hashes = data.get("source_hashes")
    if not isinstance(source_hashes, dict):
        return fail("source_hashes missing or not an object")
    if args.require_portable_exact:
        extra_sources = sorted(set(source_hashes) - set(REQUIRED_SOURCE_HASHES))
        if extra_sources:
            return fail(f"source_hashes key not allowed for portable exact: {extra_sources[0]}")
        for rel in source_hashes:
            if not is_portable_relative_key(str(rel)):
                return fail(f"source_hashes key is not portable relative: {rel}")
        for rel, expected in sorted(source_hashes.items()):
            if not isinstance(expected, str) or not is_sha256_hex(expected):
                return fail(f"source sha must be sha256 hex for {rel}")
    for rel in REQUIRED_SOURCE_HASHES:
        if not source_hashes.get(rel):
            return fail(f"source sha missing for {rel}")
    for rel, expected in sorted(source_hashes.items()):
        path = Path(rel)
        if not path.is_absolute():
            path = orfs_root / rel
        if args.require_portable_exact:
            try:
                path.resolve().relative_to(orfs_root.resolve())
            except ValueError:
                return fail(f"source_hashes path must resolve inside orfs-root: {rel}")
            if path.is_symlink():
                return fail(f"source_hashes path must not be a symlink: {rel}")
            if has_symlink_component(path):
                return fail(f"source_hashes path must not contain symlink components: {rel}")
            if path.exists() and not path.is_file():
                return fail(f"source_hashes path missing or not a regular file: {rel}")
        actual = sha256(path)
        if expected != actual:
            return fail(f"source sha mismatch for {rel}: {expected} != {actual}")

    env_values = data.get("env", {})
    if args.require_portable_exact and (not isinstance(env_values, dict) or not env_values):
        return fail("env missing or not a non-empty object")
    if not isinstance(env_values, dict):
        return fail("env is present but not an object")
    for key in env_values:
        if not isinstance(key, str) or not is_valid_env_key(key):
            return fail(f"env key is not valid: {key!r}")
    if args.require_portable_exact:
        for key in DEFAULT_ENV_KEYS:
            if key not in env_values:
                return fail(f"env key missing for {key}")
        extra_env_keys = sorted(set(env_values) - set(DEFAULT_ENV_KEYS))
        if extra_env_keys:
            return fail(f"env key not allowed for portable exact: {extra_env_keys[0]}")
    for key, expected in sorted(env_values.items()):
        if not isinstance(expected, str):
            return fail(f"env value must be string: {key}")
        if not is_valid_env_value(expected, args.require_portable_exact):
            if args.require_portable_exact:
                return fail(f"env value must not contain whitespace or control characters for portable exact: {key}")
            return fail(f"env value is not valid: {key}")
        # Legacy manifests treated empty values as unpinned. Portable-exact
        # manifests bind absence too, so a later populated env var is a miss.
        if expected == "" and not args.require_portable_exact:
            continue
        actual = os.environ.get(key, "")
        if expected != actual:
            return fail(f"env mismatch for {key}: {expected!r} != {actual!r}")
        if args.require_portable_exact:
            shape_error = portable_env_shape_error(key, expected)
            if shape_error:
                return fail(shape_error)

    if args.require_portable_exact:
        portable_error = validate_portable_schema(data)
        if portable_error:
            return fail(portable_error)
        missing = portable_missing_fields(data)
        if missing:
            return fail(f"portable exact field missing: {','.join(missing)}")
        portable_error = validate_tool_versions(data, orfs_root)
        if portable_error:
            return fail(portable_error)
        portable_error = validate_command_key(data, orfs_root)
        if portable_error:
            return fail(portable_error)

    portable_error = check_portable_fields(data, orfs_root, args.require_portable_exact)
    if portable_error:
        return fail(portable_error)

    if args.require_portable_exact:
        print(f"PDNSim cache manifest portable exact accepted: {manifest_path}")
    print(f"PDNSim cache manifest accepted: {manifest_path}")
    return 0


def audit(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        return fail(f"manifest missing: {manifest_path}")
    data, error = load_manifest(manifest_path)
    if data is None:
        return fail(error)
    rows = audit_manifest(data)
    print("field\tverdict\tdetail")
    for row in rows:
        print(f"{row['field']}\t{row['verdict']}\t{row['detail']}")
    if args.require_portable_exact and any(row["verdict"] != "pass" for row in rows):
        return fail("portable exact audit fields incomplete")
    return 0


def git_rev(path: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    except subprocess.SubprocessError:
        return ""


def rel_to_orfs(path: Path, orfs_root: Path) -> str:
    try:
        return str(path.absolute().relative_to(orfs_root.absolute()))
    except ValueError:
        return str(path)


def collect_hashes(root: Path, orfs_root: Path, suffixes: tuple[str, ...]) -> dict[str, str]:
    if not root.exists():
        return {}
    rows: dict[str, str] = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in suffixes):
        rows[rel_to_orfs(path, orfs_root)] = sha256(path)
    return rows


def hash_selected_files(orfs_root: Path, files: list[str]) -> dict[str, str]:
    rows: dict[str, str] = {}
    for item in files:
        path = Path(item)
        if not path.is_absolute():
            path = orfs_root / path
        rows[rel_to_orfs(path, orfs_root)] = sha256(path)
    return rows


def duplicate_item_error(option_name: str, items: list[str]) -> str:
    seen = set()
    for item in items:
        if item in seen:
            return f"duplicate {option_name} value: {item}"
        seen.add(item)
    return ""


def invalid_build_path_key_error(option_name: str, rels: list[str]) -> str:
    for rel in rels:
        if not rel:
            return f"{option_name} path key missing for manifest build"
        if any(char.isspace() or ord(char) < 32 or ord(char) > 126 for char in rel):
            return f"{option_name} path key must be printable ASCII without whitespace for manifest build: {rel}"
        if any(part in {"", ".", ".."} for part in rel.split("/")):
            return f"{option_name} path must be canonical relative form for manifest build: {rel}"
        path = Path(rel)
        if path.is_absolute() or ".." in path.parts or "." in path.parts:
            return f"{option_name} path must be relative and stay within root for manifest build: {rel}"
    return ""


def invalid_build_env_key_error(env_keys: list[str]) -> str:
    for key in env_keys:
        if not is_valid_env_key(key):
            return f"env key is not valid for manifest build: {key!r}"
    extra_env_keys = sorted(set(env_keys) - set(DEFAULT_ENV_KEYS))
    if extra_env_keys:
        return f"env key not allowed for manifest build: {extra_env_keys[0]}"
    for key in DEFAULT_ENV_KEYS:
        if key not in env_keys:
            return f"env key missing for manifest build: {key}"
    return ""


def invalid_build_identity_error(values: dict[str, str]) -> str:
    for field, value in values.items():
        if not is_clean_identity_segment(value):
            return f"portable exact identity field must be a clean portable path segment for manifest build: {field}={value}"
    return ""


def invalid_build_manifest_path_error(path: Path) -> str:
    if not path.is_absolute():
        return f"manifest path must be absolute for manifest build: {path}"
    if path.is_symlink():
        return f"manifest path must not be a symlink for manifest build: {path}"
    if has_symlink_component(path):
        return f"manifest path must not contain symlink components for manifest build: {path}"
    if path.exists() and not path.is_file():
        return f"manifest path exists and is not a regular file for manifest build: {path}"
    parent = path.parent
    if parent.exists() and not parent.is_dir():
        return f"manifest parent exists and is not a directory for manifest build: {parent}"
    return ""


def invalid_build_required_path_error(name: str, path: Path, kind: str) -> str:
    if not path.is_absolute():
        return f"{name} must be absolute for manifest build: {path}"
    if path.is_symlink():
        return f"{name} must not be a symlink for manifest build: {path}"
    if has_symlink_component(path):
        return f"{name} must not contain symlink components for manifest build: {path}"
    if kind == "file" and not path.is_file():
        return f"{name} must be an existing regular file for manifest build: {path}"
    if kind == "directory" and not path.is_dir():
        return f"{name} must be an existing directory for manifest build: {path}"
    return ""


def invalid_build_tree_root_error(name: str, path: Path, expected: Path) -> str:
    path_error = invalid_build_required_path_error(name, path, "directory")
    if path_error:
        return path_error
    if path.resolve() != expected.resolve():
        return f"{name} must be the canonical portable exact root for manifest build: {path.resolve()} != {expected.resolve()}"
    return ""


def invalid_build_member_file_error(name: str, rels: list[str], base: Path) -> str:
    for rel in rels:
        path = base / rel
        try:
            path.resolve().relative_to(base.resolve())
        except ValueError:
            return f"{name} path must resolve inside base for manifest build: {rel}"
        if path.is_symlink():
            return f"{name} path must not be a symlink for manifest build: {rel}"
        if has_symlink_component(path):
            return f"{name} path must not contain symlink components for manifest build: {rel}"
        if not path.is_file():
            return f"{name} path missing or not a regular file for manifest build: {rel}"
    return ""


def parse_key_value(items: list[str]) -> dict[str, str]:
    values: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"expected KEY=VALUE: {item}")
        key, value = item.split("=", 1)
        if not key:
            raise ValueError(f"empty key in {item}")
        if key in values:
            raise ValueError(f"duplicate key in '{item}': {key}")
        values[key] = value
    return values


def tool_versions(orfs_root: Path, openroad_exe: str = "") -> dict[str, Any]:
    manifest_utility = orfs_root / "flow" / "util" / "pdnsim_cache_manifest.py"
    versions: dict[str, Any] = {
        "python": {
            "executable": sys.executable,
            "version": sys.version.split()[0],
            "sha256": sha256(Path(sys.executable)),
        },
        "orfs": {
            "path": str(orfs_root.resolve()),
            "git": git_rev(orfs_root),
        },
        "manifest_utility": {
            "path": str(manifest_utility.resolve()),
            "sha256": sha256(manifest_utility),
        },
    }
    if not openroad_exe:
        openroad_exe = os.environ.get("OPENROAD_EXE", "")
    if openroad_exe:
        openroad_path = Path(openroad_exe)
        entry: dict[str, Any] = {
            "path": openroad_exe,
            "sha256": sha256(openroad_path),
        }
        try:
            proc = subprocess.run(
                [str(openroad_path), "-version"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=15,
                check=False,
            )
            entry["exit_code"] = proc.returncode
            entry["version"] = proc.stdout.strip().splitlines()[0] if proc.stdout.strip() else ""
        except Exception as exc:
            entry["error"] = str(exc)
        versions["openroad"] = entry
    return versions


def validate_tool_versions(data: dict[str, Any], orfs_root: Path) -> str:
    tools = data.get("tool_versions")
    if not isinstance(tools, dict) or not tools:
        return "tool_versions missing or not a non-empty object"
    extra_tools = sorted(set(tools) - PORTABLE_EXACT_TOOL_VERSION_KEYS)
    if extra_tools:
        return f"tool_versions key not allowed for portable exact: {extra_tools[0]}"
    for tool, allowed_fields in PORTABLE_EXACT_TOOL_VERSION_FIELDS.items():
        entry = tools.get(tool)
        if isinstance(entry, dict):
            extra_fields = sorted(set(entry) - allowed_fields)
            if extra_fields:
                return f"tool_versions.{tool} key not allowed for portable exact: {extra_fields[0]}"

    python_info = tools.get("python")
    if not isinstance(python_info, dict) or not python_info.get("version"):
        return "tool_versions.python.version missing"
    if python_info.get("version") != sys.version.split()[0]:
        return f"tool_versions.python.version mismatch: {python_info.get('version')} != {sys.version.split()[0]}"
    python_exe = python_info.get("executable", "")
    python_expected = python_info.get("sha256", "")
    if not isinstance(python_exe, str) or not python_exe or not isinstance(python_expected, str) or not python_expected:
        return "tool_versions.python executable or sha256 missing"
    python_path = Path(python_exe)
    if not python_path.is_absolute() or not python_path.is_file():
        return f"tool_versions.python.executable must be an absolute file: {python_exe}"
    current_python = Path(sys.executable)
    if current_python.resolve() != python_path.resolve():
        return f"tool_versions.python executable mismatch: {current_python.resolve()} != {python_path.resolve()}"
    env_python = os.environ.get("PYTHON_EXE", "")
    if not env_python:
        return "PYTHON_EXE must be set for portable exact tool binding"
    env_python_path = Path(env_python)
    if not env_python_path.is_absolute() or not env_python_path.is_file():
        return f"PYTHON_EXE must be an absolute file for portable exact tool binding: {env_python}"
    if env_python_path.resolve() != python_path.resolve():
        return f"PYTHON_EXE mismatch for portable exact: {env_python_path.resolve()} != {python_path.resolve()}"
    if not is_sha256_hex(python_expected):
        return "tool_versions.python sha256 must be sha256 hex"
    python_actual = sha256(python_path)
    if python_expected != python_actual:
        return f"tool_versions.python sha mismatch: {python_expected} != {python_actual}"

    orfs_info = tools.get("orfs")
    if not isinstance(orfs_info, dict):
        return "tool_versions.orfs missing or not an object"
    orfs_git = orfs_info.get("git")
    if not isinstance(orfs_git, str) or not orfs_git:
        return "tool_versions.orfs.git missing"
    orfs_path = orfs_info.get("path", "")
    if not isinstance(orfs_path, str) or not orfs_path:
        return "tool_versions.orfs.path missing"
    manifest_orfs_root = Path(orfs_path)
    if not manifest_orfs_root.is_absolute() or not manifest_orfs_root.is_dir():
        return f"tool_versions.orfs.path must be an absolute directory: {orfs_path}"
    if manifest_orfs_root.is_symlink():
        return f"tool_versions.orfs.path must not be a symlink for portable exact: {orfs_path}"
    if has_symlink_component(manifest_orfs_root):
        return f"tool_versions.orfs.path must not contain symlink components for portable exact: {orfs_path}"
    if manifest_orfs_root.resolve() != orfs_root.resolve():
        return f"tool_versions.orfs.path mismatch: {manifest_orfs_root.resolve()} != {orfs_root.resolve()}"
    actual_git = git_rev(orfs_root)
    if orfs_git != actual_git:
        return f"tool_versions.orfs.git mismatch: {orfs_git} != {actual_git}"

    tool_paths: dict[str, Path] = {}
    for tool in ("openroad", "manifest_utility"):
        entry = tools.get(tool)
        if not isinstance(entry, dict):
            return f"tool_versions.{tool} missing or not an object"
        path_value = entry.get("path", "")
        expected = entry.get("sha256", "")
        if not isinstance(path_value, str) or not path_value or not isinstance(expected, str) or not expected:
            return f"tool_versions.{tool} path or sha256 missing"
        path = Path(path_value)
        if not path.is_absolute() or not path.is_file():
            return f"tool_versions.{tool} path must be an absolute file: {path_value}"
        if tool in {"openroad", "manifest_utility"} and path.is_symlink():
            return f"tool_versions.{tool} path must not be a symlink for portable exact: {path_value}"
        if tool in {"openroad", "manifest_utility"} and has_symlink_component(path):
            return f"tool_versions.{tool} path must not contain symlink components for portable exact: {path_value}"
        if tool == "manifest_utility" and path.resolve() != Path(__file__).resolve():
            return f"tool_versions.manifest_utility path mismatch: {path.resolve()} != {Path(__file__).resolve()}"
        if not is_sha256_hex(expected):
            return f"tool_versions.{tool} sha256 must be sha256 hex"
        actual = sha256(path)
        if expected != actual:
            return f"tool_versions.{tool} sha mismatch: {expected} != {actual}"
        tool_paths[tool] = path
    openroad_info = tools["openroad"]
    openroad_version = openroad_info.get("version")
    if not isinstance(openroad_version, str) or not openroad_version:
        return "tool_versions.openroad.version missing"
    openroad_exit_code = openroad_info.get("exit_code")
    if type(openroad_exit_code) is not int or openroad_exit_code != 0:
        return f"tool_versions.openroad.exit_code must be integer 0: {openroad_exit_code!r}"
    openroad_path = tool_paths["openroad"]
    env_openroad = os.environ.get("OPENROAD_EXE", "")
    if not env_openroad:
        return "OPENROAD_EXE must be set for portable exact tool binding"
    env_openroad_path = Path(env_openroad)
    if not env_openroad_path.is_absolute() or not env_openroad_path.is_file():
        return f"OPENROAD_EXE must be an absolute file for portable exact tool binding: {env_openroad}"
    if env_openroad_path.is_symlink():
        return f"OPENROAD_EXE must not be a symlink for portable exact tool binding: {env_openroad}"
    if has_symlink_component(env_openroad_path):
        return f"OPENROAD_EXE must not contain symlink components for portable exact tool binding: {env_openroad}"
    if env_openroad_path.resolve() != openroad_path.resolve():
        return f"OPENROAD_EXE mismatch for portable exact: {env_openroad_path.resolve()} != {openroad_path.resolve()}"
    try:
        proc = subprocess.run(
            [str(openroad_path), "-version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=15,
            check=False,
        )
    except Exception as exc:
        return f"tool_versions.openroad live version failed: {exc}"
    if proc.returncode != 0:
        return f"tool_versions.openroad live version exit not 0: {proc.returncode}"
    actual_version = proc.stdout.strip().splitlines()[0] if proc.stdout.strip() else ""
    if openroad_version != actual_version:
        return f"tool_versions.openroad version mismatch: {openroad_version} != {actual_version}"
    return ""


def validate_command_key(data: dict[str, Any], orfs_root: Path) -> str:
    command_key = data.get("command_key")
    if not isinstance(command_key, dict) or not command_key:
        return "command_key missing or not a non-empty object"
    extra_fields = sorted(set(command_key) - PORTABLE_EXACT_COMMAND_KEY_FIELDS)
    if extra_fields:
        return f"command_key field not allowed for portable exact: {extra_fields[0]}"
    cwd = command_key.get("cwd")
    if not isinstance(cwd, str) or not cwd or not Path(cwd).is_absolute() or not Path(cwd).is_dir():
        return f"command_key.cwd missing or not an absolute directory: {cwd}"
    if Path(cwd).is_symlink():
        return f"command_key.cwd must not be a symlink for portable exact: {cwd}"
    if has_symlink_component(Path(cwd)):
        return f"command_key.cwd must not contain symlink components for portable exact: {cwd}"
    expected_cwd = (orfs_root / "flow").resolve()
    if Path(cwd).resolve() != expected_cwd:
        return f"command_key.cwd must be ORFS flow directory for portable exact: {Path(cwd).resolve()} != {expected_cwd}"
    argv = command_key.get("argv")
    if not isinstance(argv, list) or not argv:
        return "command_key.argv missing"
    if any(not isinstance(item, str) or not item for item in argv):
        return "command_key.argv contains non-string or empty values"
    if any(any(ord(char) < 32 or ord(char) == 127 for char in item) for item in argv):
        return "command_key.argv contains control characters"
    if argv[0] != "pdnsim_parallel.py":
        return f"command_key.argv[0] must be pdnsim_parallel.py for portable exact: {argv[0]}"
    digest = command_key.get("sha256")
    if not isinstance(digest, str) or not digest:
        return "command_key.sha256 missing"
    if not is_sha256_hex(digest):
        return "command_key.sha256 must be sha256 hex"
    expected = stable_json_hash(
        {
            "cwd": cwd,
            "argv": argv,
        }
    )
    if digest != expected:
        return f"command_key.sha256 mismatch: {digest} != {expected}"
    return ""


def build(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest)
    metrics_path = Path(args.metrics)
    results_dir = Path(args.results_dir)
    orfs_root = Path(args.orfs_root)
    manifest_path_error = invalid_build_manifest_path_error(manifest_path)
    if manifest_path_error:
        return fail(manifest_path_error)
    for name, path, kind in (
        ("metrics file", metrics_path, "file"),
        ("results-dir", results_dir, "directory"),
        ("orfs-root", orfs_root, "directory"),
    ):
        path_error = invalid_build_required_path_error(name, path, kind)
        if path_error:
            return fail(path_error)
    for option_name, items in (
        ("--env-key", args.env_key),
        ("--input-file", args.input_file),
        ("--source-file", args.source_file),
        ("--platform-file", args.platform_file),
        ("--design-file", args.design_file),
    ):
        error = duplicate_item_error(option_name, items)
        if error:
            return fail(error)

    identity_error = invalid_build_identity_error(
        {
            "module": args.module,
            "platform": args.platform,
            "design": args.design,
            "variant": args.variant,
        }
    )
    if identity_error:
        return fail(identity_error)

    platform_root = Path(args.platform_root) if args.platform_root else orfs_root / "flow" / "platforms" / args.platform
    design_root = Path(args.design_root) if args.design_root else orfs_root / "flow" / "designs" / args.platform / args.design
    platform_root_error = invalid_build_tree_root_error(
        "platform-root",
        platform_root,
        orfs_root / "flow" / "platforms" / args.platform,
    )
    if platform_root_error:
        return fail(platform_root_error)
    design_root_error = invalid_build_tree_root_error(
        "design-root",
        design_root,
        orfs_root / "flow" / "designs" / args.platform / args.design,
    )
    if design_root_error:
        return fail(design_root_error)
    try:
        hard_gates = parse_key_value(args.hard_gate)
    except ValueError as exc:
        return fail(str(exc))
    if not hard_gates:
        return fail("hard_gates missing for manifest build")
    hard_gate_error = check_hard_gates(hard_gates, require_portable_exact=True)
    if hard_gate_error:
        return fail(hard_gate_error)
    command_payload = {
        "cwd": args.command_cwd or os.getcwd(),
        "argv": args.command_arg,
    }
    command_key = {
        "sha256": stable_json_hash(command_payload),
        **command_payload,
    }
    command_error = validate_command_key({"command_key": command_key}, orfs_root)
    if command_error:
        return fail(command_error)
    tool_info = tool_versions(orfs_root, args.openroad_exe)
    tool_error = validate_tool_versions({"tool_versions": tool_info}, orfs_root)
    if tool_error:
        return fail(tool_error)
    env_keys = args.env_key if args.env_key else list(DEFAULT_ENV_KEYS)
    input_files = args.input_file if args.input_file else list(REQUIRED_INPUT_FILES)
    source_files = args.source_file if args.source_file else list(REQUIRED_SOURCE_HASHES)
    env_key_error = invalid_build_env_key_error(env_keys)
    if env_key_error:
        return fail(env_key_error)
    env_values = {name: os.environ.get(name, "") for name in env_keys}
    for key, value in sorted(env_values.items()):
        if not is_valid_env_value(value, require_portable_exact=True):
            return fail(f"env value must not contain whitespace or control characters for manifest build: {key}")
        shape_error = portable_env_shape_error(key, value)
        if shape_error:
            return fail(shape_error)
    for option_name, rels in (
        ("--input-file", input_files),
        ("--source-file", source_files),
        ("--platform-file", args.platform_file),
        ("--design-file", args.design_file),
    ):
        error = invalid_build_path_key_error(option_name, rels)
        if error:
            return fail(error)
    for name, rels, base in (
        ("input file", input_files, results_dir),
        ("source file", source_files, orfs_root),
        ("platform file", args.platform_file, orfs_root),
        ("design file", args.design_file, orfs_root),
    ):
        file_error = invalid_build_member_file_error(name, rels, base)
        if file_error:
            return fail(file_error)
    platform_files = (
        hash_selected_files(orfs_root, args.platform_file)
        if args.platform_file
        else collect_hashes(platform_root, orfs_root, PLATFORM_FILE_SUFFIXES)
    )
    design_files = (
        hash_selected_files(orfs_root, args.design_file)
        if args.design_file
        else collect_hashes(design_root, orfs_root, DESIGN_FILE_SUFFIXES)
    )
    if not platform_files:
        return fail(f"platform_files empty for manifest build: {platform_root}")
    if not design_files:
        return fail(f"design_files empty for manifest build: {design_root}")
    data = {
        "schema": "orfs-pdnsim-cache-v1",
        "module": args.module,
        "platform": args.platform,
        "design": args.design,
        "variant": args.variant,
        "metrics_sha256": sha256(metrics_path),
        "input_files": {
            rel: sha256(results_dir / rel)
            for rel in input_files
        },
        "env": env_values,
        "source_hashes": {
            rel: sha256(orfs_root / rel)
            for rel in source_files
        },
        "tool_versions": tool_info,
        "command_key": command_key,
        "platform_files": platform_files,
        "design_files": design_files,
        "hard_gates": hard_gates,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    print(f"PDNSim cache manifest written: {manifest_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    validate_parser = sub.add_parser("validate")
    validate_parser.add_argument("--manifest", required=True)
    validate_parser.add_argument("--metrics", required=True)
    validate_parser.add_argument("--module", required=True)
    validate_parser.add_argument("--platform", required=True)
    validate_parser.add_argument("--design", required=True)
    validate_parser.add_argument("--variant", default=None)
    validate_parser.add_argument("--results-dir", required=True)
    validate_parser.add_argument("--orfs-root", required=True)
    validate_parser.add_argument("--require-portable-exact", action="store_true")
    audit_parser = sub.add_parser("audit")
    audit_parser.add_argument("--manifest", required=True)
    audit_parser.add_argument("--require-portable-exact", action="store_true")
    build_parser = sub.add_parser("build")
    build_parser.add_argument("--manifest", required=True)
    build_parser.add_argument("--metrics", required=True)
    build_parser.add_argument("--module", required=True)
    build_parser.add_argument("--platform", required=True)
    build_parser.add_argument("--design", required=True)
    build_parser.add_argument("--variant", required=True)
    build_parser.add_argument("--results-dir", required=True)
    build_parser.add_argument("--orfs-root", required=True)
    build_parser.add_argument("--openroad-exe", default="")
    build_parser.add_argument("--platform-root", default="")
    build_parser.add_argument("--design-root", default="")
    build_parser.add_argument("--command-cwd", default="")
    build_parser.add_argument("--command-arg", action="append", default=[])
    build_parser.add_argument("--env-key", action="append", default=[])
    build_parser.add_argument("--input-file", action="append", default=[])
    build_parser.add_argument("--source-file", action="append", default=[])
    build_parser.add_argument("--platform-file", action="append", default=[])
    build_parser.add_argument("--design-file", action="append", default=[])
    build_parser.add_argument("--hard-gate", action="append", default=[])
    args = parser.parse_args()
    if args.cmd == "validate":
        return validate(args)
    if args.cmd == "audit":
        return audit(args)
    if args.cmd == "build":
        return build(args)
    raise AssertionError(args.cmd)


if __name__ == "__main__":
    raise SystemExit(main())
