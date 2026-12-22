"""Functions selected from the v1 release builder; historical schema and gates."""
import collections
import hashlib
import json
import re
from pathlib import Path

EDA_DOMAINS = {
    "eda",
    "hdl",
    "fpga_flow",
    "asic_flow",
    "formal",
    "simulation",
    "pcb",
    "spice",
}

REAL_SEVERITIES = {"error", "warning", "fatal", "critical", "err", "warn"}

SECRET_PATTERNS = [
    re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
]

NORMALIZE_RE = re.compile(
    r"0x[0-9a-fA-F]+|\b[0-9a-fA-F]{7,}\b|\d+(?:\.\d+)?|[/\\][^\s:()\[\]]+"
)

SPACE_RE = re.compile(r"\s+")

def compact_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

def sha256_text(value):
    return hashlib.sha256(value.encode("utf-8", "replace")).hexdigest()

def short_digest(value):
    return hashlib.sha256(value.encode("utf-8", "replace")).digest()[:16]

def stable_id(namespace, *parts):
    payload = "\x1f".join([namespace] + [str(p or "") for p in parts])
    return "%s:%s" % (namespace, sha256_text(payload))

def stable_split(group, train=9800, validation=100):
    bucket = int.from_bytes(hashlib.sha256(str(group).encode()).digest()[:4], "big") % 10000
    if bucket < train:
        return "train"
    if bucket < train + validation:
        return "validation"
    return "test"

def normalize_signature(text):
    normalized = NORMALIZE_RE.sub("#", text.lower())
    return short_digest(SPACE_RE.sub(" ", normalized).strip())

def clean_string(value):
    if value is None:
        return ""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, (dict, list)):
        return compact_json(value)
    return str(value).strip()

def normalize_license(value):
    value = clean_string(value)
    aliases = {
        "bsd-3": "BSD-3-Clause",
        "bsd-3-clause": "BSD-3-Clause",
        "cc-by-4": "CC-BY-4.0",
        "cc-by-4.0": "CC-BY-4.0",
    }
    return aliases.get(value.lower(), value)

def contains_secret(text):
    return any(pattern.search(text) for pattern in SECRET_PATTERNS)

def iter_jsonl(paths):
    for path in sorted(Path(p) for p in paths):
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line_number, line in enumerate(handle, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    yield path, line_number, json.loads(line)
                except json.JSONDecodeError:
                    yield path, line_number, {"_parse_error": line[:2000]}

def upstream_content_key(record):
    source = record.get("source") if isinstance(record.get("source"), dict) else {}
    content_hash = clean_string(source.get("content_hash") or record.get("content_hash"))
    if content_hash:
        return short_digest("upstream-content:%s" % content_hash.lower())
    identity_parts = []
    for key in (
        "source_archive",
        "member_path",
        "source_blob",
        "chunk",
        "source_id",
        "source_build",
        "job",
        "build",
        "sha",
    ):
        value = record.get(key)
        if value not in (None, "", [], {}):
            identity_parts.append("%s=%s" % (key, clean_string(value)))
    source_url = clean_string(source.get("source_url"))
    if source_url:
        identity_parts.append("source_url=%s" % source_url)
    if identity_parts:
        return short_digest("upstream-identity:%s" % "\x1f".join(identity_parts))
    return None

def record_source(record, collection, fallback_uri):
    source = record.get("source")
    if isinstance(source, dict):
        uri = source.get("source_url") or source.get("build_url") or fallback_uri
        kind = source.get("source_kind") or collection
        project = source.get("project")
        content_hash = source.get("content_hash") or record.get("content_hash")
        terms_note = source.get("license_or_terms_note")
    else:
        uri = (
            record.get("source_blob")
            or record.get("source_archive")
            or record.get("source_id")
            or clean_string(source)
            or fallback_uri
        )
        kind = collection
        project = record.get("design") or record.get("repo")
        content_hash = record.get("content_hash")
        terms_note = None
    license_id = normalize_license(record.get("license")) or None
    if not license_id and collection in {"july_campaign", "port_crawl"}:
        terms_note = terms_note or "Public CI log; upstream project and service terms apply."
    return {
        "collection": collection,
        "kind": kind,
        "uri": clean_string(uri),
        "project": clean_string(project) or None,
        "upstream_content_hash": clean_string(content_hash) or None,
        "license": license_id,
        "terms_note": clean_string(terms_note) or None,
    }

def render_june_record(record):
    record_type = record.get("record_type") or "unknown"
    if record_type in {"qa", "nl2script"}:
        return ""
    if isinstance(record.get("cleaned"), dict):
        header = ["Electronic design automation flow record.", "Record type: %s" % record_type]
        for key in ("design", "platform", "stage"):
            value = record.get(key)
            if value:
                header.append("%s: %s" % (key.replace("_", " ").title(), clean_string(value)))
        header.append("Structured observation:")
        header.append(compact_json(record["cleaned"]))
        return "\n".join(header)
    training_text = clean_string(record.get("training_text"))
    if training_text:
        return "Electronic design automation record.\nRecord type: %s\n%s" % (
            record_type,
            training_text,
        )
    useful = {
        key: value
        for key, value in record.items()
        if key not in {"usage", "model", "cleaned_text"} and value not in (None, "", [], {})
    }
    if len(useful) <= 2:
        return ""
    return "Electronic design automation record.\n%s" % compact_json(useful)

def render_modern_record(record):
    classification = record.get("classification") or {}
    cleaned = record.get("cleaned") or {}
    if not isinstance(cleaned, dict) or not cleaned:
        return ""
    return "\n".join(
        [
            "Engineering tool execution record.",
            "Classification:",
            compact_json(classification),
            "Cleaned observation:",
            compact_json(cleaned),
        ]
    )

def modern_has_signal(record):
    cleaned = record.get("cleaned") or {}
    diagnostics = cleaned.get("normalized_diagnostics") or []
    for diagnostic in diagnostics:
        if clean_string(diagnostic.get("severity")).lower() in REAL_SEVERITIES:
            return True
    metrics = cleaned.get("metrics") or {}
    return any(value not in (None, "", [], {}) for value in metrics.values())

def diagnostic_signature(record):
    diagnostics = (record.get("cleaned") or {}).get("normalized_diagnostics") or []
    keys = []
    for diagnostic in diagnostics:
        keys.append(
            "%s|%s|%s"
            % (
                clean_string(diagnostic.get("tool")).lower(),
                clean_string(diagnostic.get("code")).lower(),
                SPACE_RE.sub(
                    " ",
                    NORMALIZE_RE.sub(
                        "#", clean_string(diagnostic.get("message")).lower()
                    ),
                )[:300],
            )
        )
    return short_digest("\n".join(sorted(set(keys))))

def cpt_record(record, text, collection, source_uri, config, quality_tier, selection):
    source = record_source(record, collection, source_uri)
    classification = record.get("classification") or {}
    domain = clean_string(classification.get("domain") or record.get("domain") or "eda")
    record_type = clean_string(record.get("record_type") or "tool_record")
    group = (
        source.get("uri")
        or record.get("source_archive")
        or record.get("source_id")
        or record.get("record_id")
        or sha256_text(text)
    )
    split = stable_split(group)
    content_hash = sha256_text(text)
    identifier = stable_id("cpt", collection, record.get("record_id"), source.get("uri"), content_hash)
    return split, {
        "id": identifier,
        "text": text,
        "domain": domain,
        "domain_group": "eda_core" if domain.lower() in EDA_DOMAINS else "engineering_adjacent",
        "modality": record_type,
        "source": source,
        "provenance": {
            "producer_model": clean_string(record.get("model")) or None,
            "synthetic_transformation": bool(record.get("model") or record.get("generated")),
            "transformation": "deterministic_structured_render_v1",
        },
        "quality": {"tier": quality_tier, "selection": selection},
        "split_group": clean_string(group),
        "content_hash": content_hash,
    }

def source_file_chunks(text, max_chars=65536):
    if len(text) <= max_chars:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        if end < len(text):
            newline = text.rfind("\n", start + max_chars // 2, end)
            if newline > start:
                end = newline + 1
        chunks.append(text[start:end])
        start = end
    return chunks

def source_language(path):
    extension = path.suffix.lower()
    mapping = {
        ".v": "verilog",
        ".vh": "verilog",
        ".sv": "systemverilog",
        ".svh": "systemverilog",
        ".vhd": "vhdl",
        ".vhdl": "vhdl",
        ".tcl": "tcl",
        ".sdc": "sdc",
        ".py": "python",
        ".cc": "cpp",
        ".cpp": "cpp",
        ".c": "c",
        ".h": "cpp_header",
        ".hpp": "cpp_header",
        ".md": "markdown",
        ".rst": "rst",
        ".scala": "scala",
        ".lef": "lef",
        ".def": "def",
        ".lib": "liberty",
        ".spef": "spef",
    }
    return mapping.get(extension, extension.lstrip(".") or "text")

def sft_record(
    namespace,
    messages,
    source,
    task_type,
    domain,
    split_group,
    quality_tier,
    verification,
    metadata=None,
    record_hint=None,
    split_policy="sft",
):
    content_hash = sha256_text(compact_json(messages))
    if split_policy == "verified":
        split = stable_split(split_group, train=9000, validation=500)
    else:
        split = stable_split(split_group, train=9500, validation=250)
    output = {
        "id": stable_id(namespace, record_hint, split_group, content_hash),
        "messages": messages,
        "task_type": task_type,
        "domain": domain or "unknown",
        "source": source,
        "quality": {"tier": quality_tier},
        "verification": verification,
        "split_group": split_group,
        "content_hash": content_hash,
    }
    if metadata:
        output["metadata"] = metadata
    return split, output


def select_june(paths, emit):
    counters = collections.Counter()
    seen_text = set()
    seen_upstream = set()
    signature_counts = collections.Counter()

    june_files = sorted(paths)
    for path, line_number, record in iter_jsonl(june_files):
        counters["june_rows_seen"] += 1
        if "_parse_error" in record:
            counters["june_parse_errors"] += 1
            continue
        license_id = normalize_license(record.get("license"))
        if not license_id:
            counters["june_unlicensed_excluded"] += 1
            continue
        upstream_key = upstream_content_key(record)
        if upstream_key is not None and upstream_key in seen_upstream:
            counters["june_upstream_content_duplicates"] += 1
            continue
        text = render_june_record(record)
        if len(text) < 80:
            counters["june_short_excluded"] += 1
            continue
        digest = short_digest(text)
        if digest in seen_text:
            counters["june_exact_duplicates"] += 1
            continue
        signature = normalize_signature(text)
        if signature_counts[("june", signature)] >= 3:
            counters["june_near_duplicates"] += 1
            continue
        if contains_secret(text):
            counters["june_secret_excluded"] += 1
            continue
        seen_text.add(digest)
        if upstream_key is not None:
            seen_upstream.add(upstream_key)
        signature_counts[("june", signature)] += 1
        split, output = cpt_record(
            record,
            text,
            "june_mineout",
            "%s:%d" % (path.name, line_number),
            "eda_flow",
            "silver",
            "licensed_exact_dedup_near_duplicate_cap_3",
        )
        emit(split, output)
        counters["june_rows_kept"] += 1
    return counters
