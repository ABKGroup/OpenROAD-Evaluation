from __future__ import annotations

import json
from pathlib import Path
import subprocess
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
ORFS = ROOT / "OpenROAD-flow-scripts"
OPENROAD_BIN = ORFS / "tools" / "install" / "OpenROAD" / "bin" / "openroad"


def write_json(path: str | Path, data: dict[str, Any]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def git_sha(path: str | Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None


def openroad_shas() -> dict[str, str | None]:
    return {
        "orfs": git_sha(ORFS),
        "openroad": git_sha(ORFS / "tools" / "OpenROAD"),
        "bridge": git_sha(ROOT / "bridge"),
    }


def load_design_from_odb(odb_path: str | Path):
    import openroad

    tech = openroad.Tech()
    design = openroad.Design(tech)
    design.readDb(str(Path(odb_path).resolve()))
    # OpenROAD's Python Design wrapper depends on the Tech wrapper staying alive.
    design._gpu_boyd_tech = tech
    return design
