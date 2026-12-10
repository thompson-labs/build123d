"""The model scripts the scoreboard runs: build123d's examples and doc scripts.

Every ``*.py`` under ``examples/`` and ``docs/`` is a candidate, except files
that are not models at all (``NOT_MODELS``). A candidate that cannot be scored
headless is listed in ``SKIP`` with the reason; it is reported, never run.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

ROOTS = ("examples", "docs")

#: Python files under the roots that are tooling, not models.
NOT_MODELS = {
    "docs/conf.py": "Sphinx configuration",
    "docs/build123d_lexer.py": "Sphinx syntax highlighter",
}

#: Directories under the roots that never hold source scripts.
IGNORE_DIRS = {"_build", "_static", "__pycache__", ".venv"}

_SHOTS = (
    "screenshot driver: defines main() for tcv_screenshots and makes nothing "
    "when run; the model it photographs is scored as {}"
)

_OCCT_ONLY = "OpenCASCADE only: {}, which no other kernel has"

#: Model scripts that are not scored, with the reason.
SKIP: dict[str, str] = {
    "docs/how_to/joints_shots.py": _SHOTS.format("docs/how_to/joints_examples.py"),
    "docs/how_to/projection/projection_shots.py": _SHOTS.format(
        "docs/how_to/projection/projection_examples.py"
    ),
    "docs/tutorials/bicycle_tire_shots.py": _SHOTS.format(
        "docs/tutorials/bicycle_tire.py"
    ),
    "docs/tutorials/box_materials_shots.py": _SHOTS.format(
        "docs/tutorials/box_materials.py"
    ),
    "docs/tutorials/key_cap_shots.py": _SHOTS.format("docs/tutorials/key_cap.py"),
    "docs/tutorials/projection_chalice_shots.py": _SHOTS.format(
        "docs/tutorials/projection_chalice.py"
    ),
    "docs/tutorials/stl_reconstruction_shots.py": _SHOTS.format(
        "docs/tutorials/stl_reconstruction.py"
    ),
    "docs/tutorials/surface_heart_token_shots.py": _SHOTS.format(
        "docs/tutorials/surface_heart_token.py"
    ),
    "docs/tutorials/surface_spitfire_wing_shots.py": _SHOTS.format(
        "docs/tutorials/surface_spitfire_wing.py"
    ),
    # scripts that check OpenCASCADE objects themselves
    "docs/explanation/constraints_checks.py": _OCCT_ONLY.format(
        "reads the degree of a blend curve with OCP's BRep_Tool"
    ),
    "docs/explanation/geometry_and_topology.py": _OCCT_ONLY.format(
        "counts a face's edge uses and degenerate edges with OCP's "
        "TopExp_Explorer and BRep_Tool on .wrapped, and checks the angular "
        "(u, v) parameters of OpenCASCADE's cylinder"
    ),
    "docs/explanation/key_concepts.py": _OCCT_ONLY.format(
        "tests TopoDS_Shape.IsPartner on .wrapped"
    ),
    "docs/how_to/assemblies.py": _OCCT_ONLY.format(
        "tests TopoDS_Shape.IsPartner on .wrapped"
    ),
}

#: Per-script timeouts in seconds, where the default is too short.
TIMEOUTS: dict[str, float] = {
    # three minutes on its own on OpenCASCADE, more on a loaded machine
    "docs/tutorials/bicycle_tire.py": 900,
}

_OCP_USE = re.compile(r"^\s*(from|import)\s+OCP\b|\.wrapped\b", re.MULTILINE)


@dataclass
class Script:
    """One candidate script, relative to the repository root."""

    path: str
    skip: str | None
    uses_ocp: bool

    def to_json(self) -> dict:
        return {"path": self.path, "skip": self.skip, "uses_ocp": self.uses_ocp}


def discover(repo: Path) -> list[Script]:
    """Every candidate model script under the roots, sorted by path."""
    found = []
    for root in ROOTS:
        for path in sorted((repo / root).rglob("*.py")):
            rel = path.relative_to(repo).as_posix()
            parts = path.relative_to(repo / root).parts
            if rel in NOT_MODELS or path.name.startswith("_"):
                continue
            if any(p in IGNORE_DIRS for p in parts):
                continue
            text = path.read_text(encoding="utf-8")
            found.append(Script(rel, SKIP.get(rel), bool(_OCP_USE.search(text))))
    return found
