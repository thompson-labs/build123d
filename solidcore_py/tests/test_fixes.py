# SPDX-License-Identifier: Apache-2.0
"""Tests of the kernel's opt-in fixes as the binding sets them: every one on from import,
chosen by set_fixes() or the SOLIDCORE_FIXES environment variable, for every thread."""

from __future__ import annotations

import os
import subprocess
import sys
import threading

import pytest

import solidcore_py as sc


@pytest.fixture
def restore_fixes():
    before = sc.fixes()
    yield
    sc.set_fixes(before)


def _fixes_in_a_new_process(value: str | None) -> list[str] | str:
    """The fixes a fresh interpreter runs with, given SOLIDCORE_FIXES = value (None: unset)"""
    env = {k: v for k, v in os.environ.items() if k != "SOLIDCORE_FIXES"}
    if value is not None:
        env["SOLIDCORE_FIXES"] = value
    run = subprocess.run(
        [
            sys.executable,
            "-c",
            "import solidcore_py as sc; print(','.join(sc.fixes()))",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if run.returncode != 0:
        return run.stderr.strip().splitlines()[-1]
    return [name for name in run.stdout.strip().split(",") if name]


def test_names_are_sorted_and_known():
    names = sc.fix_names()
    assert names == sorted(names)
    assert "linear_sweep_arc_is_cylinder" in names
    assert "fillet_chamfer_cone_on_arc" in names


def test_every_fix_is_on_from_import():
    assert _fixes_in_a_new_process(None) == sc.fix_names()


def test_environment_chooses_the_fixes():
    names = sc.fix_names()
    assert _fixes_in_a_new_process("none") == []
    assert _fixes_in_a_new_process("") == []
    assert _fixes_in_a_new_process("all") == names
    assert _fixes_in_a_new_process("keep_exact_pcurves") == ["keep_exact_pcurves"]
    every_but_one = [n for n in names if n != "keep_exact_pcurves"]
    assert _fixes_in_a_new_process("-keep_exact_pcurves") == every_but_one
    assert _fixes_in_a_new_process(
        "none,keep_exact_pcurves,all,-keep_exact_pcurves"
    ) == (every_but_one)


def test_environment_with_an_unknown_name_fails_the_import():
    assert _fixes_in_a_new_process("no_such_fix").startswith("ValueError")


def test_set_fixes(restore_fixes):
    sc.set_fixes(["linear_sweep_arc_is_cylinder", "keep_exact_pcurves"])
    assert sc.fixes() == ["keep_exact_pcurves", "linear_sweep_arc_is_cylinder"]
    sc.set_fixes([])
    assert sc.fixes() == []


def test_an_unknown_name_changes_nothing(restore_fixes):
    sc.set_fixes(["keep_exact_pcurves"])
    with pytest.raises(ValueError, match="no_such_fix"):
        sc.set_fixes(["linear_sweep_arc_is_cylinder", "no_such_fix"])
    assert sc.fixes() == ["keep_exact_pcurves"]


def _chamfer_band_kind() -> str:
    c = sc.make_cylinder(5, 10)
    rim = next(e for e in c.edges() if e.curve_type().kind == "circle")
    cham = sc.chamfer(c, [rim], 1.0)
    stored = {f.surface_type().stored for f in cham.faces()} - {"plane", "cylinder"}
    (kind,) = stored
    return kind


def test_the_fixes_hold_on_every_thread(restore_fixes):
    for fixes, want in ((sc.fix_names(), "cone"), ([], "blend")):
        sc.set_fixes(fixes)
        found: list[str] = []
        threads = [
            threading.Thread(target=lambda: found.append(_chamfer_band_kind()))
            for _ in range(4)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert found == [want] * 4
