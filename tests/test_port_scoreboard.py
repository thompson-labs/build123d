"""Tests for the scoreboard comparison in port/scoreboard/compare.py.

The scoreboard tools need only the standard library, so these tests run on
any kernel.
"""

import copy
import importlib.util
import json
from pathlib import Path

import pytest

_COMPARE = Path(__file__).resolve().parent.parent / "port" / "scoreboard" / "compare.py"
_spec = importlib.util.spec_from_file_location("scoreboard_compare", _COMPARE)
compare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare)

TOL = compare.Tolerances(1e-4, 1e-7, 1e-3, 1e-6)

CYLINDER = {
    "kind": "shape",
    "type": "Solid",
    "empty": False,
    "volume": 3.14159,
    "area": 12.56637,
    "edge_length": 14.56637,
    "center_of_mass": [0.0, 0.0, 0.5],
    "bbox": {"min": [-1.0, -1.0, 0.0], "max": [1.0, 1.0, 1.0]},
    "counts": {"solids": 1, "shells": 1, "faces": 3, "wires": 4, "edges": 3, "vertices": 2},
    "face_types": {"CYLINDER": 1, "PLANE": 2},
    "edge_types": {"CIRCLE": 2, "LINE": 1},
    "valid": True,
}


def _run(shape: dict, status: str = "ok", exception: dict | None = None) -> dict:
    script = {"status": status, "exec_time": 1.0, "shapes": {"global:part": shape}}
    if exception:
        script["exception"] = exception
    return {"meta": {}, "scripts": {"examples/cyl.py": script}}


def _seamless() -> dict:
    """The cylinder as a kernel without seam edges describes it."""
    shape = copy.deepcopy(CYLINDER)
    shape["counts"].update(edges=2, wires=3)
    shape["edge_types"] = {"CIRCLE": 2}
    shape["edge_length"] = 12.56637
    return shape


ENTRY = {
    "fields": ["counts", "edge_types", "edge_length"],
    "reason": "no seam edge on the cylinder",
}


def _outcome(fork_shape, accepted=None, **kw) -> dict:
    report = compare.compare(_run(CYLINDER), _run(fork_shape, **kw), TOL, set(), accepted)
    return report["scripts"]["examples/cyl.py"]


def _write(tmp_path, text: str) -> Path:
    path = tmp_path / "accepted.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_outcome_order():
    assert compare.OUTCOMES.index("differs_valid") == 1
    rank = compare._RANK
    assert rank["match"] < rank["differs_valid"] < rank["refused"] < rank["differs"] < rank["error"]


def test_without_entry_differs():
    assert _outcome(_seamless())["outcome"] == "differs"


def test_accepted_difference():
    rec = _outcome(_seamless(), {"examples/cyl.py": ENTRY})
    assert rec["outcome"] == "differs_valid"
    assert {f["kind"] for f in rec["findings"]} == {"differs_valid"}
    assert "no seam edge on the cylinder" in rec["reason"]
    assert rec["accepted"]["unused"] == []


def test_match_stays_match_and_reports_unused():
    report = compare.compare(
        _run(CYLINDER), _run(copy.deepcopy(CYLINDER)), TOL, set(), {"examples/cyl.py": ENTRY}
    )
    assert report["scripts"]["examples/cyl.py"]["outcome"] == "match"
    assert report["accepted_unused"] == {"examples/cyl.py": ENTRY["fields"]}


def test_field_not_listed_still_differs():
    entry = {"fields": ["counts"], "reason": "no seam edge"}
    rec = _outcome(_seamless(), {"examples/cyl.py": entry})
    assert rec["outcome"] == "differs"
    kinds = {f["field"]: f["kind"] for f in rec["findings"]}
    assert kinds == {"counts": "differs_valid", "edge_length": "differs", "edge_types": "differs"}


@pytest.mark.parametrize("key", ["solids", "shells"])
def test_solid_and_shell_counts_never_accepted(key):
    shape = _seamless()
    shape["counts"][key] = 2
    rec = _outcome(shape, {"examples/cyl.py": ENTRY})
    assert rec["outcome"] == "differs"


@pytest.mark.parametrize("field,value", [("volume", 3.0), ("area", 12.0), ("valid", False)])
def test_geometry_never_accepted(field, value):
    shape = _seamless()
    shape[field] = value
    assert _outcome(shape, {"examples/cyl.py": ENTRY})["outcome"] == "differs"


def test_missing_shape_never_accepted():
    fork = _run(_seamless())
    fork["scripts"]["examples/cyl.py"]["shapes"] = {}
    report = compare.compare(_run(CYLINDER), fork, TOL, set(), {"examples/cyl.py": ENTRY})
    assert report["scripts"]["examples/cyl.py"]["outcome"] == "differs"


def test_refusal_outranks_accepted():
    shape = _seamless()
    shape["errors"] = {
        "volume": {"type": "KernelGapError", "mro": ["KernelGapError"], "chain": [], "message": "x"}
    }
    del shape["volume"]
    assert _outcome(shape, {"examples/cyl.py": ENTRY})["outcome"] == "refused"


def test_error_untouched():
    exc = {"type": "ValueError", "mro": ["ValueError"], "chain": [], "message": "boom"}
    rec = _outcome(_seamless(), {"examples/cyl.py": ENTRY}, status="error", exception=exc)
    assert rec["outcome"] == "error"


def test_unknown_script_is_an_error():
    with pytest.raises(compare.AcceptedError, match="unknown script"):
        compare.compare(_run(CYLINDER), _run(CYLINDER), TOL, set(), {"examples/nope.py": ENTRY})


def test_load_accepted(tmp_path):
    path = _write(
        tmp_path,
        '["examples/cyl.py"]\nfields = ["counts", "edge_types"]\nreason = """no seam\n  edge"""\n',
    )
    assert compare.load_accepted(path) == {
        "examples/cyl.py": {"fields": ["counts", "edge_types"], "reason": "no seam edge"}
    }


@pytest.mark.parametrize(
    "text,message",
    [
        ('["examples/cyl.py"]\nfields = ["volume"]\nreason = "r"\n', "may not be accepted"),
        ('["examples/cyl.py"]\nfields = ["bbox"]\nreason = "r"\n', "may not be accepted"),
        ('["examples/cyl.py"]\nfields = []\nreason = "r"\n', "non-empty list"),
        ('["examples/cyl.py"]\nfields = "counts"\nreason = "r"\n', "non-empty list"),
        ('["examples/cyl.py"]\nfields = ["counts", "counts"]\nreason = "r"\n', "repeats"),
        ('["examples/cyl.py"]\nfields = ["counts"]\n', "reason"),
        ('["examples/cyl.py"]\nfields = ["counts"]\nreason = "  "\n', "reason"),
        ('["examples/cyl.py"]\nfields = ["counts"]\nreason = "r"\nshapes = []\n', "unknown key"),
        ('["examples/cyl"]\nfields = ["counts"]\nreason = "r"\n', "script path"),
        ('"examples/cyl.py" = 1\n', "table"),
        ('["examples/cyl.py"\n', "accepted.toml"),
    ],
)
def test_load_accepted_is_strict(tmp_path, text, message):
    with pytest.raises(compare.AcceptedError, match=message):
        compare.load_accepted(_write(tmp_path, text))


def test_markdown_shows_whole_reason():
    reason = "no seam edge on the cylinder " * 10
    report = compare.compare(
        _run(CYLINDER),
        _run(_seamless()),
        TOL,
        set(),
        {"examples/cyl.py": {"fields": ENTRY["fields"], "reason": reason.strip()}},
    )
    table = compare.markdown_table(report)
    assert "| differs_valid | 1 |" in table
    assert reason.strip() in table


def test_command_line(tmp_path, capsys):
    stock, fork = tmp_path / "stock.json", tmp_path / "fork.json"
    stock.write_text(json.dumps(_run(CYLINDER)), encoding="utf-8")
    fork.write_text(json.dumps(_run(_seamless())), encoding="utf-8")
    accepted = _write(
        tmp_path,
        '["examples/cyl.py"]\nfields = ["counts", "edge_types", "edge_length"]\n'
        'reason = "no seam edge"\n',
    )
    out = tmp_path / "report.json"
    args = [str(stock), str(fork), "--out", str(out), "--md", str(tmp_path / "r.md")]
    assert compare.main(args + ["--accepted", "none", "--fail-on", "differs"]) == 1
    assert compare.main(args + ["--accepted", str(accepted), "--fail-on", "differs"]) == 0
    assert json.loads(out.read_text())["summary"]["differs_valid"] == 1


def test_checked_in_file_is_valid():
    """The reviewed file in the checkout must always load."""
    if compare.ACCEPTED.exists():
        compare.load_accepted(compare.ACCEPTED)
