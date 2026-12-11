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
    assert compare.OUTCOMES.index("stock_defect") == 2
    rank = compare._RANK
    assert rank["match"] < rank["differs_valid"] < rank["refused"] < rank["differs"] < rank["error"]
    # a stock defect ranks with an accepted difference, below a refusal
    assert rank["differs_valid"] <= rank["stock_defect"] < rank["refused"]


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
        "examples/cyl.py": [
            {"kind": "representation", "fields": ["counts", "edge_types"], "reason": "no seam edge"}
        ]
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
        ('["examples/cyl.py"]\nkind = "other"\nfields = ["counts"]\nreason = "r"\n', "'kind'"),
        (
            '["examples/cyl.py"]\nfields = ["counts"]\nreason = "r"\nevidence = "e"\n',
            "unknown key",
        ),
        ('["examples/cyl.py"]\nkind = "stock-defect"\nfields = ["area"]\nreason = "r"\n', "evidence"),
        (
            '["examples/cyl.py"]\nkind = "stock-defect"\nfields = ["area"]\nreason = "r"\n'
            'evidence = " "\n',
            "evidence",
        ),
        (
            '["examples/cyl.py"]\nkind = "stock-defect"\nfields = ["mass"]\nreason = "r"\n'
            'evidence = "e"\n',
            "may not be accepted",
        ),
        (
            '["examples/cyl.py"]\nkind = "stock-defect"\nfields = ["area"]\nreason = "r"\n'
            'evidence = "e"\nexpected = {"global:part" = {volume = 1.0}}\n',
            "not in 'fields'",
        ),
        (
            '["examples/cyl.py"]\nkind = "stock-defect"\nfields = ["area"]\nreason = "r"\n'
            'evidence = "e"\nexpected = {"global:part" = {area = "big"}}\n',
            "a number",
        ),
        (
            '["examples/cyl.py"]\nkind = "stock-defect"\nfields = ["center_of_mass"]\n'
            'reason = "r"\nevidence = "e"\nexpected = {"global:part" = {center_of_mass = [0, 0]}}\n',
            "three numbers",
        ),
        (
            '[["examples/cyl.py"]]\nfields = ["counts"]\nreason = "r"\n'
            '[["examples/cyl.py"]]\nfields = ["edge_types"]\nreason = "r"\n',
            "more than one entry",
        ),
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


# -- stock defects --------------------------------------------------------------

#: The stock measurement of the cylinder's area is wrong; the true value is
#: 12.56637, which the port gives.
DEFECT = {
    "kind": "stock-defect",
    "fields": ["area"],
    "reason": "stock integrates the area too coarsely",
    "evidence": "2*pi*r*h + 2*pi*r^2 with r = h = 1",
    "expected": {"global:part": {"area": 12.56637}},
}


def _defect_run(area: float) -> dict:
    shape = copy.deepcopy(CYLINDER)
    shape["area"] = area
    return _run(shape)


def test_stock_defect():
    report = compare.compare(_defect_run(12.7), _run(copy.deepcopy(CYLINDER)), TOL, set(), {"examples/cyl.py": [DEFECT]})
    rec = report["scripts"]["examples/cyl.py"]
    assert rec["outcome"] == "stock_defect"
    assert [f["kind"] for f in rec["findings"]] == ["stock_defect"]
    assert "stock integrates" in rec["reason"] and "2*pi*r*h" in rec["reason"]
    assert rec["stock_defect"]["unused"] == []
    assert report["summary"]["stock_defect"] == 1
    assert "| stock_defect | 1 |" in compare.markdown_table(report)


def test_stock_defect_port_held_to_true_value():
    # The port agrees with neither stock nor the true value: wrong.
    fork = copy.deepcopy(CYLINDER)
    fork["area"] = 12.4
    report = compare.compare(_defect_run(12.7), _run(fork), TOL, set(), {"examples/cyl.py": [DEFECT]})
    rec = report["scripts"]["examples/cyl.py"]
    assert rec["outcome"] == "differs"
    assert any(f.get("expected_mismatch") for f in rec["findings"])


def test_stock_defect_checks_true_value_even_when_stock_agrees():
    fork = copy.deepcopy(CYLINDER)
    fork["area"] = 12.7
    report = compare.compare(_defect_run(12.7), _run(fork), TOL, set(), {"examples/cyl.py": [DEFECT]})
    assert report["scripts"]["examples/cyl.py"]["outcome"] == "differs"


def test_stock_defect_true_value_of_missing_shape():
    entry = dict(DEFECT, expected={"global:other": {"area": 1.0}})
    report = compare.compare(_defect_run(12.7), _run(copy.deepcopy(CYLINDER)), TOL, set(), {"examples/cyl.py": [entry]})
    assert report["scripts"]["examples/cyl.py"]["outcome"] == "differs"


def test_stock_defect_without_true_value():
    entry = {k: v for k, v in DEFECT.items() if k != "expected"}
    entry["expected"] = {}
    report = compare.compare(_defect_run(12.7), _run(copy.deepcopy(CYLINDER)), TOL, set(), {"examples/cyl.py": [entry]})
    assert report["scripts"]["examples/cyl.py"]["outcome"] == "stock_defect"


def test_stock_defect_centre_of_mass():
    stock = copy.deepcopy(CYLINDER)
    stock["center_of_mass"] = [0.6, 0.0, 0.5]
    entry = dict(
        DEFECT,
        fields=["center_of_mass"],
        expected={"global:part": {"center_of_mass": [0.0, 0.0, 0.5]}},
    )
    report = compare.compare(_run(stock), _run(copy.deepcopy(CYLINDER)), TOL, set(), {"examples/cyl.py": [entry]})
    assert report["scripts"]["examples/cyl.py"]["outcome"] == "stock_defect"


def test_stock_defect_field_not_listed_still_differs():
    fork = _seamless()  # also differs in representation, which DEFECT does not cover
    report = compare.compare(_defect_run(12.7), _run(fork), TOL, set(), {"examples/cyl.py": [DEFECT]})
    assert report["scripts"]["examples/cyl.py"]["outcome"] == "differs"


def test_stock_defect_with_representation_entry():
    report = compare.compare(
        _defect_run(12.7), _run(_seamless()), TOL, set(), {"examples/cyl.py": [ENTRY, DEFECT]}
    )
    rec = report["scripts"]["examples/cyl.py"]
    assert rec["outcome"] == "stock_defect"
    assert {f["kind"] for f in rec["findings"]} == {"differs_valid", "stock_defect"}
    assert "no seam edge" in rec["reason"] and "stock integrates" in rec["reason"]


def test_stock_defect_refusal_outranks():
    fork = copy.deepcopy(CYLINDER)
    del fork["volume"]
    fork["errors"] = {
        "volume": {"type": "KernelGapError", "mro": ["KernelGapError"], "chain": [], "message": "x"}
    }
    report = compare.compare(_defect_run(12.7), _run(fork), TOL, set(), {"examples/cyl.py": [DEFECT]})
    assert report["scripts"]["examples/cyl.py"]["outcome"] == "refused"


def test_load_stock_defect(tmp_path):
    path = _write(
        tmp_path,
        '[["examples/cyl.py"]]\nfields = ["counts"]\nreason = "no seam"\n'
        '[["examples/cyl.py"]]\nkind = "stock-defect"\nfields = ["area", "volume"]\n'
        'reason = "coarse"\nevidence = "pi r^2"\n'
        '["examples/cyl.py".expected]\n"global:part" = {area = 12.56637}\n',
    )
    entries = compare.load_accepted(path)["examples/cyl.py"]
    assert [e["kind"] for e in entries] == ["representation", "stock-defect"]
    assert entries[1]["expected"] == {"global:part": {"area": 12.56637}}
    assert entries[1]["evidence"] == "pi r^2"
    report = compare.compare(_defect_run(12.7), _run(_seamless()), TOL, set(), {"examples/cyl.py": entries})
    assert report["scripts"]["examples/cyl.py"]["outcome"] == "differs"  # edge length, types


def test_stock_defect_may_name_items(tmp_path):
    """A list of shapes stock makes wrongly can differ in its length"""
    path = _write(
        tmp_path,
        '["examples/cyl.py"]\nkind = "stock-defect"\nfields = ["items"]\nreason = "r"\n'
        'evidence = "e"\n',
    )
    assert compare.load_accepted(path)["examples/cyl.py"][0]["fields"] == ["items"]


# -- valid alternatives ---------------------------------------------------------

#: The port builds the same part another valid way: a wall interpolated
#: through its sections where stock approximates them, 0.2% more volume.
ALTERNATIVE = {
    "kind": "alternative",
    "fields": ["volume", "area", "center_of_mass", "bbox", "face_types"],
    "within": 3e-3,
    "reason": "interpolated wall where stock approximates",
    "evidence": "both pass through every section; radius between them 6.56 for 6.51",
}


def _alternative_shape(scale: float = 1.002) -> dict:
    shape = copy.deepcopy(CYLINDER)
    shape["volume"] *= scale
    shape["area"] *= 1 + (scale - 1) / 2
    shape["center_of_mass"] = [0.002, 0.0, 0.5]
    shape["bbox"] = {"min": [-1.0, -1.0, 0.0], "max": [1.0, 1.0, 1.004]}
    shape["face_types"] = {"BSPLINE": 1, "PLANE": 2}
    return shape


def test_alternative():
    rec = _outcome(_alternative_shape(), {"examples/cyl.py": [ALTERNATIVE]})
    assert rec["outcome"] == "differs_valid"
    assert {f["kind"] for f in rec["findings"]} == {"differs_valid"}
    assert "interpolated wall" in rec["reason"] and "every section" in rec["reason"]
    assert rec["alternative"]["unused"] == []


def test_alternative_bounded():
    """Past ``within`` the port's shape is no longer the same shape made
    another way: 0.4% more volume for a bound of 0.3%"""
    rec = _outcome(_alternative_shape(1.004), {"examples/cyl.py": [ALTERNATIVE]})
    assert rec["outcome"] == "differs"
    shape = _alternative_shape()
    shape["center_of_mass"] = [0.02, 0.0, 0.5]  # 0.7% of the box diagonal
    assert _outcome(shape, {"examples/cyl.py": [ALTERNATIVE]})["outcome"] == "differs"


@pytest.mark.parametrize("field,value", [("valid", False), ("empty", True)])
def test_alternative_never_accepts_validity(field, value):
    shape = _alternative_shape()
    shape[field] = value
    assert _outcome(shape, {"examples/cyl.py": [ALTERNATIVE]})["outcome"] == "differs"


def test_alternative_keeps_solid_counts():
    shape = _alternative_shape()
    shape["counts"]["solids"] = 2
    entry = dict(ALTERNATIVE, fields=[*ALTERNATIVE["fields"], "counts"])
    assert _outcome(shape, {"examples/cyl.py": [entry]})["outcome"] == "differs"


def test_load_alternative(tmp_path):
    path = _write(
        tmp_path,
        '["examples/cyl.py"]\nkind = "alternative"\nfields = ["volume", "bbox"]\n'
        'within = 2e-3\nreason = "r"\nevidence = "e"\n',
    )
    entry = compare.load_accepted(path)["examples/cyl.py"][0]
    assert entry["within"] == 2e-3 and entry["evidence"] == "e"


@pytest.mark.parametrize(
    "text, message",
    [
        ('fields = ["volume"]\nreason = "r"\nevidence = "e"\n', "within"),
        ('fields = ["volume"]\nwithin = 0.5\nreason = "r"\nevidence = "e"\n', "within"),
        ('fields = ["volume"]\nwithin = 1e-3\nreason = "r"\n', "evidence"),
        ('fields = ["valid"]\nwithin = 1e-3\nreason = "r"\nevidence = "e"\n', "may not be accepted"),
    ],
    ids=["no-bound", "bound-too-wide", "no-evidence", "validity"],
)
def test_load_alternative_is_strict(tmp_path, text, message):
    path = _write(tmp_path, '["examples/cyl.py"]\nkind = "alternative"\n' + text)
    with pytest.raises(compare.AcceptedError, match=message):
        compare.load_accepted(path)
