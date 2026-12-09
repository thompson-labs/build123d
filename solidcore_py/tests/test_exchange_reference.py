# SPDX-License-Identifier: Apache-2.0
"""Exchange checked against build123d on OpenCASCADE.

Set ``SOLIDCORE_PY_REFERENCE_PYTHON`` to a Python interpreter that has build123d installed
with its OpenCASCADE kernel; otherwise these tests are skipped. Files written here are read
there and the other way round, and hidden-line drawings are compared by length.
"""

import json
import math
import os
import subprocess
import textwrap

import numpy as np
import pytest

import solidcore_py as sc

REFERENCE = os.environ.get("SOLIDCORE_PY_REFERENCE_PYTHON")

pytestmark = pytest.mark.skipif(
    not REFERENCE, reason="SOLIDCORE_PY_REFERENCE_PYTHON is not set"
)


def reference(tmp_path, script, **values):
    """Run `script` in the reference interpreter; it prints one JSON value."""
    path = tmp_path / "reference.py"
    path.write_text(textwrap.dedent(script))
    out = subprocess.run(
        [REFERENCE, "-I", str(path), json.dumps({k: str(v) for k, v in values.items()})],
        capture_output=True,
        text=True,
        timeout=600,
        check=True,
    )
    return json.loads(out.stdout.strip().splitlines()[-1])


def translation(x, y, z):
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m.tolist()


def rotation_z(degrees, x=0.0, y=0.0, z=0.0):
    a = math.radians(degrees)
    m = np.eye(4)
    m[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    m[:3, 3] = (x, y, z)
    return m.tolist()


READ_TREE = """
    import json, sys
    from build123d import import_step
    args = json.loads(sys.argv[1])
    shape = import_step(args["file"])
    leaves = []
    def node(n):
        if not n.children:
            leaves.append(n)
        return {
            "label": n.label,
            "color": None if n.color is None else list(tuple(n.color)),
            "volume": n.volume,
            "position": list(n.location.position),
            "children": [node(c) for c in n.children],
        }
    tree = node(shape)
    # leaves that are one shape placed more than once
    tree["shared"] = [
        [i, j]
        for i, a in enumerate(leaves)
        for j, b in enumerate(leaves)
        if i < j and a.wrapped.IsPartner(b.wrapped)
    ]
    print(json.dumps(tree))
"""


def test_reference_reads_an_assembly_written_here(tmp_path):
    bolt = sc.StepNode(
        "bolt", bodies=[sc.StepBody(sc.make_cylinder(2, 15), "bolt", color=(1, 0, 0))]
    )
    plate = sc.StepNode(
        "plate", bodies=[sc.StepBody(sc.make_box(40, 20, 5), "plate", color=(0, 0, 1))]
    )
    root = sc.StepNode(
        "assembly",
        children=[
            plate,
            (bolt, translation(5, 10, -5), "bolt 1"),
            (bolt, rotation_z(90, 35, 10, -5), "bolt 2"),
        ],
    )
    path = tmp_path / "assembly.step"
    path.write_text(sc.export_step_assembly(root))
    tree = reference(tmp_path, READ_TREE, file=path)
    assert tree["label"] == "assembly"
    assert tree["volume"] == pytest.approx(4000 + 2 * math.pi * 4 * 15, rel=1e-6)
    kids = tree["children"]
    assert [k["label"] for k in kids] == ["plate", "bolt", "bolt"]
    assert kids[0]["color"] == pytest.approx([0, 0, 1, 1])
    assert kids[1]["color"] == pytest.approx([1, 0, 0, 1])
    assert kids[1]["position"] == pytest.approx([5, 10, -5])
    assert kids[2]["position"] == pytest.approx([35, 10, -5])
    # the two bolts are one shape placed twice
    assert tree["shared"] == [[1, 2]]


WRITE_ASSEMBLY = """
    import copy, json, sys
    from build123d import Box, Color, Compound, Pos, Rot, Sphere, Unit, export_step
    args = json.loads(sys.argv[1])
    plate = Box(10, 20, 30)
    plate.label = "plate"
    plate.color = Color(0, 0, 1)
    ball = Sphere(4).solid()
    ball.label = "ball"
    ball.color = Color(1, 0, 0)
    a = copy.copy(ball).locate(Pos(20, 0, 0))
    b = copy.copy(ball).locate(Pos(-20, 0, 0) * Rot(0, 0, 45))
    balls = Compound(children=[a, b], label="balls")
    balls.location = Pos(0, 0, 40)
    assembly = Compound(children=[plate, balls], label="assembly")
    export_step(assembly, args["file"], unit=getattr(Unit, args["unit"]))
    print(json.dumps({"volume": assembly.volume}))
"""


def placed(node, world=None):
    world = np.eye(4) if world is None else world
    out = []
    for b in node.bodies:
        m = world if b.body.placement is None else world @ np.array(b.body.placement)
        out.append((node.name, b, m))
    for child, placement, _ in node.children:
        out.extend(placed(child, world if placement is None else world @ np.array(placement)))
    return out


def test_an_assembly_written_by_the_reference_reads_here(tmp_path):
    path = tmp_path / "reference.step"
    written = reference(tmp_path, WRITE_ASSEMBLY, file=path, unit="MM")
    (root,) = sc.import_step_assembly(path.read_text())
    assert root.name == "assembly"
    plate, balls = (c[0] for c in root.children)
    assert (plate.name, balls.name) == ("plate", "balls")
    assert np.array(root.children[1][1])[:3, 3] == pytest.approx([0, 0, 40])
    assert plate.bodies[0].color == pytest.approx((0, 0, 1, 1))
    (a, pa, _), (b, pb, _) = balls.children
    assert a is b  # one product, two occurrences
    assert a.name == "ball" and a.bodies[0].color == pytest.approx((1, 0, 0, 1))
    assert np.array(pa)[:3, 3] == pytest.approx([20, 0, 0])
    assert np.array(pb)[:3, :3] == pytest.approx(np.array(rotation_z(45))[:3, :3])
    bodies = placed(root)
    assert sum(b.body.volume() for _, b, _ in bodies) == pytest.approx(
        written["volume"], rel=1e-6
    )
    centres = sorted(
        tuple(np.round((m @ np.append(b.body.center_of_mass(), 1))[:3], 6))
        for name, b, m in bodies
        if name == "ball"
    )
    assert centres == [(-20, 0, 40), (20, 0, 40)]


def test_an_inch_file_reads_in_millimetres(tmp_path):
    path = tmp_path / "inch.step"
    reference(tmp_path, WRITE_ASSEMBLY, file=path, unit="IN")
    back = reference(
        tmp_path,
        """
        import json, sys
        from build123d import import_step
        print(json.dumps(import_step(json.loads(sys.argv[1])["file"]).volume))
        """,
        file=path,
    )
    (root,) = sc.import_step_assembly(path.read_text())
    volume = sum(b.body.volume() for _, b, _ in placed(root))
    assert volume == pytest.approx(back, rel=1e-6)


def segment_length(s):
    kind = s[0]
    if kind == "line":
        return math.dist(s[1], s[2])
    if kind == "arc":
        return abs(s[2] * s[4])
    t = np.linspace(0, 1, 4001)[:, None]
    if kind == "conic":
        a, apex, b, w = np.array(s[1]), np.array(s[2]), np.array(s[3]), s[4]
        p = ((1 - t) ** 2 * a + 2 * w * t * (1 - t) * apex + t**2 * b) / (
            (1 - t) ** 2 + 2 * w * t * (1 - t) + t**2
        )
    else:
        ctrl = [np.array(x) for x in (s[1:5] if kind == "cubic" else s[1])]
        n = len(ctrl) - 1
        p = sum(math.comb(n, i) * (1 - t) ** (n - i) * t**i * c for i, c in enumerate(ctrl))
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


DRAW = """
    import json, sys
    from build123d import Box, Cylinder, Pos
    args = json.loads(sys.argv[1])
    part = Box(20, 20, 10) - Cylinder(4, 10)
    v, h = part.drawing_view(tuple(json.loads(args["eye"])), (0, 0, 1), (0, 0, 0))
    print(json.dumps([sum(e.length for e in v), sum(e.length for e in h)]))
"""


@pytest.mark.parametrize("eye", [(100, -60, 80), (0, -100, 0), (30, 40, -70)])
def test_hidden_lines_match_the_reference(tmp_path, eye):
    visible, hidden = reference(tmp_path, DRAW, eye=json.dumps(eye))
    part = sc.cut(
        sc.make_box(20, 20, 10, placement=translation(-10, -10, -5)),
        sc.make_cylinder(4, 10, placement=translation(0, 0, -5)),
    )
    d = sc.hidden_lines([part], tuple(-np.array(eye, float)), (0, 0, 1))
    length = {"visible": 0.0, "hidden": 0.0, "uncertain": 0.0}
    for line in d.lines:
        for p in line.pieces:
            if not p.covered:
                length[p.visibility] += sum(segment_length(s) for s in p.segments)
    assert length["uncertain"] == 0
    assert length["visible"] == pytest.approx(visible, rel=1e-3)
    assert length["hidden"] == pytest.approx(hidden, rel=1e-3)
