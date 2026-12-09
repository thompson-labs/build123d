# SPDX-License-Identifier: Apache-2.0
"""Files and exchange: STEP assemblies, meshes, hidden lines, DXF entities and pickling."""

import math
import pickle
from collections import Counter

import numpy as np
import pytest

import solidcore_py as sc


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


def walk(node, world=None):
    """Every body of a tree with its world placement, as (name, body, matrix)."""
    world = np.eye(4) if world is None else world
    out = []
    for b in node.bodies:
        m = world if b.body.placement is None else world @ np.array(b.body.placement)
        out.append((b.name, b, m))
    for child, placement, _name in node.children:
        m = world if placement is None else world @ np.array(placement)
        out.extend(walk(child, m))
    return out


def face_centres(body):
    return [np.array(f.center()) for f in body.faces()]


# ------------------------------------------------------------------------------------------
# STEP assemblies


def bolted_plate():
    plate_body = sc.make_box(40, 20, 5)
    bolt_body = sc.make_cylinder(2, 15)
    bolt = sc.StepNode(
        "bolt", bodies=[sc.StepBody(bolt_body, "shank", color=(1, 0, 0))]
    )
    plate = sc.StepNode(
        "plate",
        bodies=[
            sc.StepBody(
                plate_body,
                "plate",
                color=(0.2, 0.4, 0.6, 0.5),
                face_colors={3: (0, 0, 1)},
                layer="sheet metal",
            )
        ],
    )
    root = sc.StepNode(
        "assembly",
        children=[
            plate,
            (bolt, translation(5, 10, -5), "bolt 1"),
            (bolt, rotation_z(90, 35, 10, -5), "bolt 2"),
        ],
    )
    return root, plate_body, bolt_body


def test_step_assembly_round_trip_keeps_names_colours_and_placements():
    root, plate_body, _ = bolted_plate()
    text = sc.export_step_assembly(root, author="someone", description="a test")
    assert "someone" in text and "a test" in text
    assert text.count("NEXT_ASSEMBLY_USAGE_OCCURRENCE") == 3
    assert text.count("MANIFOLD_SOLID_BREP") == 2
    assert "sheet metal" in text

    (back,) = sc.import_step_assembly(text)
    assert back.name == "assembly"
    children = back.children
    assert [c[0].name for c in children] == ["plate", "bolt", "bolt"]
    assert [c[2] for c in children[1:]] == ["bolt 1", "bolt 2"]
    # one product, two occurrences, one kernel body
    assert children[1][0] is children[2][0]
    (plate,) = children[0][0].bodies
    assert plate.name == "plate"
    assert plate.color[:3] == pytest.approx((0.2, 0.4, 0.6), abs=1e-6)
    assert plate.body.volume() == pytest.approx(4000)
    # the coloured face is the same face
    (face,) = plate.face_colors
    assert plate.face_colors[face] == pytest.approx((0, 0, 1, 1))
    assert face_centres(plate.body)[face] == pytest.approx(face_centres(plate_body)[3])
    (shank,) = children[1][0].bodies
    assert shank.color == pytest.approx((1, 0, 0, 1))
    # placements: the bolts' centres where they were put
    centres = {}
    for name, b, m in walk(back):
        c = np.array(b.body.center_of_mass())
        centres.setdefault(name, []).append((m @ np.append(c, 1))[:3])
    assert centres["shank"][0] == pytest.approx([5, 10, 2.5])
    assert centres["shank"][1] == pytest.approx([35, 10, 2.5])
    assert np.array(children[2][1]) == pytest.approx(np.array(rotation_z(90, 35, 10, -5)))


@pytest.mark.xfail(
    strict=True,
    reason="the STEP writer puts SURFACE_STYLE_TRANSPARENT beside the fill, where readers "
    "(its own and others) look for it only inside SURFACE_STYLE_RENDERING",
)
def test_step_opacity_round_trip():
    body = sc.StepBody(sc.make_box(1, 1, 1), "b", color=(0.2, 0.4, 0.6, 0.5))
    (back,) = sc.import_step_assembly(sc.export_step_assembly(sc.StepNode("a", bodies=[body])))
    assert back.bodies[0].color[3] == pytest.approx(0.5)


def test_step_assembly_reads_into_the_flat_import_too():
    root, _, _ = bolted_plate()
    flat = sc.import_step(sc.export_step_assembly(root))
    assert sorted(n for n, _ in flat) == ["plate", "shank", "shank"]
    assert flat[1][1].shares_kernel_body(flat[2][1])


def test_bodies_sharing_a_kernel_body_are_written_once():
    cyl = sc.make_cylinder(1, 4)
    bodies = [cyl.moved(translation(5 * i, 0, 0)) for i in range(3)]
    root = sc.StepNode("row", bodies=[sc.StepBody(b, "pin") for b in bodies])
    text = sc.export_step_assembly(root)
    assert text.count("MANIFOLD_SOLID_BREP") == 1
    (back,) = sc.import_step_assembly(text)
    placed = walk(back)
    assert len(placed) == 3
    assert all(b.body.shares_kernel_body(placed[0][1].body) for _, b, _ in placed)
    xs = sorted((m @ np.append(b.body.center_of_mass(), 1))[0] for _, b, m in placed)
    assert xs == pytest.approx([0, 5, 10])


def test_a_body_placed_by_a_scaling_is_written_resolved():
    box = sc.make_box(1, 1, 1)
    scaled = box.moved((np.diag([2.0, 2.0, 2.0, 1.0])).tolist())
    text = sc.export_step_assembly(sc.StepNode("s", bodies=[box, scaled]))
    assert text.count("MANIFOLD_SOLID_BREP") == 2
    volumes = sorted(b.body.volume() for _, b, _ in walk(sc.import_step_assembly(text)[0]))
    assert volumes == pytest.approx([1, 8])


def test_step_assembly_refusals():
    box = sc.make_box(1, 1, 1)
    part = sc.StepNode("part", bodies=[box])
    with pytest.raises(sc.KernelRefusalError):
        sc.export_step_assembly(
            sc.StepNode("a", children=[(part, np.diag([2.0, 1, 1, 1]).tolist(), "")])
        )
    with pytest.raises(sc.EmptyResultError):
        sc.export_step_assembly(sc.StepNode("nothing"))
    with pytest.raises(ValueError):
        sc.StepBody(box, color=(1, 0))
    with pytest.raises(sc.KernelArgumentError):
        sc.export_step_assembly(sc.StepNode("a", bodies=[sc.StepBody(box, color=(2, 0, 0))]))
    with pytest.raises(sc.KernelArgumentError):
        sc.export_step_assembly(
            sc.StepNode("a", bodies=[sc.StepBody(box, face_colors={99: (1, 0, 0)})])
        )
    with pytest.raises(ValueError):
        sc.StepNode("a", children=[box])


def test_step_node_colour_is_the_default_of_its_bodies():
    box = sc.make_box(1, 1, 1)
    node = sc.StepNode("n", bodies=[box, sc.StepBody(box.moved(translation(3, 0, 0)), color=(0, 1, 0))], color=(1, 0, 0))
    (back,) = sc.import_step_assembly(sc.export_step_assembly(node))
    colours = sorted(b.color for _, b, _ in walk(back))
    assert colours == [(0.0, 1.0, 0.0, 1.0), (1.0, 0.0, 0.0, 1.0)]


def test_sheets_export_and_import():
    sheet = sc.make_box(2, 3, 4).faces()[0].to_sheet()
    (back,) = sc.import_step_assembly(sc.export_step_assembly(sc.StepNode("s", bodies=[sheet])))
    (b,) = back.bodies
    assert b.body.kind == "sheet"
    assert b.body.area() == pytest.approx(sheet.area())


# ------------------------------------------------------------------------------------------
# Meshes


def arrays(m):
    p = np.frombuffer(m.positions).reshape(-1, 3)
    t = np.frombuffer(m.triangles, dtype=np.uint32).reshape(-1, 3)
    return p, t


def mesh_volume(m):
    p, t = arrays(m)
    return np.einsum("ij,ij->i", p[t[:, 0]], np.cross(p[t[:, 1]], p[t[:, 2]])).sum() / 6


def closed(m):
    _, t = arrays(m)
    sides = Counter()
    for a, b, c in t:
        for u, v in ((a, b), (b, c), (c, a)):
            sides[(min(u, v), max(u, v))] += 1
    return all(n == 2 for n in sides.values())


BODIES = {
    "box": lambda: sc.make_box(10, 20, 30),
    "cylinder": lambda: sc.make_cylinder(3, 10),
    "sphere": lambda: sc.make_sphere(5),
    "torus": lambda: sc.make_torus(10, 2),
    "cone": lambda: sc.make_cone(4, 0, 10),
}


@pytest.mark.parametrize("name", BODIES)
def test_mesh_buffers_per_face(name):
    body = BODIES[name]()
    m = sc.mesh(body, 0.01, uvs=True)
    p, t = arrays(m)
    assert m.vertex_count == len(p) and m.triangle_count == len(t)
    assert t.max() < len(p)
    n = np.frombuffer(m.normals).reshape(-1, 3)
    assert np.linalg.norm(n, axis=1) == pytest.approx(1)
    faces = np.frombuffer(m.triangle_faces, dtype=np.uint32)
    assert set(faces) == set(range(len(body.faces())))
    uv = np.frombuffer(m.uvs).reshape(-1, 2)
    assert len(uv) == len(p) and np.isfinite(uv).all()
    offsets = np.frombuffer(m.edge_offsets, dtype=np.uint32)
    assert offsets[-1] * 24 == len(m.edge_points)
    assert len(offsets) == len(m.edge_faces) + 1
    assert mesh_volume(m) == pytest.approx(body.volume(), rel=0.02)
    assert m.tolerance == 0.01 and m.welded is False


@pytest.mark.parametrize("name", BODIES)
def test_welded_meshes_are_closed(name):
    body = BODIES[name]()
    for m in (
        sc.mesh(body, 0.01, 0.2, welded=True),
        sc.mesh(body, 0.05, method="mesh", welded=True, min_angle=20),
    ):
        assert m.welded and m.normals is None and m.uvs is None
        assert closed(m)
        assert mesh_volume(m) == pytest.approx(body.volume(), rel=0.02)
        edge_vertices = np.frombuffer(m.edge_vertices, dtype=np.uint32)
        p, _ = arrays(m)
        assert p[edge_vertices] == pytest.approx(np.frombuffer(m.edge_points).reshape(-1, 3))


def test_uv_of_a_plane_face_is_its_parameters():
    box = sc.make_box(2, 3, 4)
    m = sc.mesh(box, uvs=True)
    p, _ = arrays(m)
    uv = np.frombuffer(m.uvs).reshape(-1, 2)
    faces = np.frombuffer(m.triangle_faces, dtype=np.uint32)
    t = np.frombuffer(m.triangles, dtype=np.uint32).reshape(-1, 3)
    for f in range(6):
        corners = np.unique(t[faces == f])
        face = box.faces()[f]
        for i in corners:
            assert face.point_at(*uv[i]) == pytest.approx(p[i], abs=1e-9)


def test_instances_are_meshed_once_and_moved():
    cyl = sc.make_cylinder(3, 10)
    a, b = sc.mesh_many([cyl, cyl.moved(translation(10, 20, 30))], 0.01)
    pa, ta = arrays(a)
    pb, tb = arrays(b)
    assert (ta == tb).all()
    assert pb == pytest.approx(pa + [10, 20, 30])
    # a placement that is not rigid is applied to the body first
    (s,) = sc.mesh_many([cyl.moved(np.diag([2.0, 2, 2, 1]).tolist())], 0.01)
    assert mesh_volume(s) == pytest.approx(8 * cyl.volume(), rel=0.02)


def test_mesh_arguments():
    box = sc.make_box(1, 1, 1)
    with pytest.raises(ValueError):
        sc.mesh(box, method="fine")
    with pytest.raises(ValueError):
        sc.mesh(box, angular_tolerance=0.1, method="mesh")
    with pytest.raises(ValueError):
        sc.mesh(box, min_angle=20)
    with pytest.raises(ValueError):
        sc.mesh(box, welded=True, uvs=True)
    with pytest.raises(ValueError):
        sc.mesh(box, -1.0)


def test_body_from_a_mesh():
    box = sc.make_box(10, 20, 30)
    m = sc.mesh(box, welded=True)
    body, kind = sc.body_from_mesh(m.positions, m.triangles)
    assert body.kind == "solid"
    assert body.volume() == pytest.approx(6000)
    assert kind in ("analytic", "faceted")
    with pytest.raises(ValueError):
        sc.body_from_mesh(b"123", m.triangles)


# ------------------------------------------------------------------------------------------
# Hidden lines


def drawn(d, visibility):
    """The edges with an uncovered piece of `visibility`."""
    return {
        (l.body, l.edge)
        for l in d.lines
        if l.source == "edge"
        for p in l.pieces
        if p.visibility == visibility and not p.covered
    }


def test_a_box_seen_from_a_corner_shows_nine_edges():
    box = sc.make_box(10, 10, 10)
    d = sc.hidden_lines([box], (-1, -1, -1))
    assert len(drawn(d, "visible")) == 9
    assert len(drawn(d, "hidden")) == 3
    assert drawn(d, "visible").isdisjoint(drawn(d, "hidden"))
    x, y, z = (np.array(v) for v in (d.x_axis, d.y_axis, d.direction))
    assert np.cross(z, (0, 0, 1)) / np.linalg.norm(np.cross(z, (0, 0, 1))) == pytest.approx(x)
    assert np.cross(x, z) == pytest.approx(y)
    for l in d.lines:
        for p in l.pieces:
            assert p.accuracy == ("analytic", 0.0)
            assert all(s[0] == "line" for s in p.segments)
    assert d.unsupported == []
    assert d.stats["tracks"] >= 12


def test_instances_in_one_drawing():
    box = sc.make_box(10, 10, 10)
    d = sc.hidden_lines([box, box.moved(translation(30, 0, 0))], (0, 1, 0), threads=1)
    by_body = Counter(l.body for l in d.lines)
    assert set(by_body) == {0, 1}
    xs = {
        b: sorted(
            round(pt[0], 9)
            for l in d.lines
            if l.body == b
            for p in l.pieces
            for s in p.segments
            for pt in s[1:3]
        )
        for b in (0, 1)
    }
    shift = 30 * np.dot(d.x_axis, (1, 0, 0))
    assert np.array(xs[1]) == pytest.approx(np.array(xs[0]) + shift)


def test_a_cylinder_draws_conics_and_silhouettes():
    cyl = sc.make_cylinder(3, 10)
    d = sc.hidden_lines([cyl], (1, 1, -1))
    kinds = Counter(s[0] for l in d.lines for p in l.pieces for s in p.segments)
    assert kinds["conic"] > 0
    assert any(l.source == "silhouette" for l in d.lines)
    (sil1, sil2) = sc.silhouettes(cyl, (1, 0, 0))
    assert {s.segments[0][0] for s in (sil1, sil2)} == {"line"}
    (sphere,) = sc.silhouettes(sc.make_sphere(5), (0, 0, 1), (0, 1, 0))
    pts = np.array(sphere.points)
    assert np.linalg.norm(pts, axis=1) == pytest.approx(5)


def test_hidden_line_arguments():
    with pytest.raises(sc.KernelArgumentError):
        sc.hidden_lines([sc.make_box(1, 1, 1)], (0, 0, 1), (0, 0, 1))


# ------------------------------------------------------------------------------------------
# DXF entities


def test_dxf_entities_of_drawn_curves():
    cyl = sc.make_cylinder(3, 10)
    top = [
        l
        for l in sc.hidden_lines([cyl], (0, 0, -1), (0, 1, 0)).lines
        if l.source == "edge" and l.pieces[0].visibility == "visible"
    ][0]
    segs = top.pieces[0].segments
    assert {s[0] for s in segs} == {"conic"}
    # a circle seen square on is drawn as conics, which come back as elliptical arcs of ratio 1
    entities = sc.dxf_entities(segs)
    assert {e[0] for e in entities} == {"ellipse"}
    assert [e[3] for e in entities] == pytest.approx([1.0] * len(entities))
    w = math.cos(math.pi / 4)
    quarters = [
        ("conic", (3, 0), (3, 3), (0, 3), w),
        ("conic", (0, 3), (-3, 3), (-3, 0), w),
        ("conic", (-3, 0), (-3, -3), (0, -3), w),
        ("conic", (0, -3), (3, -3), (3, 0), w),
    ]
    (whole,) = sc.dxf_entities(quarters, closed=True)
    assert whole[0] == "ellipse" and whole[3] == pytest.approx(1)
    arcs = [("arc", (0, 0), 3.0, i * math.pi / 2, math.pi / 2) for i in range(4)]
    assert sc.dxf_entities(arcs, closed=True) == [("circle", (0.0, 0.0), 3.0)]
    lines = [("line", (0, 0), (1, 0)), ("line", (1, 0), (1, 1)), ("arc", (0, 1), 1.0, 0.0, math.pi / 2)]
    (poly,) = sc.dxf_entities(lines, style="polyline")
    assert poly[0] == "polyline" and len(poly[1]) == 4
    assert poly[1][2][2] == pytest.approx(math.tan(math.pi / 8))
    exact = sc.dxf_entities(lines)
    assert [e[0] for e in exact] == ["line", "line", "arc"]
    assert exact[2][3:] == pytest.approx((0, 90))
    with pytest.raises(ValueError):
        sc.dxf_entities([("spiral", (0, 0))])
    with pytest.raises(ValueError):
        sc.dxf_entities(lines, style="arcs")


# ------------------------------------------------------------------------------------------
# Pickling


def test_pickled_bodies_keep_their_placement():
    box = sc.make_box(1, 2, 3)
    placed = box.moved(translation(5, 6, 7))
    back = pickle.loads(pickle.dumps(placed))
    assert back.placement == placed.placement
    assert not back.is_resolved
    assert back.center_of_mass() == pytest.approx(placed.center_of_mass())
    sheet = box.faces()[0].to_sheet()
    sheet_back = pickle.loads(pickle.dumps(sheet))
    assert sheet_back.kind == "sheet" and sheet_back.area() == pytest.approx(sheet.area())


def test_pickled_curves():
    curves = [
        sc.Curve.line((0, 0, 0), (1, 2, 3)),
        sc.Curve.circle((0, 0, 0), (0, 0, 1), (1, 0, 0), 2),
        *(e.to_curve() for e in sc.make_sphere(2).edges()),
        *(e.to_curve() for e in sc.make_torus(5, 1).edges()),
    ]
    back = pickle.loads(pickle.dumps(curves))
    for a, b in zip(curves, back):
        assert b.interval == a.interval
        assert b.length() == pytest.approx(a.length(), rel=1e-12)
        assert b.point_at(sum(a.interval) / 2) == pytest.approx(a.point_at(sum(a.interval) / 2))
    data = sc.curve_to_bytes(curves[0])
    assert len(data) < 100
    with pytest.raises(sc.KernelError):
        sc.curve_from_bytes(b"\x07" + data[1:])
