# SPDX-License-Identifier: Apache-2.0
"""Tests of the solidcore_py binding: primitives, booleans, views, measures, recognition,
exchange, blends, errors, immutability and determinism."""

from __future__ import annotations

import json
import math
import pickle
import threading

import pytest

import solidcore_py as sc

REL = 1e-6


def translation(x: float, y: float, z: float) -> list[list[float]]:
    return [[1, 0, 0, x], [0, 1, 0, y], [0, 0, 1, z], [0, 0, 0, 1]]


def rotation_z(angle: float) -> list[list[float]]:
    c, s = math.cos(angle), math.sin(angle)
    return [[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]


def close(a: float, b: float, rel: float = REL, abs_: float = 1e-9) -> bool:
    return math.isclose(a, b, rel_tol=rel, abs_tol=abs_)


def close3(a, b, tol: float = 1e-7) -> bool:
    return all(abs(x - y) <= tol for x, y in zip(a, b, strict=True))


# --- primitives -------------------------------------------------------------------------


def test_box_volume_area_centre():
    b = sc.make_box(10, 20, 30)
    assert close(b.volume(), 6000)
    assert close(b.area(), 2 * (200 + 600 + 300))
    assert close3(b.center_of_mass(), (5, 10, 15))
    assert b.kind == "solid"
    assert b.counts() == (6, 12, 8)
    lo, hi = b.bounding_box()
    assert close3(lo, (0, 0, 0)) and close3(hi, (10, 20, 30))


def test_cylinder_volume():
    b = sc.make_cylinder(5, 10)
    assert close(b.volume(), math.pi * 25 * 10)
    assert close(b.area(), 2 * math.pi * 5 * 10 + 2 * math.pi * 25)


def test_cone_volume():
    r1, r2, h = 5.0, 2.0, 10.0
    b = sc.make_cone(r1, r2, h)
    assert close(b.volume(), math.pi * h / 3 * (r1 * r1 + r1 * r2 + r2 * r2))
    point = sc.make_cone(4, 0, 9)
    assert close(point.volume(), math.pi * 16 * 9 / 3)


def test_sphere_volume():
    b = sc.make_sphere(5)
    assert close(b.volume(), 4 / 3 * math.pi * 125)
    assert close(b.area(), 4 * math.pi * 25)


def test_torus_volume():
    b = sc.make_torus(10, 2)
    assert close(b.volume(), 2 * math.pi**2 * 10 * 4)
    assert close(b.area(), 4 * math.pi**2 * 10 * 2)


def test_wedge_volume():
    # a frustum of a square pyramid: base 10 x 10 at y = 0, top 6 x 6 at y = 10
    b = sc.make_wedge(10, 10, 10, (2, 8), (2, 8))
    assert close(b.volume(), 10 / 6 * (100 + 4 * 64 + 36))


def test_primitive_arguments_refused():
    with pytest.raises(sc.KernelArgumentError) as info:
        sc.make_box(-1, 1, 1)
    assert isinstance(info.value, ValueError)
    assert info.value.kind == "Argument"
    with pytest.raises(sc.KernelArgumentError):
        sc.make_torus(2, 5)


# --- placement --------------------------------------------------------------------------


def test_placement_is_lazy_and_measures_follow():
    b = sc.make_box(10, 20, 30)
    moved = b.moved(translation(100, 0, 0)).moved(rotation_z(math.pi / 2))
    assert moved.placement is not None
    assert not moved.is_resolved
    # volume and centre of a rigid placement come from the shared body, unplaced
    assert close(moved.volume(), 6000)
    assert close3(moved.center_of_mass(), (-10, 105, 15), 1e-6)
    assert not moved.is_resolved
    lo, hi = moved.bounding_box()
    assert moved.is_resolved
    assert close3(lo, (-20, 100, 0), 1e-6) and close3(hi, (0, 110, 30), 1e-6)
    assert moved.shares_kernel_body(b)
    resolved = moved.resolve()
    assert resolved.placement is None and not resolved.shares_kernel_body(b)


def test_primitive_with_placement():
    b = sc.make_cylinder(2, 5, placement=translation(1, 2, 3))
    lo, hi = b.bounding_box()
    assert close3(lo, (-1, 0, 3), 1e-6) and close3(hi, (3, 4, 8), 1e-6)


def test_singular_placement_refused():
    b = sc.make_box(1, 1, 1)
    flat = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1]]
    with pytest.raises(sc.KernelArgumentError):
        b.moved(flat)


def test_scaled_placement_measures():
    b = sc.make_box(1, 2, 3)
    scale = [[2, 0, 0, 0], [0, 2, 0, 0], [0, 0, 2, 0], [0, 0, 0, 1]]
    assert close(b.moved(scale).volume(), 48)


# --- booleans ---------------------------------------------------------------------------


def test_fuse_cut_intersect():
    a = sc.make_box(10, 10, 10)
    b = sc.make_box(10, 10, 10, placement=translation(5, 0, 0))
    assert close(sc.fuse(a, b).volume(), 1500)
    assert close(sc.cut(a, b).volume(), 500)
    assert close(sc.intersect(a, b).volume(), 500)


def test_fuse_many():
    boxes = [sc.make_box(1, 1, 1, placement=translation(2 * i, 0, 0)) for i in range(6)]
    u = sc.fuse(*boxes)
    assert close(u.volume(), 6)
    assert u.solid_count() == 6


def test_cut_by_cylinder():
    plate = sc.make_box(20, 20, 5)
    hole = sc.make_cylinder(3, 5, placement=translation(10, 10, 0))
    r = sc.cut(plate, hole)
    assert close(r.volume(), 2000 - math.pi * 9 * 5)


def test_empty_results_are_none():
    a = sc.make_box(1, 1, 1)
    far = sc.make_box(1, 1, 1, placement=translation(10, 0, 0))
    assert sc.intersect(a, far) is None
    big = sc.make_box(3, 3, 3, placement=translation(-1, -1, -1))
    assert sc.cut(a, big) is None


# --- views and adjacency ----------------------------------------------------------------


def test_box_views_and_adjacency():
    b = sc.make_box(1, 2, 3)
    faces, edges, verts = b.faces(), b.edges(), b.vertices()
    assert (len(faces), len(edges), len(verts)) == (6, 12, 8)
    assert all(len(f.edges()) == 4 for f in faces)
    assert all(len(f.vertices()) == 4 for f in faces)
    assert all(len(f.adjacent_faces()) == 4 for f in faces)
    assert all(len(e.faces()) == 2 for e in edges)
    assert all(len(e.vertices()) == 2 for e in edges)
    assert all(len(v.edges()) == 3 and len(v.faces()) == 3 for v in verts)
    assert len(b.shells()) == 1 and b.shells()[0].is_closed
    assert len(b.shells()[0].faces()) == 6
    assert all(f.shell() == b.shells()[0] for f in faces)


def test_views_hash_and_compare():
    b = sc.make_box(1, 1, 1)
    f1, f2 = b.faces()[0], b.faces()[0]
    assert f1 is not f2 and f1 == f2 and hash(f1) == hash(f2)
    assert len(set(b.faces()) | set(b.faces())) == 6
    edges_by_face = set()
    for f in b.faces():
        edges_by_face.update(f.edges())
    assert edges_by_face == set(b.edges())
    other = sc.make_box(1, 1, 1)
    assert other.faces()[0] != f1
    assert f1 != b.edges()[0]
    assert f1.body is b


def test_cylinder_views():
    c = sc.make_cylinder(2, 4)
    f, e, v = c.counts()
    assert f == 3
    kinds = sorted(face.surface_type().kind for face in c.faces())
    assert kinds == ["cylinder", "plane", "plane"]
    side = next(face for face in c.faces() if face.surface_type().kind == "cylinder")
    assert len(side.edges()) == e  # the side meets every edge (two rims and the seam)
    circles = [edge for edge in c.edges() if edge.curve_type().kind == "circle"]
    assert len(circles) == 2
    assert all(len(edge.faces()) == 2 for edge in circles)
    assert len(c.vertices()) == v


def test_loops():
    plate = sc.cut(sc.make_box(20, 20, 5), sc.make_cylinder(3, 5, placement=translation(10, 10, 0)))
    top = next(
        f
        for f in plate.faces()
        if f.surface_type().kind == "plane" and close3(f.center(), (10, 10, 5), 1e-3)
    )
    loops = top.loops()
    assert len(loops) == 2
    assert len(loops[0]) == 4


# --- measures ---------------------------------------------------------------------------


def test_face_and_edge_measures():
    b = sc.make_box(2, 3, 4)
    areas = sorted(round(f.area(), 9) for f in b.faces())
    assert areas == [6, 6, 8, 8, 12, 12]
    lengths = sorted(round(e.length(), 9) for e in b.edges())
    assert lengths == [2] * 4 + [3] * 4 + [4] * 4
    top = next(f for f in b.faces() if close3(f.center(), (1, 1.5, 4)))
    (u0, u1), (v0, v1) = top.uv_bounds()
    n = top.normal_at((u0 + u1) / 2, (v0 + v1) / 2)
    assert close3(n, (0, 0, 1))
    p = top.point_at((u0 + u1) / 2, (v0 + v1) / 2)
    assert close(p[2], 4)
    assert close3(top.normal_at_point((1, 1, 4)), (0, 0, 1))
    assert top.normal_at_point((1, 1, 7)) is None
    near, uv, d = top.closest_point((1, 1, 10))
    assert close3(near, (1, 1, 4)) and close(d, 6)
    lo, hi = top.bounding_box()
    assert close3(lo, (0, 0, 4)) and close3(hi, (2, 3, 4))


def test_edge_evaluation():
    c = sc.make_cylinder(2, 4)
    rim = next(e for e in c.edges() if e.curve_type().kind == "circle")
    t0, t1 = rim.interval
    assert close(rim.length(), 4 * math.pi)
    p = rim.point_at(t0)
    assert close(math.hypot(p[0], p[1]), 2)
    t = rim.tangent_at((t0 + t1) / 2)
    assert close(math.sqrt(sum(x * x for x in t)), 1)
    curve = rim.to_curve()
    assert close(curve.length(), 4 * math.pi)
    (q, param) = curve.point_at_length(math.pi)
    assert close(math.hypot(q[0], q[1]), 2)
    near, param, d = rim.closest_point((5, 0, 0))
    assert close(d, 3, 1e-6) or close(d, math.hypot(3, 4), 1e-6)


def test_body_point_queries():
    b = sc.make_box(2, 2, 2)
    assert b.classify_point((1, 1, 1)) == "inside"
    assert b.classify_point((5, 1, 1)) == "outside"
    assert b.classify_point((2, 1, 1)) == "on"
    near, d = b.closest_point((5, 1, 1))
    assert close3(near, (2, 1, 1)) and close(d, 3)
    other = sc.make_box(1, 1, 1, placement=translation(5, 0, 0))
    d, p, q = b.distance_to(other)
    assert close(d, 3)


def test_mass_properties():
    b = sc.make_box(2, 2, 2)
    m = b.mass_properties()
    assert close(m["volume"], 8)
    assert close3(m["center"], (1, 1, 1))
    # Ixx of a cube of side a about its centre, density 1: a^5 / 6
    assert close(m["moments"][0], 32 / 6, 1e-6)


def test_check():
    report = sc.make_box(1, 1, 1).check()
    assert report.valid and bool(report) and report.failures == 0
    assert sc.make_sphere(1).check("all").valid


# --- recognition ------------------------------------------------------------------------


def test_analytic_labels():
    t = sc.make_torus(10, 2).faces()[0].surface_type()
    assert t.kind == "torus" and t.source == "label"
    assert close(t.radius, 10) and close(t.minor_radius, 2)
    s = sc.make_sphere(3).faces()[0].surface_type()
    assert s.kind == "sphere" and close(s.radius, 3) and close3(s.origin, (0, 0, 0))
    cone = next(f for f in sc.make_cone(5, 2, 10).faces() if f.surface_type().kind == "cone")
    ct = cone.surface_type()
    assert close(math.tan(ct.half_angle), 3 / 10)
    cyl = next(f for f in sc.make_cylinder(2, 4).faces() if f.surface_type().kind == "cylinder")
    st = cyl.surface_type()
    assert close(st.radius, 2) and close3([abs(x) for x in st.axis], (0, 0, 1))
    box_faces = sc.make_box(1, 1, 1).faces()
    assert all(f.surface_type().kind == "plane" for f in box_faces)
    line = sc.make_box(1, 1, 1).edges()[0].curve_type()
    assert line.kind == "line" and line.source == "label"


def _as_stored_nurbs(body: sc.Body) -> sc.Body:
    """The body with every analytic face and conic edge stored as its NURBS form."""
    rec = json.loads(body.to_record_json())
    for face in rec["faces"]:
        if face.get("nurbs") is not None:
            face["surface"] = face.pop("nurbs")
    for edge in rec["edges"]:
        if edge.get("nurbs") is not None:
            edge["curve"] = edge.pop("nurbs")
    return sc.Body.from_record_json(json.dumps(rec))


def test_recognition_of_stored_nurbs():
    cyl = _as_stored_nurbs(sc.make_cylinder(2, 4))
    assert close(cyl.volume(), math.pi * 16, 1e-6)
    side = [f for f in cyl.faces() if f.surface_type().stored != "plane"]
    assert len(side) == 1
    st = side[0].surface_type()
    assert st.stored in ("bspline", "rational_bspline")
    assert st.kind == "cylinder" and st.source == "recognised" and st.exact
    assert close(st.radius, 2, 1e-9)
    circles = [e.curve_type() for e in cyl.edges() if e.curve_type().stored != "line"]
    assert circles, "the rims are stored as splines"
    assert all(c.kind == "circle" and c.source == "recognised" for c in circles)
    assert all(close(c.radius, 2, 1e-9) for c in circles)

    sphere = _as_stored_nurbs(sc.make_sphere(3))
    st = sphere.faces()[0].surface_type()
    assert st.kind == "sphere" and st.source == "recognised" and close(st.radius, 3, 1e-9)


# --- exchange ---------------------------------------------------------------------------


def test_smb_and_pickle_round_trip():
    b = sc.cut(sc.make_box(10, 10, 10), sc.make_sphere(4, placement=translation(5, 5, 10)))
    data = b.to_smb()
    back = sc.Body.from_smb(data)
    assert close(back.volume(), b.volume(), 1e-9)
    assert back.counts() == b.counts()
    again = pickle.loads(pickle.dumps(b))
    assert close(again.volume(), b.volume(), 1e-9)
    ascii_back = sc.Body.from_smb(b.to_smb(ascii=True), ascii=True)
    assert ascii_back.counts() == b.counts()


def test_step_round_trip():
    b = sc.cut(sc.make_box(10, 10, 10), sc.make_cylinder(2, 10, placement=translation(5, 5, 0)))
    text = sc.export_step([("part", b)])
    assert text.startswith("ISO-10303-21")
    read = sc.import_step(text)
    assert len(read) == 1
    name, body = read[0]
    assert close(body.volume(), b.volume(), 1e-6)
    assert body.counts() == b.counts()
    kinds = sorted(f.surface_type().kind for f in body.faces())
    assert kinds == sorted(f.surface_type().kind for f in b.faces())


def test_step_several_bodies():
    a = sc.make_box(1, 1, 1)
    s = sc.make_sphere(1, placement=translation(5, 0, 0))
    read = sc.import_step(sc.export_step([("a", a), ("s", s)]))
    assert len(read) == 2
    vols = sorted(body.volume() for _, body in read)
    assert close(vols[0], 1) and close(vols[1], 4 / 3 * math.pi)


def test_tessellation():
    b = sc.make_cylinder(2, 4)
    m = sc.tessellate(b, 0.01)
    assert len(m.positions) == len(m.normals) > 0
    assert len(m.triangles) == len(m.triangle_faces) > 0
    assert set(m.triangle_faces) == set(range(3))
    assert len(m.edges) >= 2
    assert all(len(p) >= 2 for p in m.edges)
    coarse = sc.tessellate(b, 0.5)
    assert len(coarse.triangles) < len(m.triangles)
    pos, nor, tri, fac = m.buffers()
    assert len(pos) == 24 * len(m.positions) and len(tri) == 12 * len(m.triangles)


# --- extraction -------------------------------------------------------------------------


def test_face_to_sheet():
    b = sc.make_cylinder(2, 4)
    for f in b.faces():
        sheet = f.to_sheet()
        assert sheet.kind == "sheet"
        assert sheet.counts()[0] == 1
        assert close(sheet.area(), f.area(), 1e-6)
        assert sheet.faces()[0].surface_type().kind == f.surface_type().kind
    top = next(f for f in b.faces() if f.surface_type().kind == "plane" and f.center()[2] > 1)
    n = top.to_sheet().faces()[0]
    (u0, u1), (v0, v1) = n.uv_bounds()
    assert close3(n.normal_at((u0 + u1) / 2, (v0 + v1) / 2), (0, 0, 1))


# --- blends and shell -------------------------------------------------------------------


def test_fillet_and_chamfer():
    b = sc.make_box(10, 10, 10)
    edge = b.edges()[0]
    r = 2.0
    rounded = sc.fillet(b, [edge], r)
    assert close(rounded.volume(), 1000 - (r * r - math.pi * r * r / 4) * 10, 1e-6)
    kinds = {f.surface_type().kind for f in rounded.faces()}
    assert "cylinder" in kinds
    cham = sc.chamfer(b, [edge], 1.0)
    assert close(cham.volume(), 1000 - 0.5 * 10, 1e-6)
    # every edge
    all_round = sc.fillet(b, list(b.edges()), 1.0)
    assert all_round.check().valid
    assert all_round.volume() < 1000


def test_fillet_too_large_carries_fit():
    b = sc.make_box(10, 10, 10)
    with pytest.raises(sc.KernelRefusalError) as info:
        sc.fillet(b, list(b.edges()), 6.0)
    e = info.value
    assert e.operation == "fillet"
    assert e.remedy == "resize"
    assert e.kind in ("TooLarge", "NoRoom", "RoomRunsOut", "RoundsCross")
    if e.fit is not None:
        assert e.fit["bound"] == "at_most"
        assert 0 < e.fit["size"] < 6.0
        # the size the kernel names builds
        assert sc.fillet(b, list(b.edges()), e.fit["size"] * 0.99).volume() < 1000


def test_fillet_needs_own_edges():
    a, b = sc.make_box(1, 1, 1), sc.make_box(1, 1, 1)
    with pytest.raises(ValueError):
        sc.fillet(a, [b.edges()[0]], 0.1)


def test_shell():
    b = sc.make_box(10, 10, 10)
    top = next(f for f in b.faces() if close3(f.center(), (5, 5, 10)))
    hollow = sc.shell(b, [top], -1.0)
    assert close(hollow.volume(), 1000 - 8 * 8 * 9, 1e-6)
    with pytest.raises(sc.KernelError) as info:
        sc.shell(b, [top], -6.0)
    assert info.value.kind is not None


# --- values, determinism, threads -------------------------------------------------------


def test_inputs_never_change():
    a = sc.make_box(10, 10, 10)
    tool = sc.make_cylinder(2, 10, placement=translation(5, 5, 0))
    before_a, before_t = a.to_record_json(), tool.to_record_json()
    sc.cut(a, tool)
    sc.fuse(a, tool)
    sc.intersect(a, tool)
    sc.fillet(a, [a.edges()[0]], 1)
    sc.chamfer(a, [a.edges()[1]], 1)
    top = a.faces()[0]
    sc.shell(a, [top], -1)
    top.to_sheet()
    assert a.to_record_json() == before_a and tool.to_record_json() == before_t
    assert close(a.volume(), 1000)


def _model() -> bytes:
    plate = sc.make_box(20, 20, 5)
    holes = [sc.make_cylinder(2, 5, placement=translation(5 + 10 * i, 5 + 10 * j, 0)) for i in range(2) for j in range(2)]
    r = sc.cut(plate, *holes)
    r = sc.fillet(r, [e for e in r.edges() if e.curve_type().kind == "line" and close(e.length(), 5)], 1)
    return r.to_smb()


def test_determinism():
    assert _model() == _model()


def test_threads_run_side_by_side():
    results: list[float] = []

    def work():
        b = sc.cut(sc.make_box(10, 10, 10), sc.make_sphere(3, placement=translation(5, 5, 5)))
        results.append(b.volume())

    threads = [threading.Thread(target=work) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(results) == 4
    assert all(close(v, 1000 - 4 / 3 * math.pi * 27, 1e-6) for v in results)
