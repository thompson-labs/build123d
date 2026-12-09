# SPDX-License-Identifier: Apache-2.0
"""Solids from profiles, solid modelling operations, blends, history and repair.

Volumes are checked against closed forms; histories by their counts on simple parts.
"""

from __future__ import annotations

import math

import pytest

import solidcore_py as sc

L = sc.Curve.line


def translation(x: float, y: float, z: float) -> list[list[float]]:
    return [[1, 0, 0, x], [0, 1, 0, y], [0, 0, 1, z], [0, 0, 0, 1]]


IDENTITY = translation(0, 0, 0)


def rect(w: float, h: float, z: float = 0.0, cx: float = 0.0, cy: float = 0.0) -> list[sc.Curve]:
    p = [
        (cx - w / 2, cy - h / 2, z),
        (cx + w / 2, cy - h / 2, z),
        (cx + w / 2, cy + h / 2, z),
        (cx - w / 2, cy + h / 2, z),
    ]
    return [L(p[i], p[(i + 1) % 4]) for i in range(4)]


def circle(r: float, z: float = 0.0) -> sc.Curve:
    return sc.Curve.circle((0, 0, z), (0, 0, 1), (1, 0, 0), r)


def close(a: float, b: float, rel: float = 1e-9) -> bool:
    return math.isclose(a, b, rel_tol=rel, abs_tol=1e-9)


# -- extrude ----------------------------------------------------------------------------------


def test_extrude_rectangle():
    b = sc.extrude(rect(4, 2), (0, 0, 1), 3)
    assert close(b.volume(), 24)
    assert b.check()


def test_extrude_with_hole():
    b = sc.extrude(rect(4, 4) + [circle(1)], (0, 0, 1), 2)
    assert close(b.volume(), 32 - 2 * math.pi)


def test_extrude_both_ways():
    b = sc.extrude(rect(4, 2), (0, 0, 1), 3, both=True)
    assert close(b.volume(), 48)
    lo, hi = b.bounding_box()
    assert close(lo[2], -3) and close(hi[2], 3)


def test_extrude_tapered_frustum():
    # a square drafted inward: a frustum of a pyramid
    a, h = 4.0, 1.0
    taper = math.radians(10)
    top = a - 2 * h * math.tan(taper)
    b = sc.extrude(rect(a, a), (0, 0, 1), h, taper=taper)
    assert close(b.volume(), h / 3 * (a * a + top * top + a * top), 1e-9)
    assert b.check()
    both = sc.extrude(rect(a, a), (0, 0, 1), h, taper=taper, both=True)
    assert close(both.volume(), 2 * b.volume(), 1e-9)


def test_extrude_walls_only():
    sheet = sc.extrude(rect(4, 2), (0, 0, 1), 3, cap=False)
    assert sheet.kind == "sheet"
    assert close(sheet.area(), 2 * (4 + 2) * 3)


def test_extrude_refuses_a_negative_distance():
    with pytest.raises(sc.KernelArgumentError):
        sc.extrude(rect(2, 2), (0, 0, 1), -1)


# -- revolve ----------------------------------------------------------------------------------


def profile_xz(x0: float, x1: float, z0: float, z1: float) -> list[sc.Curve]:
    p = [(x0, 0, z0), (x1, 0, z0), (x1, 0, z1), (x0, 0, z1)]
    return [L(p[i], p[(i + 1) % 4]) for i in range(4)]


def test_revolve_rectangle_is_annulus():
    b = sc.revolve(profile_xz(1, 2, 0, 3), (0, 0, 0), (0, 0, 1))
    assert close(b.volume(), math.pi * (4 - 1) * 3)


def test_revolve_rectangle_on_axis_is_cylinder():
    b = sc.revolve(profile_xz(0, 2, 0, 3), (0, 0, 0), (0, 0, 1))
    assert close(b.volume(), math.pi * 4 * 3)


def test_revolve_partial():
    b = sc.revolve(profile_xz(1, 2, 0, 3), (0, 0, 0), (0, 0, 1), math.pi / 2)
    assert close(b.volume(), math.pi * 3 * 3 / 4)
    assert b.check()


# -- loft -------------------------------------------------------------------------------------


def frustum(a: float, b: float, h: float) -> float:
    return h / 3 * (a * a + b * b + a * b)


def test_loft_two_squares_is_frustum():
    for ruled in (True, False):
        b = sc.loft([rect(2, 2, 0), rect(1, 1, 2)], ruled=ruled)
        assert close(b.volume(), frustum(2, 1, 2))


def test_loft_two_circles_is_cone_frustum():
    b = sc.loft([[circle(2, 0)], [circle(1, 2)]])
    assert close(b.volume(), math.pi * 2 / 3 * (4 + 1 + 2))


def test_loft_ruled_through_three():
    b = sc.loft([rect(2, 2, 0), rect(1, 1, 2), rect(2, 2, 4)], ruled=True)
    assert close(b.volume(), 2 * frustum(2, 1, 2))
    smooth = sc.loft([rect(2, 2, 0), rect(1, 1, 2), rect(2, 2, 4)])
    assert smooth.volume() < b.volume()


def test_loft_end_conditions():
    free = sc.loft([rect(2, 2, 0), rect(1, 1, 2)]).volume()
    square = sc.loft([rect(2, 2, 0), rect(1, 1, 2)], start=("square", 1.0, 1))
    assert square.check() and square.volume() > free
    leave = sc.loft([rect(2, 2, 0), rect(1, 1, 2), rect(2, 2, 4)], start=("leave", 0.2, 1.0))
    assert leave.check()
    with pytest.raises(ValueError):
        sc.loft([rect(2, 2, 0), rect(1, 1, 2)], start=("sideways", 1.0))


def test_loft_to_point_is_pyramid():
    b = sc.loft_to_point(rect(2, 2, 0), (0, 0, 3))
    assert close(b.volume(), 4.0)
    through = sc.loft_to_point(
        rect(2, 2, 0), (0, 0, 3), stations=[rect(1.5, 1.5, 1)], params=[0, 1 / 3, 1]
    )
    assert through.check()


def test_loft_rails_prism():
    b = sc.loft_rails(
        [((0, 0, 0), (0, 0, 1), rect(2, 2, 0)), ((0, 0, 4), (0, 0, 1), rect(2, 2, 4))],
        [[L((1, 1, 0), (1, 1, 4))]],
    )
    assert close(b.volume(), 16, 1e-6)


# -- sweep ------------------------------------------------------------------------------------


def test_sweep_circle_along_line_is_cylinder():
    path = [L((0, 0, 0), (0, 0, 5))]
    for frame in (None, "follow", "translate", (1, 0, 0)):
        b = sc.sweep([circle(1)], path, frame=frame)
        assert close(b.volume(), math.pi * 5)


def test_sweep_along_arc_is_torus_part():
    # a circle of radius 0.5 swept half way round a circle of radius 5
    path = sc.Curve.circle((0, 5, 0), (0, 0, 1), (0, -1, 0), 5.0)
    b = sc.sweep([sc.Curve.circle((0, 0, 0), (1, 0, 0), (0, 1, 0), 0.5)], [path])
    assert close(b.volume(), math.pi * 0.25 * 2 * math.pi * 5, 1e-6)


def test_sweep_controlled_laws_and_history():
    path = [L((0, 0, 0), (0, 0, 5))]
    body, history = sc.sweep_controlled(rect(2, 1), (0, 0, 1), path, history=True)
    assert close(body.volume(), 10)
    relations = sorted(o[1] for origins in history.face_origins for o in origins)
    assert relations == ["end_cap", "start_cap"] + ["swept_from"] * 4
    walls = sorted(o[2] for origins in history.face_origins for o in origins if o[1] == "swept_from")
    assert walls == [0, 1, 2, 3]
    scaled = sc.sweep_controlled(rect(2, 2), (0, 0, 1), path, end_scale=0.5)
    assert close(scaled.volume(), frustum(2, 1, 5), 1e-9)
    twisted = sc.sweep_controlled(rect(2, 1), (0, 0, 1), path, twist=math.pi / 2)
    assert twisted.check()


def test_sweep_controlled_helix():
    turns, radius, rise = 2, 5.0, 1.0
    b = sc.sweep_controlled(
        [sc.Curve.circle((radius, 0, 0), (0, 1, 0), (1, 0, 0), 0.5)],
        (0, 1, 0),
        [("helix", (0, 0, 0), (0, 0, 1), (radius, 0, 0), turns * 2 * math.pi, rise / (2 * math.pi))],
    )
    length = turns * math.hypot(2 * math.pi * radius, rise)
    assert close(b.volume(), math.pi * 0.25 * length, 1e-3)


def test_sweep_stations_scale():
    half = [[0.5, 0, 0, 0], [0, 0.5, 0, 0], [0, 0, 1, 3], [0, 0, 0, 1]]
    b = sc.sweep_stations(rect(2, 2), [IDENTITY, half])
    assert close(b.volume(), frustum(2, 1, 3), 1e-9)


def test_screw_sweep_thread():
    tri = [L((5, 0, 0), (5.5, 0, 0.25)), L((5.5, 0, 0.25), (5, 0, 0.5)), L((5, 0, 0.5), (5, 0, 0))]
    b = sc.screw_sweep(tri, (0, 0, 0), (0, 0, 1), 1.0, 2.0)
    # Pappus: section area times the path of its centroid (a helix: the pitch is small)
    area, rc = 0.5 * 0.5 * 0.5, 5 + 0.5 / 3
    assert close(b.volume(), area * 2 * math.pi * rc * 2, 1e-3)


# -- thicken, offset, draft -------------------------------------------------------------------


def test_thicken_sheet_with_history():
    sheet = sc.planar_face(rect(4, 2))
    body, history = sc.thicken(sheet, 1.0, history=True)
    assert close(body.volume(), 8)
    relations = sorted(o[1] for origins in history.face_origins for o in origins)
    assert relations == ["along_edge"] * 4 + ["face", "offset_of"]


def test_offset_solid():
    box = sc.make_box(10, 10, 10)
    sharp = sc.offset_solid(box, 1.0, round=False)
    assert close(sharp.volume(), 12**3)
    # Steiner: V + A r + M r^2 + 4/3 pi r^3, M = pi/4 * sum of edge lengths for a box
    rounded = sc.offset_solid(box, 1.0)
    assert close(rounded.volume(), 1000 + 600 + math.pi * 30 + 4 / 3 * math.pi, 1e-6)


def test_offset_faces_and_draft():
    box = sc.make_box(10, 10, 10)
    top = max(box.faces(), key=lambda f: f.center()[2])
    assert close(sc.offset_faces(box, [top], 2.0).volume(), 1200)
    sides = [f for f in box.faces() if abs(f.normal_at_point(f.center())[2]) < 0.5]
    drafted = sc.draft(box, sides, (0, 0, 0), (0, 0, 1), (0, 0, 1), math.radians(5))
    t = 10 * math.tan(math.radians(5))
    assert close(drafted.volume(), frustum(10, 10 - 2 * t, 10), 1e-9)


def test_offset_solid_shrinks_and_leaves_the_input():
    b = sc.make_box(2, 3, 4)
    grown = sc.offset_solid(b, 0.5, round=False)
    assert close(grown.volume(), 3 * 4 * 5)
    assert len(grown.faces()) == 6
    assert close(sc.offset_solid(b, -0.5, round=False).volume(), 1 * 2 * 3)
    r = 0.5
    expected = 24 + r * 52 + math.pi * r * r / 4 * 36 + 4 / 3 * math.pi * r**3
    assert close(sc.offset_solid(b, r).volume(), expected, 1e-5)
    top = max(b.faces(), key=lambda f: f.center()[2])
    assert close(sc.offset_faces(b, [top], 1.0).volume(), 30)
    assert close(b.volume(), 24)  # the input is left as it was


def test_thicken_a_face_of_a_body():
    b = sc.make_box(2, 2, 1)
    top = max(b.faces(), key=lambda f: f.center()[2])
    solid = sc.thicken(top.to_sheet(), 1.0)
    assert solid.kind == "solid"
    assert close(solid.volume(), 4)
    low, high = solid.bounding_box()
    assert close(low[2], 1) and close(high[2], 2)


def test_draft_refuses_a_face_square_to_the_pull():
    b = sc.make_box(10, 10, 10)
    bottom = min(b.faces(), key=lambda f: f.center()[2])
    with pytest.raises(sc.KernelError):
        sc.draft(b, [bottom], (0, 0, 0), (0, 0, 1), (0, 0, 1), 0.1)


def test_hollow_and_refusal():
    box = sc.make_box(10, 10, 10)
    top = max(box.faces(), key=lambda f: f.center()[2])
    body, history = sc.hollow(box, [top], -1.0, history=True)
    assert close(body.volume(), 1000 - 8 * 8 * 9)
    # the opened face is left as the rim between the walls; the inner walls are offsets
    (rim,) = history.faces_from_face(0, top.index)
    assert history.face_changes[rim] == "modified"
    assert [o[0][1] for o in history.face_origins].count("offset_of") == 5
    with pytest.raises(sc.KernelRefusalError):
        sc.hollow(sc.make_box(2, 2, 2), [], -1.5)


# -- split, section, imprint ------------------------------------------------------------------


def test_split_by_plane():
    box = sc.make_box(10, 10, 10)
    below, above = sc.split(box, (0, 0, 3), (1, 0, 0), (0, 1, 0))
    assert close(below.volume(), 300) and close(above.volume(), 700)
    (b, hb), (a, ha) = sc.split(box, (0, 0, 3), (1, 0, 0), (0, 1, 0), history=True)
    assert hb.face_changes.count("generated") == 1 and ha.face_changes.count("generated") == 1


def test_split_by_sheet():
    box = sc.make_box(10, 10, 10)
    sheet = sc.planar_face(rect(20, 20, 4, 5, 5))
    below, above = sc.split_by_sheet(box, sheet)
    assert sorted([below.volume(), above.volume()]) == pytest.approx([400, 600])


def test_section():
    box = sc.make_box(10, 10, 10)
    face = sc.section(box, (0, 0, 5), (1, 0, 0), (0, 1, 0))
    assert face.kind == "sheet" and close(face.area(), 100)
    disc = sc.section(sc.make_sphere(2), (0, 0, 0), (1, 0, 0), (0, 1, 0))
    assert close(disc.area(), 4 * math.pi)
    assert sc.section(box, (0, 0, 50), (1, 0, 0), (0, 1, 0)) is None
    lengths = sorted(c.length() for c in sc.section_curves(box, (0, 0, 5), (0, 0, 1)))
    assert lengths == pytest.approx([10, 10, 10, 10])
    ring = sum(c.length() for c in sc.section_curves(sc.make_sphere(2), (0, 0, 0), (0, 0, 1)))
    assert close(ring, 4 * math.pi, 1e-9)


def test_imprint():
    box = sc.make_box(10, 10, 10)
    body, changed = sc.imprint(box, sc.make_box(2, 2, 2, placement=translation(4, 4, 9)))
    assert changed and body.counts()[0] == 7
    assert close(body.volume(), 1000)


# -- booleans and history ---------------------------------------------------------------------


def test_boolean_cut_history():
    box = sc.make_box(10, 10, 10)
    cyl = sc.make_cylinder(2, 20, placement=translation(5, 5, -5))
    body, history = sc.boolean("cut", box, [cyl], history=True)
    assert close(body.volume(), 1000 - math.pi * 4 * 10)
    # the four side faces are untouched; top and bottom are holed; the wall is the cylinder's
    assert sorted(history.face_changes) == ["kept"] * 4 + ["modified"] * 3
    assert history.deleted_faces(1) == [1, 2]  # the cylinder's caps
    assert history.deleted_faces(0) == []
    wall = [i for i, o in enumerate(history.face_origins) if o and o[0][0] == 1]
    assert len(wall) == 1 and wall[0] in history.new_faces()


def test_boolean_fuse_merges_coplanar_faces():
    box = sc.make_box(10, 10, 10)
    body, history = sc.boolean("fuse", box, [sc.make_box(10, 10, 10, placement=translation(5, 0, 0))], history=True)
    assert close(body.volume(), 1500)
    assert history.face_changes.count("merged") == 4
    assert len(history.deleted_faces(0)) == 1 and len(history.deleted_faces(1)) == 1


def test_boolean_several_tools_and_empty():
    box = sc.make_box(10, 10, 10)
    tools = [sc.make_box(1, 1, 20, placement=translation(2 * i + 1, 1, -5)) for i in range(4)]
    assert close(sc.boolean("cut", box, tools).volume(), 1000 - 4 * 10)
    assert sc.boolean("intersect", box, [sc.make_box(1, 1, 1, placement=translation(20, 0, 0))]) is None
    proved = sc.boolean("fuse", box, tools, proved=True)
    assert proved.check()


# -- blends -----------------------------------------------------------------------------------


def test_fillet_history_counts():
    box = sc.make_box(10, 10, 10)
    body, history = sc.blend(box, [box.edges()[0]], 1.0, history=True)
    assert body.counts() == (7, 15, 10)
    changes = history.face_changes
    assert changes.count("generated") == 1  # the round
    assert changes.count("modified") == 4  # two faces cut back, two whose edges were trimmed
    assert changes.count("kept") == 2
    assert history.deleted_edges(0) == [0]
    assert len(history.generated_edges()) == 4
    with pytest.raises(sc.KernelGapError):
        history.vertex_changes()


def test_blend_sizes_kinds_and_corners():
    box = sc.make_box(10, 10, 10)
    e0, e1 = box.edges()[:2]
    two = sc.blend(box, [e0, e1], [1.0, 2.0])
    assert two.check()
    facet = sc.blend(box, box.edges(), 1.0, kind="chamfer", chamfer_corner="facet")
    assert facet.check() and facet.counts()[0] == 6 + 12 + 8  # a triangular facet per corner
    setback = sc.blend(box, box.edges(), 1.0, setbacks=[(box.vertices()[0], 2.0)])
    assert setback.check()


def test_blend_refusal_carries_fit():
    box = sc.make_box(10, 10, 10)
    with pytest.raises(sc.KernelRefusalError) as info:
        sc.blend(box, box.edges(), 6.0)
    assert info.value.fit["measure"] == "radius"
    assert info.value.fit["size"] < 5


def test_largest_blend():
    box = sc.make_box(10, 10, 10)
    size, body = sc.largest_blend(box, box.edges(), 6.0)
    assert 4.9 < size < 5.0 and body.check()


def test_chamfer_two_distances_and_angle():
    box = sc.make_box(10, 10, 10)
    e = box.edges()[0]
    f = e.faces()[0]
    assert close(sc.chamfer_sides(box, [e], [f], 1.0, distance2=2.0).volume(), 1000 - 0.5 * 1 * 2 * 10)
    d2 = 1.0 * math.tan(math.radians(30))
    angled = sc.chamfer_sides(box, [e], [f], 1.0, angle=math.radians(30))
    assert close(angled.volume(), 1000 - 0.5 * 1 * d2 * 10, 1e-9)
    with pytest.raises(ValueError):
        sc.chamfer_sides(box, [e], [f], 1.0, distance2=1.0, angle=0.5)


def test_fillet_variable_linear():
    box = sc.make_box(10, 10, 10)
    e = box.edges()[0]
    body = sc.fillet_variable(box, e, e.vertices()[0].point, [1.0, 2.0])
    assert body.check()
    lo = 1000 - (1 - math.pi / 4) * 4 * 10
    hi = 1000 - (1 - math.pi / 4) * 1 * 10
    assert lo < body.volume() < hi


def test_blend_needs_own_edges():
    box = sc.make_box(10, 10, 10)
    other = sc.make_box(10, 10, 10)
    with pytest.raises(ValueError):
        sc.blend(box, [other.edges()[0]], 1.0)


# -- transforms -------------------------------------------------------------------------------


def test_mirror_and_scale():
    box = sc.make_box(10, 10, 10)
    m = sc.mirror(box, (0, 0, 0), (1, 0, 0))
    assert close(m.volume(), 1000) and m.check()
    lo, hi = m.bounding_box()
    assert close(lo[0], -10) and close(hi[0], 0)
    s = sc.scale(sc.make_sphere(1), (1, 2, 3))
    assert close(s.volume(), 4 / 3 * math.pi * 6) and s.check()
    assert close(sc.scale(box, 2.0).volume(), 8000)
    t = sc.transformed(box, [[2, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    assert t.placement is None and close(t.volume(), 2000)


# -- repair and contact -----------------------------------------------------------------------


def test_sew_faces_into_solid():
    cube = sc.make_box(1, 1, 1)
    body, closed, open_edges = sc.sew([f.to_sheet() for f in cube.faces()])
    assert closed and body.kind == "solid" and open_edges == []
    assert close(body.volume(), 1)


def test_merge_faces_and_heal():
    box = sc.make_box(10, 10, 10)
    joined = sc.fuse(box, sc.make_box(10, 10, 10, placement=translation(10, 0, 0)))
    assert sc.merge_faces(joined).counts()[0] == 6
    healed, report = sc.heal_body(box)
    assert report["kept"] is False and close(healed.volume(), 1000)


def test_distance_and_contact():
    box = sc.make_box(10, 10, 10)
    far = sc.make_box(1, 1, 1, placement=translation(12, 0, 0))
    lower, upper, witness = sc.boundary_distance(box, far)
    assert lower <= 2 <= upper and upper - 2 < 1e-6
    assert not sc.meets(box, far)
    assert sc.meets(box, sc.make_box(1, 1, 1, placement=translation(9.5, 0, 0)))
