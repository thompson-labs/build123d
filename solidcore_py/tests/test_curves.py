# SPDX-License-Identifier: Apache-2.0
"""Free curves: constructors, edits and queries, checked against closed forms."""

import math

import pytest

import solidcore_py as sc

C = sc.Curve


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def near(p, q, tol=1e-9):
    return all(abs(a - b) <= tol for a, b in zip(p, q))


# ---- constructors ---------------------------------------------------------------------------


def test_arcs():
    quarter = C.arc_about((0, 0, 0), (0, 0, 1), (2, 0, 0), (0, 5, 0))
    assert close(quarter.length(), math.pi)
    assert near(quarter.start_point, (2, 0, 0)) and near(quarter.end_point, (0, 2, 0))
    assert quarter.curve_type().kind == "circle" and close(quarter.curve_type().radius, 2)
    full = C.circle_through((1, 0, 0), (0, 1, 0), (-1, 0, 0))
    assert close(full.length(), 2 * math.pi) and full.is_closed()
    half = C.arc_through((1, 0, 0), (0, 1, 0), (-1, 0, 0))
    assert close(half.length(), math.pi) and near(half.end_point, (-1, 0, 0))
    with pytest.raises(sc.KernelArgumentError):
        C.arc_through((0, 0, 0), (1, 0, 0), (2, 0, 0))


def test_tangent_arc():
    arc = C.tangent_arc((0, 0, 0), (1, 0, 0), (2, 2, 0))
    assert near(arc.start_point, (0, 0, 0)) and near(arc.end_point, (2, 2, 0))
    assert near(arc.tangent_at(arc.interval[0]), (1, 0, 0))
    t = arc.curve_type()
    assert t.kind == "circle" and close(t.radius, 2) and near(t.origin, (0, 2, 0))
    assert close(arc.length(), math.pi)
    # in 3D, turning the other way
    tilted = C.tangent_arc((0, 0, 0), (0, 1, 0), (0, -1, 1))
    assert near(tilted.tangent_at(tilted.interval[0]), (0, 1, 0)) and near(tilted.end_point, (0, -1, 1))
    # the chord is 135 degrees off the tangent: 270 degrees of a unit circle
    assert close(tilted.length(), 3 * math.pi / 2)
    with pytest.raises(sc.KernelRefusalError):
        C.tangent_arc((0, 0, 0), (1, 0, 0), (2, 0, 0))


def test_ellipse():
    e = C.ellipse((1, 2, 3), (1, 0, 0), (0, 1, 0), 3, 1)
    assert e.interval == (0, 2 * math.pi)
    assert near(e.point_at(0), (4, 2, 3)) and near(e.point_at(math.pi / 2), (1, 3, 3))
    # Ramanujan's second approximation is good to 1e-10 at this ratio
    a, b = 3, 1
    h = ((a - b) / (a + b)) ** 2
    ramanujan = math.pi * (a + b) * (1 + 3 * h / (10 + math.sqrt(4 - 3 * h)))
    assert close(e.length(), ramanujan, 1e-6)
    assert e.curve_type().kind == "ellipse"
    with pytest.raises(sc.KernelError):
        C.ellipse((0, 0, 0), (1, 0, 0), (1, 1, 0), 3, 1)  # axes not square


def test_bspline_bezier_polyline():
    line = C.bspline([(0, 0, 0), (3, 4, 0)], [0, 0, 1, 1])
    assert close(line.length(), 5)
    # a quarter circle as a rational quadratic Bezier
    w = math.sqrt(0.5)
    quarter = C.bezier([(1, 0, 0), (1, 1, 0), (0, 1, 0)], [1, w, 1])
    assert close(quarter.length(), math.pi / 2)
    assert near(quarter.point_at(0.5), (w, w, 0))
    cubic = C.bezier([(0, 0, 0), (1, 2, 0), (3, 2, 0), (4, 0, 0)])
    assert near(cubic.point_at(0.5), (2, 1.5, 0))
    poly = C.polyline([(0, 0, 0), (1, 0, 0), (1, 2, 0)])
    assert poly.interval == (0, 2) and close(poly.length(), 3)
    with pytest.raises(sc.KernelArgumentError):
        C.bspline([(0, 0, 0), (1, 0, 0)], [0, 0, 1])  # too few knots
    with pytest.raises(sc.KernelArgumentError):
        C.bezier([(0, 0, 0), (1, 0, 0)], [1, -1])


def test_interpolate_and_approximate():
    pts = [(0, 0, 0), (1, 2, 0), (2, -1, 0), (3, 1, 0), (4, 0, 0)]
    s, bound = C.interpolate(pts)
    assert bound < 1e-9
    for p in pts:
        assert s.closest_point(p)[2] < 1e-9
    t, _ = C.interpolate(pts, start_tangent=(0, 1, 0), end_tangent=(0, -1, 0))
    d = t.tangent_at(t.interval[0])
    assert near(d, (0, 1, 0), 1e-9)
    fine = [(x / 20, math.sin(x / 20), 0) for x in range(41)]
    a, b = C.approximate(fine, 1e-4)
    assert b <= 1e-4
    assert all(a.closest_point(p)[2] < 1e-3 for p in fine)


def test_helix():
    h = C.helix(10, 2, 3)
    assert h.start_point == pytest.approx((2, 0, 0), abs=1e-6)
    assert h.end_point == pytest.approx((2, 0, 10), abs=1e-6)
    assert close(h.length(), math.hypot(2 * math.pi * 2 * 3, 10), 1e-6)
    left = C.helix(10, 2, 0.25, right_handed=False)
    assert left.end_point == pytest.approx((0, -2, 10), abs=1e-6)
    tapered = C.helix(10, 2, 1, end_radius=4, tolerance=1e-5)
    assert tapered.end_point == pytest.approx((4, 0, 10), abs=1e-6)
    moved = C.helix(10, 2, 1, placement=[[1, 0, 0, 5], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    assert moved.start_point == pytest.approx((7, 0, 0), abs=1e-6)


def test_conics():
    p = C.parabola((0, 0, 0), (1, 0, 0), (0, 1, 0), 0.5, -2, 2)
    # center + f t^2 x + 2 f t y
    assert near(p.start_point, (2, -2, 0)) and near(p.end_point, (2, 2, 0))
    # y^2 = 4 f x: the arc length from (2, -2) to (2, 2) of x = y^2 / 2
    exact = 2 * (math.sqrt(5) + math.asinh(2) / 2)
    assert close(p.length(), exact, 1e-9)
    h = C.hyperbola((0, 0, 0), (1, 0, 0), (0, 1, 0), 2, 1, -1, 1)
    assert near(h.start_point, (2 * math.cosh(1), -math.sinh(1), 0))
    mid = h.closest_point((2, 0, 0))
    assert mid[2] < 1e-9


# ---- edits ----------------------------------------------------------------------------------


def test_trim_split_reverse():
    c = C.ellipse((0, 0, 0), (1, 0, 0), (0, 1, 0), 3, 1)
    q = c.trimmed(0, math.pi / 2)
    assert near(q.start_point, (3, 0, 0)) and near(q.end_point, (0, 1, 0))
    a, b = c.split_at(1.0)
    assert close(a.length() + b.length(), c.length())
    r = q.reversed()
    assert near(r.start_point, q.end_point) and near(r.end_point, q.start_point)
    assert close(r.length(), q.length())
    assert near(r.tangent_at(r.interval[0]), tuple(-x for x in q.tangent_at(q.interval[1])))
    line = C.line((0, 0, 0), (10, 0, 0)).trimmed(0.2, 0.7).reversed()
    assert near(line.start_point, (7, 0, 0)) and close(line.length(), 5)
    s, _ = C.interpolate([(0, 0, 0), (1, 1, 0), (2, 0, 0), (3, 1, 0)])
    sr = s.reversed()
    assert near(sr.point_at(sr.interval[0] + 0.3), s.point_at(s.interval[1] - 0.3))
    with pytest.raises(sc.KernelArgumentError):
        c.split_at(10.0)
    with pytest.raises(sc.KernelArgumentError):
        s.trimmed(0.5, 2.0)


def test_to_nurbs_keeps_the_points():
    for c in [
        C.ellipse((0, 0, 0), (1, 0, 0), (0, 1, 0), 3, 1).trimmed(0.3, 2.0),
        C.polyline([(0, 0, 0), (1, 0, 0), (1, 1, 0)]).trimmed(0.5, 1.5),
        C.interpolate([(0, 0, 0), (1, 2, 0), (2, -1, 0), (3, 1, 0)])[0].trimmed(0.25, 0.75),
        C.line((0, 0, 0), (4, 0, 0)).trimmed(0.25, 0.5),
    ]:
        n = c.to_nurbs()
        assert n.curve_type().stored in ("bspline", "rational_bspline")
        assert near(n.start_point, c.start_point) and near(n.end_point, c.end_point)
        assert close(n.length(), c.length(), 1e-9)
        assert n.deviation(c)[0] < 1e-9


def test_extend_and_join():
    line = C.line((0, 0, 0), (10, 0, 0))
    assert close(line.extended(5).length(), 15)
    assert close(line.extended(2, at="both").length(), 14)
    assert near(line.extended(5, at="start").start_point, (-5, 0, 0))
    arc = C.arc_about((0, 0, 0), (0, 0, 1), (1, 0, 0), (0, 1, 0))
    longer = arc.extended(1.0)
    assert close(longer.length(), math.pi / 2 + 1, 1e-9)
    joined = line.joined(C.line((10, 0, 0), (10, 5, 0)))
    assert close(joined.length(), 15)
    with pytest.raises(sc.KernelGapError):
        line.joined(C.line((20, 0, 0), (30, 0, 0)))


def test_offset_planar():
    arc = C.arc_about((0, 0, 0), (0, 0, 1), (2, 0, 0), (0, 2, 0))
    left, normal, deviation = arc.offset_planar(1.0, "left")
    right, _, _ = arc.offset_planar(1.0, "right")
    assert deviation <= 1e-6 and abs(abs(normal[2]) - 1) < 1e-12
    # the arc runs anticlockwise about +z: left of it, seen down +z, is towards the centre
    inner, outer = (left, right) if normal[2] > 0 else (right, left)
    assert close(sum(c.length() for c in outer), 3 * math.pi / 2, 1e-6)
    assert close(sum(c.length() for c in inner), math.pi / 2, 1e-6)
    with pytest.raises(sc.KernelGapError):
        C.line((0, 0, 0), (1, 0, 0)).offset_planar(1.0)  # a line spans no plane


# ---- queries --------------------------------------------------------------------------------


def test_bounding_box_plane_closed():
    c = C.circle((1, 1, 0), (0, 0, 1), (1, 0, 0), 2)
    lo, hi = c.bounding_box()
    assert near(lo, (-1, -1, 0)) and near(hi, (3, 3, 0))
    q = C.ellipse((0, 0, 0), (1, 0, 0), (0, 1, 0), 3, 1).trimmed(0, math.pi / 2)
    lo, hi = q.bounding_box()
    assert near(lo, (0, 0, 0)) and near(hi, (3, 1, 0))
    origin, normal = c.plane()
    assert abs(abs(normal[2]) - 1) < 1e-12
    assert C.line((0, 0, 0), (1, 1, 1)).plane() is None
    assert c.is_closed() and not q.is_closed()


def test_samples_at_fractions():
    c = C.circle((0, 0, 0), (0, 0, 1), (1, 0, 0), 1)
    length, samples = c.samples_at_fractions([0, 0.25, 0.5])
    assert close(length, 2 * math.pi)
    assert near(samples[1][0], (0, 1, 0)) and near(samples[1][1], (-1, 0, 0))
    assert near(samples[2][0], (-1, 0, 0))


def test_intersections():
    circle = C.circle((0, 0, 0), (0, 0, 1), (1, 0, 0), 2)
    line = C.line((-5, 1, 0), (5, 1, 0))
    hits = circle.intersections(line)
    xs = sorted(p[2][0] for p in hits)
    assert len(xs) == 2 and close(xs[1], math.sqrt(3)) and close(xs[0], -math.sqrt(3))
    for t_circle, t_line, p in hits:
        assert near(circle.point_at(t_circle), p) and near(line.point_at(t_line), p)
    # only what lies on both intervals
    upper_right = C.ellipse((0, 0, 0), (1, 0, 0), (0, 1, 0), 2, 2).trimmed(0, math.pi / 2)
    assert len(upper_right.intersections(line)) == 1
    short = line.trimmed(0.0, 0.4)
    assert [round(p[2][0], 9) for p in circle.intersections(short)] == [round(-math.sqrt(3), 9)]
    assert C.line((0, 0, 0), (1, 0, 0)).intersections(C.line((0, 1, 0), (1, 1, 0))) == []


def test_plane_intersections():
    c = C.circle((0, 0, 0), (0, 0, 1), (1, 0, 0), 2)
    in_plane, points, parts = c.plane_intersections((0, 0, 0), (1, 0, 0), (0, 0, 1))
    assert not in_plane and sorted(round(u, 9) for u, _ in points) == [-2, 2]
    in_plane, _, _ = c.plane_intersections((0, 0, 0), (1, 0, 0), (0, 1, 0))
    assert in_plane
    line = C.line((0, 0, -1), (0, 0, 1)).trimmed(0.0, 0.25)
    assert line.plane_intersections((0, 0, 0), (1, 0, 0), (0, 1, 0))[1] == []


def test_deviation():
    a = C.line((0, 0, 0), (1, 0, 0))
    b = C.line((0, 0.1, 0), (1, 0.1, 0))
    d, at, to, bound = a.deviation(b)
    assert close(d, 0.1) and bound is not None and bound >= d - 1e-15


def test_project_to_face():
    box = sc.make_box(10, 10, 10)
    top = next(f for f in box.faces() if abs(f.center()[2] - 10) < 1e-9)
    along = C.line((-2, 5, 20), (4, 5, 20)).project_to_face(box, top.index, (0, 0, -1))
    assert len(along) == 1 and close(along[0].length(), 4, 1e-6)
    ends = sorted([along[0].start_point, along[0].end_point])
    assert ends[0] == pytest.approx((0, 5, 10), abs=1e-6)
    assert ends[1] == pytest.approx((4, 5, 10), abs=1e-6)
    dropped = C.line((1, 1, 12), (4, 4, 12)).project_to_face(box, top.index)
    assert dropped[0].end_point == pytest.approx((4, 4, 10), abs=1e-6)
