# SPDX-License-Identifier: Apache-2.0
"""Wires (ordered chains of free curves) and the faces they bound, checked against closed forms."""

import math

import pytest

import solidcore_py as sc

C = sc.Curve
W = sc.Wire


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def near(p, q, tol=1e-9):
    return all(abs(a - b) <= tol for a, b in zip(p, q))


def square(side=10.0, z=0.0):
    s = side
    return W.polygon([(0, 0, z), (s, 0, z), (s, s, z), (0, s, z)])


# ---- chains ---------------------------------------------------------------------------------


def test_polygon_and_queries():
    sq = square()
    assert sq.is_closed and len(sq) == 4 and close(sq.length(), 40)
    assert sq.vertices() == [(0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0)]
    assert near(sq.position_at(0.5), (10, 10, 0))
    assert near(sq.tangent_at(0.3), (0, 1, 0))
    point, tangent, index, t = sq.point_at_length(15)
    assert near(point, (10, 5, 0)) and index == 1 and close(t, 0.5)
    nearest, index, t, d = sq.closest_point((5, -3, 0))
    assert near(nearest, (5, 0, 0)) and index == 0 and close(d, 3)
    assert sq.bounding_box() == ((0, 0, 0), (10, 10, 0))
    origin, normal = sq.plane()
    assert abs(abs(normal[2]) - 1) < 1e-12
    open_ = W.polygon([(0, 0, 0), (1, 0, 0), (1, 1, 0)], close=False)
    assert not open_.is_closed and open_.vertices()[-1] == (1, 1, 0)


def test_ordering_and_orientation():
    pieces = [
        C.line((10, 0, 0), (10, 10, 0)),
        C.line((0, 0, 0), (10, 0, 0)),
        C.line((0, 10, 0), (10, 10, 0)),
        C.line((0, 10, 0), (0, 0, 0)),
    ]
    with pytest.raises(sc.KernelRefusalError):
        W(pieces)  # in the order given, the second does not meet the first
    w = W(pieces, sequence=True)
    assert w.is_closed and close(w.length(), 40)
    for a, b in zip(w.curves, w.curves[1:] + w.curves[:1]):
        assert near(a.end_point, b.start_point)
    # in order, each turned to run on
    w = W([C.line((1, 0, 0), (0, 0, 0)), C.line((1, 0, 0), (1, 1, 0)), C.line((2, 1, 0), (1, 1, 0))])
    assert w.start_point == (0, 0, 0) and w.end_point == (2, 1, 0)
    chains = W.chains(pieces + [C.line((20, 0, 0), (30, 0, 0))])
    assert sorted(len(c) for c in chains) == [1, 4]
    # a gap within the tolerance is a joint
    assert W([C.line((0, 0, 0), (1, 0, 0)), C.line((1, 1e-4, 0), (1, 1, 0))], tolerance=1e-3)
    r = square().reversed()
    assert r.vertices() == [(0, 0, 0), (0, 10, 0), (10, 10, 0), (10, 0, 0)]
    one = W([C.circle((0, 0, 0), (0, 0, 1), (1, 0, 0), 1)])
    assert one.is_closed


def test_to_curve_and_intersections():
    w = W.polygon([(0, 0, 0), (3, 0, 0), (3, 4, 0)], close=False)
    c = w.to_curve()
    assert close(c.length(), 7) and near(c.end_point, (3, 4, 0))
    hits = square().intersections(C.line((-1, 5, 0), (11, 5, 0)))
    assert sorted((i, round(p[0], 9)) for i, _, _, p in hits) == [(1, 10), (3, 0)]


# ---- offsets, fillets, chamfers -------------------------------------------------------------


@pytest.mark.parametrize(
    "corner, outer_length",
    [("arc", 48 - 8 + 2 * math.pi), ("intersection", 48), ("chamfer", None)],
)
def test_offset_2d(corner, outer_length):
    sq = square()
    (inner,) = sq.offset_2d(1.0, "inside", corner)
    assert inner.is_closed and close(inner.length(), 32)
    (outer,) = sq.offset_2d(1.0, "outside", corner)
    assert outer.is_closed
    if outer_length is not None:
        assert close(outer.length(), outer_length, 1e-9)
    else:
        assert 40 + 4 * math.sqrt(2) < outer.length() < 48
    # outside and inside do not depend on the wire's direction
    (again,) = sq.reversed().offset_2d(1.0, "outside", corner)
    assert close(again.length(), outer.length(), 1e-9)


def test_offset_2d_open_chain_with_a_normal():
    line = W([C.line((0, 0, 0), (10, 0, 0))])
    (left,) = line.offset_2d(2.0, "left", normal=(0, 0, 1))
    assert near(left.start_point, (0, 2, 0)) and near(left.end_point, (10, 2, 0))
    with pytest.raises(sc.KernelGapError):
        line.offset_2d(2.0)  # a line spans no plane: the normal is needed
    both = line.offset_2d(2.0, "both", normal=(0, 0, 1))
    assert sorted(round(w.start_point[1], 9) for w in both) == [-2, 2]


def test_fillet_2d():
    sq = square()
    f = sq.fillet_2d(1.0, [0, 1, 2, 3])
    assert f.is_closed and len(f) == 8
    assert close(f.length(), 40 - 8 + 2 * math.pi, 1e-9)
    kinds = [c.curve_type().kind for c in f.curves]
    assert kinds == ["line", "circle"] * 4
    assert all(close(c.curve_type().radius, 1) for c in f.curves if c.curve_type().kind == "circle")
    assert close(sc.make_face(f).area(), 100 - (4 - math.pi), 1e-9)
    # an open zigzag turns both ways
    z = W.polygon([(0, 0, 0), (10, 0, 0), (10, 10, 0), (20, 10, 0)], close=False)
    zf = z.fillet_2d(2.0, [1, 2])
    assert close(zf.length(), 30 - 8 + 2 * math.pi, 1e-9)
    for a, b in zip(zf.curves, zf.curves[1:]):
        assert near(a.end_point, b.start_point, 1e-9)
        assert near(a.tangent_at(a.interval[1]), b.tangent_at(b.interval[0]), 1e-7)
    with pytest.raises(sc.KernelRefusalError):
        z.fillet_2d(20.0, [1])
    # a line into an arc it is tangent to has no corner to round
    smooth = W([C.line((-10, 0, 0), (0, 0, 0)), C.arc_about((0, 5, 0), (0, 0, 1), (0, 0, 0), (5, 5, 0))])
    with pytest.raises(sc.KernelRefusalError):
        smooth.fillet_2d(1.0, [1], normal=(0, 0, 1))
    # a line meeting an arc at a corner
    corner = W([C.line((-10, 5, 0), (0, 0, 0)), C.arc_about((5, 0, 0), (0, 0, 1), (0, 0, 0), (5, 5, 0))])
    cf = corner.fillet_2d(1.0, [1], normal=(0, 0, 1))
    radii = [c.curve_type().radius for c in cf.curves]
    assert radii[0] is None and close(radii[1], 1, 1e-9) and close(radii[2], 5, 1e-9)
    for a, b in zip(cf.curves, cf.curves[1:]):
        assert near(a.end_point, b.start_point, 1e-9)
        assert near(a.tangent_at(a.interval[1]), b.tangent_at(b.interval[0]), 1e-7)


def test_chamfer_2d():
    sq = square()
    c = sq.chamfer_2d(1.0, [0, 1, 2, 3])
    assert close(c.length(), 40 - 8 + 4 * math.sqrt(2))
    assert close(sc.make_face(c).area(), 100 - 2)
    uneven = sq.chamfer_2d(1.0, [1], 2.0)
    assert uneven.vertices() == [(0, 0, 0), (9, 0, 0), (10, 2, 0), (10, 10, 0), (0, 10, 0)]
    with pytest.raises(sc.KernelRefusalError):
        sq.chamfer_2d(11.0, [1])


# ---- faces ----------------------------------------------------------------------------------


def test_make_face():
    sq = square()
    assert close(sc.make_face(sq).area(), 100)
    hole = W([C.circle((5, 5, 0), (0, 0, 1), (1, 0, 0), 2.0)])
    holed = sc.make_face(sq, [hole])
    assert close(holed.area(), 100 - 4 * math.pi) and len(holed.faces()) == 1
    ellipse = W([C.ellipse((0, 0, 0), (1, 0, 0), (0, 1, 0), 3, 1)])
    assert close(sc.make_face(ellipse).area(), 3 * math.pi)
    e = C.ellipse((0, 0, 0), (1, 0, 0), (0, 1, 0), 3, 1).trimmed(0, math.pi)
    half = W([e, C.line((-3, 0, 0), (3, 0, 0))])
    assert close(sc.make_face(half).area(), 1.5 * math.pi)
    with pytest.raises(sc.KernelRefusalError):
        sc.make_face(W.polygon([(0, 0, 0), (1, 0, 0), (1, 1, 0)], close=False))


def test_extrude_takes_an_ellipse():
    e = C.ellipse((0, 0, 0), (1, 0, 0), (0, 1, 0), 3, 1)
    assert close(sc.extrude([e], (0, 0, 1), 2).volume(), 6 * math.pi, 1e-9)


def test_boolean2d():
    a = sc.make_face(square())
    b = sc.make_face(W.polygon([(5, 5, 0), (15, 5, 0), (15, 15, 0), (5, 15, 0)]))
    assert close(sc.boolean2d(a, b, "fuse").area(), 175)
    assert close(sc.boolean2d(a, b, "cut").area(), 75)
    assert close(sc.boolean2d(a, b, "intersect").area(), 25)
    far = sc.make_face(W.polygon([(50, 50, 0), (60, 50, 0), (60, 60, 0), (50, 60, 0)]))
    assert sc.boolean2d(a, far, "intersect") is None


def test_offset_profile():
    sq = square()
    grown = sc.offset_profile([sq], 1.0, "right", True)
    shrunk = sc.offset_profile([sq], 1.0, "left", True)
    small, big = sorted([grown.area(), shrunk.area()])
    assert close(small, 64) and close(big, 100 + 40 + math.pi, 1e-9)
    square_corners = sc.offset_profile([sq], 1.0, "right", False).area()
    assert close(max(square_corners, sc.offset_profile([sq], 1.0, "left", False).area()), 144)


def test_surfaces_from_curves():
    ruled = sc.ruled_surface(C.line((0, 0, 0), (2, 0, 0)), C.line((0, 0, 3), (2, 0, 3)))
    assert close(ruled.area(), 6)
    sides = [
        C.line((0, 0, 0), (1, 0, 0)),
        C.line((1, 0, 0), (1, 1, 0)),
        C.line((1, 1, 0), (0, 1, 0)),
        C.line((0, 1, 0), (0, 0, 0)),
    ]
    assert close(sc.boundary_surface(sides).area(), 1)
    us = [C.line((0, 0, 0), (1, 0, 0)), C.line((0, 1, 0), (1, 1, 0))]
    vs = [C.line((0, 0, 0), (0, 1, 0)), C.line((1, 0, 0), (1, 1, 0))]
    gordon, bound = sc.gordon_surface(us, vs)
    assert close(gordon.area(), 1) and bound < 1e-6
    assert sc.plane_of(sides)[1][2] in (-1.0, 1.0)


def test_face_on_surface():
    box = sc.make_box(10, 10, 10)
    top = next(f for f in box.faces() if abs(f.center()[2] - 10) < 1e-9)
    outer = W.polygon([(1, 1, 10), (9, 1, 10), (9, 9, 10), (1, 9, 10)])
    hole = W([C.circle((5, 5, 10), (0, 0, 1), (1, 0, 0), 2.0)]).reversed()
    patch = sc.face_on_surface(box, top.index, outer, [hole])
    assert close(patch.area(), 64 - 4 * math.pi, 1e-9)
    cylinder = sc.make_cylinder(5, 10)
    side = next(f for f in cylinder.faces() if f.surface_type().kind == "cylinder")

    def p(a, z):
        return (5 * math.cos(a), 5 * math.sin(a), z)

    loop = W(
        [
            C.arc_about((0, 0, 2), (0, 0, 1), p(0, 2), p(math.pi / 2, 2)),
            C.line(p(math.pi / 2, 2), p(math.pi / 2, 8)),
            C.arc_about((0, 0, 8), (0, 0, 1), p(0, 8), p(math.pi / 2, 8)).reversed(),
            C.line(p(0, 8), p(0, 2)),
        ]
    )
    expected = 5 * math.pi / 2 * 6
    assert close(sc.face_on_surface(cylinder, side.index, loop).area(), expected, 1e-9)
    # the other way round is turned over
    assert close(sc.face_on_surface(cylinder, side.index, loop.reversed()).area(), expected, 1e-9)


# ---- tangent circles ------------------------------------------------------------------------


def test_tangent_circles():
    a = C.line((0, 0, 0), (10, 0, 0))
    b = C.line((0, 0, 0), (0, 10, 0))
    normal, sols = sc.tangent_circles(a, b, 1.0, normal=(0, 0, 1))
    assert normal == (0, 0, 1) and len(sols) == 1
    centre, (pa, ta, sa), (pb, tb, sb) = sols[0]
    assert near(centre, (1, 1, 0)) and near(pa, (1, 0, 0)) and near(pb, (0, 1, 0))
    assert (sa, sb) == ("left", "right") and close(ta, 0.1) and close(tb, 0.1)
    # a line and a circle: centres at y = 1 on the circle of radius 2 about (0, 2.5)
    _, sols = sc.tangent_circles(a.extended(10, at="start"), C.circle((0, 2.5, 0), (0, 0, 1), (1, 0, 0), 1), 1.0)
    xs = sorted(s[0][0] for s in sols)
    assert len(xs) == 2 and close(xs[1], math.sqrt(4 - 2.25), 1e-9) and close(xs[0], -xs[1], 1e-9)
    # a circle and a point it passes through
    big = C.circle((0, 0, 0), (0, 0, 1), (1, 0, 0), 5)
    _, sols = sc.tangent_circles(big, (8, 0, 0), 2.0)
    assert len(sols) == 2 and all(close(s[0][0], 6.8125, 1e-9) for s in sols)
    # two points: the two circles through both
    _, sols = sc.tangent_circles((0, 0, 0), (2, 0, 0), 2.0, normal=(0, 0, 1))
    assert sorted(round(s[0][1], 9) for s in sols) == [round(-math.sqrt(3), 9), round(math.sqrt(3), 9)]
    with pytest.raises(sc.KernelArgumentError):
        sc.tangent_circles((0, 0, 0), (2, 0, 0), 2.0)  # two points span no plane: give a normal
