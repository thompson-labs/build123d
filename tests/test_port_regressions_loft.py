"""
Regression tests for lofts through sections with different numbers of edges.

Each test is a minimal repro, written in build123d's own terms, of a loft
that the solidcore port refused or built wrong while stock build123d built
it. Reference volumes from OpenCASCADE's loft are quoted where the shapes
are not known exactly; the port's smooth loft is not expected to equal it
to the last digit (its skin is fitted differently), only to pass through
every section without twisting.
"""

import math

import pytest

from build123d import *
from build123d.topology._kernel import KernelGapError


def _assert_through(solid: Solid, sections, tolerance=1e-6):
    """Every section lies on the solid"""
    for section in sections:
        for edge in section.edges():
            for t in (0.0, 0.13, 0.5, 0.77):
                assert solid.distance_to(edge.position_at(t)) < tolerance


def _assert_valid(solid: Solid):
    assert solid.is_valid
    assert len(solid.solids()) == 1
    assert solid.volume > 0


class TestThroughSeveralSections:
    """Smooth and ruled lofts through more than two sections whose numbers
    of edges differ"""

    def test_circle_rectangle_circle(self):
        sections = [
            Circle(10),
            Plane.XY.offset(10) * Rectangle(15, 12),
            Plane.XY.offset(20) * Circle(8),
        ]
        solid = loft(sections)
        _assert_valid(solid)
        _assert_through(solid, sections)
        # OpenCASCADE: 4118.81
        assert solid.volume == pytest.approx(4118.81, rel=2e-3)
        bbox = solid.bounding_box()
        assert tuple(bbox.min) == pytest.approx((-10, -10, 0), abs=1e-4)
        assert tuple(bbox.max) == pytest.approx((10, 10, 20), abs=1e-4)

    def test_large(self):
        """A hundred times larger: its walls and caps get different
        tolerances from the kernel, and are sewn at one"""
        sections = [
            Circle(1000),
            Plane.XY.offset(1000) * Rectangle(1500, 1200),
            Plane.XY.offset(2000) * Circle(800),
        ]
        solid = loft(sections)
        _assert_valid(solid)
        _assert_through(solid, sections, tolerance=1e-4)
        assert solid.volume == pytest.approx(4118.81e6, rel=2e-3)

    def test_closed_curves_whose_skin_fails(self):
        """Many sections, each one closed spline, turning about a bend as
        they go: the kernel's skin gives up, so each is halved and skinned
        wall by wall"""

        def slat(half_w, half_h, n=40):
            points = []
            for i in range(n):
                angle = 2 * math.pi * i / n
                c, s = math.cos(angle), math.sin(angle)
                points.append(
                    (
                        half_w * math.copysign(abs(c) ** 0.625, c),
                        half_h * math.copysign(abs(s) ** 0.625, s),
                    )
                )
            return make_face(Spline(*points, periodic=True))

        sections = []
        for i in range(46):
            a = math.radians(-30 + 60 * i / 45)
            origin = Vector(600 * math.sin(a), 0, 600 * math.cos(a) - 600)
            towards = Vector(math.cos(a), 0, -math.sin(a))
            up = Vector(0, 1, 0)
            turn = math.radians(40 * i / 45)
            x_dir = up * math.cos(turn) + towards.cross(up) * math.sin(turn)
            f = 0.4 + 0.6 * math.sin(math.pi * i / 45)
            plane = Plane(origin=origin, x_dir=x_dir, z_dir=towards)
            sections.append(plane * slat(15 * (0.42 + 0.58 * f), 12.5 * f))
        solid = loft(sections)
        _assert_valid(solid)
        _assert_through(solid, sections)
        # OpenCASCADE: 296349.68
        assert solid.volume == pytest.approx(296349.68, rel=1e-3)

    def test_ruled(self):
        """Ruled, each span is straight between its two sections: the same
        solid as OpenCASCADE's"""
        sections = [
            Circle(10),
            Plane.XY.offset(10) * Rectangle(15, 12),
            Plane.XY.offset(20) * Circle(8),
        ]
        solid = loft(sections, ruled=True)
        _assert_valid(solid)
        _assert_through(solid, sections)
        assert solid.volume == pytest.approx(4368.3076, rel=1e-6)
        assert solid.area == pytest.approx(1622.3578, rel=1e-6)

    def test_circle_to_rounded_rectangles(self):
        sections = [
            Plane.XY.offset(-10) * Circle(23),
            Plane.XY.offset(-22) * RectangleRounded(44, 54, 14),
            Plane.XY.offset(-34) * RectangleRounded(50, 72, 10),
        ]
        solid = loft(sections)
        _assert_valid(solid)
        _assert_through(solid, sections)
        bbox = solid.bounding_box()
        assert tuple(bbox.min) == pytest.approx((-25, -36, -34), abs=1e-4)
        assert tuple(bbox.max) == pytest.approx((25, 36, -10), abs=1e-4)
        # symmetric: no twist moves the centre off the axis
        assert tuple(solid.center())[:2] == pytest.approx((0, 0), abs=1e-6)

    def test_polygons(self):
        sections = [
            RegularPolygon(10, 6),
            Plane.XY.offset(10) * Rectangle(14, 14),
            Plane.XY.offset(20) * RegularPolygon(8, 3),
        ]
        solid = loft(sections)
        _assert_valid(solid)
        _assert_through(solid, sections)
        # OpenCASCADE: 3769.98
        assert solid.volume == pytest.approx(3769.98, rel=2e-3)

    def test_four_sections_with_ellipse(self):
        sections = [
            Ellipse(20, 12),
            Plane.XY.offset(15) * RectangleRounded(30, 20, 4),
            Plane.XY.offset(25) * Circle(9),
            Plane.XY.offset(30) * RectangleRounded(20, 30, 6),
        ]
        solid = loft(sections)
        _assert_valid(solid)
        _assert_through(solid, sections)

    def test_tilted_sections(self):
        sections = [
            Circle(10),
            Plane.XY.offset(10).rotated((15, 0, 0)) * Rectangle(15, 12),
            Plane.XY.offset(22).rotated((-10, 5, 0)) * RegularPolygon(8, 5),
        ]
        solid = loft(sections)
        _assert_valid(solid)
        _assert_through(solid, sections)
        # OpenCASCADE: 4152.65
        assert solid.volume == pytest.approx(4152.65, rel=2e-3)


class TestToVertex:
    def test_sections_to_vertex(self):
        sections = [
            Circle(10),
            Plane.XY.offset(10) * Rectangle(15, 12),
            Plane.XY.offset(20) * Circle(8),
        ]
        solid = loft(sections + [Vertex(0, 0, 30)])
        _assert_valid(solid)
        _assert_through(solid, sections)
        assert solid.bounding_box().max.Z == pytest.approx(30)
        # OpenCASCADE: 5236.99
        assert solid.volume == pytest.approx(5236.99, rel=5e-3)

    def test_vertex_first(self):
        sections = [Circle(10), Plane.XY.offset(10) * Rectangle(15, 12)]
        solid = loft([Vertex(0, 0, -10)] + sections + [Plane.XY.offset(20) * Circle(8)])
        _assert_valid(solid)
        assert solid.bounding_box().min.Z == pytest.approx(-10)
        # OpenCASCADE: 6208.98
        assert solid.volume == pytest.approx(6208.98, rel=5e-3)

    def test_ruled_to_vertex(self):
        """Ruled, the last span is a pyramid on the divided section"""
        solid = loft(
            [Circle(10), Plane.XY.offset(10) * Rectangle(15, 12), Vertex(0, 0, 30)],
            ruled=True,
        )
        _assert_valid(solid)
        assert solid.volume == pytest.approx(3653.255, rel=1e-6)


    def test_ruled_same_edges_to_vertex(self):
        """Ruled through squares to a vertex: a frustum and a pyramid"""
        solid = loft(
            [Rectangle(4, 4), Plane.XY.offset(5) * Rectangle(2, 2), Vertex(0, 0, 8)],
            ruled=True,
        )
        _assert_valid(solid)
        assert solid.volume == pytest.approx(5 / 3 * (16 + 4 + 8) + 4, rel=1e-9)


class TestBetweenVertices:
    def test_ruled_double_cone(self):
        """Ruled, a circle between two vertices is two cones"""
        solid = loft([Vertex(0, 0, -10), Circle(10), Vertex(0, 0, 20)], ruled=True)
        _assert_valid(solid)
        assert solid.volume == pytest.approx(math.pi * 100 * 30 / 3, rel=1e-6)

    def test_smooth_through_sections(self):
        sections = [Circle(10), Plane.XY.offset(10) * Rectangle(15, 12)]
        solid = loft([Vertex(0, 0, -10)] + sections + [Vertex(0, 0, 20)])
        _assert_valid(solid)
        _assert_through(solid, sections)
        bbox = solid.bounding_box()
        assert (bbox.min.Z, bbox.max.Z) == pytest.approx((-10, 20))


class TestPairedAsGiven:
    """Sections with the same number of edges are lofted wall by wall, each
    edge to its partner, without the skin re-pairing their corners"""

    @pytest.mark.parametrize("ruled", [False, True])
    def test_arch_duct(self, ruled):
        bottom = make_face(Spline((-20, 0), (0, 12), (20, 0)) + Line((20, 0), (-20, 0)))
        top = Pos(0, 0, 25) * make_face(
            Spline((-12, 0), (0, 18), (12, 0)) + Line((12, 0), (-12, 0))
        )
        solid = loft([bottom, top], ruled=ruled)
        _assert_valid(solid)
        _assert_through(solid, [bottom, top])
        # a straight wall between the arches' areas: Simpson's rule is exact
        assert solid.volume == pytest.approx(25 / 6 * (320 + 4 * 320 + 288), rel=1e-9)
        assert len(solid.faces()) == 4
        assert max(f.area for f in solid.faces().filter_by(GeomType.PLANE)) == (
            pytest.approx(800)
        )


class TestSingleClosedCurves:
    """Sections of one closed curve each that are not star-shaped about
    their centres"""

    @staticmethod
    def _crescent(dx=0.0):
        points = []
        for i in range(24):
            a = 2 * math.pi * i / 24
            x = 20 * math.cos(a)
            points.append((x + dx, math.sin(a) + 6 * (1 - (x / 20) ** 2)))
        return make_face(Spline(*points, periodic=True))

    def test_oblique_prism(self):
        """The same curve moved sideways: an oblique prism, whose volume is
        its base's area times its height"""
        base = self._crescent()
        top = Plane.XY.offset(5) * self._crescent(dx=1.0)
        solid = loft([base, top], ruled=True)
        _assert_valid(solid)
        assert solid.volume == pytest.approx(base.area * 5, rel=1e-6)

    def test_through_several(self):
        sections = [
            self._crescent(),
            Plane.XY.offset(5) * self._crescent(dx=1.0),
            Plane.XY.offset(10) * self._crescent(dx=0.5),
        ]
        solid = loft(sections)
        _assert_valid(solid)
        _assert_through(solid, sections)


def test_refuses_walls_it_cannot_orient():
    """A loft whose long thin walls the kernel can't orient is refused, not
    built inside out"""
    with pytest.raises(KernelGapError):
        loft(
            [
                RegularPolygon(10, 6),
                Plane.XY.offset(5) * RegularPolygon(8, 3),
                Vertex(0, 0, 30),
            ]
        )


class TestEdgesRunningBackwards:
    """Sections drawn clockwise: their faces' wires keep the edges in a
    loop whose curves don't each run on from the one before"""

    @staticmethod
    def _band(x):
        low, high = 10 + 3 * math.sin(x / 40), 60 - 4 * math.cos(x / 50)
        outer, inner = [], []
        for k in range(15):
            z = low + (high - low) * k / 14
            y = 40 + 1.5 * math.sin(z / 15 + x / 90)
            outer.append((y, z))
            inner.append((y + 25 + z / 40, z))
        wire = (
            Spline(*outer)
            + Line(outer[-1], inner[-1])
            + Spline(*reversed(inner))
            + Line(inner[0], outer[0])
        )
        return (Plane.YZ.offset(x) * make_face(wire)).face()

    def test_through_an_ellipse(self):
        sections = [
            self._band(0),
            (Plane.YZ.offset(60) * Pos(53, 35) * Ellipse(13, 22)).face(),
            self._band(120),
        ]
        solid = loft(sections)
        _assert_valid(solid)
        _assert_through(solid, sections)
        # OpenCASCADE: 122796.28
        assert solid.volume == pytest.approx(122796.28, rel=2e-3)

    def test_ruled_to_a_vertex(self):
        sections = [self._band(0), self._band(60), Vertex(130, 60, 35)]
        solid = loft(sections, ruled=True)
        _assert_valid(solid)
        _assert_through(solid, sections[:2])
        # OpenCASCADE: 98555.633
        assert solid.volume == pytest.approx(98555.633, rel=1e-6)
        assert len(solid.faces()) == 9

    def test_same_edges_paired_as_drawn(self):
        sections = [self._band(x) for x in range(0, 130, 10)]
        solid = loft(sections)
        _assert_valid(solid)
        # OpenCASCADE: 145642.81, one wall per edge and two caps
        assert solid.volume == pytest.approx(145642.81, rel=1e-5)
        assert len(solid.faces()) == 6
