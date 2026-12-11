"""
Regression tests for slow paths of the port found by running larger modelling
workloads, and for the faster paths that replace them.

Each test is a minimal repro, written in build123d's own terms. The faster
path must build the shape the slow one did (and OCCT does): the tests check
the geometry exactly where it is known in closed form.
"""

import math
from collections import Counter

import pytest

from build123d import *
from build123d.topology import _coaxial_blend, _kernel


def _ring(r_edge, legs):
    """The volume of the ring a chamfer section sweeps: the triangle with its
    right angle on the circle of radius ``r_edge`` and legs (dr, dz), turned
    about the axis (Pappus)"""
    dr, dz = legs
    area = abs(dr * dz) / 2
    return area * 2 * math.pi * (r_edge + dr / 3)


def _types(shape):
    return Counter(f.geom_type for f in shape.faces())


@pytest.fixture
def no_kernel_blend(monkeypatch):
    """Fail if the kernel's blend is asked to chamfer anything"""

    def refuse(*_args, **_kwargs):
        raise AssertionError("the kernel's blend was called")

    monkeypatch.setattr(_kernel.sc, "blend", refuse)
    monkeypatch.setattr(_kernel.sc, "chamfer_sides", refuse)


@pytest.fixture
def kernel_without_cone_fix():
    """The kernel without its fix that builds a chamfer round a circle as its
    cone, the configuration the boolean shortcut is for"""
    before = _kernel.sc.fixes()
    _kernel.sc.set_fixes([n for n in before if n != "fillet_chamfer_cone_on_arc"])
    yield
    _kernel.sc.set_fixes(before)


@pytest.mark.usefixtures("kernel_without_cone_fix")
class TestCoaxialChamfer:
    """A chamfer of a full circle where a plane meets a coaxial cylinder or
    cone is a boolean with a revolved triangle, not the kernel's blend (which
    takes up to seconds on one without its fix ``fillet_chamfer_cone_on_arc``)"""

    def test_shaft_ends(self, no_kernel_blend):
        shaft = Cylinder(3, 10)
        done = shaft.chamfer(0.5, None, shaft.edges().filter_by(GeomType.CIRCLE))
        assert done.is_valid
        expected = math.pi * 9 * 10 - 2 * _ring(3, (-0.5, 0.5))
        assert done.volume == pytest.approx(expected, rel=1e-9)
        # one cone per circle, as OCCT makes it: 5 faces, 7 edges
        assert _types(done) == {GeomType.CONE: 2, GeomType.CYLINDER: 1, GeomType.PLANE: 2}
        assert len(done.edges()) == 7
        for face in done.faces().filter_by(GeomType.CONE):
            assert face.semi_angle == pytest.approx(45)

    def test_holes_and_bosses(self, no_kernel_blend):
        hole = Box(20, 20, 10) - Pos(0, 0, 3) * Cylinder(3, 4)
        done = hole.chamfer(0.5, None, hole.edges().filter_by(GeomType.CIRCLE))
        # the rim of the hole loses a ring, its floor gains one
        expected = hole.volume - _ring(3, (0.5, 0.5)) + _ring(3, (-0.5, 0.5))
        assert done.volume == pytest.approx(expected, rel=1e-9)
        assert (len(done.faces()), len(done.edges())) == (10, 19)
        assert done.is_valid

        boss = Box(20, 20, 4) + Pos(0, 0, 5) * Cylinder(3, 6)
        done = boss.chamfer(0.5, None, boss.edges().filter_by(GeomType.CIRCLE))
        expected = boss.volume - _ring(3, (-0.5, 0.5)) + _ring(3, (0.5, 0.5))
        assert done.volume == pytest.approx(expected, rel=1e-9)
        assert (len(done.faces()), len(done.edges())) == (10, 19)
        assert done.is_valid

    def test_counterbore_countersink_and_cone(self, no_kernel_blend):
        bored = Box(20, 20, 8) - Pos(0, 0, 4) * Cylinder(5, 4) - Cylinder(2.5, 8)
        done = bored.chamfer(0.4, None, bored.edges().filter_by(GeomType.CIRCLE))
        assert (len(done.faces()), len(done.edges())) == (13, 26)
        assert _types(done)[GeomType.CONE] == 4
        assert done.is_valid

        seat = Cone(2, 5, 3, align=(Align.CENTER, Align.CENTER, Align.MAX))
        sunk = Box(20, 20, 8) - Pos(0, 0, 4) * seat - Cylinder(2, 8)
        done = sunk.chamfer(0.3, None, sunk.edges().filter_by(GeomType.CIRCLE))
        assert (len(done.faces()), len(done.edges())) == (11, 23)
        assert _types(done)[GeomType.CONE] == 4
        assert done.is_valid

        frustum = Cone(3, 2, 5)
        done = frustum.chamfer(0.3, None, frustum.edges().filter_by(GeomType.CIRCLE))
        assert _types(done) == {GeomType.CONE: 3, GeomType.PLANE: 2}
        assert done.is_valid

    def test_asymmetric(self, no_kernel_blend):
        shaft = Cylinder(3, 10)
        top = shaft.faces().sort_by(Axis.Z)[-1]
        rim = shaft.edges().filter_by(GeomType.CIRCLE).sort_by(Axis.Z)[-1]
        done = shaft.chamfer(1.0, 0.25, [rim], top)
        # 1 back along the top face, 0.25 down the side
        expected = math.pi * 9 * 10 - _ring(3, (-1.0, 0.25))
        assert done.volume == pytest.approx(expected, rel=1e-9)
        assert done.is_valid

    def test_placed(self, no_kernel_blend):
        tube = Rot(30, 40, 10) * Pos(3, -2, 7) * (Cylinder(4, 9) - Cylinder(1.5, 9))
        done = tube.chamfer(0.5, None, tube.edges().filter_by(GeomType.CIRCLE))
        expected = tube.volume - 2 * _ring(4, (-0.5, 0.5)) - 2 * _ring(1.5, (0.5, 0.5))
        assert done.volume == pytest.approx(expected, rel=1e-9)
        assert (len(done.faces()), len(done.edges())) == (8, 14)

    def test_with_other_edges(self):
        """Circles apart from the other edges are chamfered by the boolean,
        the rest by the kernel, and the two together are what the kernel makes
        of them all"""
        part = Box(20, 20, 4) + Pos(0, 0, 5) * Cylinder(3, 6)
        edges = part.edges().filter_by(Axis.Z) + part.edges().filter_by(
            GeomType.CIRCLE
        ).group_by(Axis.Z)[-1]
        done = part.chamfer(0.5, None, edges)
        _coaxial_blend.ENABLED = False
        try:
            reference = part.chamfer(0.5, None, edges)
        finally:
            _coaxial_blend.ENABLED = True
        assert done.volume == pytest.approx(reference.volume, rel=1e-9)
        assert (len(done.faces()), len(done.edges())) == (13, 29)
        assert done.is_valid

    def test_falls_back_when_the_tool_reaches_past_the_faces(self):
        """At the foot of a boss on a plate thinner than the chamfer, the
        revolved tool runs out through the plate: the result is not used, and
        the kernel chamfers the edge"""
        part = Box(20, 20, 0.3) + Pos(0, 0, 2.15) * Cylinder(3, 4)
        foot = part.edges().filter_by(GeomType.CIRCLE).sort_by(Axis.Z)[0]
        done = part.chamfer(0.5, None, [foot])
        expected = part.volume + _ring(3, (0.5, 0.5))
        assert done.volume == pytest.approx(expected, rel=1e-6)
        assert done.is_valid

    def test_selects_the_chamfer_faces_as_new(self, no_kernel_blend):
        with BuildPart() as shaft:
            Cylinder(3, 10)
            chamfer(shaft.edges().filter_by(GeomType.CIRCLE), 0.5)
        new = shaft.faces(Select.NEW)
        assert len(new) == 2
        assert all(face.geom_type == GeomType.CONE for face in new)
        assert len(shaft.faces(Select.LAST)) == 2


class TestBlendRecord:
    """The record of a blend attributes each new face to the edge it rounds
    off by looking at the edges between the faces next to it, not by
    measuring the face against every blended edge: with many edges that
    costs the square of their number"""

    def test_each_chamfer_face_measured_against_few_edges(self):
        from build123d.topology.history import ShapeHistory

        prism = extrude(RegularPolygon(20, 24), 5)
        rim = prism.edges().group_by(Axis.Z)[-1]
        body = _kernel.bodies(prism.wrapped, "chamfer")[0]
        views = [edge.wrapped for edge in rim]
        result, record = _kernel.sc.blend(
            body, views, 0.5, kind="chamfer", history=True
        )
        measured = [0]

        class Counted:
            def __init__(self, face):
                self._face = face

            def closest_point(self, point):
                measured[0] += 1
                return self._face.closest_point(point)

            def __getattr__(self, name):
                return getattr(self._face, name)

        class Result:
            def faces(self):
                return [Counted(face) for face in result.faces()]

            def edges(self):
                return result.edges()

        history = ShapeHistory.from_kernel(
            record, [body], Result(), blended=views
        ).steps[0]
        new = [
            f for f in record.face_origins if not f
        ]  # the chamfer faces the kernel attributes to nothing
        assert len(new) == 24
        assert measured[0] <= 2 * len(new)
        # every rim edge generated exactly one face
        generated = Counter(
            source.index
            for origins in history.values()
            for source, how in origins
            if how == "generated" and isinstance(source, _kernel.sc.Edge)
        )
        assert sorted(generated) == sorted(v.index for v in views)


class TestPlacedEmptiness:
    def test_is_empty_leaves_the_placement_pending(self):
        """Whether a moved shape is empty is read without moving the body: a
        placement changes no kind, and applying it copies the whole body"""
        moved = Solid.make_box(1, 2, 3).moved(Location((5, 0, 0)))
        assert not moved.wrapped.is_resolved
        assert not moved.is_empty
        assert moved
        assert not moved.wrapped.is_resolved
        assert moved.volume == pytest.approx(6)


class TestMergePrecheck:
    """After a boolean the kernel's face merge is asked for only where two
    faces could lie on one surface: it proves its input and its result, and
    costs far more than the look that rules it out"""

    def _body(self, shape):
        return _kernel.bodies(shape.wrapped, "merge")[0]

    def test_swept_tube_has_nothing_to_merge(self):
        from build123d.topology import history

        path = Spline((0, 0, 0), (10, 5, 0), (20, 0, 5))
        tube = sweep(Plane(path.location_at(0)) * Circle(1), path)
        # a spline face closed on itself round its seam, between two caps
        assert not history._may_merge(self._body(tube))

    def test_pins_of_one_radius_on_different_axes(self):
        from build123d.topology import history

        # two pins of one radius side by side, touching along a line, fused:
        # their cylinders share an edge but not an axis
        pins = Cylinder(1, 4) + Pos(2, 0, 0) * Cylinder(1, 4)
        body = self._body(pins)
        merged = history.merged_faces(body)
        assert merged is None
        assert not history._may_merge(body)

    def test_one_surface_needs_one_axis(self):
        from build123d.topology import history

        def surface(shape):
            face = shape.faces().filter_by(GeomType.CYLINDER)[0]
            return _kernel.surface_type(face.wrapped)

        here = surface(Cylinder(1, 4))
        half = surface(Rot(0, 0, 90) * Cylinder(1, 6, arc_size=180, align=None))
        beside = surface(Pos(2, 0, 0) * Cylinder(1, 4))
        assert history._one_surface(here, half, 10)
        assert not history._one_surface(here, beside, 10)
