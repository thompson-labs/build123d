"""
Regression tests for walls swept from circular arcs and for blends round
arcs on the solidcore port.

Each test is a minimal repro, written in build123d's own terms, of a shape
that raised, came out as an approximation, took far longer than a straight
edge's, or faced the other way from stock build123d's.
"""

import math
import time
from collections import Counter

import pytest

from build123d import *
from build123d.topology import _coaxial_blend
from build123d.topology._kernel import sc


def _quarter_disc() -> Face:
    """The quarter disc of radius 12 about (20, 12) below and right of its
    centre: an arc from 270 to 360 degrees closed by two radii"""
    arc = CenterArc((20, 12), 12, 270, 90)
    return Face(Wire([arc, Line(arc @ 1, (20, 12)), Line((20, 12), arc @ 0)]))


def _types(shape) -> Counter:
    return Counter(f.geom_type for f in shape.faces())


class TestExtrudedArcWalls:
    def test_wall_of_an_extruded_arc_is_a_cylinder(self):
        part = extrude(_quarter_disc(), 10)
        assert part.is_valid
        assert part.volume == pytest.approx(math.pi * 144 / 4 * 10, rel=1e-12)
        (wall,) = part.faces().filter_by(GeomType.CYLINDER)
        assert wall.radius == pytest.approx(12)
        assert wall.area == pytest.approx(math.pi * 24 / 4 * 10, rel=1e-12)

    def test_fuse_with_a_quarter_turn_of_its_own_profile(self):
        """A slab extruded from a profile, and the same profile turned a
        quarter about a line through it into the slab, share the profile and
        meet tangentially along the arc's ends; the fuse used to fail in the
        kernel's point classification"""
        profile = _quarter_disc()
        slab = extrude(profile, -10)
        turned = revolve(profile, Axis((16, 0, 0), (0, 1, 0)), 90)
        assert turned.bounding_box().min.Z == pytest.approx(-16)
        # Pappus: the profile's centroid lies 4 * 12 / (3 * pi) right of the
        # arc's centre, 4 + 16 / pi from the axis, and turns a quarter round
        assert turned.volume == pytest.approx(
            math.pi * 144 / 4 * (4 + 16 / math.pi) * math.pi / 2, rel=1e-12
        )
        fused = slab + turned
        assert fused.is_valid
        assert len(fused.solids()) == 1
        assert len(fused.faces()) == 8
        common = slab & turned
        assert fused.volume == pytest.approx(
            slab.volume + turned.volume - common.volume, rel=1e-12
        )
        # stock build123d (OCCT) gives 1782.164329
        assert fused.volume == pytest.approx(1782.16433, rel=1e-6)

    def test_fuse_of_round_ended_bars(self):
        """A V of two round-ended bars, one of them built of two prisms, fused
        with a third bar its tip overlaps"""

        def bar(a, b, width):
            length = math.hypot(b[0] - a[0], b[1] - a[1])
            body = extrude(SlotOverall(length + width, width), amount=0.35, both=True)
            angle = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
            return Pos((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) * Rot(0, 0, angle) * body

        v = bar((4.8, 6.8), (2.1, 20.5), 1.65).fuse(bar((2.1, 20.5), (4.8, 34.2), 1.65))
        fused = v.fuse(bar((0, 7.7), (0, 33.3), 2.8))
        assert fused.is_valid
        # stock build123d (OCCT) gives 88.168295
        assert fused.volume == pytest.approx(88.168295, rel=1e-6)

    @pytest.mark.parametrize(
        "start, end, direction",
        [
            (0, 90, (0, 0, 10)),
            (0, 90, (0, 0, -10)),
            (30, 200, (0, 0, 10)),
            (0, 360, (0, 0, 10)),
        ],
    )
    def test_face_extruded_from_an_arc_faces_as_upstream(self, start, end, direction):
        """The normal of a face swept from an edge is the direction crossed
        with the edge, whatever surface the kernel stores the face on"""
        arc = Edge.make_circle(5.0, Plane.XY, start, end)
        face = Face.extrude(arc, direction)
        assert face.geom_type == GeomType.CYLINDER
        middle = arc @ 0.5
        expected = Vector(direction).cross(arc % 0.5)
        assert face.normal_at(middle).dot(expected) > 0.99 * expected.length

    def test_offset_of_an_extruded_arc_by_its_radius_collapses(self):
        # a counter-clockwise arc swept up faces its axis: offsetting it by
        # its radius leaves nothing, and by less shrinks it
        quarter = Face.extrude(Edge.make_circle(5.0, Plane.XY, 0, 90), (0, 0, 10))
        with pytest.raises(ValueError):
            quarter.offset(5.0)
        smaller = quarter.offset(4.0)
        assert smaller.geom_type == GeomType.CYLINDER
        assert smaller.area == pytest.approx(math.pi / 2 * 10, rel=1e-9)
        larger = quarter.offset(-1.0)
        assert larger.area == pytest.approx(math.pi / 2 * 6 * 10, rel=1e-9)

    def test_shell_extruded_from_a_wire_starting_with_an_arc(self):
        arc = Edge.make_circle(5.0, Plane.XY, 0, 90)
        wire = Wire([arc, Edge.make_line(arc @ 1, (-3, 5, 0))])
        shell = Shell.extrude(wire, (0, 0, 10))
        assert len(shell.faces()) == 2
        for edge in wire.edges():
            expected = Vector(0, 0, 10).cross(edge % 0.5)
            (face,) = [f for f in shell.faces() if f.distance_to(edge @ 0.5) < 1e-9]
            assert face.normal_at(edge @ 0.5).dot(expected) > 0.99 * expected.length

    def test_touching_curved_face_gives_no_empty_edge(self):
        """A box whose top edge touches a half cylinder where it meets the
        cylinder's own edge: the touching point is no edge of no length"""
        half = sweep(Rot(90) * CenterArc((0, 0), 2, 0, 180), Line((0, 2), (0, -2)))
        shell = Shell([Pos(-4) * Rectangle(4, 4).face(), half.faces()[0]])
        found = (Pos(-2, 3) * Box(2, 2, 2).solid()).intersect(
            shell, include_touched=True
        )
        assert all(e.length > 1e-6 for e in found.edges())
        assert sorted(round(e.length, 6) for e in found.edges()) == [
            1.0,
            round(math.pi / 3, 6),
        ]


class TestChamferRoundArcs:
    @staticmethod
    def rounded_square_block():
        """A 100 x 100 block 40 high whose vertical corners are rounded r3"""
        outline = fillet(Rectangle(100, 100).vertices(), 3)
        return extrude(outline, 40)

    def test_chamfer_of_a_rounded_outline(self):
        block = self.rounded_square_block()
        top = block.edges().group_by(Axis.Z)[-1]
        assert len(top) == 8
        done = chamfer(top, 0.5)
        assert done.is_valid
        # the chamfer section, a right triangle of legs 0.5, runs along 4
        # straight sides of 94 and turns a quarter round each corner, its
        # centroid 3 - 0.5 / 3 from the corner's axis (Pappus)
        section = 0.5 * 0.5 / 2
        removed = section * 4 * 94 + 4 * section * math.pi / 2 * (3 - 0.5 / 3)
        assert done.volume == pytest.approx(block.volume - removed, rel=1e-12)
        assert _types(done) == {
            GeomType.PLANE: 10,
            GeomType.CYLINDER: 4,
            GeomType.CONE: 4,
        }
        for cone in done.faces().filter_by(GeomType.CONE):
            assert abs(cone.semi_angle) == pytest.approx(45, abs=1e-9)

    def test_chamfer_of_a_rounded_outline_is_quick(self):
        """Each corner's chamfer is the cone it is, not a traced section: no
        slower than the round of the same edges"""
        block = self.rounded_square_block()
        top = block.edges().group_by(Axis.Z)[-1]

        def best(blend):
            times = []
            for _ in range(3):
                start = time.perf_counter()
                blend(top, 0.5)
                times.append(time.perf_counter() - start)
            return min(times)

        assert best(chamfer) < 2 * best(fillet) + 0.05

    def test_chamfer_of_a_rim_by_the_kernel_is_its_cone(self):
        """The kernel's own chamfer of a cylinder's rim is the exact cone, as
        quick as its round"""
        assert not _coaxial_blend.wanted()
        cylinder = Cylinder(20, 60)
        rim = cylinder.edges().group_by(Axis.Z)[-1]
        start = time.perf_counter()
        done = chamfer(rim, 1)
        chamfer_time = time.perf_counter() - start
        start = time.perf_counter()
        fillet(rim, 1)
        fillet_time = time.perf_counter() - start
        assert done.is_valid
        # Pappus: the triangle of legs 1 at radius 20 - 1 / 3
        removed = 0.5 * 2 * math.pi * (20 - 1 / 3)
        assert done.volume == pytest.approx(math.pi * 400 * 60 - removed, rel=1e-12)
        (cone,) = done.faces().filter_by(GeomType.CONE)
        assert abs(cone.semi_angle) == pytest.approx(45, abs=1e-9)
        assert chamfer_time < 3 * fillet_time + 0.05

    def test_kernel_chamfers_coaxial_circles_as_the_boolean_did(self):
        """Holes through a plate and a tube's rims, chamfered by the kernel
        and by the boolean the port uses when the kernel's cone fix is off"""
        plate = (
            Box(40, 40, 5) - Pos(-10, 0) * Cylinder(3, 5) - Pos(10, 0) * Cylinder(4, 5)
        )
        tube = Cylinder(10, 20) - Cylinder(6, 20)
        for part in (plate, tube):
            circles = part.edges().filter_by(GeomType.CIRCLE)
            by_kernel = chamfer(circles, 0.5)
            before = sc.fixes()
            sc.set_fixes([n for n in before if n != "fillet_chamfer_cone_on_arc"])
            try:
                assert _coaxial_blend.wanted()
                by_boolean = chamfer(circles, 0.5)
            finally:
                sc.set_fixes(before)
            assert by_kernel.is_valid and by_boolean.is_valid
            assert by_kernel.volume == pytest.approx(by_boolean.volume, rel=1e-12)
            assert _types(by_kernel) == _types(by_boolean)
            assert len(by_kernel.edges()) == len(by_boolean.edges())


class TestRoundsOnRims:
    def test_round_of_a_rim_by_the_cylinders_radius_is_a_sphere(self):
        """The ball's centre stays on the axis: the round is a hemisphere"""
        cylinder = Solid.make_cylinder(5, 20)
        domed = cylinder.fillet(5, cylinder.edges().sort_by(Axis.Z)[-1:])
        assert domed.is_valid
        assert domed.volume == pytest.approx(
            math.pi * 25 * 15 + 2 / 3 * math.pi * 125, rel=1e-12
        )
        (dome,) = domed.faces().filter_by(GeomType.SPHERE)
        assert dome.radius == pytest.approx(5)
        assert dome.area == pytest.approx(2 * math.pi * 25, rel=1e-12)

    def test_round_where_a_plane_meets_a_sphere_is_its_torus(self):
        """A ball touching a plane and a sphere has its centre on a circle
        about the axis through the sphere's centre: the round is that torus,
        exactly"""
        block = Box(30, 30, 10, align=(Align.CENTER, Align.CENTER, Align.MIN))
        dished = block - Pos(0, 0, 18) * Sphere(12)
        (rim,) = (
            dished.edges()
            .filter_by(GeomType.CIRCLE)
            .filter_by(lambda e: abs(e.radius - math.sqrt(80)) < 1e-6)
        )
        rounded = fillet(rim, 1)
        assert rounded.is_valid
        assert rounded.volume < dished.volume
        (round_face,) = rounded.faces().filter_by(GeomType.TORUS)
        # the ball's centre is 1 below the top and 12 + 1 from the sphere's
        # centre, 8 above it: sqrt(13^2 - 9^2) from the axis
        major, minor = round_face.radii
        assert major == pytest.approx(math.sqrt(88), rel=1e-12)
        assert minor == pytest.approx(1, rel=1e-12)
