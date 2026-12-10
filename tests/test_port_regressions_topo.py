"""
Regression tests for face and edge types that came out differently on the
solidcore port than on stock build123d, the shapes themselves agreeing.

Each test is a minimal repro, written in build123d's own terms.
"""

import math

import pytest

from build123d import *


class TestNarrowChamferCone:
    @pytest.mark.parametrize("size", [0.025, 0.1])
    def test_chamfered_hole_rims_are_cones(self, size):
        """A small chamfer round a hole is a narrow band of a cone, which is
        also within the recognition tolerance of a sphere: it reads CONE"""
        block = Box(5, 5, 2) - Cylinder(1.5, 3)
        block = chamfer(block.edges().filter_by(GeomType.CIRCLE), size)
        cones = block.faces().filter_by(GeomType.CONE)
        assert len(cones) == 2
        assert not block.faces().filter_by(GeomType.SPHERE)
        for cone in cones:
            assert abs(cone.semi_angle) == pytest.approx(45, abs=1e-4)
        assert block.volume == pytest.approx(
            50 - math.pi * 1.5**2 * 2 - 2 * math.pi * size**2 * (1.5 + size / 3)
        )

    def test_sphere_band_stays_a_sphere(self):
        """A band of a sphere's blend stays SPHERE"""
        ball = fillet(Box(4, 4, 4).edges(), 0.5)
        assert len(ball.faces().filter_by(GeomType.SPHERE)) == 8
        assert not ball.faces().filter_by(GeomType.CONE)

    def test_chamfer_along_part_of_a_circle_is_a_cone(self):
        """A chamfer along the arcs a notch leaves of a hole's rim is cones,
        however the arcs are split"""
        with BuildPart() as part:
            Cylinder(27, 22)
            Cylinder(10, 24, mode=Mode.SUBTRACT)
            with Locations((0, 12, 0)):
                Box(6, 7, 24, mode=Mode.SUBTRACT)
        rims = [
            e
            for e in part.part.edges().filter_by(GeomType.CIRCLE)
            if e.radius == pytest.approx(10)
        ]
        cut = chamfer(rims, 0.7)
        assert not cut.faces().filter_by(GeomType.BSPLINE)
        cones = cut.faces().filter_by(GeomType.CONE)
        assert len(cones) >= 2
        for cone in cones:
            assert abs(cone.semi_angle) == pytest.approx(45, abs=1e-4)
        # the two chamfer faces upstream makes, 58.351 each
        assert sum(f.area for f in cones) == pytest.approx(2 * 58.351, rel=1e-4)

    def test_chamfer_along_a_short_round_is_a_cone(self):
        """A chamfer along the narrow round of a shallow corner turns its
        normals only a few degrees: still a cone"""
        outline = [(-10, -3.5), (0, 0), (9.1, 5), (9.1, -12), (-10, -12)]
        face = make_face(Polyline(*[(x, 0, z) for x, z in outline], close=True))
        plate = extrude(face, amount=2, dir=(0, 1, 0))
        plate = fillet(plate.edges().filter_by(Axis.Y), 2.0)
        top = plate.faces().sort_by(Axis.Y)[-1]
        plate = chamfer(top.edges(), 0.8)
        assert not plate.faces().filter_by(GeomType.BSPLINE)
        assert len(plate.faces().filter_by(GeomType.CONE)) == 5


class TestShallowCornerFillet:
    def test_fillet_at_a_shallow_corner_is_a_cylinder(self):
        """A round of an edge where a profile turns a couple of degrees is a
        cylinder, though the kernel can store it as a cone whose angle is
        rounding noise"""
        outline = [(0, 0), (11, 5), (20.5, 9), (20.5, -10), (0, -10)]
        face = make_face(Polyline(*[(x, 0, z) for x, z in outline], close=True))
        solid = extrude(face, amount=19, dir=(0, 1, 0))
        corner = [e for e in solid.edges().filter_by(Axis.Y) if e.center().X == pytest.approx(11)]
        rounded = fillet(corner, 2.2)
        assert not rounded.faces().filter_by(GeomType.CONE)
        rounds = rounded.faces().filter_by(GeomType.CYLINDER)
        assert len(rounds) == 1
        assert rounds[0].radius == pytest.approx(2.2)
        assert rounds[0].semi_angle is None
