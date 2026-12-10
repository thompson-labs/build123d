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
