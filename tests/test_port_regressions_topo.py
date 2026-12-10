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
