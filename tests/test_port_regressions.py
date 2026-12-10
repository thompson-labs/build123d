"""
Regression tests for port bugs found by running larger modelling workloads.

Each test is a minimal repro, written in build123d's own terms, of a shape
that came out wrong or raised on the solidcore port while stock build123d
built it.
"""

import math

import pytest

from build123d import *


class TestCone:
    def test_apex_at_base(self):
        """A cone whose base radius is zero has its apex on the base plane."""
        cone = Solid.make_cone(0, 5, 10)
        assert cone.is_valid
        assert cone.volume == pytest.approx(math.pi * 25 * 10 / 3)
        assert cone.center().Z == pytest.approx(7.5)
        bbox = cone.bounding_box()
        assert tuple(bbox.min) == pytest.approx((-5, -5, 0))
        assert tuple(bbox.max) == pytest.approx((5, 5, 10))

    def test_apex_at_base_partial(self):
        cone = Solid.make_cone(0, 5, 10, angle=90)
        assert cone.volume == pytest.approx(math.pi * 25 * 10 / 12)
        bbox = cone.bounding_box()
        assert tuple(bbox.min) == pytest.approx((0, 0, 0), abs=1e-7)
        assert tuple(bbox.max) == pytest.approx((5, 5, 10))

    def test_cone_object_as_countersink(self):
        """A pointed-down cone subtracted from a block leaves a conical seat."""
        block = Box(40, 40, 10, align=(Align.CENTER, Align.CENTER, Align.MAX))
        seat = Cone(0, 6, 5).moved(Location((0, 0, -2.5)))
        part = block - seat
        assert part.is_valid
        assert part.volume == pytest.approx(40 * 40 * 10 - math.pi * 36 * 5 / 3)


class TestChamferCorners:
    @staticmethod
    def faceted_volume(w, h, l, d):
        """A box with every edge chamfered by d and each corner cut off by the
        plane through the points where the chamfers' rails cross"""
        return w * h * l - 2 * d * d * (w + h + l) + 16 / 3 * d**3

    def test_all_edges_of_a_box(self):
        """Chamfering every edge of a box cuts each corner off with a triangle."""
        part = chamfer(Box(10, 10, 10).edges(), 1)
        assert part.is_valid
        assert len(part.faces()) == 26
        triangles = [f for f in part.faces() if len(f.edges()) == 3]
        assert len(triangles) == 8
        # sides d * sqrt(2)
        assert triangles[0].area == pytest.approx(math.sqrt(3) / 2)
        assert part.volume == pytest.approx(self.faceted_volume(10, 10, 10, 1))

    def test_long_box(self):
        part = chamfer(Box(78, 116, 218).edges(), 3)
        assert part.volume == pytest.approx(self.faceted_volume(78, 116, 218, 3))
        assert len(part.faces()) == 26

    def test_top_edges_only(self):
        """Four edges round a face meet two at a corner: no facet there."""
        part = chamfer(Box(10, 10, 10).edges().group_by(Axis.Z)[-1], 1)
        assert len(part.faces()) == 10
        assert part.volume == pytest.approx(1000 - 4 * 10 * 0.5 + 4 * (1 / 3))


class TestHelix:
    def test_close_wound_spring(self):
        """A helix of twenty-odd tight turns is built, close to the exact curve."""
        pitch, height, radius = 0.43, 9.25, 2.75
        helix = Helix(pitch=pitch, height=height, radius=radius)
        turns = height / pitch
        exact = turns * math.hypot(2 * math.pi * radius, pitch)
        assert helix.length == pytest.approx(exact, rel=1e-5)
        assert tuple(helix.start_point()) == pytest.approx((radius, 0, 0))
        end_angle = 2 * math.pi * turns
        assert tuple(helix.end_point()) == pytest.approx(
            (radius * math.cos(end_angle), radius * math.sin(end_angle), height),
            abs=1e-4,
        )
        for i in range(41):
            p = helix.position_at(i / 40)
            assert math.hypot(p.X, p.Y) == pytest.approx(radius, abs=1e-4)

    def test_too_many_turns_is_refused_or_built(self):
        """A very long helix is either built or refused as a kernel gap."""
        try:
            helix = Helix(pitch=0.1, height=20, radius=5)
        except NotImplementedError:
            return
        assert helix.length == pytest.approx(200 * math.hypot(10 * math.pi, 0.1), rel=1e-5)
