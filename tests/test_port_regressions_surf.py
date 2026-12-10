"""
Regression tests for port bugs found by running larger modelling workloads:
sculpted and swept shapes, blends on them.

Each test is a minimal repro, written in build123d's own terms, of a shape
that came out wrong or raised on the solidcore port while stock build123d
built it.
"""

import math

import pytest

from build123d import *


def _turns(points):
    """The turning angle at each corner of a closed polygon"""
    turns = []
    for i, here in enumerate(points):
        before, after = points[i - 1], points[(i + 1) % len(points)]
        a = math.atan2(here[1] - before[1], here[0] - before[0])
        b = math.atan2(after[1] - here[1], after[0] - here[0])
        turns.append(abs((b - a + math.pi) % (2 * math.pi) - math.pi))
    return turns


class TestShallowCrease:
    """Upstream takes two faces meeting within 0.1 rad as tangent: a blend
    passes over the edge between them and leaves it sharp."""

    # a plate whose top side bends by about one degree at (9.1, 8)
    outline = [(0, 0), (19, 0), (19, 6), (9.1, 8), (0, 10)]

    def plate(self):
        return extrude(Polygon(*self.outline, align=None), 3)

    def test_fillet_passes_over_a_shallow_corner(self):
        plate = self.plate()
        rounded = fillet(plate.edges().filter_by(Axis.Z), 2)
        assert rounded.is_valid
        # four corners rounded, the shallow one left sharp
        assert len(rounded.faces()) == 7 + 4
        corner = [
            e
            for e in rounded.edges().filter_by(Axis.Z)
            if (e.center() - Vector(9.1, 8, 1.5)).length < 1e-6
        ]
        assert len(corner) == 1
        cut = sum(
            4 * (math.tan(t / 2) - t / 2) for t in _turns(self.outline) if t > 0.1
        )
        assert rounded.volume == pytest.approx(plate.volume - 3 * cut, rel=1e-9)

    def test_chamfer_passes_over_a_shallow_corner(self):
        plate = self.plate()
        cut = chamfer(plate.edges().filter_by(Axis.Z), 1)
        assert cut.is_valid
        assert len(cut.faces()) == 7 + 4

    def test_crease_just_over_the_limit_is_rounded(self):
        half = math.radians(6.0) / 2
        outline = [(0, 0), (20, 0), (20, 10), (10, 10 + 10 * math.tan(half)), (0, 10)]
        plate = extrude(Polygon(*outline, align=None), 3)
        rounded = fillet(plate.edges().filter_by(Axis.Z), 2)
        assert len(rounded.faces()) == 7 + 5


class TestFrenetSweepOfCircles:
    """A section of circles centred on the path and square to it looks the
    same however it is turned about the path: a Frenet sweep of it is the
    sweep in any frame, along any path."""

    # a spline that bends one way, then the other, and climbs: neither
    # planar nor a helix
    points = [(0, 0, 0), (20, 0, 5), (40, 6, 20), (60, 4, 18), (80, 10, 10)]

    def test_tube(self):
        path = Edge.make_spline(self.points)
        plane = Plane(origin=self.points[0], z_dir=path.tangent_at(0))
        tube = sweep(Circle(2).moved(plane.location), path=path, is_frenet=True)
        assert tube.is_valid
        assert tube.volume == pytest.approx(math.pi * 4 * path.length, rel=1e-6)
        assert tube.area == pytest.approx(
            2 * math.pi * 2 * path.length + 2 * math.pi * 4, rel=1e-6
        )

    def test_hollow_tube(self):
        path = Edge.make_spline(self.points)
        plane = Plane(origin=self.points[0], z_dir=path.tangent_at(0))
        ring = Circle(2).moved(plane.location) - Circle(1).moved(plane.location)
        tube = sweep(ring, path=path, is_frenet=True)
        assert tube.is_valid
        assert tube.volume == pytest.approx(math.pi * 3 * path.length, rel=1e-6)

    def test_tilted_circle_is_still_refused(self):
        """Tilted against the path, the circle's turn about it shows: the
        kernel has no Frenet frame to carry it in"""
        path = Edge.make_spline(self.points)
        chord = Vector(self.points[1]) - Vector(self.points[0])
        plane = Plane(origin=self.points[0], z_dir=chord)
        with pytest.raises(KernelGapError):
            sweep(Circle(2).moved(plane.location), path=path, is_frenet=True)
