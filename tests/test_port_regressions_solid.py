"""
Regression tests for revolving profiles that come very near the axis.

Each test is a minimal repro, written in build123d's own terms.
"""

import math

import pytest

from build123d import *
from build123d.topology._kernel import KernelGapError


def _outline(gap: float) -> list[tuple[float, float]]:
    """(x, z) corners of a closed outline whose inner edge runs ``gap`` from
    the Z axis"""
    return [(gap, -9), (9.5, -2), (12, 0), (gap, 0)]


def _profile(gap: float) -> Face:
    return Face(Wire.make_polygon([(x, 0, z) for x, z in _outline(gap)]))


def _turned_volume(gap: float) -> float:
    """Pappus: a full turn about Z sweeps 2 pi times the outline's first
    moment about the axis, the integral of x over its area"""
    pts = _outline(gap)
    moment = 0.0
    for (x0, z0), (x1, z1) in zip(pts, pts[1:] + pts[:1]):
        moment += (x0 + x1) * (x0 * z1 - x1 * z0) / 6
    return 2 * math.pi * abs(moment)


class TestRevolveNearAxis:
    @pytest.mark.parametrize("gap", [1e-6])
    def test_point_just_off_axis_is_refused(self, gap):
        """A profile point a hair off the axis turns into circles shorter
        than the kernel's edge tolerance, and the solid it makes fails the
        kernel's check: refused, not returned invalid."""
        with pytest.raises(KernelGapError, match="revolve-near-axis"):
            Solid.revolve(_profile(gap), 360, Axis.Z)

    @pytest.mark.parametrize("gap", [1e-4, 1e-5, 2e-6])
    def test_point_near_axis_is_kept(self, gap):
        """Circles a few micrometres round are still the kernel's to make"""
        solid = Solid.revolve(_profile(gap), 360, Axis.Z)
        assert solid.is_valid
        assert solid.volume == pytest.approx(_turned_volume(gap), rel=1e-9)
        assert len(solid.faces()) == 4

    def test_point_on_axis_is_kept(self):
        solid = Solid.revolve(_profile(0.0), 360, Axis.Z)
        assert solid.is_valid
        assert solid.volume == pytest.approx(_turned_volume(0.0), rel=1e-9)

    def test_point_clear_of_axis_is_kept(self):
        solid = Solid.revolve(_profile(0.5), 360, Axis.Z)
        assert solid.is_valid
        assert solid.volume == pytest.approx(_turned_volume(0.5), rel=1e-9)

    def test_builder_refuses_too(self):
        with pytest.raises(KernelGapError, match="revolve-near-axis"):
            with BuildPart():
                with BuildSketch(Plane.XZ):
                    Polygon((1e-6, -9), (9.5, -2), (12, 0), (1e-6, 0), align=None)
                revolve(axis=Axis.Z)


class TestSplineIsNotACircle:
    @pytest.mark.parametrize("minor, span", [(0.8, 0.3), (0.5, 0.2)])
    def test_short_spline_near_a_circle(self, minor, span):
        """A short polynomial spline through points of an ellipse stays
        within 1e-4 of some circle, but it is no circle: its geom_type stays
        BSPLINE, as upstream, so selecting edges by type finds it."""
        points = [
            (math.cos(a), minor * math.sin(a), 0)
            for a in (span * (k / 3 - 1) for k in range(7))
        ]
        edge = Edge.make_spline(points)
        assert edge.geom_type == GeomType.BSPLINE

    def test_chamfered_rims_stay_circles(self):
        """The kernel keeps a chamfered rim as a close polynomial spline; it
        still reads as the circle it is"""
        part = chamfer(Cylinder(5, 10).edges(), 1)
        circles = part.edges().filter_by(GeomType.CIRCLE)
        assert sorted(round(e.radius, 6) for e in circles) == [4, 4, 5, 5]
