"""
Regression tests for failures the solidcore port raised as plain errors where
stock build123d builds the shape, found by running larger modelling workloads.

Each test is a minimal repro written in build123d's own terms. Where the
kernel cannot build the shape the port must say so with a ``KernelGapError``
that names the cause, never a bare failure an author would read as their own
mistake.
"""

import math

import pytest

from build123d import *


def _bent_path():
    # starts straight along X, then turns down sharply: the bend at the start
    # has a radius of 3/8
    return Edge.make_bezier((0, 0, 0), (1, 0, 0), (1.5, 0, -4), (4, 0, -4))


def _section(path, radius):
    plane = Plane(origin=path.position_at(0), z_dir=path.tangent_at(0))
    return plane * Circle(radius)


class TestSweepFold:
    def test_section_inside_the_bend_sweeps(self):
        path = _bent_path()
        body = sweep(_section(path, 0.3), path=path)
        assert body.is_valid
        assert body.volume == pytest.approx(math.pi * 0.3**2 * path.length, rel=1e-3)

    def test_section_past_the_bend_is_a_named_gap(self):
        """A section wider than the path's tightest bend folds its wall
        through itself on the inside of the bend: the kernel refuses that
        body, and the port names why rather than a bare sweep failure."""
        path = _bent_path()
        with pytest.raises(KernelGapError) as info:
            sweep(_section(path, 0.7), path=path)
        assert info.value.operation == "sweep-fold"
        assert "radius 0.374 " in str(info.value)


class TestRoundsTurningRoundAnEdge:
    def test_rim_of_d_shaped_hole(self):
        """Rounding both rim edges of a D-shaped hole: the two rounds meet at
        the sharp edge between the hole's flat and its curved wall, which is
        not rounded. Their mitre can't be joined there; turned round the
        edge, as OCCT does, the round builds."""
        radius, flat = 1.03, 0.75
        half = math.sqrt(radius**2 - flat**2)
        d_shape = Wire(
            [
                Edge.make_three_point_arc((flat, half, 0), (-radius, 0, 0), (flat, -half, 0)),
                Edge.make_line((flat, -half, 0), (flat, half, 0)),
            ]
        )
        disc = Cylinder(3.55, 1.45)
        disc -= Pos(0, 0, -1) * extrude(Face(d_shape), amount=3)
        rim = [e for e in disc.edges() if abs(e.center().Z - 0.725) < 1e-6 and e.length < 7]
        assert len(rim) == 2
        rounded = disc.fillet(0.1, rim)
        assert rounded.is_valid
        # OCCT's volume for the same round
        assert rounded.volume == pytest.approx(52.9556075, rel=1e-6)
        assert rounded.volume < disc.volume
