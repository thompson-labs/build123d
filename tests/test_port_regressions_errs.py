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


def _helical_groove_path(radius=7.0, pitch=0.8, pieces=12):
    """One turn of a helix as cubic Bezier pieces"""
    step = 2 * math.pi / pieces
    reach = 4 / 3 * math.tan(step / 4) * radius
    edges = []
    for i in range(pieces):
        a0, a1 = i * step, (i + 1) * step
        z0, z1 = pitch * a0 / (2 * math.pi), pitch * a1 / (2 * math.pi)
        p0 = Vector(radius * math.cos(a0), radius * math.sin(a0), z0)
        p3 = Vector(radius * math.cos(a1), radius * math.sin(a1), z1)
        t0 = Vector(-math.sin(a0), math.cos(a0), (z1 - z0) / (3 * reach))
        t1 = Vector(-math.sin(a1), math.cos(a1), (z1 - z0) / (3 * reach))
        edges.append(Edge.make_bezier(p0, p0 + t0 * reach, p3 - t1 * reach, p3))
    return Wire(edges)


class TestSmoothEdgeTest:
    def test_creases_of_a_helical_groove(self):
        """Telling a crease from a smooth edge, which a fillet does for the
        edges running on from those it rounds, looks for the point of each
        face nearest the edge. Where that search fails on a face cut by a
        helical groove, the edge is judged by the face's normal at the
        point instead of failing the fillet."""
        from build123d.topology.three_d import _is_smooth

        path = _helical_groove_path()
        start = path.edges()[0]
        section = Plane(origin=start.position_at(0), z_dir=start.tangent_at(0)) * Circle(0.35)
        groove = sweep(section, path=path, is_frenet=False)
        drum = Pos(0, 0, -1) * Cylinder(7.2, 3.8, align=(Align.CENTER, Align.CENTER, Align.MIN))
        body = drum - groove
        judged = [_is_smooth(edge.wrapped) for edge in body.edges()]
        # the groove's lips are creases; the joins of its pieces are smooth
        assert not all(judged) and any(judged)


class TestBooleanMakingAnInvalidBody:
    """A boolean whose result fails the kernel's validity check, made from
    operands that pass it, is the kernel's failure, not its input's: it
    is a ``KernelGapError`` naming the boolean, not a ``ValueError`` an
    author reads as a fault in their own shapes. The kernel's failure is
    stood in for, as the shapes that provoke it are large."""

    @staticmethod
    def _failing(kind):
        from build123d.topology import shape_core
        from build123d.topology._kernel import KernelRefusalError

        def boolean(*_args, **_kwargs):
            error = KernelRefusalError(
                "boolean: the body is not a closed solid facing out"
            )
            error.kind = kind
            raise error

        return shape_core, boolean

    def test_invalid_result_of_valid_operands(self, monkeypatch):
        shape_core, boolean = self._failing("NotSolidBecause")
        monkeypatch.setattr(shape_core, "_kernel_boolean", boolean)
        with pytest.raises(KernelGapError) as info:
            Box(2, 2, 2) - Pos(1, 1, 1) * Box(2, 2, 2)
        assert info.value.operation == "boolean"
        assert "NotSolidBecause" in str(info.value)

    def test_other_refusals_stay_value_errors(self, monkeypatch):
        shape_core, boolean = self._failing("NoRoom")
        monkeypatch.setattr(shape_core, "_kernel_boolean", boolean)
        with pytest.raises(ValueError):
            Box(2, 2, 2) - Pos(1, 1, 1) * Box(2, 2, 2)


def _plate_with_lobe():
    """A plate with a disc on its top edge: the disc's wall meets one side of
    the plate tangentially (x = 24) and cuts through the other (x = -20)"""
    plate = Pos(2, 0, -22) * Box(44, 8, 44)
    lobe = Rot(-90, 0, 0) * Cylinder(24, 8)
    return plate + lobe


class TestBlendFailuresThatDoNotDependOnSize:
    """A fillet or chamfer that fails whatever its size must not say "try a
    smaller value": a retry loop that halves the size then runs down to
    nothing. It raises BlendGapError, which is still a ValueError (as the
    failure of a blend that is too large) and a KernelGapError."""

    def test_error_is_both_kinds(self):
        assert issubclass(BlendGapError, ValueError)
        assert issubclass(BlendGapError, KernelGapError)

    @pytest.mark.parametrize("operation", [fillet, chamfer])
    def test_edge_without_a_crease(self, operation):
        """The edge where the disc's wall runs tangentially into the plate's
        side has no crease to blend, at any size."""
        body = _plate_with_lobe()
        tangent = [
            e
            for e in body.edges().filter_by(Axis.Y)
            if abs(e.center().X - 24) < 1e-6 and abs(e.center().Z) < 1e-6
        ]
        assert len(tangent) == 1
        with pytest.raises(BlendGapError) as info:
            operation(tangent, 1)
        message = str(info.value)
        assert "smaller" not in message.replace("a smaller", "")
        assert "will not help" in message
        assert "tangentially" in message
        assert info.value.remedy == "change_input"

    def test_kernel_failure_at_every_size(self):
        """Chamfering the edge where the plate's side cuts the disc's wall
        together with the disc's front rim: the kernel fails to join the
        chamfers at their corner at 1.2, 0.12 and 0.012 alike."""
        body = _plate_with_lobe()
        sharp = [e for e in body.edges().filter_by(Axis.Y) if abs(e.center().X + 20) < 1e-6]
        rim = [e for e in body.edges().filter_by(GeomType.CIRCLE) if e.center().Y < 0]
        with pytest.raises(ValueError) as info:
            chamfer(sharp + rim, 1.2)
        assert isinstance(info.value, BlendGapError)
        message = str(info.value)
        assert "try a smaller" not in message
        assert "fails with length 0.12 and 0.012 too" in message
        assert "fewer of them" in message

    def test_failure_that_depends_on_size_keeps_its_message(self):
        """A round wider than the box is a failure of size: the message still
        says to try a smaller value, and the error is no BlendGapError."""
        with pytest.raises(ValueError, match="try a smaller value") as info:
            fillet(Box(10, 10, 10).edges(), 6)
        assert not isinstance(info.value, KernelGapError)
        with pytest.raises(ValueError, match="try a smaller length") as info:
            chamfer(Box(10, 10, 10).edges(), 6)
        assert not isinstance(info.value, KernelGapError)
