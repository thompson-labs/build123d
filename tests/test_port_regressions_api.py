"""
Regression tests for API behaviour that stock build123d leaves to
OpenCASCADE and the solidcore port defines, or tells the caller it cannot.

Each test is a minimal repro written in build123d's own terms.
"""

import warnings

import pytest

from build123d import *


def _chamfer_warnings(make):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        make()
    return [w for w in caught if "chamfer lengths" in str(w.message)]


class TestAsymmetricChamferWithoutReference:
    """Which face (in 2D, which edge) of a corner gets ``length`` of an
    asymmetric chamfer follows the kernel's order when no reference is given,
    and that order is not OpenCASCADE's: chamfering each edge of
    Box(10, 20, 30) with 1 and 3, the two put the lengths on opposite faces
    at 5 of the 12 edges. Such a call warns, once, at the caller's line."""

    def test_solid_chamfer(self):
        box = Box(10, 20, 30)
        caught = _chamfer_warnings(lambda: box.chamfer(1, 3, box.edges()))
        assert len(caught) == 1
        message = str(caught[0].message)
        assert "not defined" in message and "OpenCASCADE" in message
        assert "face=" in message
        assert caught[0].category is UserWarning
        assert caught[0].filename == __file__

    def test_solid_chamfer_with_face_or_equal_lengths(self):
        box = Box(10, 20, 30)
        top = box.faces().sort_by(Axis.Z)[-1]
        assert not _chamfer_warnings(lambda: box.chamfer(1, 3, top.edges(), top))
        assert not _chamfer_warnings(lambda: box.chamfer(1, 1, box.edges()))
        assert not _chamfer_warnings(lambda: box.chamfer(1, None, box.edges()))

    def test_algebra_chamfer(self):
        box = Box(10, 20, 30)
        caught = _chamfer_warnings(lambda: chamfer(box.edges(), 1, 3))
        assert len(caught) == 1
        assert "reference=" in str(caught[0].message)
        assert caught[0].filename == __file__
        # an angle gives the second length
        assert len(_chamfer_warnings(lambda: chamfer(box.edges(), 1, angle=30))) == 1
        assert not _chamfer_warnings(lambda: chamfer(box.edges(), 1, angle=45))
        top = box.faces().sort_by(Axis.Z)[-1]
        assert not _chamfer_warnings(
            lambda: chamfer(top.edges(), 1, 3, reference=top)
        )

    def test_builder_chamfer(self):
        def build():
            with BuildPart() as part:
                Box(10, 20, 30)
                chamfer(part.edges().group_by(Axis.Z)[-1], 1, 3)

        caught = _chamfer_warnings(build)
        assert len(caught) == 1
        assert caught[0].filename == __file__

    def test_sketch_chamfer(self):
        """Once for the call, though the sketch has two faces"""
        sketch = Rectangle(20, 10) + Pos(30, 0) * Rectangle(10, 10)
        caught = _chamfer_warnings(lambda: chamfer(sketch.vertices(), 1, 2))
        assert len(caught) == 1
        assert "which edge" in str(caught[0].message)
        face = sketch.faces()[0]
        caught = _chamfer_warnings(lambda: face.chamfer_2d(1, 2, face.vertices()))
        assert len(caught) == 1
        assert "edge=" in str(caught[0].message)

    def test_wire_chamfer(self):
        """Along a wire ``length`` is on the edge before each corner, as in
        OpenCASCADE, except where a closed wire starts and ends"""
        wire = Polyline((0, 0), (10, 0), (12, 8), (-3, 6), close=True)
        inner = [v for v in wire.vertices() if v.X == 10]
        assert not _chamfer_warnings(lambda: chamfer(inner, 1, 3))
        assert len(_chamfer_warnings(lambda: chamfer(wire.vertices(), 1, 3))) == 1
