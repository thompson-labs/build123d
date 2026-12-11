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


class TestLocationFromMatrix:
    """A placement given as a 4x4 matrix (a rotation in the first three
    columns, a translation in the fourth) becomes a Location, and a Location
    gives its matrix back. Only rigid placements are Locations."""

    # a quarter turn about Z, then a move to (5, 6, 7)
    ROWS = [[0, -1, 0, 5], [1, 0, 0, 6], [0, 0, 1, 7]]

    @pytest.mark.parametrize(
        "matrix",
        [
            ROWS,
            ROWS + [[0, 0, 0, 1]],
            tuple(tuple(row) for row in ROWS),
            Matrix(ROWS),
        ],
        ids=["3x4", "4x4", "tuples", "Matrix"],
    )
    def test_rigid_matrix(self, matrix):
        location = Location(matrix)
        assert location == Location((5, 6, 7), (0, 0, 90))
        box = location * Box(1, 2, 3, align=Align.MIN)
        bbox = box.bounding_box()
        assert tuple(bbox.min) == pytest.approx((3, 6, 7))
        assert tuple(bbox.max) == pytest.approx((5, 7, 10))

    def test_keyword(self):
        assert Location(matrix=self.ROWS) == Location((5, 6, 7), (0, 0, 90))

    def test_round_trip(self):
        location = Location((1, 2, 3), (10, 20, 30))
        matrix = location.to_matrix()
        assert isinstance(matrix, Matrix)
        assert [matrix[3, c] for c in range(4)] == [0, 0, 0, 1]
        assert Location(matrix) == location
        rows = [[matrix[r, c] for c in range(4)] for r in range(4)]
        assert Location(rows) == location
        assert [matrix[r, 3] for r in range(3)] == pytest.approx([1, 2, 3])

    def test_rotation_written_to_six_places(self):
        """A rotation of 45 degrees about Z written out to six decimal places
        is a placement too, made exactly orthonormal"""
        c = 0.707107
        location = Location([[c, -c, 0, 0], [c, c, 0, 0], [0, 0, 1, 0]])
        assert location.orientation.Z == pytest.approx(45, abs=1e-4)
        rows = [[location.to_matrix()[r, k] for k in range(3)] for r in range(3)]
        for i in range(3):
            for j in range(3):
                dot = sum(rows[k][i] * rows[k][j] for k in range(3))
                assert dot == pytest.approx(1.0 if i == j else 0.0, abs=1e-12)

    @pytest.mark.parametrize(
        "rows, words",
        [
            ([[2, 0, 0, 0], [0, 2, 0, 0], [0, 0, 2, 0]], "scales by 2"),
            ([[2, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], "unevenly"),
            ([[1, 0.5, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], "shears"),
            ([[-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], "mirrors"),
            ([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]], "flattens"),
            (
                [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0.1, 1]],
                "last row",
            ),
            ([[1, 0, 0], [0, 1, 0], [0, 0, 1]], "4x4 or 3x4"),
        ],
        ids=["scale", "uneven-scale", "shear", "mirror", "projection", "perspective", "3x3"],
    )
    def test_not_a_placement(self, rows, words):
        with pytest.raises(ValueError, match=words):
            Location(rows)

    def test_points_are_still_positions(self):
        assert Location([1, 2, 3]) == Location((1, 2, 3))
        assert Location((1, 2, 3), (0, 0, 90)).position == Vector(1, 2, 3)

    def test_validity_check(self):
        """Shape.is_valid is the public validity check"""
        assert Box(1, 2, 3).is_valid is True


class TestTessellationTolerance:
    """Shape.tessellate takes its tolerance relative to the size of each
    solid, as stock build123d (OpenCASCADE's relative deflection) and the
    exporters do, so a default mesh has as many triangles whatever the size
    of the model; taken as a length it meshed a sphere of radius 500 into
    about 190 000 triangles, where OpenCASCADE makes about 10 000."""

    @pytest.mark.parametrize("radius", [1, 25, 500])
    def test_sphere_mesh_size(self, radius):
        vertices, triangles = Sphere(radius).tessellate(1e-3, 0.1)
        assert 5_000 < len(triangles) < 20_000
        # every triangle within the tolerance, as a fraction of the size
        worst = max(
            radius - (vertices[a] + vertices[b] + vertices[c]).length / 3
            for a, b, c in triangles
        )
        assert 0 < worst <= 1e-3 * 2 * radius

    def test_same_count_at_any_scale(self):
        counts = {len(Torus(4 * size, size).tessellate(1e-3)[1]) for size in (0.5, 10, 400)}
        assert len(counts) == 1

    def test_same_mesh_as_the_exporters(self, tmp_path):
        part = Torus(20, 5)
        export_stl(part, tmp_path / "part.stl")
        written = (tmp_path / "part.stl").read_bytes()
        assert int.from_bytes(written[80:84], "little") == len(part.tessellate(1e-3)[1])
