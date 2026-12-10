"""
Regression tests for the identity of sub-shapes an operation leaves alone.

Upstream, a face, edge or vertex that a fillet, chamfer, boolean or split
does not touch is the same shape in the result: it is `is_same`, `==`, `in`
and hashes like the one collected before the operation. Code that changes a
part step by step and finds what it collected earlier in the new part relies
on it. The expected counts are those upstream gives.

Each test is a minimal repro, written in build123d's own terms.
"""

import copy
import math

import pytest

import solidcore_py
from build123d import *
from build123d.topology import _kernel as kernel
from build123d.topology._kernel import KernelGapError
from build123d.topology.three_d import _is_smooth


def _top_front(part):
    """The box edge along X at the top front"""
    return part.edges().filter_by(Axis.X).group_by(Axis.Z)[-1].sort_by(Axis.Y)[0]


def _found(before, after, kind):
    """How many of ``before``'s sub-shapes of ``kind`` are in ``after``, each
    way of asking: is_same, ==, in, and as set members"""
    old = getattr(before, kind)()
    new = getattr(after, kind)()
    return (
        sum(any(a.is_same(b) for b in new) for a in old),
        sum(any(a == b for b in new) for a in old),
        sum(a in new for a in old),
        len(set(old) & set(new)),
    )


def _kept(before, after):
    """(faces, edges, vertices) of ``before`` still in ``after``, checking
    that every way of asking agrees"""
    counts = []
    for kind in ("faces", "edges", "vertices"):
        ways = _found(before, after, kind)
        assert len(set(ways)) == 1, (kind, ways)
        counts.append(ways[0])
    return tuple(counts)


class TestKeptThroughOperations:
    def test_fillet(self):
        """Rounding one edge of a box rebuilds the two faces along it, the
        two at its ends, the four edges meeting it and its two vertices; the
        bottom and back faces, seven edges and six vertices are untouched."""
        box = Box(10, 10, 10)
        assert _kept(box, fillet(_top_front(box), 1)) == (2, 7, 6)
        assert _kept(box, box.fillet(1, [_top_front(box)])) == (2, 7, 6)

    def test_chamfer(self):
        box = Box(10, 10, 10)
        assert _kept(box, chamfer(_top_front(box), 1)) == (2, 7, 6)

    def test_bottom_back_edge_still_found(self):
        box = Box(10, 10, 10)
        bottom_back = box.edges().filter_by(Axis.X).group_by(Axis.Z)[0].sort_by(Axis.Y)[-1]
        rounded = fillet(_top_front(box), 1)
        assert any(bottom_back.is_same(e) for e in rounded.edges())
        assert bottom_back in rounded.edges()
        twin = [e for e in rounded.edges() if e == bottom_back][0]
        assert hash(twin) == hash(bottom_back)
        assert twin.wrapped.body is not bottom_back.wrapped.body

    def test_cylinder_rim(self):
        cylinder = Cylinder(5, 10)
        top = cylinder.edges().sort_by(Axis.Z)[-1]
        assert _kept(cylinder, fillet(top, 1)) == (1, 1, 1)

    @pytest.mark.parametrize(
        "tool, kept",
        [
            (Pos(5, 5, 5) * Box(2, 2, 2), (3, 9, 7)),  # a corner notched
            (Cylinder(1, 20), (4, 12, 8)),  # a hole right through
            (Pos(0, 0, 5) * Cylinder(1, 2), (5, 12, 8)),  # a blind hole
        ],
    )
    def test_cut(self, tool, kept):
        box = Box(10, 10, 10)
        assert _kept(box, box - tool) == kept
        assert _kept(box, box.cut(tool)) == kept

    def test_fuse(self):
        box = Box(10, 10, 10)
        assert _kept(box, box + Pos(0, 0, 6) * Box(2, 2, 2)) == (5, 12, 8)
        assert _kept(box, box.fuse(Pos(0, 0, 6) * Box(2, 2, 2))) == (5, 12, 8)

    def test_fuse_apart_keeps_the_solid(self):
        box = Box(10, 10, 10)
        both = box + Pos(20, 0, 0) * Box(2, 2, 2)
        assert _kept(box, both) == (6, 12, 8)
        assert sum(box.solids()[0] == s for s in both.solids()) == 1
        assert sum(box.shells()[0] == s for s in both.shells()) == 1

    def test_fuse_merging_faces_rebuilds_around_them(self):
        """Upstream's boolean leaves merging the faces on one surface to
        UnifySameDomain, which rebuilds each merged face's boundary and the
        faces along it: here every face of the box touches a merged one."""
        box = Box(10, 10, 10)
        assert _kept(box, box + Pos(5, 0, 0) * Box(10, 10, 10)) == (0, 0, 0)

    def test_split(self):
        box = Box(10, 10, 10)
        top = split(box, Plane.XY.offset(2))
        assert _kept(box, top) == (1, 4, 4)

    def test_cuts_one_after_another(self):
        box = Box(10, 10, 10)
        once = box - Pos(5, 5, 5) * Box(2, 2, 2)
        twice = once - Pos(-5, -5, -5) * Box(2, 2, 2)
        assert _kept(box, twice) == (0, 6, 6)
        assert _kept(once, twice) == (6, 18, 13)

    def test_new_and_rebuilt_are_not_the_same(self):
        """Only what the operation left alone is carried: the rest of the
        result is new, and nothing in it is the same as two inputs"""
        box = Box(10, 10, 10)
        rounded = fillet(_top_front(box), 1)
        fresh = [e for e in rounded.edges() if e not in box.edges()]
        assert len(fresh) == 15 - 7
        assert len(set(rounded.edges())) == 15
        assert len(set(rounded.edges()) | set(box.edges())) == 12 + 15 - 7


class TestPlacementAndCopies:
    def test_moved_is_not_the_same(self):
        box = Box(10, 10, 10)
        assert _kept(box, box.moved(Location((1, 0, 0)))) == (0, 0, 0)
        assert _kept(box, Pos(1, 0, 0) * box) == (0, 0, 0)

    def test_moved_then_rounded(self):
        """A located part's untouched sub-shapes are the located ones"""
        placed = Pos(1, 2, 3) * Box(10, 10, 10)
        assert _kept(placed, fillet(_top_front(placed), 1)) == (2, 7, 6)

    def test_copies(self):
        box = Box(10, 10, 10)
        assert _kept(box, copy.copy(box)) == (6, 12, 8)
        assert _kept(box, copy.deepcopy(box)) == (0, 0, 0)


class TestStepByStep:
    """The pattern that relies on it: collect edges, then change the part one
    edge at a time, finding each collected edge in the part as it is now"""

    @staticmethod
    def _rounded_by(find):
        part = Box(10, 10, 10)
        done = 0
        for edge in part.edges().filter_by(Axis.Z):
            match = find(part, edge)
            if match is not None:
                part = part.fillet(1, [match])
                done += 1
        return done, part

    @pytest.mark.parametrize(
        "find",
        [
            lambda part, edge: next((c for c in part.edges() if c.is_same(edge)), None),
            lambda part, edge: next((c for c in part.edges() if c == edge), None),
            lambda part, edge: edge if edge in part.edges() else None,
            lambda part, edge: {c: c for c in part.edges()}.get(edge),
            lambda part, edge: edge if edge in set(part.edges()) else None,
        ],
        ids=["is_same", "eq", "in", "dict", "set"],
    )
    def test_each_edge_found(self, find):
        done, part = self._rounded_by(find)
        assert done == 4
        assert len(part.faces()) == 10
        assert part.volume == pytest.approx(1000 - 4 * (1 - math.pi / 4) * 10, rel=1e-6)

    def test_edge_of_the_earlier_part_rounds_this_one(self):
        """Upstream, the collected edge itself is an edge of the new part"""
        part = Box(10, 10, 10)
        for edge in part.edges().filter_by(Axis.Z):
            part = part.fillet(1, [edge])
        assert len(part.faces()) == 10

    def test_edge_of_another_part_is_refused(self):
        part = Box(10, 10, 10)
        other = Box(10, 10, 10)
        with pytest.raises(ValueError):
            part.fillet(1, [other.edges()[0]])

    def test_chamfer_face_of_the_earlier_part(self):
        """An asymmetric chamfer measured from a face collected before an
        earlier chamfer left that face alone"""
        part = Box(10, 10, 10)
        along_y = part.edges().filter_by(Axis.Y)
        bottom_left = along_y.group_by(Axis.Z)[0].sort_by(Axis.X)[0]
        top_right = along_y.group_by(Axis.Z)[-1].sort_by(Axis.X)[-1]
        bottom = part.faces().sort_by(Axis.Z)[0]
        right = part.faces().sort_by(Axis.X)[-1]
        part = part.chamfer(1, 2, [bottom_left], face=bottom)
        part = part.chamfer(1, 2, [top_right], face=right)
        assert len(part.faces()) == 8
        assert part.volume == pytest.approx(1000 - 2 * 10, rel=1e-6)
        # measured 1 down the right face, 2 across the top
        top = part.faces().sort_by(Axis.Z)[-1]
        assert top.bounding_box().max.X == pytest.approx(3)


class TestBuilders:
    def test_build_part_fillet(self):
        with BuildPart() as builder:
            Box(10, 10, 10)
            before = builder.part
            fillet(_top_front(builder.part), 1)
        assert _kept(before, builder.part) == (2, 7, 6)

    def test_build_part_subtract(self):
        with BuildPart() as builder:
            Box(10, 10, 10)
            before = builder.part
            with Locations((5, 5, 5)):
                Box(2, 2, 2, mode=Mode.SUBTRACT)
        assert _kept(before, builder.part) == (3, 9, 7)

    def test_build_part_located(self):
        with BuildPart() as builder:
            with Locations((1, 2, 3)):
                Box(10, 10, 10)
            before = builder.part
            fillet(_top_front(builder.part), 1)
        assert _kept(before, builder.part) == (2, 7, 6)

    def test_build_part_step_by_step(self):
        with BuildPart() as builder:
            Box(10, 10, 10)
            done = 0
            for edge in builder.edges().filter_by(Axis.Z):
                match = [c for c in builder.edges() if c.is_same(edge)]
                if match:
                    fillet(match[0], 1)
                    done += 1
        assert done == 4
        assert len(builder.part.faces()) == 10

    def test_build_part_collected_edges(self):
        with BuildPart() as builder:
            Box(10, 10, 10)
            for edge in builder.edges().filter_by(Axis.Z):
                fillet(edge, 1)
        assert len(builder.part.faces()) == 10

    def test_select_last_unchanged(self):
        with BuildPart() as builder:
            Box(10, 10, 10)
            fillet(builder.edges().group_by(Axis.Z)[-1], 1)
            assert len(builder.edges(Select.LAST)) == 12
            assert len(builder.edges(Select.NEW)) == 12

    def test_sketch_cut(self):
        square = Rectangle(10, 10)
        notched = square - Pos(5, 5) * Rectangle(2, 2)
        assert _kept(square, notched)[1:] == (2, 3)


class TestHash:
    def test_hash_follows_equality(self):
        box = Box(10, 10, 10)
        rounded = fillet(_top_front(box), 1)
        everything = (
            box.faces() + box.edges() + box.vertices()
            + rounded.faces() + rounded.edges() + rounded.vertices()
        )
        for a in everything:
            for b in everything:
                if a == b:
                    assert hash(a) == hash(b)

    def test_hash_does_not_change(self):
        """Identity is given once, when the result is made: a hash taken
        before an operation still holds after it"""
        box = Box(10, 10, 10)
        hashes = {e: hash(e) for e in box.edges()}
        rounded = fillet(_top_front(box), 1)
        assert all(hash(e) == h for e, h in hashes.items())
        assert sum(e in hashes for e in rounded.edges()) == 7
        assert all(hash(e) == h for e, h in hashes.items())


class TestFilletNearTangent:
    def test_probe_falls_back_to_the_normal(self):
        """The test for faces meeting tangentially at an edge asks the kernel
        for the nearest point of each face; where that search fails on the
        face's boundary, the normal there is taken another way rather than
        the fillet failing."""

        class Face:
            def __init__(self, normal, fails):
                self.normal, self.fails = normal, fails

            def closest_point(self, point):
                if self.fails:
                    raise kernel.KernelError("nearest point not found")
                return point, (0.0, 0.0), 0.0

            def normal_at(self, u, v):
                return self.normal

            def normal_at_point(self, point):
                return self.normal

        class Edge:
            interval = (0.0, 1.0)

            def __init__(self, *faces):
                self._faces = faces

            def faces(self):
                return self._faces

            def point_at(self, t):
                return (t, 0.0, 0.0)

        flat, steep = (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)
        assert _is_smooth(Edge(Face(flat, False), Face(flat, True)))
        assert not _is_smooth(Edge(Face(flat, False), Face(steep, True)))

    def test_shallow_crease_refused_as_upstream(self):
        """A crease of one degree all along: upstream fails to round it
        too, and so does the kernel; a plain error, not a gap"""
        a = math.radians(1.0)
        outline = [(-10, 0), (10, 0), (10, 5), (0, 5), (-10, 5 + 10 * math.tan(a))]
        part = extrude(Polygon(*outline, align=None), 4)
        crease = part.edges().filter_by(Axis.Z).filter_by(
            lambda e: abs(e.center().X) < 1e-6 and e.center().Y > 1
        )[0]
        with pytest.raises(ValueError, match="Failed creating a fillet"):
            fillet(crease, 0.05)

    def test_round_too_small_where_crease_fades_is_a_gap(self, monkeypatch):
        """The kernel refuses a round as too small for the faces somewhere
        along a crease that is clear elsewhere, as where a crease fades into
        a tangent join; upstream rounds it, so this is a gap"""

        def refuse(*_args, **_kwargs):
            err = solidcore_py.KernelRefusalError(
                "blend: the round of edge 0 is too small to change the part"
            )
            err.kind = "RoundTooSmall"
            err.fit = {"size": 0.0563, "measure": "radius", "bound": "at_least"}
            raise err

        monkeypatch.setattr(solidcore_py, "blend", refuse)
        box = Box(10, 10, 10)
        with pytest.raises(KernelGapError, match="fillet-fading-crease"):
            box.fillet(0.03, [_top_front(box)])
