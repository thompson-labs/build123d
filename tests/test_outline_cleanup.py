"""
Cleaning outlines, tracing lines, fusing wires and hidden lines

name: test_outline_cleanup.py
by:   Gumyr
date: December 10, 2026

desc:
    How a cleaned sketch joins the smooth runs of its splines, how trace lays
    the band of a straight line, how a fuse of edges keeps a wire, and how a
    hidden line partly under a visible one is drawn.

license:

    Copyright 2026 Gumyr

    Licensed under the Apache License, Version 2.0 (the "License");
    you may not use this file except in compliance with the License.
    You may obtain a copy of the License at

        http://www.apache.org/licenses/LICENSE-2.0

    Unless required by applicable law or agreed to in writing, software
    distributed under the License is distributed on an "AS IS" BASIS,
    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
    See the License for the specific language governing permissions and
    limitations under the License.

"""

import math

import pytest

from build123d import (
    Align,
    BuildSketch,
    Box,
    Curve,
    Edge,
    Face,
    GeomType,
    Line,
    Mode,
    Plane,
    Pos,
    TangentArc,
    Text,
    Wire,
    mirror,
    trace,
)


def _types(shape):
    found: dict[str, int] = {}
    for edge in shape.edges():
        found[edge.geom_type.name] = found.get(edge.geom_type.name, 0) + 1
    return found


class TestCleanJoinsSmoothSplines:
    def test_glyph_runs_become_one_spline_each(self):
        """The quadratic Beziers of a glyph between its corners are joined
        into one B-spline each, exactly"""
        raw = Text("2", font_size=10, align=(Align.MIN, Align.MIN))
        with BuildSketch() as two:
            Text("2", font_size=10, align=(Align.MIN, Align.MIN))
        assert len(raw.edges()) == 18
        assert _types(two.sketch) == {"BSPLINE": 4, "LINE": 6}
        assert two.sketch.area == pytest.approx(raw.area, rel=1e-12)
        assert sum(e.length for e in two.sketch.edges()) == pytest.approx(
            sum(e.length for e in raw.edges()), rel=1e-9
        )

    def test_corner_between_splines_is_kept(self):
        """Two Beziers meeting at an angle stay apart"""
        corner = Face(
            Wire(
                [
                    Edge.make_bezier((0, 0), (2, -1), (4, 0)),
                    Edge.make_bezier((4, 0), (5, 3), (2, 4)),
                    Edge.make_line((2, 4), (0, 0)),
                ]
            )
        )
        assert len(corner.clean().edges()) == 3

    def test_smooth_join_of_two_beziers(self):
        """Two Beziers with one tangent direction where they meet, at any
        speed, become one spline; the area is unchanged"""
        for speed in (0.5, 1.0, 3.0):
            face = Face(
                Wire(
                    [
                        Edge.make_bezier((0, 0), (2, -1), (4, 0)),
                        Edge.make_bezier((4, 0), (4 + 2 * speed, speed), (2, 6)),
                        Edge.make_line((2, 6), (0, 0)),
                    ]
                )
            )
            cleaned = face.clean()
            assert _types(cleaned) == {"BSPLINE": 1, "LINE": 1}
            assert cleaned.area == pytest.approx(face.area, rel=1e-12)

    def test_closed_smooth_loop_keeps_second_vertex(self):
        """A loop smooth all round becomes one closed spline whose vertex is
        where its first two curves met"""
        raw = Text("o", font_size=10, align=(Align.MIN, Align.MIN))
        with BuildSketch() as letter:
            Text("o", font_size=10, align=(Align.MIN, Align.MIN))
        wires = [raw.faces()[0].outer_wire(), *raw.faces()[0].inner_wires()]
        expected = sorted(tuple(w.edges()[0] @ 1) for w in wires)
        cleaned = letter.sketch.faces()[0]
        assert len(cleaned.edges()) == 2
        found = sorted(tuple(v) for v in cleaned.vertices())
        for point, want in zip(found, expected):
            assert point == pytest.approx(want, abs=1e-9)

    def test_glyph_bezier_is_not_a_circle(self):
        """A quadratic Bezier is an arc of a parabola, read as a spline even
        when close to a circle"""
        arc = Edge.make_bezier((0, 0), (1, 1e-3), (2, 0))
        assert arc.geom_type in (GeomType.BEZIER, GeomType.BSPLINE)


class TestTrace:
    @pytest.mark.parametrize("end", [(0, 6), (6, 0), (3, 4)])
    def test_straight_line_band_lies_in_xy(self, end):
        band = trace(Edge.make_line((0, 0), end), 0.25, mode=Mode.PRIVATE)
        box = band.bounding_box()
        assert box.min.Z == pytest.approx(0) and box.max.Z == pytest.approx(0)
        assert band.area == pytest.approx(math.hypot(*end) * 0.25)

    def test_closed_band_has_one_line_a_side(self):
        frame = Wire.make_polygon([(-84, 56), (84, 56), (84, -56), (-84, -56)])
        band = trace(frame, 0.25, mode=Mode.PRIVATE)
        assert len(band.faces()) == 1
        assert len(band.edges()) == 8


class TestFusedWire:
    def test_fuse_keeps_a_wire(self):
        """A wire fused with edges stays a wire of its pieces"""
        arc = TangentArc((0, 0), (1, 0.75), tangent=(1, 0))
        arrow = arc + mirror(arc, Plane.XZ)
        assert isinstance(arrow, Wire)
        stem = Line((0, -2), (0, 2))
        fused = Curve() + stem
        fused += Pos(0, 0) * arrow
        assert len(fused.wires()) == 1
        assert len(fused.edges()) == 4


class TestHiddenLines:
    def test_hidden_line_partly_under_visible_one(self, monkeypatch):
        """A hidden line that runs on under a visible one is drawn whole, even
        when it comes in pieces split where the visible line ends"""
        from build123d.topology import _hidden_lines

        lines = _hidden_lines.ViewLines()
        lines.visible = [Edge.make_line((0, 0), (0, 10))]
        lines.hidden = [
            Edge.make_line((0, 5), (0, 10)),
            Edge.make_line((0, 10), (0, 12)),
        ]
        monkeypatch.setattr(_hidden_lines, "view_lines", lambda *args: lines)
        visible, hidden = Box(1, 1, 1).drawing_view((0, -10, 0), look_at=(0, 0, 0))
        assert len(visible) == 1
        assert len(hidden) == 1
        assert hidden[0].length == pytest.approx(7)

    def test_hidden_piece_wholly_under_visible_line_is_dropped(self, monkeypatch):
        from build123d.topology import _hidden_lines

        lines = _hidden_lines.ViewLines()
        lines.visible = [Edge.make_line((0, 0), (0, 10))]
        lines.hidden = [Edge.make_line((0, 2), (0, 8))]
        monkeypatch.setattr(_hidden_lines, "view_lines", lambda *args: lines)
        _visible, hidden = Box(1, 1, 1).drawing_view((0, -10, 0), look_at=(0, 0, 0))
        assert len(hidden) == 0
