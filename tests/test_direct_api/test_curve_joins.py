"""
Curves measured and joined as upstream does: centroids of splines with
knots, smooth splines joined in face loops and closed wires, hyperbolas
read as such, and a sweep with walls per path curve.

license:

    Copyright 2025 Gumyr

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

import pytest

from build123d import (
    Axis,
    BlendCurve,
    BuildLine,
    BuildSketch,
    CenterArc,
    CenterOf,
    Edge,
    Bezier,
    Circle,
    Curve,
    GeomType,
    Helix,
    HyperbolicCenterArc,
    Line,
    Plane,
    Pos,
    RadiusArc,
    Spline,
    make_face,
    mirror,
    sweep,
)


def test_centroid_of_a_spline_with_a_knot():
    """The blend and the spline it runs into are one edge with a C1 knot;
    its centroid, integrated span by span, is that of the two pieces"""
    with BuildLine() as line:
        arc = CenterArc((0, 0), 5, 135, -135)
        spline = Spline((0, -5), (-3, -8), (0, -11))
        blend = BlendCurve(arc, spline, tangent_scalars=(2, 5))
    joined = max(line.line.edges(), key=lambda e: e.length)
    pieces = [spline, blend]
    total = sum(p.length for p in pieces)
    expected = sum((p.center(CenterOf.MASS) * p.length for p in pieces[1:]), pieces[0].center(CenterOf.MASS) * pieces[0].length) / total
    assert joined.length == pytest.approx(total, rel=1e-9)
    assert (joined.center(CenterOf.MASS) - expected).length < 1e-9


def test_face_joins_smooth_splines():
    """Mirrored Beziers meeting square to the mirror run on smoothly, and the
    face's clean joins them, as it joins the two halves of the base line"""
    with BuildSketch() as club:
        with BuildLine():
            l0 = Line((0, -188), (76, -188))
            b0 = Bezier(l0 @ 1, (61, -185), (33, -173), (17, -81))
            b1 = Bezier(b0 @ 1, (49, -128), (146, -145), (167, -67))
            b2 = Bezier(b1 @ 1, (187, 9), (94, 52), (32, 18))
            Bezier(b2 @ 1, (92, 57), (113, 188), (0, 188))
            mirror(about=Plane.YZ)
        make_face()
    assert len(club.sketch.edges()) == 8
    assert club.sketch.area == pytest.approx(71447.8, abs=1e-6)


@pytest.mark.parametrize("turn, edges", [(0.0, 2), (1e-7, 3)])
def test_face_joins_splines_only_where_tangents_agree(turn, edges):
    """Where a loop's splines meet with their tangents a little apart (more
    than OCCT's angular precision) a boolean leaves them two edges"""
    first = Bezier((0, 0), (5, 0), (10, 5), (10, 10))
    second = Bezier((10, 10), (0, 12), (-5, turn * 5), (0, 0))
    face = make_face(Curve([first, second])) - Pos(4, 3) * Circle(1)
    assert len(face.edges()) == edges


def test_closed_wire_joins_splines_through_its_start():
    powerup = Spline(
        (0, 0, 0), (50, 0, 50), (100, 0, 0), tangents=((1, 0, 0), (1, 0, 0))
    )
    corner = RadiusArc(powerup @ 1, (100, 60, 0), -30)
    screw = Helix(75, 150, 15, center=(75, 40, 15), direction=(-1, 0, 0))
    track = Curve() + (powerup + corner + screw)
    track += Spline(corner @ 1, screw @ 0, tangents=(corner % 1, screw % 0))
    track += Spline(screw @ 1, (-100, 30, 10), powerup @ 0, tangents=(screw % 1, powerup % 0))
    assert sorted(e.geom_type.name for e in track.edges()) == sorted(
        ["CIRCLE", "BSPLINE"]
    )


def test_hyperbola_type():
    arc = HyperbolicCenterArc((0, 0), 2, 1, 0, arc_size=90)
    assert arc.geom_type == GeomType.HYPERBOLA
    assert arc.reversed().geom_type == GeomType.HYPERBOLA
    assert arc.mirror(Plane.YZ).geom_type == GeomType.HYPERBOLA
    limited = HyperbolicCenterArc((0, 0), 2, 1, 0, arc_size=Axis((0, 1), (1, 0)))
    assert limited.geom_type == GeomType.HYPERBOLA
    # a weighted span made from poles is a spline, though it is a hyperbola
    poles = Edge.make_bspline(
        [(0, 0), (1, 1), (2, 0)], [0, 0, 0, 1, 1, 1], degree=2, weights=[1, 2, 1]
    )
    assert poles.geom_type == GeomType.BSPLINE


def test_sweep_has_a_wall_per_path_curve():
    arc = RadiusArc((0, 0), (10, 10), 20)
    spline = Spline(arc @ 1, (20, 30), (30, 30), tangents=(arc % 1, (0, -1)))
    path = arc + spline + Line(spline @ 1, (30, 0))
    pipe = sweep((path ^ 0) * Circle(1), path)
    kinds = sorted(f.geom_type.name for f in pipe.faces())
    assert kinds == ["BSPLINE", "CYLINDER", "PLANE", "PLANE", "TORUS"]
    assert pipe.is_valid
    assert pipe.volume == pytest.approx(252.2426, rel=1e-5)
