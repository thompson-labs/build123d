"""
build123d exporters

name: exporters.py
by:   JRMobley
date: March 19th, 2023

desc:
    This python module contains exporters for SVG and DXF file formats.

license:

    Copyright 2023 JRMobley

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

import json
import math
import io
import xml.etree.ElementTree as ET
from copy import copy
from enum import Enum, auto
from io import BytesIO
from os import PathLike, fsdecode
from typing import Any, TypeAlias
from typing import cast as tcast
from warnings import warn

from collections.abc import Callable, Iterable

import svgpathtools as PT
from ezdxf import units as dxf_units
from ezdxf import zoom
from ezdxf.colors import RGB, aci2rgb, rgb2int
from ezdxf.filemanagement import new as new_dxf
from ezdxf.lldxf.const import DXF2004, DXF2013
from ezdxf.math import BSpline as DXFBSpline
from ezdxf.math import Vec2
import numpy as np
from typing_extensions import Self, sentinel

from build123d.build_enums import Unit, GeomType
from build123d.geometry import Color, ColorLike, Vector, VectorLike
from build123d.topology import (
    BoundBox,
    Compound,
    Edge,
    Wire,
    Shape,
)
from build123d.topology import _evaluate
from build123d.topology import _kernel as kernel
from build123d.topology._kernel import KernelGapError, gap, sc
from build123d.build_constants import UNITS_PER_METER

PathSegment: TypeAlias = PT.Line | PT.Arc | PT.QuadraticBezier | PT.CubicBezier
"""A type alias for the various path segment types in the svgpathtools library."""

_INHERIT_COLOR = sentinel("INHERIT_COLOR")
"""Use a shape's color, falling back to the SVG layer default."""

# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------


class Drawing:
    """A base drawing object

    A hidden-line drawing of a shape, seen from ``look_from`` towards
    ``look_at`` with ``look_up`` up the page. The lines are edges in the XY
    plane, in drawing coordinates centred on ``look_at`` (the shape's centre
    by default): ``visible_lines`` holds the visible sharp, smooth and outline
    edges, ``hidden_lines`` the hidden sharp and outline edges.
    """

    def __init__(
        self,
        shape: Shape,
        *,
        look_at: VectorLike | None = None,
        look_from: VectorLike = (1, -1, 1),
        look_up: VectorLike = (0, 0, 1),
        with_hidden: bool = True,
        focus: float | None = None,
    ):
        if focus is not None:
            raise gap("perspective-drawing", "a perspective hidden-line drawing")

        projection_origin = Vector(look_at) if look_at else shape.center()
        projection_dir = Vector(look_from).normalized()

        bodies = kernel.bodies(shape.wrapped, "a hidden-line drawing")
        drawing = sc.hidden_lines(
            bodies,
            tuple(-projection_dir),
            tuple(Vector(look_up).normalized()),
            tangent_edges=True,
            freeform=True,
        )
        if drawing.unsupported:
            warn(
                f"{len(drawing.unsupported)} faces could not be drawn exactly; "
                "their outlines may be missing",
                stacklevel=2,
            )
        offset = (
            projection_origin.dot(Vector(drawing.x_axis)),
            projection_origin.dot(Vector(drawing.y_axis)),
        )

        visible: list[Edge] = []
        hidden: list[Edge] = []
        for line in drawing.lines:
            for piece in line.pieces:
                if piece.covered:
                    # drawn by another piece already
                    continue
                if piece.visibility == "hidden":
                    # hidden smooth edges are left out of a drawing
                    if not with_hidden or line.tangent:
                        continue
                    found = hidden
                else:
                    # an uncertain piece is drawn as visible
                    found = visible
                found.extend(_screen_edges(piece.segments, piece.accuracy, offset))

        # Convert and store the results.
        self.visible_lines = Compound(visible)
        self.hidden_lines = Compound(hidden)


def _screen_edges(
    segments: list[tuple], accuracy: tuple[str, float], offset: tuple[float, float]
) -> list[Edge]:
    """Edges in the XY plane for the segments of a drawn piece"""
    ox, oy = offset

    def point(xy) -> tuple[float, float, float]:
        return (xy[0] - ox, xy[1] - oy, 0.0)

    if (
        accuracy[0] != "analytic"
        and len(segments) > 1
        and all(segment[0] == "line" for segment in segments)
    ):
        # a curve drawn as the polyline through samples of it: one edge
        points = [point(segments[0][1])] + [point(segment[2]) for segment in segments]
        curve = _through_samples(points, accuracy[1])
        return [] if curve is None else [Edge(curve)]

    edges = []
    for segment in segments:
        kind = segment[0]
        try:
            if kind == "line":
                a, b = point(segment[1]), point(segment[2])
                if math.dist(a, b) <= 1e-9:
                    continue
                curve = sc.Curve.line(a, b)
            elif kind == "arc":
                _, centre, radius, start, sweep = segment
                c = point(centre)
                normal = (0.0, 0.0, 1.0 if sweep > 0 else -1.0)
                begin = (
                    c[0] + radius * math.cos(start),
                    c[1] + radius * math.sin(start),
                )
                if abs(sweep) >= 2 * math.pi - 1e-9:
                    x_dir = (math.cos(start), math.sin(start), 0.0)
                    curve = sc.Curve.circle(c, normal, x_dir, radius)
                else:
                    end = start + sweep
                    finish = (
                        c[0] + radius * math.cos(end),
                        c[1] + radius * math.sin(end),
                    )
                    curve = sc.Curve.arc_about(c, normal, (*begin, 0.0), (*finish, 0.0))
            elif kind == "cubic":
                curve = sc.Curve.bezier([point(p) for p in segment[1:5]])
            elif kind == "conic":
                _, a, apex, b, weight = segment
                curve = sc.Curve.bezier(
                    [point(a), point(apex), point(b)], [1.0, weight, 1.0]
                )
            elif kind == "bezier":
                curve = sc.Curve.bezier([point(p) for p in segment[1]])
            else:
                raise ValueError(f"Unknown drawing segment {kind}")
        except kernel.KernelError:
            # a piece too small to make an edge of
            continue
        edges.append(Edge(curve))
    return edges


def _through_samples(points: list[tuple], deviation: float) -> Any:
    """A curve through a drawn curve's samples: a line where they are in
    line, otherwise a smooth spline within a small tolerance of them"""
    ring = np.array(points, dtype=float)
    chord = ring[-1] - ring[0]
    size = float(np.linalg.norm(np.ptp(ring, axis=0)))
    if size <= 1e-9:
        return None
    length = float(np.linalg.norm(chord))
    if length > 1e-9:
        across = np.cross(ring - ring[0], chord / length)
        if float(np.abs(across).max()) <= 1e-9 * max(1.0, size):
            return sc.Curve.line(points[0], points[-1])
    tolerance = max(1e-5 * max(1.0, size), 2 * deviation)
    try:
        return sc.Curve.approximate(points, tolerance, 3)[0]
    except kernel.KernelError:
        return sc.Curve.polyline(points)


# ---------------------------------------------------------------------------
# Edge geometry for the 2D exporters
# ---------------------------------------------------------------------------


def _curve_of(edge: Edge) -> Any:
    """The edge's curve as a free kernel curve in global coordinates,
    running in the edge's direction"""
    return kernel.to_free(edge.wrapped)


def _xyz(point: Any) -> np.ndarray:
    return np.array(tuple(point)[:3], dtype=float)


def _turns_left(curve: Any, centre: np.ndarray) -> bool:
    """Does a circle or ellipse arc run anticlockwise about +Z from its start"""
    start = _xyz(curve.start_point) - centre
    tangent = _xyz(curve.tangent_at(curve.interval[0]))
    return float(start[0] * tangent[1] - start[1] * tangent[0]) > 0


def _span(first: float, last: float, anticlockwise: bool) -> float:
    """The angle swept from angle ``first`` to angle ``last`` in the given
    direction, in (0, 2 pi]"""
    sweep = (last - first) if anticlockwise else (first - last)
    sweep %= 2 * math.pi
    return sweep if sweep > 1e-12 else 2 * math.pi


def _ellipse_frame(found: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """An ellipse's centre and the major and minor directions of its plane,
    the minor one anticlockwise from the major one about +Z"""
    centre = np.array(found.origin, dtype=float)
    x_dir = np.array(found.x_axis, dtype=float)
    y_dir = np.array((-x_dir[1], x_dir[0], 0.0))
    return centre, x_dir, y_dir


def _eccentric_angle(found: Any, point: Any) -> float:
    """The parameter angle of a point on an ellipse, anticlockwise about +Z
    from the major axis"""
    centre, x_dir, y_dir = _ellipse_frame(found)
    offset = _xyz(point) - centre
    return math.atan2(
        float(offset @ y_dir) / found.minor_radius,
        float(offset @ x_dir) / found.radius,
    )


def _nurbs(curve: Any) -> tuple[int, list[float], np.ndarray, np.ndarray | None]:
    """A curve as an exact NURBS: degree, knots, poles and weights (None for
    a polynomial spline)"""
    record = json.loads(curve.to_nurbs().to_record_json())["curve"]
    knots = list(record["knots"])
    if record["kind"] == "rational_spline":
        homogeneous = np.array(record["homogeneous"], dtype=float)
        weights = homogeneous[:, 3]
        poles = homogeneous[:, :3] / weights[:, None]
    elif record["kind"] == "spline":
        poles = np.array(record["points"], dtype=float)
        weights = None
    else:
        raise ValueError(f"Unexpected curve record {record['kind']}")
    degree = len(knots) - len(poles) - 1
    return degree, knots, poles, weights


def _cubic_curve(curve: Any) -> Any:
    """A curve as a polynomial spline of degree 3 or less: the curve itself
    where it is one, otherwise a close approximation"""
    degree, knots, _poles, weights = _nurbs(curve)
    rational = weights is not None and np.ptp(weights) > 1e-12
    if degree <= 3 and not rational:
        return curve
    start, end = curve.interval
    spans = max(1, len(set(knots)) - 1)
    count = max(65, 16 * spans + 1)
    points = [curve.point_at(t) for t in np.linspace(start, end, count)]
    size = float(np.linalg.norm(np.ptp(np.array(points), axis=0)))
    tolerance = min(1e-3, max(1e-4 * size, 1e-7))
    approximation, _error = sc.Curve.approximate(points, tolerance, 3)
    return approximation


def _bezier_pieces(
    degree: int, knots: list[float], poles: np.ndarray
) -> list[np.ndarray]:
    """The Bezier pieces of a clamped spline, by knot insertion: each the
    ``degree + 1`` poles of one span"""
    knots = list(knots)
    points = [np.asarray(p, dtype=float) for p in poles]
    first, last = knots[degree], knots[-degree - 1]
    interior = sorted({k for k in knots if first < k < last})
    for knot in interior:
        while sum(1 for k in knots if abs(k - knot) <= 1e-14) < degree:
            span = max(i for i in range(len(knots) - 1) if knots[i] <= knot)
            inserted = []
            for i in range(len(points) + 1):
                if i <= span - degree:
                    inserted.append(points[i])
                elif i > span:
                    inserted.append(points[i - 1])
                else:
                    alpha = (knot - knots[i]) / (knots[i + degree] - knots[i])
                    inserted.append((1 - alpha) * points[i - 1] + alpha * points[i])
            points = inserted
            knots.insert(span + 1, knot)
    pieces = (len(points) - 1) // degree if degree > 0 else 0
    return [
        np.array(points[i * degree : i * degree + degree + 1]) for i in range(pieces)
    ]


def _is_clamped(degree: int, knots: list[float]) -> bool:
    return len(set(knots[: degree + 1])) == 1 and len(set(knots[-degree - 1 :])) == 1


def _spline_edge(edge: Edge) -> tuple[Edge, bool]:
    """The edge as splines of degree 3, and whether the exporter still has to
    reduce it to that"""
    try:
        return edge.to_splines(), False
    except KernelGapError:
        return edge, True


def _loop_area_normal(curves: list[Any]) -> np.ndarray:
    """Twice the vector area of a closed loop of curves"""
    points = []
    for curve in curves:
        start, end = curve.interval
        points.extend(curve.point_at(t) for t in np.linspace(start, end, 17)[:-1])
    ring = np.array(points, dtype=float)
    return np.cross(ring, np.roll(ring, -1, axis=0)).sum(axis=0)


def _oriented_curves(wire: Wire) -> list[Any]:
    """The curves of a wire in order, each running along the wire"""
    curves = []
    for edge, forward in _evaluate.segments(wire.wrapped):
        curve = kernel.to_free(edge)
        curves.append(curve if forward else curve.reversed())
    return curves


def _face_loop(wire: Wire, normal: Vector, outer: bool) -> list[Edge]:
    """The edges of a face's boundary loop, running anticlockwise about the
    face's normal for its outer loop and clockwise for a hole"""
    curves = _oriented_curves(wire)
    turns_left = float(_loop_area_normal(curves) @ np.array(tuple(normal))) > 0
    if turns_left != outer:
        curves = [curve.reversed() for curve in reversed(curves)]
    return [Edge(curve) for curve in curves]


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------


class AutoNameEnum(Enum):
    """An enum class that automatically sets members' value to their name."""

    @staticmethod
    def _generate_next_value_(name, start, count, last_values):
        return name


class LineType(AutoNameEnum):
    """Line Types"""

    CONTINUOUS = auto()

    BORDER = auto()
    BORDER2 = auto()
    BORDERX2 = auto()
    CENTER = auto()
    CENTER2 = auto()
    CENTERX2 = auto()
    DASHDOT = auto()
    DASHDOT2 = auto()
    DASHDOTX2 = auto()
    DASHED = auto()
    DASHED2 = auto()
    DASHEDX2 = auto()
    DIVIDE = auto()
    DIVIDE2 = auto()
    DIVIDEX2 = auto()
    DOT = auto()
    DOT2 = auto()
    DOTX2 = auto()
    HIDDEN = auto()
    HIDDEN2 = auto()
    HIDDENX2 = auto()
    PHANTOM = auto()
    PHANTOM2 = auto()
    PHANTOMX2 = auto()

    ISO_DASH = "ACAD_ISO02W100"  # __ __ __ __ __ __ __ __ __ __ __ __ __
    ISO_DASH_SPACE = "ACAD_ISO03W100"  # __    __    __    __    __    __
    ISO_LONG_DASH_DOT = "ACAD_ISO04W100"  # ____ . ____ . ____ . ____ . _
    ISO_LONG_DASH_DOUBLE_DOT = "ACAD_ISO05W100"  # ____ .. ____ .. ____ .
    ISO_LONG_DASH_TRIPLE_DOT = "ACAD_ISO06W100"  # ____ ... ____ ... ____
    ISO_DOT = "ACAD_ISO07W100"  # . . . . . . . . . . . . . . . . . . . .
    ISO_LONG_DASH_SHORT_DASH = "ACAD_ISO08W100"  # ____ __ ____ __ ____ _
    ISO_LONG_DASH_DOUBLE_SHORT_DASH = "ACAD_ISO09W100"  # ____ __ __ ____
    ISO_DASH_DOT = "ACAD_ISO10W100"  # __ . __ . __ . __ . __ . __ . __ .
    ISO_DOUBLE_DASH_DOT = "ACAD_ISO11W100"  # __ __ . __ __ . __ __ . __ _
    ISO_DASH_DOUBLE_DOT = "ACAD_ISO12W100"  # __ . . __ . . __ . . __ . .
    ISO_DOUBLE_DASH_DOUBLE_DOT = "ACAD_ISO13W100"  # __ __ . . __ __ . . _
    ISO_DASH_TRIPLE_DOT = "ACAD_ISO14W100"  # __ . . . __ . . . __ . . . _
    ISO_DOUBLE_DASH_TRIPLE_DOT = "ACAD_ISO15W100"  # __ __ . . . __ __ . .


class ColorIndex(Enum):
    """Colors"""

    RED = 1
    YELLOW = 2
    GREEN = 3
    CYAN = 4
    BLUE = 5
    MAGENTA = 6
    BLACK = 7
    GRAY = 8
    LIGHT_GRAY = 9


class DotLength(Enum):
    """Line type dash pattern dot widths, expressed in tenths of an inch."""

    TRUE_DOT = 0.0
    """A true, circular dot which renders properly in web browsers."""

    INKSCAPE_COMPAT = 0.01
    """A very, very short segment which will render in Inkscape but still
    look like a circle."""

    QCAD_IMPERIAL = 0.2
    """A visibly elongated dot which will match QCAD rendering of
    documents that use the imperial measurement system."""


def ansi_pattern(*args):
    """Prepare an ANSI line pattern for ezdxf usage.
    Input pattern is specified in inches.
    Output is given in tenths of an inch, and the total pattern length
    is prepended to the list."""
    abs_args = [abs(l) for l in args]
    result = [(l * 10) for l in [sum(abs_args), *args]]
    return result


def iso_pattern(*args):
    """Prepare an ISO line pattern for ezdxf usage.
    Input pattern is specified in millimeters.
    Output is given in tenths of an inch, and the total pattern length
    is prepended to the list."""
    abs_args = [abs(l) for l in args]
    result = [(l / 2.54) for l in [sum(abs_args), *args]]
    return result


def unit_conversion_scale(from_unit: Unit, to_unit: Unit) -> float:
    """Return the multiplicative conversion factor to go from from_unit to to_unit."""
    result = UNITS_PER_METER[to_unit] / UNITS_PER_METER[from_unit]
    return result


# ---------------------------------------------------------------------------
#
# ---------------------------------------------------------------------------


class Export2D:
    """Base class for 2D exporters (DXF, SVG)."""

    # When specifying a parametric interval [u1, u2] on a spline,
    # OCCT considers two parameters to be equal if
    # abs(u1-u2) < tolerance, and generally raises an exception in
    # this case.
    PARAMETRIC_TOLERANCE = 1e-9

    DEFAULT_COLOR_INDEX = ColorIndex.BLACK
    DEFAULT_LINE_WEIGHT = 0.09
    DEFAULT_LINE_TYPE = LineType.CONTINUOUS

    # Define the line types.
    LINETYPE_DEFS = {
        LineType.CONTINUOUS.value: ("Solid", [0.0]),
        LineType.BORDER.value: (
            "Border __ __ . __ __ . __ __ . __ __ . __ __ .",
            ansi_pattern(0.5, -0.25, 0.5, -0.25, 0, -0.25),
        ),
        LineType.BORDER2.value: (
            "Border (.5x) __.__.__.__.__.__.__.__.__.__.__.",
            ansi_pattern(0.25, -0.125, 0.25, -0.125, 0, -0.125),
        ),
        LineType.BORDERX2.value: (
            "Border (2x) ____  ____  .  ____  ____  .  ___",
            ansi_pattern(1.0, -0.5, 1.0, -0.5, 0, -0.5),
        ),
        LineType.CENTER.value: (
            "Center ____ _ ____ _ ____ _ ____ _ ____ _ ____",
            ansi_pattern(1.25, -0.25, 0.25, -0.25),
        ),
        LineType.CENTER2.value: (
            "Center (.5x) ___ _ ___ _ ___ _ ___ _ ___ _ ___",
            ansi_pattern(0.75, -0.125, 0.125, -0.125),
        ),
        LineType.CENTERX2.value: (
            "Center (2x) ________  __  ________  __  _____",
            ansi_pattern(2.5, -0.5, 0.5, -0.5),
        ),
        LineType.DASHDOT.value: (
            "Dash dot __ . __ . __ . __ . __ . __ . __ . __",
            ansi_pattern(0.5, -0.25, 0, -0.25),
        ),
        LineType.DASHDOT2.value: (
            "Dash dot (.5x) _._._._._._._._._._._._._._._.",
            ansi_pattern(0.25, -0.125, 0, -0.125),
        ),
        LineType.DASHDOTX2.value: (
            "Dash dot (2x) ____  .  ____  .  ____  .  ___",
            ansi_pattern(1.0, -0.5, 0, -0.5),
        ),
        LineType.DASHED.value: (
            "Dashed __ __ __ __ __ __ __ __ __ __ __ __ __ _",
            ansi_pattern(0.5, -0.25),
        ),
        LineType.DASHED2.value: (
            "Dashed (.5x) _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ ",
            ansi_pattern(0.25, -0.125),
        ),
        LineType.DASHEDX2.value: (
            "Dashed (2x) ____  ____  ____  ____  ____  ___",
            ansi_pattern(1.0, -0.5),
        ),
        LineType.DIVIDE.value: (
            "Divide ____ . . ____ . . ____ . . ____ . . ____",
            ansi_pattern(0.5, -0.25, 0, -0.25, 0, -0.25),
        ),
        LineType.DIVIDE2.value: (
            "Divide (.5x) __..__..__..__..__..__..__..__.._",
            ansi_pattern(0.25, -0.125, 0, -0.125, 0, -0.125),
        ),
        LineType.DIVIDEX2.value: (
            "Divide (2x) ________  .  .  ________  .  .  _",
            ansi_pattern(1.0, -0.5, 0, -0.5, 0, -0.5),
        ),
        LineType.DOT.value: (
            "Dot . . . . . . . . . . . . . . . . . . . . . . . .",
            ansi_pattern(0, -0.25),
        ),
        LineType.DOT2.value: (
            "Dot (.5x) ........................................",
            ansi_pattern(0, -0.125),
        ),
        LineType.DOTX2.value: (
            "Dot (2x) .  .  .  .  .  .  .  .  .  .  .  .  .  .",
            ansi_pattern(0, -0.5),
        ),
        LineType.HIDDEN.value: (
            "Hidden __ __ __ __ __ __ __ __ __ __ __ __ __ __",
            ansi_pattern(0.25, -0.125),
        ),
        LineType.HIDDEN2.value: (
            "Hidden (.5x) _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ ",
            ansi_pattern(0.125, -0.0625),
        ),
        LineType.HIDDENX2.value: (
            "Hidden (2x) ____ ____ ____ ____ ____ ____ ____ ",
            ansi_pattern(0.5, -0.25),
        ),
        LineType.PHANTOM.value: (
            "Phantom ______  __  __  ______  __  __  ______ ",
            ansi_pattern(1.25, -0.25, 0.25, -0.25, 0.25, -0.25),
        ),
        LineType.PHANTOM2.value: (
            "Phantom (.5x) ___ _ _ ___ _ _ ___ _ _ ___ _ _",
            ansi_pattern(0.625, -0.125, 0.125, -0.125, 0.125, -0.125),
        ),
        LineType.PHANTOMX2.value: (
            "Phantom (2x) ____________    ____    ____   _",
            ansi_pattern(2.5, -0.5, 0.5, -0.5, 0.5, -0.5),
        ),
        LineType.ISO_DASH.value: (
            "ISO dash __ __ __ __ __ __ __ __ __ __ __ __ __",
            iso_pattern(12, -3),
        ),
        LineType.ISO_DASH_SPACE.value: (
            "ISO dash space __    __    __    __    __    __",
            iso_pattern(12, -18),
        ),
        LineType.ISO_LONG_DASH_DOT.value: (
            "ISO long-dash dot ____ . ____ . ____ . ____ . _",
            iso_pattern(24, -3, 0, -3),
        ),
        LineType.ISO_LONG_DASH_DOUBLE_DOT.value: (
            "ISO long-dash double-dot ____ .. ____ .. ____ . ",
            iso_pattern(24, -3, 0, -3, 0, -3),
        ),
        LineType.ISO_LONG_DASH_TRIPLE_DOT.value: (
            "ISO long-dash triple-dot ____ ... ____ ... ____",
            iso_pattern(24, -3, 0, -3, 0, -3, 0, -3),
        ),
        LineType.ISO_DOT.value: (
            "ISO dot . . . . . . . . . . . . . . . . . . . . ",
            iso_pattern(0, -3),
        ),
        LineType.ISO_LONG_DASH_SHORT_DASH.value: (
            "ISO long-dash short-dash ____ __ ____ __ ____ _",
            iso_pattern(24, -3, 6, -3),
        ),
        LineType.ISO_LONG_DASH_DOUBLE_SHORT_DASH.value: (
            "ISO long-dash double-short-dash ____ __ __ ____",
            iso_pattern(24, -3, 6, -3, 6, -3),
        ),
        LineType.ISO_DASH_DOT.value: (
            "ISO dash dot __ . __ . __ . __ . __ . __ . __ . ",
            iso_pattern(12, -3, 0, -3),
        ),
        LineType.ISO_DOUBLE_DASH_DOT.value: (
            "ISO double-dash dot __ __ . __ __ . __ __ . __ _",
            iso_pattern(12, -3, 12, -3, 0, -3),
        ),
        LineType.ISO_DASH_DOUBLE_DOT.value: (
            "ISO dash double-dot __ . . __ . . __ . . __ . . ",
            iso_pattern(12, -3, 0, -3, 0, -3),
        ),
        LineType.ISO_DOUBLE_DASH_DOUBLE_DOT.value: (
            "ISO double-dash double-dot __ __ . . __ __ . . _",
            iso_pattern(12, -3, 12, -3, 0, -3, 0, -3),
        ),
        LineType.ISO_DASH_TRIPLE_DOT.value: (
            "ISO dash triple-dot __ . . . __ . . . __ . . . _",
            iso_pattern(12, -3, 0, -3, 0, -3, 0, -3),
        ),
        LineType.ISO_DOUBLE_DASH_TRIPLE_DOT.value: (
            "ISO double-dash triple-dot __ __ . . . __ __ . .",
            iso_pattern(12, -3, 12, -3, 0, -3, 0, -3, 0, -3),
        ),
    }

    # Scale factor to convert from linetype units (1/10 inch).
    LTYPE_SCALE = {
        Unit.IN: 0.1,
        Unit.FT: 0.1 / 12,
        Unit.MM: 2.54,
        Unit.CM: 0.254,
        Unit.M: 0.00254,
    }


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------


class ExportDXF(Export2D):
    """
    The ExportDXF class provides functionality for exporting 2D shapes to DXF
    (Drawing Exchange Format) format. DXF is a widely used file format for
    exchanging CAD (Computer-Aided Design) data between different software
    applications.


    Args:
        version (str, optional): The DXF version to use for the output file.
            Defaults to ezdxf.DXF2013.
        unit (Unit, optional): The unit used for the exported DXF. It should be
            one of the Unit enums: Unit.MC, Unit.MM, Unit.CM,
            Unit.M, Unit.IN, or Unit.FT. Defaults to Unit.MM.
        color (ColorLike | None, optional): The default color for shapes. Use a
            color name, hexadecimal value, or normalized RGB(A) tuple. Legacy
            ColorIndex values remain supported with a DeprecationWarning.
            Defaults to None.
        line_weight (Optional[float], optional): The default line weight
            (stroke width) for shapes, in millimeters. . Defaults to None.
        line_type (Optional[LineType], optional): e default line type for shapes.
            It should be a LineType enum or None.. Defaults to None.


    Example:

        .. code-block:: python

            exporter = ExportDXF(unit=Unit.MM, line_weight=0.5)
            exporter.add_layer("Layer 1", color="red", line_type=LineType.DASHED)
            exporter.add_shape(shape_object, layer="Layer 1")
            exporter.write("output.dxf")

    Raises:
        ValueError: unit not supported

    """

    # A dictionary that maps Unit enums to their corresponding DXF unit
    # constants used by the ezdxf library for conversion.
    _UNITS_LOOKUP = {
        Unit.MC: 13,
        Unit.MM: dxf_units.MM,
        Unit.CM: dxf_units.CM,
        Unit.M: dxf_units.M,
        Unit.IN: dxf_units.IN,
        Unit.FT: dxf_units.FT,
    }

    #  A set containing the Unit enums that represent metric units
    # (millimeter, centimeter, and meter).
    METRIC_UNITS = {
        Unit.MM,
        Unit.CM,
        Unit.M,
    }

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

    def __init__(
        self,
        version: str = DXF2013,
        unit: Unit = Unit.MM,
        color: ColorLike | ColorIndex | None = None,
        line_weight: float | None = None,
        line_type: LineType | None = None,
    ):
        self._non_planar_point_count = 0
        if unit not in self._UNITS_LOOKUP:
            raise ValueError(f"unit `{unit.name}` not supported.")
        if unit in ExportDXF.METRIC_UNITS:
            self._linetype_scale = Export2D.LTYPE_SCALE[Unit.MM]
        else:
            self._linetype_scale = 1
        self._document = new_dxf(
            dxfversion=version,
            units=self._UNITS_LOOKUP[unit],
            setup=False,
        )
        self._modelspace = self._document.modelspace()

        default_layer = self._document.layers.get("0")
        if color is not None:
            self._set_layer_color(default_layer, color)
        if line_weight is not None:
            default_layer.dxf.lineweight = round(line_weight * 100)
        if line_type is not None:
            default_layer.dxf.linetype = self._linetype(line_type)

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

    def add_layer(
        self,
        name: str,
        *,
        color: ColorLike | ColorIndex | None = None,
        line_weight: float | None = None,
        line_type: LineType | None = None,
    ) -> Self:
        """add_layer

        Adds a new layer to the DXF export with the given properties.

        Args:
            name (str): The name of the layer definition. Must be unique among all layers.
            color (ColorLike | None, optional): The color for shapes on this layer.
                Use a color name, hexadecimal value, or normalized RGB(A) tuple.
                Legacy ColorIndex values remain supported with a
                DeprecationWarning. Defaults to None.
            line_weight (Optional[float], optional): The line weight (stroke width) for shapes
                on this layer, in millimeters. Defaults to None.
            line_type (Optional[LineType], optional): The line type for shapes on this layer.
                It should be a LineType enum or None. Defaults to None.

        Returns:
            Self: DXF document with additional layer
        """
        # ezdxf :doc:`line type <ezdxf-stable:concepts/linetypes>`.

        kwargs: dict[str, Any] = {}

        if line_type is not None:
            linetype = self._linetype(line_type)
            kwargs["linetype"] = linetype

        if line_weight is not None:
            kwargs["lineweight"] = round(line_weight * 100)

        layer = self._document.layers.add(name, **kwargs)
        if color is not None:
            self._set_layer_color(layer, color)
        return self

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

    def _color_attribs(self, color: ColorLike | ColorIndex) -> dict[str, int]:
        """Convert a color into ezdxf layer attributes.

        DXF versions before R2004 have no true color, so there a ColorLike is
        written as the nearest AutoCAD Color Index instead.
        """
        if isinstance(color, ColorIndex):
            warn(
                "ExportDXF ColorIndex values are deprecated; use ColorLike values "
                "such as 'red' or 0xFF0000 instead.",
                DeprecationWarning,
                stacklevel=4,
            )
            return {"color": color.value}

        red, green, blue, _ = tuple(Color(color))
        rgb = (round(red * 255), round(green * 255), round(blue * 255))
        if self._document.dxfversion < DXF2004:
            return {"color": self._nearest_aci(rgb)}
        return {"true_color": rgb2int(rgb)}

    @staticmethod
    def _nearest_aci(rgb: tuple[int, int, int]) -> int:
        """The AutoCAD Color Index whose palette entry is closest to ``rgb``."""

        def distance(index: int) -> int:
            return sum((a - b) ** 2 for a, b in zip(rgb, aci2rgb(index)))

        return min(range(1, 256), key=distance)

    def _set_layer_color(self, layer: Any, color: ColorLike | ColorIndex) -> None:
        """Apply color and ColorLike alpha to an ezdxf layer."""
        layer.update_dxf_attribs(self._color_attribs(color))
        if not isinstance(color, ColorIndex):
            *_, alpha = tuple(Color(color))
            if alpha < 1:
                layer.transparency = 1 - alpha

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

    def _linetype(self, line_type: LineType) -> str:
        """Ensure that the specified LineType has been defined in the document,
        and return its string name."""
        linetype = line_type.value
        if linetype not in self._document.linetypes:
            # The linetype is not in the doc yet.
            # Add it from our available definitions.
            if linetype in Export2D.LINETYPE_DEFS:
                desc, pattern = Export2D.LINETYPE_DEFS.get(linetype)  # type: ignore[misc]
                self._document.linetypes.add(
                    name=linetype,
                    pattern=[self._linetype_scale * v for v in pattern],
                    description=desc,
                )
            else:
                raise ValueError(f"Unknown linetype `{linetype}`.")
        return linetype

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

    def add_shape(self, shape: Shape | Iterable[Shape], layer: str = "") -> Self:
        """add_shape

        Adds a shape to the specified layer.

        Args:
            shape (Shape | Iterable[Shape]): The shape or collection of shapes to be
                  added. It can be a single Shape object or an iterable of Shape objects.
            layer (str, optional): The name of the layer where the shape will be
                added. If not specified, the default layer will be used. Defaults to "".

        Returns:
            Self: Document with additional shape
        """
        if isinstance(shape, Shape):
            self._add_single_shape(shape, layer)
        else:
            for s in shape:
                self._add_single_shape(s, layer)
        if self._non_planar_point_count > 0:
            warn(
                "Exporting non-planar shape to 2D format; "
                f"{self._non_planar_point_count} points found outside the XY plane.",
                stacklevel=2,
            )
        return self

    def _add_single_shape(self, shape: Shape, layer: str = ""):
        if shape.is_empty:
            raise ValueError(
                f"There is nothing to export: the {type(shape).__name__} is empty"
            )
        attributes = {}
        if layer:
            attributes["layer"] = layer
        for edge in shape.edges():
            self._convert_edge(edge, attributes)

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

    def write(
        self,
        file_name: PathLike | str | bytes | BytesIO,
        ascii_format: bool = True,
    ):
        """write

        Writes the DXF data to the specified file name.

        Args:
            file_name (PathLike |  str |  bytes | BytesIO): The file name (including path) where
                the DXF data will be written.
            ascii_format (bool, optional): Export the file as ASCII (True) or binary
                (False) DXF format. Defaults to True.
        """
        # Reset the main CAD viewport of the model space to the
        # extents of its entities.
        # https://github.com/gumyr/build123d/issues/382 tracks
        # exposing viewport control to the user.
        zoom.extents(self._modelspace)

        if not isinstance(file_name, BytesIO):
            file_name = fsdecode(file_name)
            self._document.saveas(file_name, fmt="asc" if ascii_format else "bin")
        else:
            if ascii_format:
                text_stream = io.TextIOWrapper(
                    file_name,
                    encoding="utf-8",
                    newline="",
                )
                try:
                    self._document.write(text_stream, fmt="asc")
                    text_stream.flush()
                finally:
                    text_stream.detach()
            else:
                self._document.write(file_name, fmt="bin")

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

    def _convert_point(self, pt: Vector) -> Vec2:
        """Create a Vec2 from a Vector.
        This method also checks for points z != 0."""
        if not isinstance(pt, Vector):
            raise TypeError(f"Expected `Vector`.  Got `{type(pt).__name__}`.")
        return self._convert_xyz(tuple(pt))

    def _convert_xyz(self, xyz: Iterable[float]) -> Vec2:
        x, y, z = (float(v) for v in xyz)
        if abs(z) > 1e-6:
            self._non_planar_point_count += 1
        return Vec2(x, y)

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

    def _convert_line(self, edge: Edge, attribs: dict):
        """Converts a Line object into a DXF line entity."""
        self._modelspace.add_line(
            self._convert_point(edge.start_point()),
            self._convert_point(edge.end_point()),
            attribs,
        )

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

    def _convert_circle(self, edge: Edge, attribs: dict):
        """Converts a Circle object into a DXF circle entity."""
        curve = _curve_of(edge)
        found = kernel.curve_type(curve)
        centre = np.array(found.origin, dtype=float)
        center = self._convert_xyz(centre)
        radius = found.radius

        if curve.is_closed():
            self._modelspace.add_circle(center, radius, attribs)

        else:

            def angle(point: Any) -> float:
                offset = _xyz(point) - centre
                return math.degrees(math.atan2(offset[1], offset[0]))

            ccw = _turns_left(curve, centre)
            angle1 = angle(curve.start_point)
            angle2 = angle(curve.end_point)
            self._modelspace.add_arc(center, radius, angle1, angle2, ccw, attribs)

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

    def _convert_ellipse(self, edge: Edge, attribs: dict):
        """Converts an Ellipse object into a DXF ellipse entity."""
        curve = _curve_of(edge)
        found = kernel.curve_type(curve)
        if found.x_axis is None or found.minor_radius is None:
            self._convert_bspline(edge, attribs)
            return
        centre, x_dir, _y_dir = _ellipse_frame(found)
        if curve.is_closed():
            start, end = 0.0, 2 * math.pi
        else:
            first = _eccentric_angle(found, curve.start_point)
            last = _eccentric_angle(found, curve.end_point)
            if _turns_left(curve, centre):
                start, end = first, last
            else:
                start, end = last, first
        self._modelspace.add_ellipse(
            self._convert_xyz(centre),
            self._convert_xyz(found.radius * x_dir),
            found.minor_radius / found.radius,
            start,
            end,
            attribs,
        )

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

    def _convert_bspline(self, edge: Edge, attribs):
        """Converts a BSpline object into a DXF spline entity.

        The edge's curve is written exactly, as a NURBS of its own degree:
        this also converts basically any edge into a B-Spline.
        """
        if not edge or edge.location is None:
            raise ValueError(f"Edge is empty {edge}.")
        degree, knots, poles, weights = _nurbs(_curve_of(edge))
        points = [self._convert_xyz(p) for p in poles]
        dxf_spline = DXFBSpline(
            points, degree + 1, knots, None if weights is None else list(weights)
        )

        self._modelspace.add_spline(dxfattribs=attribs).apply_construction_tool(
            dxf_spline
        )

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

    def _convert_other(self, edge: Edge, attribs: dict):
        """Converts any other type of Edge object into a DXF entity."""
        self._convert_bspline(edge, attribs)

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

    # A dictionary that maps geometry types (e.g., LINE, CIRCLE, ELLIPSE, BSPLINE)
    # to their corresponding conversion methods.
    _CONVERTER_LOOKUP = {
        GeomType.LINE: _convert_line,
        GeomType.CIRCLE: _convert_circle,
        GeomType.ELLIPSE: _convert_ellipse,
        GeomType.BSPLINE: _convert_bspline,
    }

    def _convert_edge(self, edge: Edge, attribs: dict):
        geom_type = edge.geom_type
        convert = self._CONVERTER_LOOKUP.get(geom_type, ExportDXF._convert_other)
        convert(self, edge, attribs)


# ---------------------------------------------------------------------------
#
# ---------------------------------------------------------------------------


class ExportSVG(Export2D):
    """ExportSVG

    SVG file export functionality.

    The ExportSVG class provides functionality for exporting 2D shapes to SVG
    (Scalable Vector Graphics) format. SVG is a widely used vector graphics format
    that is supported by web browsers and various graphic editors.

    Args:
        unit (Unit, optional): The unit used for the exported SVG. It should be one of
            the Unit enums: Unit.MM, Unit.CM, or Unit.IN. Defaults to
            Unit.MM.
        scale (float, optional): The scaling factor applied to the exported SVG.
            Defaults to 1.
        margin (float, optional): The margin added around the exported shapes.
            Defaults to 0.
        fit_to_stroke (bool, optional): A boolean indicating whether the SVG view box
            should fit the strokes of the shapes. Defaults to True.
        precision (int, optional): The number of decimal places used for rounding
            coordinates in the SVG. Defaults to 6.
        fill_color (ColorLike | None, optional): The fill color for shapes. When
            omitted, Face colors are used, falling back to no fill. Defaults to
            INHERIT_COLOR.
        line_color (ColorLike | None, optional): The line color for shapes. When
            omitted, Edge and Wire colors are used, falling back to black. Defaults
            to INHERIT_COLOR.
        line_weight (float, optional): The default line weight (stroke width) for
            shapes, in millimeters. Defaults to Export2D.DEFAULT_LINE_WEIGHT.
        line_type (LineType, optional): The default line type for shapes. It should be
            a LineType enum. Defaults to Export2D.DEFAULT_LINE_TYPE.
        dot_length (DotLength |  float, optional): The width of rendered dots in a
            Can be either a DotLength enum or a float value in tenths of an inch.
            Defaults to DotLength.INKSCAPE_COMPAT.


    Example:

        .. code-block:: python

            exporter = ExportSVG(unit=Unit.MM, line_weight=0.5)
            exporter.add_layer("Layer 1", fill_color="red", line_color="blue")
            exporter.add_shape(shape_object, layer="Layer 1")
            exporter.write("output.svg")

    Raises:
        ValueError: Invalid unit.

    """

    _Converter = Callable[[Edge], ET.Element]

    # These are the units which are available in the Unit enum *and*
    # are valid units in SVG.
    _UNIT_STRING = {
        Unit.MM: "mm",
        Unit.CM: "cm",
        Unit.IN: "in",
    }

    class _Layer:
        def __init__(
            self,
            name: str,
            fill_color: ColorLike | ColorIndex | RGB | None | sentinel,
            line_color: ColorLike | ColorIndex | RGB | None | sentinel,
            line_weight: float,
            line_type: LineType,
        ):
            def convert_color(
                input_color: ColorLike | ColorIndex | RGB | None,
            ) -> Color | None:
                """Normalize ColorLike and temporarily supported legacy colors."""

                # four of these returns serve deprecated inputs - ColorIndex,
                # ezdxf RGB and 0-255 tuples - and go when those are removed
                # pylint: disable=too-many-return-statements
                if input_color is None:
                    return None
                if isinstance(input_color, ColorIndex):
                    warn(
                        "ExportSVG ColorIndex values are deprecated; use ColorLike "
                        "values such as 'red' or 0xFF0000 instead.",
                        DeprecationWarning,
                        stacklevel=5,
                    )
                    if input_color is ColorIndex.BLACK:
                        return Color("black")
                    return Color(*aci2rgb(input_color.value).to_floats())
                if isinstance(input_color, RGB):
                    warn(
                        "ExportSVG ezdxf RGB values are deprecated; use normalized "
                        "ColorLike tuples instead.",
                        DeprecationWarning,
                        stacklevel=5,
                    )
                    return Color(*input_color.to_floats())
                if (
                    isinstance(input_color, tuple)
                    and len(input_color) in (3, 4)
                    and all(
                        isinstance(component, (int, float)) for component in input_color
                    )
                ):
                    legacy_color = tcast(tuple[float | int, ...], input_color)
                    if not any(component > 1 for component in legacy_color):
                        return Color(input_color)
                    warn(
                        "ExportSVG 0-255 RGB tuples are deprecated; use normalized "
                        "ColorLike tuples, a hexadecimal integer, or a color name "
                        "instead.",
                        DeprecationWarning,
                        stacklevel=5,
                    )
                    red, green, blue = (
                        legacy_color[0],
                        legacy_color[1],
                        legacy_color[2],
                    )
                    alpha = legacy_color[3] if len(legacy_color) == 4 else 255
                    normalized_alpha = alpha / 255 if alpha > 1 else alpha
                    return Color(red / 255, green / 255, blue / 255, normalized_alpha)
                return Color(input_color)

            self.name = name
            self.fill_color_override = fill_color is not _INHERIT_COLOR
            self.line_color_override = line_color is not _INHERIT_COLOR
            self.fill_color = (
                None
                if fill_color is _INHERIT_COLOR
                else convert_color(
                    tcast(ColorLike | ColorIndex | RGB | None, fill_color)
                )
            )
            self.line_color = (
                Color("black")
                if line_color is _INHERIT_COLOR
                else convert_color(
                    tcast(ColorLike | ColorIndex | RGB | None, line_color)
                )
            )
            self.line_weight = line_weight
            self.line_type = line_type
            self.elements: list[ET.Element] = []

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

    # pylint: disable=too-many-arguments
    # pylint: disable=too-many-positional-arguments
    def __init__(
        self,
        unit: Unit = Unit.MM,
        scale: float = 1,
        margin: float = 0,
        fit_to_stroke: bool = True,
        precision: int = 6,
        fill_color: ColorLike | ColorIndex | RGB | None | sentinel = _INHERIT_COLOR,
        line_color: ColorLike | ColorIndex | RGB | None | sentinel = _INHERIT_COLOR,
        line_weight: float = Export2D.DEFAULT_LINE_WEIGHT,  # in millimeters
        line_type: LineType = Export2D.DEFAULT_LINE_TYPE,
        dot_length: DotLength | float = DotLength.INKSCAPE_COMPAT,
    ):
        if unit not in ExportSVG._UNIT_STRING:
            raise ValueError(
                "Invalid unit.  Supported units are "
                f"{', '.join(ExportSVG._UNIT_STRING.values())}."
            )
        self.unit = unit
        self.scale = scale
        self.margin = margin
        self.fit_to_stroke = fit_to_stroke
        self.precision = precision
        self.dot_length = dot_length
        self._non_planar_point_count = 0
        self._layers: dict[str, ExportSVG._Layer] = {}
        self._bounds: BoundBox | None = None

        # Add the default layer.
        self.add_layer(
            name="",
            fill_color=fill_color,
            line_color=line_color,
            line_weight=line_weight,
            line_type=line_type,
        )

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

    def add_layer(
        self,
        name: str,
        *,
        fill_color: ColorLike | ColorIndex | RGB | None | sentinel = _INHERIT_COLOR,
        line_color: ColorLike | ColorIndex | RGB | None | sentinel = _INHERIT_COLOR,
        line_weight: float = Export2D.DEFAULT_LINE_WEIGHT,  # in millimeters
        line_type: LineType = Export2D.DEFAULT_LINE_TYPE,
    ) -> Self:
        """add_layer

        Adds a new layer to the SVG export with the given properties.

        Args:
            name (str): The name of the layer. Must be unique among all layers.
            fill_color (ColorLike | None, optional): The fill color for shapes on
                this layer. When omitted, Face colors are used, falling back to no
                fill. Defaults to INHERIT_COLOR.
            line_color (ColorLike | None, optional): The line color for shapes on
                this layer. When omitted, Edge and Wire colors are used, falling
                back to black. Defaults to INHERIT_COLOR.
            line_weight (float, optional): The line weight (stroke width) for shapes on
                this layer, in millimeters. Defaults to Export2D.DEFAULT_LINE_WEIGHT.
            line_type (LineType, optional): The line type for shapes on this layer.
                It should be a LineType enum. Defaults to Export2D.DEFAULT_LINE_TYPE.

        Raises:
            ValueError: Duplicate layer name
            ValueError: Unknown linetype

        Returns:
            Self: Drawing with an additional layer
        """
        if name in self._layers:
            raise ValueError(f"Duplicate layer name '{name}'.")
        if line_type.value not in Export2D.LINETYPE_DEFS:
            raise ValueError(f"Unknown linetype `{line_type.value}`.")
        layer = ExportSVG._Layer(
            name=name,
            fill_color=fill_color,
            line_color=line_color,
            line_weight=line_weight,
            line_type=line_type,
        )
        self._layers[name] = layer
        return self

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

    def add_shape(
        self,
        shape: Shape | Iterable[Shape],
        layer: str = "",
        reverse_wires: bool = False,
    ):
        """add_shape

        Adds a shape or a collection of shapes to the specified layer.

        Args:
            shape (Shape | Iterable[Shape]): The shape or collection of shapes to be
                  added. It can be a single Shape object or an iterable of Shape objects.
            layer (str, optional): The name of the layer where the shape(s) will be added.
                Defaults to "".
            reverse_wires (bool, optional): A boolean indicating whether the wires of the
                shape(s) should be in reversed direction. Defaults to False.

        Raises:
            ValueError: Undefined layer
        """
        if layer not in self._layers:
            raise ValueError(f"Undefined layer: {layer}.")
        _layer = self._layers[layer]
        if isinstance(shape, Shape):
            self._add_single_shape(shape, _layer, reverse_wires)
        else:
            for s in shape:
                self._add_single_shape(s, _layer, reverse_wires)

    def _add_single_shape(self, shape: Shape, layer: _Layer, reverse_wires: bool):
        if shape.is_empty:
            raise ValueError(
                f"There is nothing to export: the {type(shape).__name__} is empty"
            )
        self._non_planar_point_count = 0
        bb = shape.bounding_box()
        self._bounds = self._bounds.add(bb) if self._bounds else bb
        elements = []
        shape_color = shape.color

        # Process Faces.
        faces = shape.faces()
        # print(f"{len(faces)} faces")
        for face in faces:
            normal = face.normal_at()
            outer = _face_loop(face.outer_wire(), normal, outer=True)
            inner = [_face_loop(w, normal, outer=False) for w in face.inner_wires()]
            if 0 == len(inner):
                # Faces without inner wires can be processed as bare wires.
                # This allows circles and ellipses to be preserved in the
                # output as primitives.
                face_element = self._edges_element(
                    ExportSVG._ordered(outer, reverse_wires), reverse_wires
                )
            else:
                # Faces with inner wires are converted into a single SVG
                # path element with the inner and outer wires, so that faces
                # with holes will render correctly with a fill color.
                face_segments = self._edges_segments(
                    ExportSVG._ordered(outer, reverse_wires), reverse_wires
                )
                for i in inner:
                    segments = self._edges_segments(
                        ExportSVG._ordered(i, reverse_wires), reverse_wires
                    )
                    face_segments.extend(segments)
                face_path = PT.Path(*face_segments)
                face_element = ET.Element("path", {"d": face_path.d()})
            if shape_color is not None and not layer.fill_color_override:
                self._set_element_color(face_element, "fill", shape_color)
            elements.append(face_element)

        # Process Wires that are not part of Faces.
        # Each wire is converted to a single SVG element.
        # Circles and ellipses are preserved, everything else will
        # be output as an SVG path element.
        loose_wires = []
        loose_edges = []
        for item in kernel.top_level(shape.wrapped):
            if isinstance(item, kernel.WIRES):
                loose_wires.append(Wire(item))
            elif kernel.kind_of(item) == "Edge":
                loose_edges.append(Edge(item))
        # print(f"{len(loose_wires)} loose wires")
        for wire in loose_wires:
            wire_element = self._wire_element(wire, reverse_wires)
            if shape_color is not None and not layer.line_color_override:
                self._set_element_color(wire_element, "stroke", shape_color)
            elements.append(wire_element)

        # Process Edges that are not part of Wires.
        # Each edge is output as an SVG element.
        # Closed circular or elliptical edges are output as
        # circle or ellipse primitives.  Everything else is output
        # as an SVG path element.
        # print(f"{len(loose_edges)} loose edges")
        loose_edge_elements = [self._edge_element(edge) for edge in loose_edges]
        if shape_color is not None and not layer.line_color_override:
            for edge_element in loose_edge_elements:
                self._set_element_color(edge_element, "stroke", shape_color)
        elements.extend(loose_edge_elements)

        layer.elements.extend(elements)
        if self._non_planar_point_count > 0:
            warn(
                "Exporting non-planar shape to 2D format; "
                f"{self._non_planar_point_count} points found outside the XY plane.",
                stacklevel=3,
            )

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

    @staticmethod
    def _ordered(edges: list[Edge], reverse: bool) -> list[Edge]:
        return list(reversed(edges)) if reverse else list(edges)

    @staticmethod
    def _wire_edges(wire: Wire, reverse: bool) -> list[Edge]:
        """The wire's edges in order, each running along the wire"""
        edges = [Edge(curve) for curve in _oriented_curves(wire)]
        return ExportSVG._ordered(edges, reverse)

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

    def _edges_segments(self, edges: list[Edge], reverse: bool) -> list[PathSegment]:
        wire_segments: list[PathSegment] = []
        for edge in edges:
            edge_segments = self._edge_segments(edge, reverse)
            wire_segments.extend(edge_segments)
        return wire_segments

    def _wire_segments(self, wire: Wire, reverse: bool) -> list[PathSegment]:
        edges = ExportSVG._wire_edges(wire, reverse)
        return self._edges_segments(edges, reverse)

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

    def _edges_element(self, edges: list[Edge], reverse: bool) -> ET.Element:
        if len(edges) == 1:
            wire_element = self._edge_element(edges[0])
        else:
            wire_path = PT.Path(*self._edges_segments(edges, reverse))
            wire_element = ET.Element("path", {"d": wire_path.d()})
        return wire_element

    def _wire_element(self, wire: Wire, reverse: bool) -> ET.Element:
        edges = ExportSVG._wire_edges(wire, reverse)
        return self._edges_element(edges, reverse)

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

    def _path_point(self, pt: Vector) -> complex:
        """Create a complex point from a Vector.
        We are using complex because that is what svgpathtools wants.
        This method also checks for points z != 0."""
        if not isinstance(pt, Vector):
            raise TypeError(f"Expected `Vector`.  Got `{type(pt).__name__}`.")
        return self._path_xyz(tuple(pt))

    def _path_xyz(self, xyz: Iterable[float]) -> complex:
        x, y, z = tuple(round(float(v), self.precision) for v in xyz)
        if z != 0:
            self._non_planar_point_count += 1
        return complex(x, y)

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

    def _line_segment(self, edge: Edge, reverse: bool) -> PT.Line:
        curve = _curve_of(edge)
        ends = (curve.start_point, curve.end_point)
        p0, p1 = (self._path_xyz(p) for p in (ends[::-1] if reverse else ends))
        result = PT.Line(p0, p1)
        return result

    def _line_segments(self, edge: Edge, reverse: bool) -> list[PathSegment]:
        return [self._line_segment(edge, reverse)]

    def _line_element(self, edge: Edge) -> ET.Element:
        """Converts a Line object into an SVG line element."""
        segment = self._line_segment(edge, reverse=False)
        result = ET.Element(
            "line",
            {
                "x1": str(segment.start.real),
                "y1": str(segment.start.imag),
                "x2": str(segment.end.real),
                "y2": str(segment.end.imag),
            },
        )
        return result

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

    def _circle_segments(self, edge: Edge, reverse: bool) -> list[PathSegment]:
        if edge.length < 1e-6:
            warn(
                "Skipping arc that is too small to export safely (length < 1e-6).",
                stacklevel=7,
            )
            return []
        curve = _curve_of(edge)
        found = kernel.curve_type(curve)
        centre = np.array(found.origin, dtype=float)
        sweep = _turns_left(curve, centre) ^ reverse
        u0, u1 = _xyz(curve.start_point), _xyz(curve.end_point)
        if reverse:
            u0, u1 = u1, u0
        start = self._path_xyz(u0)
        end = self._path_xyz(u1)
        radius = complex(found.radius, found.radius)
        if curve.is_closed():
            midway = self._path_xyz(2 * centre - u0)
            result = [
                PT.Arc(start, radius, 0.0, False, sweep, midway),
                PT.Arc(midway, radius, 0.0, False, sweep, end),
            ]
        else:
            first = math.atan2(*(u0 - centre)[1::-1])
            last = math.atan2(*(u1 - centre)[1::-1])
            large_arc = _span(first, last, sweep) > math.pi
            result = [PT.Arc(start, radius, 0.0, large_arc, sweep, end)]
        return result

    def _circle_element(self, edge: Edge) -> ET.Element:
        """Converts a Circle object into an SVG circle element."""
        if edge.is_closed:
            found = kernel.curve_type(_curve_of(edge))
            c = self._path_xyz(found.origin)
            result = ET.Element(
                "circle",
                {"cx": str(c.real), "cy": str(c.imag), "r": str(found.radius)},
            )
        else:
            arcs = self._circle_segments(edge, reverse=False)
            path = PT.Path(*arcs)
            result = ET.Element("path", {"d": path.d()})
        return result

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

    def _ellipse_segments(self, edge: Edge, reverse: bool) -> list[PathSegment]:
        if edge.length < 1e-6:
            warn(
                "Skipping ellipse that is too small to export safely (length < 1e-6).",
                stacklevel=7,
            )
            return []
        curve = _curve_of(edge)
        found = kernel.curve_type(curve)
        if found.x_axis is None or found.minor_radius is None:
            return self._bspline_segments(edge, reverse)
        centre, x_dir, _y_dir = _ellipse_frame(found)
        sweep = _turns_left(curve, centre) ^ reverse
        u0, u1 = _xyz(curve.start_point), _xyz(curve.end_point)
        if reverse:
            u0, u1 = u1, u0
        start = self._path_xyz(u0)
        end = self._path_xyz(u1)
        radius = complex(found.radius, found.minor_radius)
        rotation = math.degrees(math.atan2(x_dir[1], x_dir[0]))
        if curve.is_closed():
            midway = self._path_xyz(2 * centre - u0)
            result = [
                PT.Arc(start, radius, rotation, False, sweep, midway),
                PT.Arc(midway, radius, rotation, False, sweep, end),
            ]
        else:
            first = _eccentric_angle(found, u0)
            last = _eccentric_angle(found, u1)
            large_arc = _span(first, last, sweep) > math.pi
            result = [PT.Arc(start, radius, rotation, large_arc, sweep, end)]
        return result

    def _ellipse_element(self, edge: Edge) -> ET.Element:
        """Converts an Ellipse object into an SVG ellipse element."""
        arcs = self._ellipse_segments(edge, reverse=False)
        path = PT.Path(*arcs)
        result = ET.Element("path", {"d": path.d()})
        return result

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

    def _bspline_segments(self, edge: Edge, reverse: bool) -> list[PathSegment]:
        # This reduces the B-Spline to degree 3, generally adding
        # poles and knots to approximate the original.
        # This also will convert basically any edge into a B-Spline.
        edge, reduce = _spline_edge(edge)

        if not edge or edge.location is None:
            raise ValueError(f"Edge is empty {edge}.")
        curve = _curve_of(edge)
        if reduce:
            curve = _cubic_curve(curve)
        if reverse:
            curve = curve.reversed()

        # Convert the B-Spline to Bezier curves.
        degree, knots, poles, weights = _nurbs(curve)
        if not _is_clamped(degree, knots):
            degree, knots, poles, weights = _nurbs(_cubic_curve(curve))
        if weights is not None:
            # the pieces' poles; SVG has no rational curves
            poles = np.hstack([poles * weights[:, None], weights[:, None]])
        pieces = _bezier_pieces(degree, knots, poles)
        if weights is not None:
            pieces = [piece[:, :3] / piece[:, 3:] for piece in pieces]

        def make_segment(bezier: np.ndarray) -> PathSegment:
            p = [self._path_xyz(pole) for pole in bezier]
            if len(p) == 2:
                result = PT.Line(start=p[0], end=p[1])
            elif len(p) == 3:
                result = PT.QuadraticBezier(start=p[0], control=p[1], end=p[2])
            elif len(p) == 4:
                result = PT.CubicBezier(
                    start=p[0], control1=p[1], control2=p[2], end=p[3]
                )
            else:
                raise ValueError(f"Surprising Bézier of degree {len(p) - 1}!")
            return result

        return [make_segment(piece) for piece in pieces]

    def _bspline_element(self, edge: Edge) -> ET.Element:
        """Converts a BSpline object into an SVG path element representing a Bézier curve."""
        segments = self._bspline_segments(edge, reverse=False)
        path = PT.Path(*segments)
        result = ET.Element("path", {"d": path.d()})
        return result

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

    def _other_segments(self, edge: Edge, reverse: bool):
        # _bspline_segments can actually handle basically anything
        # because it calls Edge.to_splines() first thing.
        return self._bspline_segments(edge, reverse)

    def _other_element(self, edge: Edge) -> ET.Element:
        # _bspline_element can actually handle basically anything
        # because it calls Edge.to_splines() first thing.
        return self._bspline_element(edge)

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

    _SEGMENT_LOOKUP = {
        GeomType.LINE: _line_segments,
        GeomType.CIRCLE: _circle_segments,
        GeomType.ELLIPSE: _ellipse_segments,
        GeomType.BSPLINE: _bspline_segments,
    }

    def _edge_segments(self, edge: Edge, reverse: bool) -> list[PathSegment]:
        if not edge:
            raise ValueError(f"Edge is empty {edge}.")
        geom_type = edge.geom_type
        segments = self._SEGMENT_LOOKUP.get(geom_type, ExportSVG._other_segments)
        result = segments(self, edge, reverse)
        return result

    _ELEMENT_LOOKUP = {
        GeomType.LINE: _line_element,
        GeomType.CIRCLE: _circle_element,
        GeomType.ELLIPSE: _ellipse_element,
        GeomType.BSPLINE: _bspline_element,
    }

    def _edge_element(self, edge: Edge) -> ET.Element:
        geom_type = edge.geom_type
        element = self._ELEMENT_LOOKUP.get(geom_type, ExportSVG._other_element)
        result = element(self, edge)
        return result

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

    def _stroke_dasharray(self, layer: _Layer):
        ltname = layer.line_type.value
        _, pattern = Export2D.LINETYPE_DEFS[ltname]

        d = (
            self.dot_length.value
            if isinstance(self.dot_length, DotLength)
            else self.dot_length
        )
        pattern = copy(pattern)
        plen = len(pattern)
        for i in range(0, plen):
            if pattern[i] == 0:
                pattern[i] = d
                pattern[i - 1] -= d / 2
                pattern[(i + 1) % plen] -= d / 2

        ltscale = ExportSVG.LTYPE_SCALE[self.unit] * layer.line_weight / self.scale
        result = [f"{round(ltscale * abs(e), self.precision)}" for e in pattern[1:]]
        return result

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

    @staticmethod
    def _color_attribs(color: Color | None) -> tuple[str, str | None]:
        """Convert a Color into SVG color and optional opacity attributes."""
        if color is None:
            return ("none", None)
        red, green, blue, alpha = tuple(color)
        rgb = f"rgb({int(red * 255)},{int(green * 255)},{int(blue * 255)})"
        opacity = f"{round(alpha, 3)}" if alpha < 1 else None
        return (rgb, opacity)

    @classmethod
    def _set_element_color(
        cls, element: ET.Element, attribute: str, color: Color
    ) -> None:
        """Set an SVG fill or stroke color directly on an element."""
        color_value, opacity = cls._color_attribs(color)
        element.set(attribute, color_value)
        if opacity is not None:
            element.set(f"{attribute}-opacity", opacity)

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

    def _group_for_layer(
        self, layer: _Layer, attribs: dict | None = None
    ) -> ET.Element:
        if attribs is None:
            attribs = {}
        fill, fill_opacity = self._color_attribs(layer.fill_color)
        attribs["fill"] = fill
        if fill_opacity is not None:
            attribs["fill-opacity"] = fill_opacity
        stroke, stroke_opacity = self._color_attribs(layer.line_color)
        attribs["stroke"] = stroke
        if stroke_opacity:
            attribs["stroke-opacity"] = stroke_opacity
        lwscale = unit_conversion_scale(Unit.MM, self.unit) / self.scale
        stroke_width = layer.line_weight * lwscale
        attribs["stroke-width"] = f"{stroke_width}"
        result = ET.Element("g", attribs)
        if layer.name:
            result.set("id", layer.name)

        if layer.line_type is not LineType.CONTINUOUS:
            dash_array = self._stroke_dasharray(layer)
            result.set("stroke-dasharray", " ".join(dash_array))

        for element in layer.elements:
            result.append(element)

        return result

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

    def write(self, path: PathLike | str | bytes | BytesIO):
        """write

        Writes the SVG data to the specified file path.

        Args:
            path (PathLike | str | bytes | BytesIO): The file path where the
                SVG data will be written.
        """
        bb = self._bounds
        if bb is None:
            raise ValueError("No shapes to export.")
        doc_margin = self.margin
        if self.fit_to_stroke:
            max_line_weight = max(l.line_weight for l in self._layers.values())
            doc_margin += max_line_weight / 2
        view_margin = doc_margin / self.scale
        view_left = round(+bb.min.X - view_margin, self.precision)
        view_top = round(-bb.max.Y - view_margin, self.precision)
        view_width = round(bb.size.X + 2 * view_margin, self.precision)
        view_height = round(bb.size.Y + 2 * view_margin, self.precision)
        view_box = [str(f) for f in [view_left, view_top, view_width, view_height]]
        doc_width = round(view_width * self.scale, self.precision)
        doc_height = round(view_height * self.scale, self.precision)
        doc_unit = self._UNIT_STRING.get(self.unit, "")
        svg = ET.Element(
            "svg",
            {
                "width": f"{doc_width}{doc_unit}",
                "height": f"{doc_height}{doc_unit}",
                "viewBox": " ".join(view_box),
                "version": "1.1",
                "xmlns": "http://www.w3.org/2000/svg",
            },
        )

        container_group = ET.Element(
            "g",
            {
                "transform": "scale(1,-1)",
                "stroke-linecap": "round",
            },
        )
        svg.append(container_group)

        for _, layer in self._layers.items():
            if layer.elements:
                layer_group = self._group_for_layer(layer)
                container_group.append(layer_group)

        xml = ET.ElementTree(svg)
        ET.indent(xml, "  ")

        if not isinstance(path, BytesIO):
            path = fsdecode(path)

        # xml.write(path, encoding="utf-8", xml_declaration=True, default_namespace=False)
        xml.write(path, encoding="utf-8", xml_declaration=True, default_namespace=None)
