"""
build123d topology: hidden-line drawings

name: _hidden_lines.py

desc:
    Line drawings of shapes on the kernel's hidden-line removal: the edges
    and silhouettes of a shape seen along a direction, as edges in the plane
    of the view, split into visible and hidden pieces.

license:

    Copyright 2026 The build123d Authors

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

from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from build123d.geometry import Vector, VectorLike

from . import _kernel as kernel
from ._kernel import gap, sc

if TYPE_CHECKING:  # pragma: no cover
    from .one_d import Edge
    from .shape_core import Shape


# pieces shorter than this are a speck where lines meet, not a line to draw
_SHORTEST = 1e-5


@dataclass
class ViewLines:
    """The lines of a view, as edges in the view's plane"""

    visible: list[Edge] = field(default_factory=list)
    hidden: list[Edge] = field(default_factory=list)
    # hidden pieces of the lines between tangent faces
    hidden_smooth: list[Edge] = field(default_factory=list)
    # pieces drawn by another piece: duplicates and hidden pieces under
    # visible ones
    covered_visible: list[Edge] = field(default_factory=list)
    covered_hidden: list[Edge] = field(default_factory=list)


def view_lines(
    shape: Shape,
    look_from: VectorLike,
    up: VectorLike,
    look_at: VectorLike | None,
    focus: float | None,
) -> ViewLines:
    """The lines of ``shape`` seen from the direction ``look_from`` with
    ``up`` up the view, centred on ``look_at`` (the shape's centre by
    default)

    The view's x axis is ``up`` x ``look_from`` and its y axis ``look_from``
    x x: the coordinates of OpenCASCADE's hidden-line projector. Faces hide
    the lines behind them; loose edges and wires are drawn as seen, all
    visible.
    """
    if focus is not None:
        raise gap("perspective-drawing", "a perspective hidden-line drawing")
    projection_dir = Vector(look_from).normalized()
    up_dir = Vector(up).normalized()
    origin = Vector(look_at) if look_at is not None else shape.center()

    surfaces = []
    curves = []
    for item in kernel.top_level(shape.wrapped):
        dimension = kernel.dimension(item)
        if dimension is not None and dimension >= 2:
            if isinstance(item, sc.Shell) and item.is_closed:
                # a closed shell is drawn as the solid it bounds
                item = kernel.to_free(item)
            surfaces.append(item)
        elif dimension == 1:
            curves.append(item)

    lines = ViewLines()
    if surfaces:
        bodies = kernel.bodies(kernel.Group(surfaces), "a hidden-line drawing")
        drawing = sc.hidden_lines(
            bodies,
            tuple(-projection_dir),
            tuple(up_dir),
            tangent_edges=True,
            freeform=True,
        )
        if drawing.unsupported:
            warnings.warn(
                f"{len(drawing.unsupported)} faces could not be drawn exactly; "
                "their outlines may be missing",
                stacklevel=3,
            )
        x_axis = Vector(drawing.x_axis)
        y_axis = Vector(drawing.y_axis)
        offset = (origin.dot(x_axis), origin.dot(y_axis))
        for line in drawing.lines:
            for piece in _line_pieces(line.pieces):
                edges = screen_edges(piece.segments, piece.accuracy, offset)
                if piece.visibility == "hidden":
                    if piece.covered:
                        lines.covered_hidden.extend(edges)
                    elif line.tangent:
                        lines.hidden_smooth.extend(edges)
                    else:
                        lines.hidden.extend(edges)
                elif piece.covered:
                    # an uncertain piece is drawn as visible
                    lines.covered_visible.extend(edges)
                else:
                    lines.visible.extend(edges)
    else:
        x_axis = up_dir.cross(projection_dir).normalized()
        y_axis = projection_dir.cross(x_axis)

    if curves:
        from .one_d import Edge  # pylint: disable=import-outside-toplevel

        frame = (origin, x_axis, y_axis)
        for value in curves:
            for edge, _forward in _edges_of(value):
                lines.visible.append(Edge(_flattened(kernel.to_free(edge), frame)))
    return lines


@dataclass
class _Piece:
    """A run of a drawn line of one visibility"""

    visibility: str
    covered: bool
    segments: list
    accuracy: tuple


def _line_pieces(pieces: list) -> list[_Piece]:
    """The pieces of a drawn line, with an uncertain (covered) piece that
    lies between hidden pieces of the line, or a hidden piece and the line's
    end, joined to them as hidden

    A piece of a hidden line that falls on another, visible, line in the
    view can't be told apart from it by the drawing; it is the line's own
    continuation, hidden like the rest of it, as OpenCASCADE draws it. So is
    a piece whose visibility the kernel could not settle ("uncertain"), as
    where a hidden line passes behind the edge two hiding faces share.
    """

    def unsettled(piece: Any) -> bool:
        return bool(piece.covered) or piece.visibility == "uncertain"

    runs: list[_Piece] = []
    for index, piece in enumerate(pieces):
        visibility, covered = piece.visibility, piece.covered
        if unsettled(piece):
            before = next(
                (p for p in reversed(pieces[:index]) if not unsettled(p)), None
            )
            after = next((p for p in pieces[index + 1 :] if not unsettled(p)), None)
            sides = [p for p in (before, after) if p is not None]
            if sides and all(p.visibility == "hidden" for p in sides):
                visibility, covered = "hidden", False
        if (
            runs
            and runs[-1].visibility == visibility == "hidden"
            and not runs[-1].covered
            and not covered
            and runs[-1].accuracy[0] == piece.accuracy[0]
        ):
            last = runs[-1]
            last.segments = list(last.segments) + list(piece.segments)
            last.accuracy = (last.accuracy[0], max(last.accuracy[1], piece.accuracy[1]))
            continue
        runs.append(
            _Piece(visibility, covered, list(piece.segments), tuple(piece.accuracy))
        )
    return runs


def _beyond_visible(edge: Any, visible: list, tolerance: float) -> Any:
    """``edge``, a hidden line, without a stretch at either end that one of
    the ``visible`` lines draws"""
    box = edge.bounding_box(optimal=False)
    for line in visible:
        if not box.intersects(line.bounding_box(optimal=False), tolerance):
            continue
        for at_end in (0.0, 1.0):
            if line.distance_to(edge @ at_end) > tolerance:
                continue
            for point in (line @ 0, line @ 1):
                if edge.distance_to(point) > tolerance:
                    continue
                cut = edge.param_at_point(point)
                if not 1e-9 < cut < 1.0 - 1e-9:
                    continue
                # the stretch between is the visible line's, not a gap
                if line.distance_to(edge @ ((cut + at_end) / 2)) > tolerance:
                    continue
                edge = edge.trim(cut, 1.0) if at_end == 0.0 else edge.trim(0.0, cut)
                box = edge.bounding_box(optimal=False)
                break
    return edge


def _edges_of(value: Any) -> list:
    if isinstance(value, kernel.WIRES):
        return [(edge, True) for edge in kernel.wire_edges(value)]
    return [(value, True)]


def _flattened(curve: Any, frame: tuple[Vector, Vector, Vector]) -> Any:
    """A curve projected onto the plane of a view, in the view's coordinates"""
    origin, x_axis, y_axis = frame
    record = json.loads(curve.to_nurbs().to_record_json())["curve"]
    knots = record["knots"]
    weights = None
    if record["kind"] == "rational_spline":
        homogeneous = np.array(record["homogeneous"], dtype=float)
        weights = homogeneous[:, 3]
        poles = homogeneous[:, :3] / weights[:, None]
    else:
        poles = np.array(record["points"], dtype=float)
    poles = poles - np.array(tuple(origin))
    flat = np.column_stack(
        [poles @ np.array(tuple(x_axis)), poles @ np.array(tuple(y_axis))]
    )
    points = [(float(x), float(y), 0.0) for x, y in flat]
    return sc.Curve.bspline(
        points, list(knots), None if weights is None else list(map(float, weights))
    )


def screen_edges(
    segments: list[tuple], accuracy: tuple[str, float], offset: tuple[float, float]
) -> list[Edge]:
    """Edges in the XY plane for the segments of a drawn piece"""
    # pylint: disable=import-outside-toplevel
    from .one_d import Edge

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
        if curve is None or curve.length() <= _SHORTEST:
            return []
        return [Edge(curve)]

    edges = []
    for run in _conic_runs(segments):
        try:
            if run[0][0] == "conic":
                curve = _ellipse_arc(run, point)
            else:
                curve = _segment_curve(run[0], point)
            if curve is not None:
                # the kernel can't measure or classify a piece much shorter
                # than its tolerance; such a piece is invisible in a drawing
                curve.length()
                curve.curve_type(1e-7)
        except kernel.KernelError:
            # a piece too small to make an edge of
            continue
        if curve is not None and curve.length() > _SHORTEST:
            edges.append(Edge(curve))
    return edges


def _conic_runs(segments: list[tuple]) -> list[list[tuple]]:
    """The segments with each run of conic segments on one ellipse together"""
    runs: list[list[tuple]] = []
    for segment in segments:
        if (
            segment[0] == "conic"
            and runs
            and runs[-1][0][0] == "conic"
            and np.allclose(runs[-1][-1][3], segment[1], atol=1e-9)
            and _same_conic(runs[-1][0], segment)
        ):
            runs[-1].append(segment)
        else:
            runs.append([segment])
    return runs


def _conic_ellipse(segment: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The ellipse a conic segment lies on: its centre and the half axes as
    vectors, the major one first"""
    _, a, apex, b, weight = segment
    a, apex, b = (np.array(p, dtype=float) for p in (a, apex, b))
    if not 0 < weight < 1:
        raise kernel.KernelError("not an elliptical arc")
    middle = (a + b) / 2
    centre = middle + (middle - apex) * weight**2 / (1 - weight**2)
    shoulder = (a + 2 * weight * apex + b) / (2 * (1 + weight))
    # the ellipse's quadratic form through three of its points
    rows = []
    for p in (a, shoulder, b):
        x, y = p - centre
        rows.append((x * x, 2 * x * y, y * y))
    p_, q_, r_ = np.linalg.solve(np.array(rows), np.ones(3))
    values, vectors = np.linalg.eigh(np.array([[p_, q_], [q_, r_]]))
    if values.min() <= 0:
        raise kernel.KernelError("not an elliptical arc")
    radii = 1 / np.sqrt(values)
    # eigh sorts the values up, so the larger radius comes first
    return centre, vectors[:, 0] * radii[0], vectors[:, 1] * radii[1]


def _same_conic(first: tuple, second: tuple) -> bool:
    try:
        c1, major1, minor1 = _conic_ellipse(first)
        c2, major2, minor2 = _conic_ellipse(second)
    except (kernel.KernelError, np.linalg.LinAlgError):
        return False
    size = max(1.0, float(np.linalg.norm(major1)))
    if np.linalg.norm(c1 - c2) > 1e-7 * size:
        return False
    if abs(np.linalg.norm(minor1) - np.linalg.norm(minor2)) > 1e-7 * size:
        return False
    return (
        np.linalg.norm(major1 - major2) <= 1e-7 * size
        or np.linalg.norm(major1 + major2) <= 1e-7 * size
        or abs(np.linalg.norm(major1) - np.linalg.norm(minor1)) <= 1e-7 * size
    )


def _ellipse_arc(run: list[tuple], point: Any) -> Any:
    """The elliptical (or circular) arc a run of conic segments draws"""
    try:
        centre, major, minor = _conic_ellipse(run[0])
    except np.linalg.LinAlgError:
        major = None
    if major is None:
        # draw the run segment by segment as rational Béziers
        return _segment_curve(run[0], point) if len(run) == 1 else None
    start = np.array(run[0][1], dtype=float)
    tangent = np.array(run[0][2], dtype=float) - start
    end = np.array(run[-1][3], dtype=float)
    radius, minor_radius = float(np.linalg.norm(major)), float(np.linalg.norm(minor))
    x_dir = major / radius
    y_dir = np.array((-x_dir[1], x_dir[0]))
    offset = start - centre
    if float(offset[0] * tangent[1] - offset[1] * tangent[0]) < 0:
        # the run turns clockwise: let the parameter run the same way
        y_dir = -y_dir
    c3 = point(centre)

    def angle(p: np.ndarray) -> float:
        d = p - centre
        return math.atan2(float(d @ y_dir) / minor_radius, float(d @ x_dir) / radius)

    first = angle(start)
    last = angle(end)
    sweep = (last - first) % (2 * math.pi)
    closed = float(np.linalg.norm(end - start)) <= 1e-9 * max(1.0, radius)
    if closed or sweep <= 1e-12:
        sweep = 2 * math.pi
    normal = (
        0.0,
        0.0,
        1.0 if float(x_dir[0] * y_dir[1] - x_dir[1] * y_dir[0]) > 0 else -1.0,
    )
    if abs(radius - minor_radius) <= 1e-9 * max(1.0, radius):
        begin = point(start)
        if sweep >= 2 * math.pi - 1e-12:
            x_start = tuple(float(v) for v in offset / radius) + (0.0,)
            return sc.Curve.circle(c3, normal, x_start, radius)
        return sc.Curve.arc_about(c3, normal, begin, point(end))
    ellipse = sc.Curve.ellipse(
        c3, (*map(float, x_dir), 0.0), (*map(float, y_dir), 0.0), radius, minor_radius
    )
    if sweep >= 2 * math.pi - 1e-12:
        return ellipse
    low = ellipse.interval[0]
    first = low + (first - low) % (2 * math.pi)
    return ellipse.trimmed(first, first + sweep)


def _segment_curve(segment: tuple, point: Any) -> Any:
    kind = segment[0]
    if kind == "line":
        a, b = point(segment[1]), point(segment[2])
        if math.dist(a, b) <= 1e-9:
            return None
        return sc.Curve.line(a, b)
    if kind == "arc":
        _, centre, radius, start, sweep = segment
        c = point(centre)
        normal = (0.0, 0.0, 1.0 if sweep > 0 else -1.0)
        begin = (c[0] + radius * math.cos(start), c[1] + radius * math.sin(start), 0.0)
        if abs(sweep) >= 2 * math.pi - 1e-9:
            x_dir = (math.cos(start), math.sin(start), 0.0)
            return sc.Curve.circle(c, normal, x_dir, radius)
        end = start + sweep
        finish = (c[0] + radius * math.cos(end), c[1] + radius * math.sin(end), 0.0)
        return sc.Curve.arc_about(c, normal, begin, finish)
    if kind == "cubic":
        return sc.Curve.bezier([point(p) for p in segment[1:5]])
    if kind == "conic":
        _, a, apex, b, weight = segment
        return sc.Curve.bezier([point(a), point(apex), point(b)], [1.0, weight, 1.0])
    if kind == "bezier":
        return sc.Curve.bezier([point(p) for p in segment[1]])
    raise ValueError(f"Unknown drawing segment {kind}")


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


def drawing_view(
    shape: Shape,
    viewpoint: VectorLike,
    up: VectorLike,
    look_at: VectorLike | None,
    focus: float | None,
) -> Any:
    """The line drawing of ``shape`` seen from ``viewpoint``: see
    :meth:`~topology.Mixin1D.drawing_view`"""
    # pylint: disable=import-outside-toplevel
    from . import one_d
    from .shape_core import ShapeList

    eye = Vector(viewpoint)
    centre = Vector(look_at) if look_at is not None else shape.center()
    lines = view_lines(shape, eye - centre, up, centre, focus)

    tolerance = one_d.TOLERANCE
    settled_visible = [e.to_analytic() for e in lines.visible]
    covered_visible = [e.to_analytic() for e in lines.covered_visible]
    visible = settled_visible + covered_visible
    # Where two unfused bodies share an edge, each body's copy carries its own
    # estimate of where the edge passes out of sight: a hidden piece of one
    # copy stops where a visible piece of the other ends. (A hidden line that
    # merely falls in part on another visible line is drawn whole.)
    hidden = [
        _beyond_visible(e.to_analytic(), covered_visible, tolerance)
        for e in lines.hidden + lines.hidden_smooth
    ] + [
        _beyond_visible(e.to_analytic(), visible, tolerance)
        for e in lines.covered_hidden
    ]
    # The same line can be drawn more than once: in the pieces of an edge, as
    # the join of unfused parts, or hidden under a visible line. Keep each
    # line once, as visible or as hidden.
    visible = one_d._merge_edges(
        one_d._drop_subset_edges(visible, None, tolerance), tolerance
    )
    kept = one_d._drop_subset_edges(hidden, visible, tolerance)
    covered = [e for e in hidden if not any(e is k for k in kept)]
    hidden = _rejoined(one_d._merge_edges(kept, tolerance), covered, tolerance)
    return one_d.DrawingViewOutput(ShapeList(visible), ShapeList(hidden))


def _rejoined(lines: list, covered: list, tolerance: float) -> list:
    """``lines`` with each piece of ``covered`` that continues one of them
    joined back on.

    A hidden line comes in more pieces than OpenCASCADE draws it in (split
    where the kernel's edge is, as at a seam), and the pieces that lie under
    a visible line are dropped. Where such a piece continues a hidden line
    that is kept, it is part of that line: upstream draws a line hidden along
    part of a visible one whole, so the piece is joined back on.
    """
    lines, covered = list(lines), list(covered)
    boxes = [line.bounding_box(optimal=False) for line in lines]
    grown = True
    while grown and covered:
        grown = False
        for piece in list(covered):
            box = piece.bounding_box(optimal=False)
            for i, line in enumerate(lines):
                if not boxes[i].intersects(box, tolerance):
                    continue
                both = line.merge(piece, tolerance)
                if both is None:
                    continue
                lines[i], boxes[i] = both, both.bounding_box(optimal=False)
                covered.remove(piece)
                grown = True
                # The longer line may now reach another kept line
                j = 0
                while j < len(lines):
                    if j != i and boxes[i].intersects(boxes[j], tolerance):
                        joined = lines[i].merge(lines[j], tolerance)
                        if joined is not None:
                            lines[i] = joined
                            boxes[i] = joined.bounding_box(optimal=False)
                            del lines[j], boxes[j]
                            if j < i:
                                i -= 1
                            j = 0
                            continue
                    j += 1
                break
    return lines
