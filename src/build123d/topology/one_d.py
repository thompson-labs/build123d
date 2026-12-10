"""
build123d topology

name: one_d.py
by:   Gumyr
date: January 07, 2025

desc:

This module defines the classes and methods for one-dimensional geometric entities in the build123d
CAD library. It focuses on `Edge` and `Wire`, representing essential topological elements like
curves and connected sequences of curves within a 3D model. These entities are pivotal for
constructing complex shapes, boundaries, and paths in CAD applications.

Key Features:
- **Edge Class**:
  - Represents curves such as lines, arcs, splines, and circles.
  - Supports advanced operations like trimming, offsetting, splitting, and projecting onto shapes.
  - Includes methods for geometric queries like finding tangent angles, normals, and intersection
    points.

- **Wire Class**:
  - Represents a connected sequence of edges forming a continuous path.
  - Supports operations such as closure, projection, and edge manipulation.

- **Mixin1D**:
  - Shared functionality for both `Edge` and `Wire` classes, enabling splitting, extrusion, and
    1D-specific operations.

This module integrates deeply with OpenCascade, leveraging its robust geometric and topological
operations. It provides utility functions to create, manipulate, and query 1D geometric entities,
ensuring precise and efficient workflows in 3D modeling tasks.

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

from __future__ import annotations

import json
import math
from types import SimpleNamespace
import warnings
from collections.abc import Callable, Iterable, Iterator, Sequence
from itertools import combinations
from math import atan2, ceil, copysign, cos, floor, isclose, pi, radians, sin
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple
from typing import cast as tcast
from typing import overload

import numpy as np
from scipy.spatial import ConvexHull
from typing_extensions import Self, deprecated

from build123d.build_enums import (
    AngularDirection,
    CenterOf,
    ContinuityLevel,
    Convexity,
    FrameMethod,
    GeomType,
    Hit,
    Keep,
    Kind,
    PositionMode,
    Sagitta,
    Select,
    Side,
    Tangency,
    Unit,
)
from build123d.geometry import (
    DEG2RAD,
    TOLERANCE,
    Axis,
    Color,
    Location,
    Plane,
    Vector,
    VectorLike,
    logger,
)

from .constrained_lines import (
    _make_2tan_lines,
    _make_2tan_on_arcs,
    _make_2tan_rad_arcs,
    _make_3tan_arcs,
    _make_tan_cen_arcs,
    _make_tan_on_rad_arcs,
    _make_tan_oriented_lines,
)
from . import _evaluate as _ev
from . import _kernel as kernel
from . import _hidden_lines
from ._kernel import Chain, gap
from .shape_core import (
    TOPODS,
    Shape,
    ShapeList,
    SkipClean,
    _mass_properties,
    _matrix_of,
)
from .zero_d import Vertex, topo_explore_common_vertex

if TYPE_CHECKING:  # pragma: no cover
    from .composite import Compound, Curve, Part, Sketch  # pylint: disable=R0801
    from .three_d import Solid  # pylint: disable=R0801
    from .two_d import Face, Shell  # pylint: disable=R0801


def _xyz(value: Any) -> tuple[float, float, float]:
    """A point or direction as the kernel takes it"""
    x, y, z = Vector(value)
    return (float(x), float(y), float(z))


def _curve_or_value_error(make: Callable[..., Any], *args: Any) -> Any:
    """Make a curve, turning the kernel's refusal of its arguments into the
    ValueError build123d raises for bad construction input"""
    try:
        return make(*args)
    except (kernel.KernelArgumentError, kernel.KernelRefusalError) as exc:
        raise ValueError(f"Unable to build the curve: {exc}") from exc


# ---- curves on the kernel ----


def _curve_of(value: Any) -> kernel.Curve:
    """The free curve of an edge value: the curve itself, or a view's curve"""
    if isinstance(value, kernel.EdgeView):
        return value.to_curve()
    if isinstance(value, kernel.Curve):
        return value
    raise ValueError(f"{type(value).__name__} is not an edge")


def _oriented_curves(value: Any) -> list[kernel.Curve]:
    """The free curves of an edge or wire value, each running the way the
    edge or wire is traversed, in order"""
    if isinstance(value, kernel.sc.Wire):
        return list(value.curves)
    found = []
    for edge, forward in _ev.segments(value):
        curve = _curve_of(edge)
        found.append(curve if forward else curve.reversed())
    return found


def _curves_of(shape: Shape) -> list[kernel.Curve]:
    """The free curves of every edge of a shape"""
    return [
        _curve_of(e)
        for v in kernel.top_level(shape.wrapped)
        for e in kernel.entities(v, "Edge")
    ]


def _param_at_fraction(edge: Any, fraction: float) -> float:
    """The curve parameter a fraction of an edge's length from its start"""
    start, end = edge.interval
    if abs(fraction) <= 1e-9:
        fraction = 0.0
    elif abs(fraction - 1.0) <= 1e-9:
        fraction = 1.0
    if fraction <= 0.0:
        return start if fraction == 0.0 else _ev.edge_parameter(edge, fraction)
    if fraction >= 1.0:
        return end if fraction == 1.0 else _ev.edge_parameter(edge, fraction)
    return _ev.edge_parameter_at_length(edge, fraction * _ev.edge_length(edge))


def _wire_value(curves: Sequence[kernel.Curve], sequenced: bool = False) -> Any:
    """A wire of free curves: the binding's Wire, built in the order given if
    the curves follow on from one another, else in the order they connect

    Raises:
        ValueError: the curves are disconnected
    """
    curves = list(curves)
    try:
        return _first_kept(kernel.sc.Wire(curves, sequence=sequenced), curves)
    except kernel.KernelError:
        pass
    try:
        return _first_kept(kernel.sc.Wire(curves, sequence=True), curves)
    except kernel.KernelError as exc:
        if _branches(curves):
            warnings.warn(
                "Wire is non manifold (e.g. branching, self intersecting)",
                stacklevel=3,
            )
            return Chain(curves)
        raise ValueError("Edges are disconnected") from exc


def _merged_neighbours(edges: Sequence[Edge]) -> list[Edge]:
    """Edges in sequence, with each run of neighbours that lie end to end on
    one curve merged into one edge"""
    merged: list[Edge] = []
    for edge in edges:
        if merged and merged[-1].geom_type == edge.geom_type == GeomType.BSPLINE:
            joined_curve = _smooth_join(
                _curve_of(merged[-1].wrapped), _curve_of(edge.wrapped)
            )
            if joined_curve is not None:
                merged[-1] = Edge(joined_curve)
                continue
        if merged and _same_domain(merged[-1], edge):
            joined = merged[-1].merge(edge)
            if (
                joined is not None
                and abs(joined.length - merged[-1].length - edge.length) <= TOLERANCE
            ):
                merged[-1] = joined
                continue
        merged.append(edge)
    if len(merged) > 1 and _same_domain(merged[-1], merged[0]):
        # the last run closes up onto the first, as a whole circle does
        joined = merged[-1].merge(merged[0])
        if (
            joined is not None
            and joined.is_closed
            and abs(joined.length - merged[-1].length - merged[0].length) <= TOLERANCE
        ):
            merged = [joined] + merged[1:-1]
    return merged


def _closed_loops(chain, tolerance: float) -> list:
    """Split a chain into wires that end where they close

    A chain may run round a loop and on past the vertex where the loop
    closes (a branch at that vertex). As when edges are connected one by one,
    a wire is finished once an edge added to it brings it back to its start,
    and the rest of the chain makes the next wire.
    """
    curves = chain.curves
    if len(curves) < 3:
        return [chain]
    loops: list = [[]]
    start = None
    for curve in curves:
        current = loops[-1]
        if not current:
            start = Vector(*curve.start_point)
        current.append(curve)
        end = Vector(*curve.end_point)
        if len(current) > 1 and (end - start).length <= tolerance:
            loops.append([])
    loops = [loop for loop in loops if loop]
    if len(loops) == 1:
        return [chain]
    return [kernel.sc.Wire(loop, tolerance) for loop in loops]


def _smooth_join(first: Any, second: Any, tolerance: float = TOLERANCE) -> Any:
    """The curve ``first`` and then ``second`` make, where the end of one is
    the start of the other: collinear lines as one line, and splines that
    carry on smoothly as one spline, as OpenCASCADE's clean concatenates
    them; None for any other pair"""
    kinds = [kernel.curve_type(c).kind for c in (first, second)]
    end = np.asarray(first.end_point, dtype=float)
    if float(np.linalg.norm(end - np.asarray(second.start_point, dtype=float))) > tolerance:
        return None
    if kinds == ["line", "line"]:
        if not _collinear(first, second, tolerance):
            return None
        return kernel.Curve.line(first.start_point, second.end_point)
    if any(k in ("line", "circle", "ellipse") for k in kinds):
        return None
    out = np.asarray(first.derivative_at(first.interval[1]), dtype=float)
    into = np.asarray(second.derivative_at(second.interval[0]), dtype=float)
    sizes = float(np.linalg.norm(out)) * float(np.linalg.norm(into))
    if sizes == 0 or float(out @ into) / sizes < 1 - 1e-9:
        return None
    try:
        return first.joined(second, tolerance)
    except kernel.KernelError:
        return None


def _unified_curves(curves: list[Any], tolerance: float = TOLERANCE) -> list[Any]:
    """Free curves with each two that run on from one another (the end of
    one is the start of the other) at a point no other curve reaches joined
    where they make one line, one circle or one smooth spline, as
    OpenCASCADE's clean of a fuse of edges joins them. Two curves that both
    start, or both end, at the point are left apart, as there."""
    curves = list(curves)
    changed = True
    while changed:
        changed = False
        ends = [
            (np.asarray(point, dtype=float), index, at_start)
            for index, curve in enumerate(curves)
            for point, at_start in ((curve.start_point, True), (curve.end_point, False))
        ]
        for point, index, at_start in ends:
            meeting = [
                e for e in ends if float(np.linalg.norm(e[0] - point)) <= tolerance
            ]
            if len(meeting) != 2 or meeting[0][1] == meeting[1][1]:
                continue
            (_, i, i_start), (_, j, j_start) = meeting
            if i_start == j_start:
                continue
            first = curves[i].reversed() if i_start else curves[i]
            second = curves[j] if j_start else curves[j].reversed()
            joined = _smooth_join(first, second, tolerance)
            if joined is None and all(
                kernel.curve_type(c).kind == "circle" for c in (first, second)
            ):
                found = Edge(first).merge(Edge(second), tolerance)
                if found is not None and abs(
                    found.length - _ev.length(first) - _ev.length(second)
                ) <= tolerance:
                    joined = _curve_of(found.wrapped)
            if joined is None:
                continue
            if i_start:
                joined = joined.reversed()
            curves[i] = joined
            del curves[j]
            changed = True
            break
    return curves


def _same_domain(first: Edge, second: Edge) -> bool:
    """A quick test of whether two edges may lie on one curve"""
    kind = first.geom_type
    if kind != second.geom_type or kind not in (GeomType.LINE, GeomType.CIRCLE):
        return False
    if kind == GeomType.LINE:
        return (first % 0).cross(second % 0).length <= TOLERANCE
    return (
        abs(first.radius - second.radius) <= TOLERANCE
        and (first.arc_center - second.arc_center).length <= TOLERANCE
    )


def _projected_along(
    curve: kernel.Curve, origin: Vector, normal: Vector, direction: Vector
) -> kernel.Curve:
    """A curve projected onto a plane along a direction

    The projection is affine, so it is exact on the control points of the
    curve's NURBS form, weights and knots unchanged.
    """
    n = np.asarray(tuple(normal), dtype=float)
    d = np.asarray(tuple(direction), dtype=float)
    o = np.asarray(tuple(origin), dtype=float)
    linear = np.eye(3) - np.outer(d, n) / float(d @ n)
    shift = d * float(n @ o) / float(d @ n)
    record = json.loads(curve.to_nurbs().to_record_json())
    body = record["curve"]
    if "homogeneous" in body:
        body["homogeneous"] = [
            [*(linear @ np.asarray(p[:3]) + shift * p[3]), p[3]]
            for p in body["homogeneous"]
        ]
    else:
        body["points"] = [list(linear @ np.asarray(p) + shift) for p in body["points"]]
    return kernel.Curve.from_record_json(json.dumps(record))


def _first_kept(wire: Any, curves: Sequence[kernel.Curve]) -> Any:
    """The wire, reversed if need be so that the first of the curves it was
    made from runs the way it did"""
    first = curves[0]
    start, end = np.asarray(first.start_point), np.asarray(first.end_point)
    if float(np.linalg.norm(start - end)) <= TOLERANCE:
        return wire
    for curve in wire.curves:
        here, there = np.asarray(curve.start_point), np.asarray(curve.end_point)
        if (
            float(np.linalg.norm(here - start)) <= TOLERANCE
            and float(np.linalg.norm(there - end)) <= TOLERANCE
        ):
            return wire
        if (
            float(np.linalg.norm(here - end)) <= TOLERANCE
            and float(np.linalg.norm(there - start)) <= TOLERANCE
        ):
            return wire.reversed()
    return wire


def _branches(curves: Sequence[kernel.Curve], tolerance: float = TOLERANCE) -> bool:
    """Do the curves meet as one connected network with a branch in it"""
    ends: list[np.ndarray] = []
    for curve in curves:
        ends.extend(
            (np.asarray(curve.start_point), np.asarray(curve.end_point))
        )
    groups: list[list[int]] = []
    for index, point in enumerate(ends):
        for group in groups:
            if np.linalg.norm(ends[group[0]] - point) <= tolerance:
                group.append(index)
                break
        else:
            groups.append([index])
    if not any(len(group) > 2 for group in groups):
        return False
    # one network: every curve reached from the first through shared ends
    reached = {0}
    changed = True
    while changed:
        changed = False
        for group in groups:
            curves_here = {index // 2 for index in group}
            if curves_here & reached and not curves_here <= reached:
                reached |= curves_here
                changed = True
    return len(reached) == len(curves)


def _split_curve(
    curve: kernel.Curve, parameters: Iterable[float], tolerance: float = TOLERANCE
) -> list[kernel.Curve]:
    """A curve cut at parameters within it, the pieces in order"""
    start, end = curve.interval
    length = curve.length()
    slack = (end - start) * tolerance / max(length, tolerance)
    cuts = sorted(
        {round(float(t), 12) for t in parameters if start + slack < t < end - slack}
    )
    bounds = [start] + cuts + [end]
    pieces = []
    for low, high in zip(bounds, bounds[1:]):
        if high - low <= slack:
            continue
        pieces.append(curve if (low, high) == (start, end) else curve.trimmed(low, high))
    return pieces


def _on_curve(point: Sequence[float], curve: kernel.Curve, tolerance: float) -> bool:
    """Is a point on a curve, within tolerance"""
    return curve.closest_point(tuple(point))[2] <= tolerance


def _lies_on(piece: kernel.Curve, others: Iterable[kernel.Curve], tolerance: float) -> bool:
    """Does a curve lie on any one of others: its ends and middle on it"""
    start, end = piece.interval
    samples = [piece.point_at(start + f * (end - start)) for f in (0.0, 0.25, 0.5, 0.75, 1.0)]
    return any(all(_on_curve(p, other, tolerance) for p in samples) for other in others)


def _cut_points(
    curve: kernel.Curve, others: Iterable[kernel.Curve], tolerance: float
) -> list[float]:
    """The parameters of a curve where others cross it, touch it, or begin or
    end on it"""
    found = []
    for other in others:
        if other is curve:
            continue
        try:
            crossings = curve.intersections(other, tolerance)
        except kernel.KernelError:
            crossings = []
        found.extend(t for t, _u, _p in crossings)
        for end in (other.start_point, other.end_point):
            _point, t, distance = curve.closest_point(end)
            if distance <= tolerance:
                found.append(t)
    return found


def _curve_boolean(args: list[Any], tools: list[Any], operation: str) -> list[Any]:
    """The boolean of edges and wires, as edge values: fused edges are split
    where they meet and overlaps kept once, cut edges lose the stretches lying
    on the tools, and intersected edges keep only those stretches

    Raises:
        KernelGapError: a value that is not an edge or a wire
    """
    def curves_of(values: list[Any]) -> list[kernel.Curve]:
        found = []
        for value in values:
            for item in kernel.top_level(value):
                if kernel.dimension(item) != 1:
                    raise gap(
                        "curve-boolean",
                        f"the {operation} of an edge or wire with a "
                        f"{kernel.kind_of(item).lower()}",
                    )
                found.extend(_curve_of(e) for e in kernel.entities(item, "Edge"))
        return found

    tolerance = TOLERANCE
    arg_curves, tool_curves = curves_of(args), curves_of(tools)
    if operation == "fuse":
        everything = arg_curves + tool_curves
        kept: list[kernel.Curve] = []
        for curve in everything:
            pieces = _split_curve(curve, _cut_points(curve, everything, tolerance))
            if (
                len(pieces) > 2
                and curve.is_closed()
                and not any(
                    other is not curve
                    and other.closest_point(curve.start_point)[2] <= tolerance
                    for other in everything
                )
            ):
                # the seam of a closed curve is no vertex of its pieces:
                # those either side of it are one, as on OpenCASCADE
                try:
                    pieces = [pieces[-1].joined(pieces[0])] + pieces[1:-1]
                except kernel.KernelError:
                    pass
            kept.extend(p for p in pieces if not _lies_on(p, kept, tolerance))
        if SkipClean.clean:
            kept = _unified_curves(kept, tolerance)
        return kept
    pieces = [
        piece
        for curve in arg_curves
        for piece in _split_curve(curve, _cut_points(curve, tool_curves, tolerance))
    ]
    if operation == "cut":
        return [p for p in pieces if not _lies_on(p, tool_curves, tolerance)]
    if operation == "intersect":
        return [p for p in pieces if _lies_on(p, tool_curves, tolerance)]
    raise ValueError(f"Unknown boolean operation {operation}")


def _curve_solid_boolean(
    args: list[Any], tools: list[Any], operation: str, samples: int = 256
) -> list[Any]:
    """The cut or intersection of edges and wires with solids, as edge
    values: the curves are split where they pass into or out of a solid,
    found by classifying points along them, and the pieces outside (cut) or
    inside or on the surface (intersect) kept

    Raises:
        KernelGapError: a fuse
    """
    if operation not in ("cut", "intersect"):
        raise gap("curve-boolean", f"the {operation} of an edge with a solid")
    # each edge on its own, each wire as its curves in order
    runs = [
        (
            _oriented_curves(item)
            if isinstance(item, kernel.WIRES)
            else [_curve_of(e) for e in kernel.entities(item, "Edge")]
        )
        for value in args
        for item in kernel.top_level(value)
    ]
    bodies = [b for value in tools for b in kernel.bodies(value, operation)]
    solids = [b for b in bodies if b.kind == "solid"]
    # a sheet has no inside: a point on it, boundary included, is in it
    sheets = [b for b in bodies if b.kind != "solid"]

    def where(curve: kernel.Curve, t: float) -> str:
        point = tuple(curve.point_at(t))
        if any(b.closest_point(point)[1] <= 1e-9 for b in sheets):
            return "inside"
        found = [b.classify_point(point) for b in solids]
        if "inside" in found:
            return "inside"
        return "on" if "on" in found else "outside"

    def kept_of(curve: kernel.Curve) -> list[Any]:
        start, end = curve.interval
        params = np.linspace(start, end, samples + 1)
        states = [where(curve, float(t)) for t in params]
        cuts = []
        for (low, state), (high, next_state) in zip(
            zip(params, states), zip(params[1:], states[1:])
        ):
            if state == next_state:
                continue
            if "on" in (state, next_state):
                cuts.append(float(low if state == "on" else high))
                continue
            low, high = float(low), float(high)
            for _ in range(60):  # bisect the crossing down to the parameter
                middle = (low + high) / 2
                if where(curve, middle) == state:
                    low = middle
                else:
                    high = middle
            cuts.append((low + high) / 2)
        pieces = _split_curve(curve, cuts)
        wanted = []
        for piece in pieces:
            low, high = piece.interval
            inside = where(piece, (low + high) / 2) != "outside"
            wanted.append(inside == (operation == "intersect"))
        mine = [p for p, keep in zip(pieces, wanted) if keep]
        if len(pieces) > 2 and wanted[0] and wanted[-1] and curve.is_closed():
            # the pieces either side of the seam of a closed curve are one
            try:
                mine = [pieces[-1].joined(pieces[0])] + mine[1:-1]
            except kernel.KernelError:
                pass
        return mine

    kept: list[Any] = []
    for curves in runs:
        kept.extend(_connected_runs([p for c in curves for p in kept_of(c)]))
    return kept


def _connected_runs(pieces: list[Any]) -> list[Any]:
    """Curve pieces in the order they were cut from one edge or wire, those
    that still meet end to start joined into wires, as a cut keeps them"""
    groups: list[list[Any]] = []
    for piece in pieces:
        if groups and _meet(groups[-1][-1].end_point, piece.start_point):
            groups[-1].append(piece)
        else:
            groups.append([piece])
    if (
        len(groups) > 1
        and _meet(groups[-1][-1].end_point, groups[0][0].start_point)
    ):
        # round the start of a closed wire
        groups[0] = groups.pop() + groups[0]
    return [g[0] if len(g) == 1 else kernel.free_wire(g) for g in groups]


def _meet(first: Any, second: Any) -> bool:
    return float(np.linalg.norm(np.subtract(first, second))) <= TOLERANCE


def _split_edge_at_vertex(edge: Edge, split_vertex: Vertex) -> list[Any]:
    """Split an edge at a vertex and return the resulting edge values"""
    curve = _curve_of(edge.wrapped)
    _point, t, distance = curve.closest_point(tuple(Vector(split_vertex)))
    if distance > TOLERANCE:
        return [curve]
    return _split_curve(curve, [t])


def _offset_curves_to_bsplines(wire: Wire) -> Wire:
    """The kernel's offsets are made of lines, arcs and B-splines already"""
    return wire


def _joined_wire(
    edges: Sequence[Edge],
    before: Iterable[Any],
    brought: Iterable[Any],
) -> Wire:
    """A wire from connected edges

    Raises:
        ValueError: the edges do not make one wire
    """
    del before, brought  # the kernel keeps no record of how a wire was made
    curves = [_curve_of(e.wrapped) for e in edges if not e.is_empty]
    if not curves:
        raise ValueError("No edges to join")
    try:
        value = _first_kept(kernel.sc.Wire(curves), curves)
    except kernel.KernelError:
        try:
            value = _first_kept(kernel.sc.Wire(curves, sequence=True), curves)
        except kernel.KernelError as exc:
            if not _branches(curves):
                raise ValueError("The edges do not make one wire") from exc
            value = Chain(curves)  # a branching wire
    return Wire(value)


def _periodic_range(
    start: float, middle: float, end: float, period: float
) -> tuple[float, float]:
    """The stretch of a periodic curve an open edge covers, as the parameter it
    starts at and its span in the direction the parameter grows, from the
    parameters of the edge's start, middle and end whichever way the edge runs"""
    span = (end - start) % period
    if (middle - start) % period > span:
        return end, period - span  # the edge runs against the parameter
    return start, span


def _extended_to(
    base: Edge, extra: Edge, tolerance: float, deflection: float | None
) -> Any | None:
    """``base`` extended along its own curve to take in ``extra``, if ``extra``
    lies on that curve and the two touch or overlap. See :meth:`Edge.merge`

    A line is extended as a line and an arc of a circle or an ellipse round
    its conic; other curves are joined end to end.
    """
    kind = base.geom_type
    if kind == GeomType.LINE:
        direction = base.tangent_at(0)
        origin = base.position_at(0)
        points = [base @ 0, base @ 1, extra @ 0, extra @ 1]
        if any(
            (p - origin - direction * (p - origin).dot(direction)).length > tolerance
            for p in points
        ):
            return None
        along = sorted(((p - origin).dot(direction), p) for p in points)
        base_span = sorted((p - origin).dot(direction) for p in points[:2])
        extra_span = sorted((p - origin).dot(direction) for p in points[2:])
        if extra_span[0] > base_span[1] + tolerance or extra_span[1] < base_span[0] - tolerance:
            return None
        return kernel.Curve.line(_xyz(along[0][1]), _xyz(along[-1][1]))
    if kind in (GeomType.CIRCLE, GeomType.ELLIPSE):
        found = kernel.curve_type(base.wrapped)
        if found.origin is None or found.axis is None:
            return None
        center, normal = Vector(*found.origin), Vector(*found.axis)
        x_dir = (
            Vector(*found.x_axis)
            if found.x_axis is not None
            else (base @ 0 - center).normalized()
        )
        frame = Plane(center, x_dir=x_dir, z_dir=normal)
        if kind == GeomType.CIRCLE:
            whole = kernel.Curve.circle(
                _xyz(center), _xyz(normal), _xyz(x_dir), float(found.radius)
            )
        else:
            whole = kernel.Curve.ellipse(
                _xyz(center),
                _xyz(x_dir),
                _xyz(frame.y_dir),
                float(found.radius),
                float(found.minor_radius),
            )
        period = 2 * pi

        def angle_of(point: Vector) -> float | None:
            """The angle of a point round the conic, if it is on it"""
            _p, t, distance = whole.closest_point(_xyz(point))
            if distance > tolerance:
                return None
            if kind == GeomType.ELLIPSE:  # its parameter is the angle
                return t
            local = point - center
            return atan2(local.dot(frame.y_dir), local.dot(frame.x_dir)) % period

        params = []
        for edge in (base, extra):
            ends = [angle_of(edge @ u) for u in (0, 0.5, 1)]
            if any(t is None for t in ends):
                return None
            params.append(_periodic_range(*ends, period))
        (b_start, b_span), (e_start, e_span) = params
        slack = tolerance * period / max(whole.length(), tolerance)
        offset = (e_start - b_start) % period
        if offset <= b_span + slack:
            start, span = b_start, max(b_span, offset + e_span)
        elif (b_start - e_start) % period <= e_span + slack:
            start = e_start
            span = max(e_span, (b_start - e_start) % period + b_span)
        else:
            return None
        if span >= period - slack:
            return whole
        if kind == GeomType.CIRCLE:
            radius = float(found.radius)

            def at(angle: float) -> tuple[float, float, float]:
                return _xyz(frame.from_local_coords((radius * cos(angle), radius * sin(angle))))

            return kernel.Curve.arc_about(
                _xyz(center), _xyz(normal), at(start), at(start + span)
            )
        return whole.trimmed(start, start + span)
    # any other curve: extend base along the curve it was cut from
    base_curve = _curve_of(base.wrapped)
    record = json.loads(base_curve.to_record_json())
    knots = record.get("curve", {}).get("knots")
    basis = base_curve
    if knots:
        record["interval"] = [knots[0], knots[-1]]
        try:
            basis = kernel.Curve.from_record_json(json.dumps(record))
        except kernel.KernelError:
            pass
    first, last = base_curve.interval
    params = []
    for u in (0, 0.5, 1):
        _p, t, distance = basis.closest_point(_xyz(extra @ u))
        if distance > tolerance:
            return None
        params.append(t)
    slack = tolerance * (last - first) / max(base.length, tolerance)
    low, high = sorted((params[0], params[2]))
    if low > last + slack or high < first - slack:
        return None
    low, high = min(low, first), max(high, last)
    try:
        return basis.trimmed(low, high)
    except kernel.KernelError:
        return None


def _analytic_subset(inner: Edge, outer: Edge, tolerance: float) -> bool:
    """Does one line lie on another, or one arc of a circle or an ellipse on
    another? See :meth:`Edge.is_subset_of`

    ``inner`` must lie on the line or conic that carries ``outer``, and the
    stretch of it that ``inner`` covers within the stretch ``outer`` does.
    """
    points = [inner.position_at(i / 4) for i in range(5)]
    if outer.geom_type == GeomType.LINE:
        start, end = outer @ 0, outer @ 1
        direction = (end - start).normalized()
        length = (end - start).length
        for point in points:
            along = (point - start).dot(direction)
            if (point - start - direction * along).length > tolerance:
                return False
            if not -tolerance <= along <= length + tolerance:
                return False
        return True
    outer_curve = _curve_of(outer.wrapped)
    if inner.is_closed and not outer.is_closed:
        return False
    return all(_on_curve(_xyz(p), outer_curve, tolerance) for p in points) and all(
        _on_curve(_xyz(inner.position_at(i / 128)), outer_curve, tolerance)
        for i in range(1, 128, 2)
    )


def _lagrange_derivative(
    points: np.ndarray, parameters: np.ndarray, at: float
) -> np.ndarray:
    """The first derivative at ``at`` of the polynomial through ``points`` at
    ``parameters``"""
    total = np.zeros(points.shape[1])
    for i, (point, u_i) in enumerate(zip(points, parameters)):
        weight = 0.0
        for k, u_k in enumerate(parameters):
            if k == i:
                continue
            term = 1 / (u_i - u_k)
            for m, u_m in enumerate(parameters):
                if m not in (i, k):
                    term *= (at - u_m) / (u_i - u_m)
            weight += term
        total += weight * point
    return total


def _interpolated(
    points: list[Vector],
    tangents: list[Vector] | None,
    scale: bool,
    parameters: list[float] | None = None,
) -> kernel.Curve:
    """The spline through ``points`` that OpenCASCADE interpolates
    (``GeomAPI_Interpolate``), built from its poles and knots

    ``tangents`` holds a tangent for each point, or ``None``. The parameter
    at each point is given or, by default, the running sum of the distances
    between the points. With no tangents two points give a line, three the
    parabola through them, more a cubic with a knot at every point whose end
    derivatives are those of the cubic through the first and the last four
    points. With tangents the spline is a cubic with a knot at every point,
    doubled where a tangent is given inside, and the tangents as its
    derivatives; an end given none takes the derivative of the cubic through
    the four points nearest it (the parabola, for three points). Scaled, each tangent is multiplied by the sum of the absolute
    coordinates of the derivative of a parabola through three of the points
    (the line through two) over the same sum of its own coordinates, the
    parabola running along the points as OpenCASCADE's ``ScaleTangents``
    steps through them: the end tangents of a spline given only those are
    both scaled by the parabola through the first three points.

    Raises:
        ValueError: two consecutive points coincide, or a tangent is zero,
            or an end of two points has no tangent
    """
    # pylint: disable=import-outside-toplevel
    from scipy.interpolate import BSpline

    xyz = np.array([tuple(p) for p in points], dtype=float)
    count = len(xyz)
    if parameters is None:
        steps = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
        if np.any(steps <= TOLERANCE):
            raise ValueError("B-spline interpolation failed: two points coincide")
        params = np.concatenate([[0.0], np.cumsum(steps)])
    else:
        params = np.array(parameters, dtype=float)
        if np.any(np.diff(params) <= 0):
            raise ValueError("B-spline interpolation failed: parameters must increase")
    if tangents is None:
        if count == 2:
            return kernel.Curve.bspline(
                [tuple(p) for p in xyz], [params[0], params[0], params[1], params[1]]
            )
        if count == 3:
            # the parabola through the points, as one Bezier piece
            s = (params[1] - params[0]) / (params[2] - params[0])
            middle = (xyz[1] - (1 - s) ** 2 * xyz[0] - s * s * xyz[2]) / (
                2 * s * (1 - s)
            )
            knots = [params[0]] * 3 + [params[2]] * 3
            return kernel.Curve.bspline(
                [tuple(p) for p in (xyz[0], middle, xyz[2])], knots
            )
        flags = [True] + [False] * (count - 2) + [True]
        derivatives = [np.zeros(3) for _ in range(count)]
        derivatives[0] = _lagrange_derivative(xyz[:4], params[:4], params[0])
        derivatives[-1] = _lagrange_derivative(xyz[-4:], params[-4:], params[-1])
    else:
        flags = [t is not None for t in tangents]
        derivatives = [
            np.zeros(3) if t is None else np.array(tuple(t), dtype=float)
            for t in tangents
        ]
        if any(f and np.abs(d).sum() <= 0 for f, d in zip(flags, derivatives)):
            raise ValueError("B-spline interpolation failed: a zero tangent")
        if scale:
            degree = 1 if count == 2 else 2
            index = 0
            for i in range(count):
                if not flags[i]:
                    continue
                window = slice(index, index + degree + 1)
                lagrange = _lagrange_derivative(xyz[window], params[window], params[i])
                derivatives[i] = (
                    derivatives[i]
                    * np.abs(lagrange).sum()
                    / np.abs(derivatives[i]).sum()
                )
                if i != 0:
                    index = min(index + 1, count - 1 - degree)
        # an end without a tangent takes that of the cubic (the parabola,
        # for three points) through the points nearest it
        if not (flags[0] and flags[-1]):
            if count < 3:
                raise ValueError(
                    "B-spline interpolation needs both end tangents for two points"
                )
            near = min(count, 4)
            if not flags[0]:
                derivatives[0] = _lagrange_derivative(
                    xyz[:near], params[:near], params[0]
                )
            if not flags[-1]:
                derivatives[-1] = _lagrange_derivative(
                    xyz[-near:], params[-near:], params[-1]
                )
    # a cubic with a knot at every point, doubled where a tangent is given
    # inside; one condition per pole
    knots = [params[0]] * 4
    conditions = [(params[0], 0, xyz[0]), (params[0], 1, derivatives[0])]
    for i in range(1, count - 1):
        knots.append(params[i])
        conditions.append((params[i], 0, xyz[i]))
        if flags[i]:
            knots.append(params[i])
            conditions.append((params[i], 1, derivatives[i]))
    knots += [params[-1]] * 4
    conditions += [(params[-1], 1, derivatives[-1]), (params[-1], 0, xyz[-1])]
    size = len(conditions)
    basis = BSpline(np.array(knots), np.eye(size), 3, extrapolate=False)
    slopes = basis.derivative(1)
    matrix = np.array(
        [(basis if order == 0 else slopes)(at) for at, order, _ in conditions]
    )
    if not np.all(np.isfinite(matrix)):
        raise ValueError("B-spline interpolation failed")
    values = np.array([value for _, _, value in conditions])
    try:
        poles = np.linalg.solve(matrix, values)
    except np.linalg.LinAlgError as exc:
        raise ValueError("B-spline interpolation failed") from exc
    return kernel.Curve.bspline(
        [tuple(float(c) for c in pole) for pole in poles], [float(k) for k in knots]
    )


def _native_derivative(edge: Any, parameter: float, order: int) -> np.ndarray:
    """The ``order``th derivative of an edge's curve at a parameter, by the
    parameter OpenCASCADE gives a curve of its kind: a line by its length,
    a circle or an ellipse by its angle; a spline by its own"""
    found = kernel.curve_type(edge)
    if found.kind not in ("line", "circle", "ellipse") or (
        found.kind != "line" and found.origin is None
    ):
        return _ev.edge_derivative(edge, parameter, order)
    tangent = np.asarray(edge.derivative_at(parameter), dtype=float)
    size = float(np.linalg.norm(tangent))
    if size == 0:
        return _ev.edge_derivative(edge, parameter, order)
    tangent = tangent / size
    if found.kind == "line":
        return tangent if order == 1 else np.zeros(3)
    centre = np.asarray(found.origin, dtype=float)
    axis = np.asarray(found.axis, dtype=float)
    offset = np.asarray(_ev.edge_point(edge, parameter), dtype=float) - centre
    offset = offset - axis * float(offset @ axis)
    if found.kind == "circle" or found.x_axis is None:
        radius = float(found.radius)
        x_dir = offset / float(np.linalg.norm(offset))
        major, minor, angle = radius, radius, 0.0
    else:
        x_dir = np.asarray(found.x_axis, dtype=float)
        major, minor = float(found.radius), float(found.minor_radius)
        y_axis = np.cross(axis, x_dir)
        angle = math.atan2(float(offset @ y_axis) / minor, float(offset @ x_dir) / major)
    y_dir = np.cross(axis, x_dir)
    if float((-major * math.sin(angle) * x_dir + minor * math.cos(angle) * y_dir) @ tangent) < 0:
        # the curve turns the other way about the axis
        y_dir, angle = -y_dir, -angle
    cos, sin = math.cos(angle), math.sin(angle)
    # the derivatives of (a cos t, b sin t) in turn
    cycle = [
        (-major * sin, minor * cos),
        (-major * cos, -minor * sin),
        (major * sin, -minor * cos),
        (major * cos, minor * sin),
    ]
    along_x, along_y = cycle[(order - 1) % 4]
    result = along_x * x_dir + along_y * y_dir
    # no rounding noise in the components that are zero
    result[np.abs(result) <= 1e-14 * max(major, 1.0)] = 0.0
    return result


def _one_sided_offset_reversed(
    side: Side, distance: float, normal: Vector, is_straight: bool
) -> bool:
    """Does upstream's offset of an open wire to one side run against it?

    Upstream offsets the wire all round and keeps the side asked for, which
    then runs the way the outline round it does. A straight wire's offset
    runs back along it on the right. Otherwise the side the distance puts
    the offset on (the other one for a negative distance) is taken about
    the normal of the plane of the wire that points along its largest
    component; the offset runs back along the wire on the left.
    """
    if is_straight:
        return side == Side.RIGHT
    left = (side == Side.LEFT) == (distance >= 0)
    leading = max((normal.X, normal.Y, normal.Z), key=abs)
    if leading < 0:
        left = not left
    return left


def _merge_collinear(
    wire: Any, tolerance: float = TOLERANCE, kept: list[np.ndarray] | None = None
) -> Any:
    """A binding wire with each run of consecutive lines along one line made
    one line, as an offset with extended corners comes back in pieces

    Joints at the points ``kept`` stay: an offset keeps a piece for each
    piece of the wire it offsets, also where two of them carry on straight.
    """
    kept = kept or []

    def joins(first: kernel.Curve, second: kernel.Curve) -> bool:
        joint = np.asarray(first.end_point)
        if any(np.linalg.norm(joint - point) <= tolerance for point in kept):
            return False
        return _collinear(first, second, tolerance)

    curves = list(wire.curves)
    exact = [_exact_arc(curve) for curve in curves]
    merged: list[kernel.Curve] = []
    for curve in exact:
        if merged and joins(merged[-1], curve):
            merged[-1] = kernel.Curve.line(merged[-1].start_point, curve.end_point)
        else:
            merged.append(curve)
    if wire.is_closed and len(merged) > 2 and joins(merged[-1], merged[0]):
        merged[0] = kernel.Curve.line(merged[-1].start_point, merged[0].end_point)
        merged.pop()
    if len(merged) == len(curves) and all(a is b for a, b in zip(exact, curves)):
        return wire
    return kernel.sc.Wire(merged)


def _exact_arc(curve: kernel.Curve) -> kernel.Curve:
    """An open curve the kernel approximates a circular arc with, as that
    exact arc: the offset of an arc is an arc, but a trimmed one can come
    back as a spline that only fits it"""
    found = kernel.curve_type(curve)
    if found.kind != "circle" or not isinstance(found, kernel.FittedCurveType):
        return curve
    start, end = np.asarray(curve.start_point), np.asarray(curve.end_point)
    if np.linalg.norm(end - start) <= TOLERANCE:
        return curve
    low, high = curve.interval
    try:
        return kernel.Curve.arc_through(
            curve.start_point, curve.point_at((low + high) / 2), curve.end_point
        )
    except kernel.KernelError:  # pragma: no cover
        return curve


def _collinear(first: kernel.Curve, second: kernel.Curve, tolerance: float) -> bool:
    """Is ``second`` a line carrying on straight from the end of line ``first``"""
    for curve in (first, second):
        if curve.curve_type(kernel.GEOM_TYPE_TOLERANCE).kind != "line":
            return False
    a, b = np.asarray(first.start_point), np.asarray(first.end_point)
    c = np.asarray(second.end_point)
    ab, bc = b - a, c - b
    if np.dot(ab, bc) <= 0:
        return False
    return float(np.linalg.norm(np.cross(ab, bc))) <= tolerance * float(
        np.linalg.norm(ab) + np.linalg.norm(bc)
    )


def _curve_record(value: Any) -> dict | None:
    """The kernel's description of an edge's curve: its kind, poles, knots and
    weights, and the stretch of it the edge covers"""
    try:
        return json.loads(_curve_of(value).to_record_json())
    except (kernel.KernelError, ValueError):
        return None


def _records_equal(first: Any, second: Any, tolerance: float) -> bool:
    """Are two curve records the same, numbers within tolerance"""
    if isinstance(first, dict) and isinstance(second, dict):
        return first.keys() == second.keys() and all(
            _records_equal(first[k], second[k], tolerance) for k in first
        )
    if isinstance(first, (list, tuple)) and isinstance(second, (list, tuple)):
        return len(first) == len(second) and all(
            _records_equal(a, b, tolerance) for a, b in zip(first, second)
        )
    if isinstance(first, (int, float)) and isinstance(second, (int, float)):
        return abs(first - second) < tolerance
    return first == second


def _ellipse_arc(edge: Edge, found: Any) -> kernel.Curve | None:
    """The arc of the ellipse the kernel recognised in an edge, with the edge's
    ends and direction"""
    if found.x_axis is None or found.axis is None:
        return None
    center = Vector(*found.origin)
    normal = Vector(*found.axis)
    x_dir = Vector(*found.x_axis)
    y_dir = normal.cross(x_dir)
    start, quarter = edge.position_at(0), edge.position_at(0.25)
    if (start - center).cross(quarter - center).dot(normal) < 0:
        # the edge runs clockwise about the axis: turn the frame over
        y_dir = -y_dir
    whole = kernel.Curve.ellipse(
        _xyz(center),
        _xyz(x_dir),
        _xyz(y_dir),
        float(found.radius),
        float(found.minor_radius),
    )
    low, high = whole.interval
    period = high - low
    t0 = whole.closest_point(_xyz(start))[1]
    if edge.is_closed:
        return whole.trimmed(t0, t0 + period)
    t1 = whole.closest_point(_xyz(edge.position_at(1)))[1]
    return whole.trimmed(t0, t0 + (t1 - t0) % period)


def _fitted_conic(edge: Edge, tolerance: float) -> kernel.Curve | None:
    """The arc of a circle or an ellipse an edge lies on, found by fitting a
    conic to points along it, if every point of each lies within
    ``tolerance`` of the other"""
    count = 40
    points = np.array([_xyz(edge.position_at(i / count)) for i in range(count + 1)])
    centroid = points.mean(axis=0)
    _u, sizes, axes = np.linalg.svd(points - centroid)
    scale = float(sizes[0]) / np.sqrt(len(points))
    if scale <= 0 or sizes[1] <= 1e-9 * sizes[0]:
        return None  # a point or a line
    normal = axes[2]
    if np.max(np.abs((points - centroid) @ normal)) > tolerance:
        return None  # not flat
    flat = (points - centroid) @ axes[:2].T / scale
    x, y = flat[:, 0], flat[:, 1]
    design = np.column_stack([x * x, x * y, y * y, x, y, np.ones_like(x)])
    a, b, c, d, e, f = np.linalg.svd(design)[2][-1]
    if b * b - 4 * a * c >= 0:
        return None  # a parabola or a hyperbola
    x0, y0 = np.linalg.solve([[2 * a, b], [b, 2 * c]], [-d, -e])
    constant = a * x0 * x0 + b * x0 * y0 + c * y0 * y0 + d * x0 + e * y0 + f
    values, vectors = np.linalg.eigh(np.array([[a, b / 2], [b / 2, c]]))
    if constant == 0 or np.any(-constant / values <= 0):
        return None
    radii = np.sqrt(-constant / values) * scale  # eigh sorts: major radius first
    center = centroid + scale * (x0 * axes[0] + y0 * axes[1])
    major_dir = vectors[0, 0] * axes[0] + vectors[1, 0] * axes[1]
    edge_curve = _curve_of(edge.wrapped)

    def fits(curve: kernel.Curve) -> bool:
        """Is every point of each close to the other"""
        if any(curve.closest_point(tuple(p))[2] > tolerance for p in points):
            return False
        return all(
            edge_curve.closest_point(
                curve.point_at(_param_at_fraction(curve, i / count))
            )[2]
            <= tolerance
            for i in range(count + 1)
        )

    candidates: list[Callable[[], kernel.Curve | None]] = []
    start, middle, end = (edge.position_at(u) for u in (0, 0.5, 1))
    if edge.is_closed:
        origin = Vector(*center)
        turn = (start - origin).cross(edge.position_at(0.25) - origin).normalized()
        candidates.append(
            lambda: kernel.Curve.circle(
                _xyz(origin),
                _xyz(turn),
                _xyz((start - origin).normalized()),
                (start - origin).length,
            )
        )
    else:
        candidates.append(
            lambda: kernel.Curve.arc_through(_xyz(start), _xyz(middle), _xyz(end))
        )
    recognised = SimpleNamespace(
        origin=tuple(center),
        axis=tuple(normal),
        x_axis=tuple(major_dir),
        radius=float(radii[0]),
        minor_radius=float(radii[1]),
    )
    candidates.append(lambda: _ellipse_arc(edge, recognised))
    for candidate in candidates:
        try:
            curve = candidate()
            if curve is not None and fits(curve):
                return curve
        except kernel.KernelError:
            continue
    return None


def _with_ends(
    curve: kernel.Curve, start: Sequence[float], end: Sequence[float]
) -> kernel.Curve:
    """A curve moved to begin and end at nearby points: a line is rebuilt,
    any other curve is joined to short lines at the ends that moved"""
    if curve.curve_type(kernel.GEOM_TYPE_TOLERANCE).kind == "line":
        return kernel.Curve.line(tuple(start), tuple(end))
    result = curve
    if np.linalg.norm(np.subtract(start, curve.start_point)) > 1e-12:
        result = kernel.Curve.line(tuple(start), curve.start_point).joined(result)
    if np.linalg.norm(np.subtract(end, curve.end_point)) > 1e-12:
        result = result.joined(kernel.Curve.line(curve.end_point, tuple(end)))
    return result


def _self_crossings(
    curve: kernel.Curve, tolerance: float, samples: int = 256
) -> list[Vector]:
    """The points where a curve crosses itself.

    The curve is sampled into a polyline, crossing segment pairs that are not
    neighbours are found, and each is refined with Newton steps on the curve.
    """
    params = [_param_at_fraction(curve, i / samples) for i in range(samples + 1)]
    pts = np.array([curve.point_at(t) for t in params])
    starts, ends = pts[:-1], pts[1:]
    step = float(np.max(np.linalg.norm(ends - starts, axis=1)))
    found: list[Vector] = []
    for i in range(samples - 2):
        # closest approach between segment i and every later non-adjacent one
        p0, d0 = starts[i], ends[i] - starts[i]
        q0, d1 = starts[i + 2 :], ends[i + 2 :] - starts[i + 2 :]
        r = p0 - q0
        a = d0 @ d0
        e = np.einsum("ij,ij->i", d1, d1)
        b = d1 @ d0
        c = r @ d0
        f = np.einsum("ij,ij->i", d1, r)
        denom = a * e - b * b
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.clip(np.where(denom > 1e-30, (b * f - c * e) / denom, 0.0), 0, 1)
            t = np.clip(np.where(e > 1e-30, (b * s + f) / e, 0.0), 0, 1)
            s = np.clip(np.where(a > 1e-30, (b * t - c) / a, 0.0), 0, 1)
        gap = np.linalg.norm(p0 + np.outer(s, d0) - (q0 + t[:, None] * d1), axis=1)
        for k in np.nonzero(gap < 0.1 * step)[0]:
            j = i + 2 + int(k)
            if i == 0 and j == samples - 1 and curve.is_closed:
                continue
            u = params[i] + s[k] * (params[i + 1] - params[i])
            v = params[j] + t[k] * (params[j + 1] - params[j])
            for _ in range(30):
                pu, pv = np.asarray(curve.point_at(u)), np.asarray(curve.point_at(v))
                du = np.asarray(curve.derivative_at(u))
                dv = np.asarray(curve.derivative_at(v))
                jac = np.column_stack([du, -dv])
                delta = np.linalg.lstsq(jac, pv - pu, rcond=None)[0]
                u += delta[0]
                v += delta[1]
                if np.linalg.norm(delta) < 1e-14:
                    break
            lo, hi = curve.interval
            if not (lo <= u <= hi and lo <= v <= hi):
                continue
            pu, pv = np.asarray(curve.point_at(u)), np.asarray(curve.point_at(v))
            if np.linalg.norm(pu - pv) > tolerance:
                continue
            ends_at = [np.asarray(curve.start_point), np.asarray(curve.end_point)]
            point = (pu + pv) / 2
            if abs(u - v) < 1e-9 or (
                curve.is_closed
                and any(np.linalg.norm(point - x) <= tolerance for x in ends_at)
            ):
                continue
            found.append(Vector(*point))
    return found


def _plane_crossings(
    curve: Any, plane: Plane
) -> tuple[bool, list[tuple[float, tuple]], list[tuple[float, float]]]:
    """Where a curve meets a plane: whether it lies in it, the isolated
    crossings as (curve parameter, point) and the parameter stretches in it"""
    origin, x_dir, y_dir = plane.origin, plane.x_dir, plane.y_dir
    lies_in, found, stretches = curve.plane_intersections(
        _xyz(origin), _xyz(x_dir), _xyz(y_dir)
    )
    crossings = []
    for x, y in found:
        # the kernel gives crossings in the plane's own coordinates
        point = origin + x_dir * x + y_dir * y
        _closest, t, _distance = curve.closest_point(_xyz(point))
        crossings.append((t, _xyz(point)))
    return lies_in, crossings, stretches


def _axis_edge(axis: Axis, reach: Shape) -> Edge:
    """A stretch of an axis long enough to cross the whole of ``reach``"""
    box = reach.bounding_box(optimal=False)
    position = Vector(axis.position)
    half = box.diagonal + (box.center() - position).length + 1.0
    return Edge.make_line(
        position - axis.direction * half, position + axis.direction * half
    )


def _project_curves(
    curves: Iterable[kernel.Curve], target: Any, direction: Vector
) -> list[kernel.Curve]:
    """The curves projected along ``direction`` onto every face of a value"""
    faces = [f for v in kernel.top_level(target) for f in kernel.entities(v, "Face")]
    found: list[kernel.Curve] = []
    for face in faces:
        if isinstance(face, kernel.Body):
            body, index = face, 0
        else:
            body, index = face.body, face.index
        for curve in curves:
            try:
                pieces = curve.project_to_face(body, index, direction=_xyz(direction))
            except (kernel.KernelArgumentError, kernel.sc.EmptyResultError):
                continue  # misses this face
            # faces meeting at an edge both take a piece lying along it
            found.extend(p for p in pieces if not _lies_on(p, found, TOLERANCE))
    return found


def _chains(curves: Sequence[kernel.Curve]) -> list[Any]:
    """Curves joined end to end into as few wires as they make"""
    if not curves:
        return []
    return list(kernel.sc.Wire.chains(list(curves), tolerance=TOLERANCE))


def _sample_parameters(edge: Any, deflection: float) -> list[float]:
    """Parameters along an edge close enough together that the polygon
    through their points stays within ``deflection`` of the edge"""
    start, end = edge.interval

    def point(t: float) -> np.ndarray:
        return np.asarray(edge.point_at(t), dtype=float)

    def deviation(a: float, b: float) -> float:
        pa, pb = point(a), point(b)
        chord = pb - pa
        size = float(np.linalg.norm(chord))
        worst = 0.0
        for f in np.linspace(0.0, 1.0, 9)[1:-1]:
            p = point(a + f * (b - a))
            if size < 1e-15:
                worst = max(worst, float(np.linalg.norm(p - pa)))
            else:
                off = p - pa - chord * (np.dot(p - pa, chord) / size**2)
                worst = max(worst, float(np.linalg.norm(off)))
        return worst

    params = [start]
    stack = [(start, end, 0)]
    while stack:
        a, b, depth = stack.pop()
        if depth < 20 and deviation(a, b) > deflection:
            middle = (a + b) / 2
            stack.append((middle, b, depth + 1))
            stack.append((a, middle, depth + 1))
        else:
            params.append(b)
    return params



class DrawingViewOutput(NamedTuple):
    """What :meth:`~topology.Mixin1D.drawing_view` gives back: the edges of the shape as
    seen from the viewpoint, split by hidden-line removal.

    ``visible, hidden = part.drawing_view(viewpoint)`` unpacks it, and the fields are
    there by name too.

    Args:
        visible (ShapeList[Edge]): edges in sight from the viewpoint
        hidden (ShapeList[Edge]): edges behind the shape's own surface
    """

    visible: ShapeList[Edge]
    hidden: ShapeList[Edge]


def _drop_subset_edges(
    edges: list[Edge], references: list[Edge] | None, tolerance: float
) -> list[Edge]:
    """Remove the edges that lie on another edge

    With ``references``, an edge is dropped when it is a subset of one of them;
    without, when it is a subset of another of ``edges``, keeping one of each
    set of identical edges. The order of the kept edges is unchanged.
    """
    boxes = [edge.bounding_box(optimal=False) for edge in edges]
    if references is None:
        # Longest first, so each edge is tested against those that can hold it
        kept: list[int] = []
        for i in sorted(range(len(edges)), key=lambda i: -edges[i].length):
            if not any(
                boxes[i].intersects(boxes[k], tolerance)
                and edges[i].is_subset_of(edges[k], tolerance)
                for k in kept
            ):
                kept.append(i)
        return [edges[i] for i in sorted(kept)]

    reference_boxes = [edge.bounding_box(optimal=False) for edge in references]
    return [
        edge
        for edge, box in zip(edges, boxes)
        if not any(
            box.intersects(reference_box, tolerance)
            and edge.is_subset_of(reference, tolerance)
            for reference, reference_box in zip(references, reference_boxes)
        )
    ]


def _merge_edges(edges: list[Edge], tolerance: float) -> list[Edge]:
    """Merge every pair of edges that lie on the same curve and touch or overlap"""
    merged = list(edges)
    boxes = [edge.bounding_box(optimal=False) for edge in merged]
    i = 0
    while i < len(merged):
        j = i + 1
        while j < len(merged):
            both = (
                merged[i].merge(merged[j], tolerance)
                if boxes[i].intersects(boxes[j], tolerance)
                else None
            )
            if both is None:
                j += 1
                continue
            # Grow edge i and check it again against everything after it
            merged[i], boxes[i] = both, both.bounding_box(optimal=False)
            del merged[j], boxes[j]
            j = i + 1
        i += 1
    return merged


class Mixin1D(Shape[TOPODS]):
    """Methods to add to the Edge and Wire classes"""

    # ---- Properties ----

    @property
    def _dim(self) -> int:
        """Dimension of Edges and Wires"""
        return 1

    @property
    def is_closed(self) -> bool:
        """Are the start and end points equal?"""
        if self.is_empty:
            raise ValueError("Can't determine if empty Edge or Wire is closed")
        return _ev.is_closed(self.wrapped)

    @property
    def is_forward(self) -> bool:
        """Does the Edge/Wire loop forward or reverse"""
        if self.is_empty:
            raise ValueError("Can't determine direction of empty Edge or Wire")
        return True

    @property
    def convexity(self) -> Convexity:
        """How the shape this edge was selected from sits around it.

        An edge of a solid or shell is a crease between two faces, and the
        dihedral angle through the material says which way the crease turns:
        ``CONVEX`` on the outer edge of a box, ``CONCAVE`` at the inner corner
        of a pocket, ``SMOOTH`` where a fillet meets the face it blends into.
        The angle is sampled along the edge, so one that turns one way at one
        end and the other way at the other is a ``SADDLE``. A seam edge, with
        the same face on both sides, is ``SMOOTH``.

        The faces come from ``topo_parent``, so the edge has to have been
        selected from a shape rather than built on its own. See
        :class:`~build_enums.Convexity`.

        Raises:
            ValueError: the edge has no ``topo_parent``; it lies on one face
                only, as a boundary edge of a face or open shell does; or more
                than two faces meet at it
        """
        faces = topo_explore_connected_faces(self)
        if len(faces) == 1:
            if _edge_is_seam_of(self.wrapped, faces[0]):
                return Convexity.SMOOTH
            raise ValueError(
                "this edge lies on one face only, so there is no crease to "
                "classify - convexity needs an edge shared by two faces"
            )
        if len(faces) != 2:
            raise ValueError(
                f"{len(faces)} faces meet at this edge - convexity needs exactly two"
            )
        return _dihedral_convexity(self.wrapped, faces[0], faces[1])

    @property
    def is_interior(self) -> bool:
        """Is this a concave edge of the shape it was selected from?

        Equivalent to ``edge.convexity == Convexity.CONCAVE``: the material
        closes around the edge by more than half a turn, as at the inner
        corner of a pocket. See :attr:`convexity`.

        Raises:
            ValueError: the edge cannot be classified, see :attr:`convexity`
        """
        return self.convexity == Convexity.CONCAVE

    @property
    def length(self) -> float:
        """Edge or Wire length"""
        return _ev.length(self.wrapped)

    @property
    def radius(self) -> float:
        """Calculate the radius.

        Note that when applied to a Wire, the radius is simply the radius of the first edge.

        Args:

        Returns:
          radius

        Raises:
          ValueError: if kernel can not reduce the shape to a circular edge

        """
        value = self.wrapped
        if isinstance(value, kernel.WIRES):
            # Wire: the radius of the first edge
            value = kernel.wire_edges(value)[0]
        found = kernel.curve_type(value)
        if found.kind != "circle" or found.radius is None:
            raise ValueError("Shape could not be reduced to a circle")
        return kernel.snapped(float(found.radius))

    @property
    def volume(self) -> float:
        """volume - the volume of this Edge or Wire, which is always zero"""
        return 0.0

    def mass(self, mass_unit: Unit = Unit.G, length_unit: Unit = Unit.MM) -> float:
        """mass - the mass of this Edge or Wire, which is always zero"""
        del mass_unit, length_unit  # a 1D shape has no mass to express in them
        return 0.0

    # ---- Class Methods ----

    @classmethod
    def extrude(
        cls, obj: Shape, direction: VectorLike
    ) -> Edge | Face | Shell | Solid | Compound:
        """Unused - only here because Mixin1D is a subclass of Shape"""
        return NotImplemented

    # ---- Static Methods ----

    @staticmethod
    def _to_param(edge_wire: Mixin1D, value: float | VectorLike, name: str) -> float:
        """Convert a float or VectorLike into a curve parameter."""
        if isinstance(value, (int, float)):
            return float(value)
        try:
            point = Vector(value)
        except TypeError as exc:
            raise TypeError(
                f"{name} must be a float or VectorLike, not {value!r}"
            ) from exc
        param = edge_wire.param_at_point(point)
        if edge_wire.is_closed and min(param, 1.0 - param) < 1e-9:
            # The seam of a closed edge or wire is both its start and its end
            return 1.0 if name == "end" else 0.0
        return param

    # ---- Instance Methods ----

    @overload
    def __add__(self, other: None) -> Self: ...
    @overload
    def __add__(self, other: Shape | Iterable[Shape]) -> Edge | Wire | Curve: ...
    def __add__(
        self, other: None | Shape | Iterable[Shape]
    ) -> Edge | Wire | Curve | Self:
        """fuse shape to wire/edge operator +"""

        # Convert `other` to a list of kernel values, leaving out empty shapes
        if other is None:
            summand_values = []
        else:
            summand_values = [
                value
                for o in ([other] if isinstance(other, Shape) else other)
                if o is not None and not o.is_empty
                for value in kernel.top_level(o.wrapped)
            ]
        # If there is nothing to add return the original object
        if not summand_values:
            return self

        if not all(kernel.dimension(value) == 1 for value in summand_values):
            raise ValueError("Only shapes with the same dimension can be added")

        # Convert back to Edge/Wire objects now that it's safe to do so
        summands = ShapeList(
            [tcast(Edge | Wire, Mixin1D.cast(value)) for value in summand_values]
        )
        summand_edges = [e for summand in summands for e in summand.edges()]

        # An edge lying on another connects to it at the end they share, so
        # joining would keep both, one on top of the other; a fuse merges them
        own_edges = [] if self.is_empty else list(self.edges())
        doubled = any(
            shorter.is_subset_of(longer)
            for index, summand_edge in enumerate(summand_edges)
            for placed in own_edges + summand_edges[:index]
            for shorter, longer in [
                sorted((summand_edge, placed), key=lambda edge: edge.length)
            ]
        )

        if self.is_empty:  # an empty object
            if len(summands) == 1:
                sum_shape: Edge | Wire | Shape = summands[0]
            else:
                try:
                    if doubled:
                        raise ValueError("Edges lying on one another are fused")
                    sum_shape = _joined_wire(summand_edges, [], [])
                except ValueError:
                    # pylint: disable=[no-member]
                    sum_shape = summands.first.fuse(*summands[1:])
        else:
            try:
                if doubled:
                    raise ValueError("Edges lying on one another are fused")
                sum_shape = _joined_wire(
                    self.edges() + ShapeList(summand_edges), [], []
                )
            except ValueError:
                sum_shape = self.fuse(*summands)

        if SkipClean.clean:
            sum_shape = sum_shape.clean()
            if not isinstance(sum_shape, (Edge, Wire)):
                # the fused pieces may make up one wire, or one edge, again
                pieces = list(sum_shape.edges())
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        joined = _wire_value([_curve_of(e.wrapped) for e in pieces])
                    except ValueError:
                        joined = None
                if isinstance(joined, kernel.sc.Wire):
                    sum_shape = Wire(joined).clean()
                else:
                    merged = _merged_neighbours(pieces)
                    if len(merged) == 1:
                        sum_shape = merged[0]

        # If there is only one Edge, return that
        if len(sum_shape.edges()) == 1:
            sum_shape = sum_shape.edge()

        return sum_shape

    def __matmul__(self, position: float) -> Vector:
        """Position on wire operator @"""
        return self.position_at(position)

    def __mod__(self, position: float) -> Vector:
        """Tangent on wire operator %"""
        return self.tangent_at(position)

    def __xor__(self, position: float) -> Location:
        """Location on wire caret operator ^"""
        return self.location_at(position)

    def clean(self) -> Self:
        """clean

        Merge neighbouring edges of a wire that lie on one curve, such as
        collinear lines or arcs of one circle, into single edges.

        Returns:
            Self: the cleaned edge or wire
        """
        if self.is_empty or not isinstance(self, Wire):
            return self
        if not isinstance(self.wrapped, kernel.sc.Wire):
            return self  # a branching wire
        edges = [Edge(curve) for curve in _oriented_curves(self.wrapped)]
        merged = _merged_neighbours(edges)
        if len(merged) == len(edges):
            return self
        value = _wire_value([_curve_of(e.wrapped) for e in merged], True)
        return self._copied(lambda _: value, keep_history=False)

    def center(self, center_of: CenterOf = CenterOf.GEOMETRY) -> Vector:
        """Center of object

        Return the center based on center_of

        Args:
            center_of (CenterOf, optional): centering option. Defaults to CenterOf.GEOMETRY.

        Returns:
            Vector: center
        """
        self._needs_geometry("center")
        if center_of == CenterOf.GEOMETRY:
            middle = self.position_at(0.5)
        elif center_of == CenterOf.MASS:
            middle = Vector(*_mass_properties(self.wrapped)["center"])
        else:  # center_of == CenterOf.BOUNDING_BOX:
            middle = self.bounding_box().center()
        # The kernel's intersection curves carry a bit or two of noise (a
        # circle cut by the plane z=147 can be centred at 146.99999999999997);
        # take it off so centres that are equal compare equal, as sorting
        # and grouping by position expect.
        return Vector(*(kernel.snapped(c) for c in middle))

    def common_plane(
        self, *lines: Edge | Wire | None, tolerance: float = TOLERANCE
    ) -> None | Plane:
        """common_plane

        Find the plane containing all the edges/wires (including self). If there
        is no common plane return None. If the edges are coaxial, select one
        of the infinite number of valid planes.

        Args:
            lines (sequence of Edge | Wire): edges in common with self
            tolerance (float): amount lines can deviate from plane. Defaults to TOLERANCE.

        Returns:
            None |  Plane: Either the common plane or None
        """
        # Note: BRepLib_FindSurface is not helpful as it requires the
        # Edges to form a surface perimeter.
        points: list[Vector] = []
        all_lines: list[Edge | Wire] = [
            line for line in [self, *lines] if line is not None
        ]
        if any(not isinstance(line, (Edge, Wire)) for line in all_lines):
            raise ValueError("Only Edges or Wires are valid")
        if any(line.is_empty for line in all_lines):
            return None  # nothing lies in no plane

        result = None
        # Are they all co-axial - if so, select one of the infinite planes
        all_edges: list[Edge] = [e for l in all_lines for e in l.edges()]
        if all(e.geom_type == GeomType.LINE for e in all_edges):
            as_axis = [Axis(e @ 0, e % 0) for e in all_edges]
            if all(a0.is_coaxial(a1) for a0, a1 in combinations(as_axis, 2)):
                origin = as_axis[0].position
                x_dir = as_axis[0].direction
                z_dir = Plane(as_axis[0]).x_dir
                result = Plane(origin, z_dir=z_dir)

        if result is None:  # not coaxial
            # Shorten any infinite lines (from converted Axis)
            normal_lines = list(filter(lambda line: line.length <= 1e50, all_lines))
            infinite_lines = filter(lambda line: line.length > 1e50, all_lines)
            shortened_lines = [l.trim_to_length(0.5, 10) for l in infinite_lines]
            all_lines = normal_lines + shortened_lines

            for line in all_lines:
                num_points = 2 if line.geom_type == GeomType.LINE else 8
                points.extend(
                    [line.position_at(i / (num_points - 1)) for i in range(num_points)]
                )
            points = list(set(points))  # unique points
            extreme_areas = {}
            for subset in combinations(points, 3):
                vector1 = subset[1] - subset[0]
                vector2 = subset[2] - subset[0]
                area = 0.5 * (vector1.cross(vector2).length)
                extreme_areas[area] = subset
            # The points that create the largest area make the most accurate plane
            extremes = extreme_areas[sorted(list(extreme_areas.keys()))[-1]]

            # Create a plane from these points
            x_dir = (extremes[1] - extremes[0]).normalized()
            z_dir = (extremes[2] - extremes[0]).cross(x_dir)
            try:
                c_plane = Plane(
                    origin=(sum(extremes, Vector(0, 0, 0)) / 3), z_dir=z_dir
                )
            except ValueError:
                # There is no valid common plane
                result = None
            else:
                # Are all of the points on the common plane
                common = all(c_plane.contains(p, tolerance) for p in points)
                result = c_plane if common else None

        if result is None:
            return result

        # Center the plane on the lines
        # pylint: disable=consider-using-generator
        global_center = sum(
            [e.position_at(0.5) for e in all_lines], start=Vector(0, 0, 0)
        ) / len(all_lines)
        center_axis = Axis(global_center, result.z_dir)
        plane_origin = result.intersect(center_axis)
        assert isinstance(plane_origin, Vector)

        return result.shift_origin(plane_origin)

    def curvature_comb(
        self, count: int = 100, max_tooth_size: float | None = None
    ) -> ShapeList[Edge]:
        """
        Build a *curvature comb* for a planar (XY) 1D curve.

        A curvature comb is a set of short line segments (“teeth”) erected
        perpendicular to the curve that visualize the signed curvature κ(u).
        Tooth length is proportional to the magnitude of κ and the direction
        encodes the sign (left normal for κ>0, right normal for κ<0). This is
        useful for inspecting fairness and continuity (C0/C1/C2) of edges and
        wires.

        Args:
            count (int, optional): Number of uniformly spaced samples over the normalized
                parameter. Increase for a denser comb. Defaults to 100.
            max_tooth_size (float | None, optional): Maximum tooth height in model units.
                If None, set to 10% maximum curve dimension. Defaults to None.

        Raises:
            ValueError: Empty curve.
            ValueError: If the curve is not planar on `Plane.XY`.

        Returns:
            ShapeList[Edge]: A list of short `Edge` objects (lines) anchored on the curve
            and oriented along the left normal `n̂ = normalize(t) × +Z`.

        Notes:
            - On circles, κ = 1/R so tooth length is constant.
            - On straight segments, κ = 0 so no teeth are drawn.
            - At inflection points κ→0 and the tooth flips direction.
            - At C0 corners the tangent is discontinuous; nearby teeth may jump.
              C1 yields continuous direction; C2 yields continuous magnitude as well.

        Example:
            >>> comb = my_wire.curvature_comb(count=200, max_tooth_size=2.0)
            >>> show(my_wire, Curve(comb))

        """
        if self.is_empty:
            raise ValueError("Can't create curvature_comb for empty curve")
        pln = self.common_plane()
        if pln is None or not isclose(abs(pln.z_dir.Z), 1.0, abs_tol=TOLERANCE):
            raise ValueError("curvature_comb only works for curves on Plane.XY")

        # If periodic the first and last tooth would be the same so skip them
        u_values = np.linspace(0, 1, count, endpoint=not self.is_closed)

        # first pass: gather kappas for scaling
        kappas = []
        tangents, curvatures = [], []
        for u in u_values:
            tangent = self.tangent_at(u)
            # the kernel's own curvature, exact across the knots of a spline
            edge, parameter, _forward = _ev.locate(self.wrapped, float(u), False)
            curve = edge if isinstance(edge, kernel.Curve) else edge.to_curve()
            curvature = Vector(*curve.curvature_at(parameter))
            tangents.append(tangent)
            curvatures.append(curvature)
            cross = tangent.cross(curvature)
            kappa = curvature.length
            # signed for XY:
            sign = 1.0 if cross.Z >= 0 else -1.0
            kappas.append(sign * kappa)

        # choose a scale so the tallest tooth is max_tooth_size
        max_kappa_size = max(TOLERANCE, max(abs(k) for k in kappas))
        curve_size = max(self.bounding_box().size)
        max_tooth_size = (
            max_tooth_size if max_tooth_size is not None else curve_size / 10
        )
        scale = max_tooth_size / max_kappa_size

        comb_edges = ShapeList[Edge]()
        for u, kappa, tangent in zip(u_values, kappas, tangents):
            # Avoid tiny teeth
            if abs(length := scale * kappa) < TOLERANCE:
                continue
            pnt_on_curve = self @ u
            # left normal in XY (principal normal direction for a planar curve)
            kappa_dir = tangent.normalized().cross(Vector(0, 0, 1))
            comb_edges.append(
                Edge.make_line(pnt_on_curve, pnt_on_curve + length * kappa_dir)
            )

        return comb_edges

    def derivative_at(
        self,
        position: float | VectorLike,
        order: int = 2,
        position_mode: PositionMode = PositionMode.PARAMETER,
    ) -> Vector:
        """Derivative At

        Generate a derivative along the underlying curve.

        Args:
            position (float | VectorLike): distance, parameter value or point
            order (int): derivative order. Defaults to 2
            position_mode (PositionMode, optional): position calculation mode. Defaults to
                PositionMode.PARAMETER.

        Raises:
            ValueError: position must be a float or a point

        Returns:
            Vector: position on the underlying curve
        """
        by_length = position_mode == PositionMode.LENGTH
        if isinstance(position, (float, int)):
            where = float(position)
        else:
            try:
                point_on_curve = Vector(position)
            except Exception as exc:
                raise ValueError("position must be a float or a point") from exc
            where = self.param_at_point(point_on_curve)
            by_length = False
        edge, parameter, forward = _ev.locate(self.wrapped, where, by_length)
        found = _native_derivative(edge, parameter, order)
        if not forward and order % 2:
            found = -found
        if not np.any(found):
            return Vector(0, 0, 0)
        return Vector(*found)

    def end_point(self) -> Vector:
        """The end point of this edge.

        Note that circles may have identical start and end points.
        """
        return Vector(*_ev.end_points(self.wrapped)[1])

    def _intersect(
        self,
        other: Shape | Vector | Location | Axis | Plane,
        tolerance: float = 1e-6,
        include_touched: bool = False,
    ) -> ShapeList | None:
        """Single-object intersection for Edge/Wire.

        Returns same-dimension overlap or crossing geometry:
        - 1D + 1D → Edge (collinear overlap) + Vertex (crossing)
        - 1D + Face/Solid/Compound → delegates to other._intersect(self)

        Args:
            other: Shape or geometry object to intersect with
            tolerance: tolerance for intersection detection
            include_touched: if True, include boundary contacts
                (only relevant when Solids are involved)
        """
        # Convert geometry objects to shapes
        if isinstance(other, Vector):
            other = Vertex(other)
        elif isinstance(other, Location):
            other = Vertex(other.position)
        elif isinstance(other, Axis):
            other = _axis_edge(other, self)

        results: ShapeList = ShapeList()

        # Trim infinite edges to the size of this shape
        if isinstance(other, Edge) and other.is_infinite:
            bbox = self.bounding_box(optimal=False)
            other = other.trim_infinite(
                bbox.diagonal + (other.center() - bbox.center()).length
            )

        if isinstance(other, Plane):
            for curve in _oriented_curves(self.wrapped):
                lies_in, crossings, stretches = _plane_crossings(curve, other)
                if lies_in:
                    results.append(Edge(curve))
                    continue
                for low, high in stretches:
                    results.append(Edge(curve.trimmed(min(low, high), max(low, high))))
                for _t, point in crossings:
                    results.append(Vertex(*point))

        # 1D + 1D: the stretches they share and the points where they cross
        elif isinstance(other, (Edge, Wire)):
            mine, theirs = _oriented_curves(self.wrapped), _oriented_curves(
                other.wrapped
            )
            common = _curve_boolean([self.wrapped], [other.wrapped], "intersect")
            results.extend(Edge(c) for c in common)
            points: list[tuple] = []
            for curve in mine:
                for other_curve in theirs:
                    try:
                        crossings = curve.intersections(other_curve, tolerance)
                    except kernel.KernelError:
                        crossings = []
                    points.extend(p for _t, _u, p in crossings)
            # where the ends of one meet the other
            for first, second in ((mine, theirs), (theirs, mine)):
                for curve in first:
                    for end in (curve.start_point, curve.end_point):
                        if any(_on_curve(end, c, tolerance) for c in second):
                            points.append(end)
            unique: list[tuple] = []
            for point in points:
                if any(
                    np.linalg.norm(np.subtract(point, kept)) <= tolerance
                    for kept in unique
                ):
                    continue
                if any(_on_curve(point, c, tolerance) for c in common):
                    continue
                unique.append(point)
            results.extend(Vertex(*p) for p in unique)

        # 1D + Vertex: point containment on edge
        elif isinstance(other, Vertex):
            if other.distance_to(self) <= tolerance:
                results.append(other)

        # Delegate to higher-order shapes (Face, Solid, etc.)
        else:
            result = other._intersect(self, tolerance, include_touched)
            if result:
                results.extend(result)

        return results if results else None

    def _split_by_plane(self, plane: Plane, keep: Keep) -> Any:
        """Split this edge/wire where it crosses a plane, see :meth:`Shape.split`"""
        origin, normal = plane.origin, plane.z_dir
        tops: list[kernel.Curve] = []
        bottoms: list[kernel.Curve] = []
        for curve in _oriented_curves(self.wrapped):
            _lies_in, crossings, _stretches = _plane_crossings(curve, plane)
            for piece in _split_curve(curve, [t for t, _point in crossings]):
                low, high = piece.interval
                middle = Vector(*piece.point_at((low + high) / 2))
                (tops if (middle - origin).dot(normal) >= 0 else bottoms).append(piece)

        def side(curves: list[kernel.Curve]) -> list[Shape]:
            if isinstance(self, Wire):
                found = [Wire(w) for w in _chains(curves)]
            else:
                found = [Edge(c) for c in curves]
            for piece in found:
                self.copy_attributes_to(piece, ["wrapped", "_NodeMixin__children"])
            return found

        top_pieces = side(tops) if keep != Keep.BOTTOM else []
        bottom_pieces = side(bottoms) if keep != Keep.TOP else []
        if keep == Keep.ALL:
            return ShapeList(top_pieces + bottom_pieces)
        top = self._one_or_list(top_pieces)
        bottom = self._one_or_list(bottom_pieces)
        if keep == Keep.BOTH:
            return (top, bottom)
        return top if keep == Keep.TOP else bottom

    def location_at(
        self,
        distance: float,
        position_mode: PositionMode = PositionMode.PARAMETER,
        frame_method: FrameMethod = FrameMethod.FRENET,
        x_dir: VectorLike | None = None,
    ) -> Location:
        """Locations along curve

        Generate a location along the underlying curve (also available via the
        caret operator ``^``, e.g., ``edge ^ 0.5``).

        Args:
            distance (float): normalized parameter or length value
            position_mode (PositionMode, optional): position calculation mode.
                Defaults to PositionMode.PARAMETER.
            frame_method (FrameMethod, optional): moving frame calculation method.
                The FRENET frame can “twist” or flip unexpectedly, especially near flat
                spots. The CORRECTED frame behaves more like a “camera dolly” or
                sweep profile would — it's smoother and more stable. Both are
                worked out on one edge at a time, so along a Wire the frame can
                roll about the tangent from one edge to the next. The CONTINUOUS
                frame is the CORRECTED frame carried from edge to edge without
                that roll, as a section swept along the Wire is carried; on an
                Edge it is the CORRECTED frame. Defaults to FrameMethod.FRENET.
            x_dir (VectorLike, optional): override the x_dir to help with plane
                creation along a 1D shape. Must be perpendicular to shapes tangent.
                Defaults to None.

        Note:
            Numeric values are normally within the shape: ``[0.0, 1.0]`` in
            parameter mode or ``[0.0, length]`` in length mode. Values outside
            that range extrapolate or wrap on an Edge where its underlying curve
            supports it, while a Wire clamps them to its first or last point.

        Returns:
            Location: A Location object representing local coordinate system
                at the specified distance.
        """
        if (
            frame_method == FrameMethod.CONTINUOUS
            and isinstance(self, Wire)
            and x_dir is None
        ):
            return self._continuous_location(distance, position_mode)
        by_length = position_mode == PositionMode.LENGTH
        origin = _ev.position(self.wrapped, distance, by_length)
        tangent = _ev.derivative(self.wrapped, distance, by_length, 1)
        tangent = tangent / np.linalg.norm(tangent)
        if x_dir is not None:
            x_axis = np.asarray(tuple(Vector(x_dir)), dtype=float)
            if abs(float(np.dot(x_axis, tangent))) > TOLERANCE * np.linalg.norm(x_axis):
                raise ValueError(
                    f"Unable to create location with given x_dir {x_dir}. "
                    f"x_dir must be perpendicular to shape's tangent "
                    f"{tuple(Vector(*tangent))}."
                )
        elif frame_method == FrameMethod.CORRECTED:
            if len(_ev.segments(self.wrapped)) > 1:
                # worked out on the edge of the wire the location is on
                edge_value, parameter, forward = _ev.locate(
                    self.wrapped, distance, by_length
                )
                piece = Edge(edge_value)
                along = _ev._length_to(edge_value, parameter)
                if not forward:
                    piece = piece.reversed(reconstruct=True)
                    along = _ev.edge_length(edge_value) - along
                x_axis = piece._corrected_normal(along, True, tangent)
            else:
                x_axis = self._corrected_normal(distance, by_length, tangent)
        else:
            x_axis = _frame_normal(self.wrapped, distance, by_length, tangent)
        return Plane(
            Vector(*origin),
            x_dir=None if x_axis is None else Vector(*x_axis),
            z_dir=Vector(*tangent),
        ).location

    def _corrected_normal(
        self, distance: float, by_length: bool, tangent: np.ndarray
    ) -> np.ndarray:
        """The x direction of the corrected (rotation minimizing) frame

        The frame starts as the Frenet frame where the shape starts curved,
        else with its x direction square to the plane the shape lies in, and
        is carried along by double reflection, so it neither twists about
        the tangent nor flips where the curvature vanishes or a wire turns a
        corner.
        """
        total = self.length
        target = distance if by_length else distance * total
        target = min(max(target, 0.0), total)

        def frame_at(at: float) -> tuple[np.ndarray, np.ndarray]:
            point = np.asarray(_ev.position(self.wrapped, at, True), dtype=float)
            direction = np.asarray(_ev.derivative(self.wrapped, at, True, 1), dtype=float)
            return point, direction / np.linalg.norm(direction)

        point, along = frame_at(0.0)
        normal = _frame_normal(self.wrapped, 0.0, True, along)
        if normal is None:
            plane = self.common_plane()
            if plane is not None and abs(plane.z_dir.dot(Vector(*along))) < 1e-9:
                axis = plane.z_dir
                for reference in (Vector(0, 0, 1), Vector(0, -1, 0), Vector(1, 0, 0)):
                    if abs(axis.dot(reference)) > TOLERANCE:
                        axis = axis if axis.dot(reference) > 0 else -axis
                        break
                normal = np.asarray(tuple(axis), dtype=float)
            else:
                normal = np.asarray(
                    tuple(Plane((0, 0, 0), z_dir=Vector(*along)).x_dir), dtype=float
                )
        steps = max(1, int(np.ceil(256 * target / total))) if total > 0 else 1
        for i in range(1, steps + 1):
            next_point, next_along = frame_at(target * i / steps)
            v1 = next_point - point
            c1 = float(v1 @ v1)
            if c1 > 1e-24:
                normal = normal - (2 / c1) * (v1 @ normal) * v1
                reflected = along - (2 / c1) * (v1 @ along) * v1
            else:
                reflected = along
            v2 = next_along - reflected
            c2 = float(v2 @ v2)
            if c2 > 1e-24:
                normal = normal - (2 / c2) * (v2 @ normal) * v2
            point, along = next_point, next_along
        normal = normal - float(normal @ tangent) * tangent
        return normal / np.linalg.norm(normal)

    def locations(
        self,
        distances: Iterable[float] | None = None,
        position_mode: PositionMode = PositionMode.PARAMETER,
        frame_method: FrameMethod = FrameMethod.FRENET,
        x_dir: VectorLike | None = None,
        deflection: float | None = None,
    ) -> list[Location]:
        """Locations along curve

        Generate locations along the curve, either at the given ``distances``
        or, with ``deflection``, wherever the curve needs one for the polygon
        through the locations to stay within that distance of it. Deflection
        gives a wire with many edges its locations in one pass over the whole
        curve, where each distance is located on its own.

        Args:
            distances (Iterable[float] | None, optional): distance or parameter
                values. Defaults to None.
            position_mode (PositionMode, optional): position calculation mode only
                applies when using distances. Defaults to PositionMode.PARAMETER.
            frame_method (FrameMethod, optional): moving frame calculation method.
                Defaults to FrameMethod.FRENET.
            x_dir (VectorLike, optional): override the x_dir to help with plane
                creation along a 1D shape. Must be perpendicular to shapes tangent.
                Defaults to None.
            deflection (float | None, optional): maximum deflection between the
                curve and the polygon through the locations. Defaults to None.

        Raises:
            ValueError: neither distances nor deflection given

        Returns:
            list[Location]: A list of Location objects representing local coordinate
                systems along the curve.
        """
        if deflection is not None:
            distances = self._deflection_parameters(deflection)
            position_mode = PositionMode.PARAMETER
        if distances is not None:
            return [
                self.location_at(d, position_mode, frame_method, x_dir)
                for d in distances
            ]
        raise ValueError("Either distances or deflection must be provided")

    def normal(self) -> Vector:
        """Calculate the normal Vector. Only possible for planar curves.

        :return: normal vector

        Args:

        Returns:

        """
        if self.is_empty:
            raise ValueError("Can't find normal of empty edge/wire")
        parts = _ev.segments(self.wrapped)
        if len(parts) == 1:
            found = kernel.curve_type(parts[0][0])
            if found.kind in ("circle", "ellipse") and found.axis is not None:
                return Vector(*found.axis)
        normal = _ev.plane_normal(_ev.samples(self.wrapped), TOLERANCE)
        if normal is None:
            raise ValueError("Normal not defined")
        return Vector(*normal)

    def to_splines(
        self, degree: int = 3, tolerance: float = 1e-3, nurbs: bool = False
    ) -> Self:
        """to_splines

        A copy of this edge or wire with every curve a B-spline: converted
        exactly where it can be, else approximated.

        Args:
            degree (int, optional): Maximum degree of an approximation.
                Defaults to 3.
            tolerance (float, optional): Approximation tolerance. Defaults to 1e-3.
            nurbs (bool, optional): Allow rational splines, which describe
                conics exactly. Defaults to False.

        Returns:
            Self: the shape with B-spline curves
        """
        if self.is_empty:
            raise ValueError("Cannot approximate an empty shape")

        def as_spline(curve: kernel.Curve) -> kernel.Curve:
            converted = curve.to_nurbs()
            if nurbs or converted.curve_type(TOLERANCE).stored == "bspline":
                record = json.loads(converted.to_record_json())["curve"]
                poles = record.get("points") or record.get("homogeneous") or []
                if len(record.get("knots", [])) - len(poles) - 1 <= degree:
                    return converted
            count = min(2000, max(32, int(curve.length() / max(tolerance, 1e-12) ** 0.5)))
            points = [
                curve.point_at(_param_at_fraction(curve, i / count))
                for i in range(count + 1)
            ]
            fitted, _bound = kernel.sc.Curve.approximate(
                points, tolerance, min(degree, len(points) - 1)
            )
            return fitted

        if isinstance(self.wrapped, (kernel.Curve, kernel.EdgeView)):
            value = as_spline(_curve_of(self.wrapped))
        else:
            value = _wire_value(
                [as_spline(c) for c in _oriented_curves(self.wrapped)], True
            )
        return self._copied(lambda _: value, keep_history=False)

    def offset_2d(
        self,
        distance: float,
        kind: Kind = Kind.ARC,
        side: Side = Side.BOTH,
        closed: bool = True,
        plane: Plane | None = None,
        as_bspline: bool = True,
    ) -> Edge | Wire:
        """2d Offset

        Offsets a planar edge/wire within its plane.

        Left and right are those of someone travelling along the edge/wire from
        its start with the normal of the plane pointing up. The plane is
        ``plane`` if given, otherwise the one the edge/wire lies in, with its
        normal taken from the location of the edge/wire or from Plane.XY where
        one of them matches. A straight edge/wire lies in many planes: that of
        its location is used if the line is in it, then Plane.XY.

        The offset of a line is a line and that of a circle is a circle, but
        the offset of any other curve is not a curve of the same kind. The
        kernel describes it as an offset curve: the original curve and a
        distance. By default each of these is replaced by a B-spline within a
        tenth of TOLERANCE of it, as some operations - STEP export among them -
        cannot handle offset curves.

        Args:
            distance (float): distance from edge/wire to offset
            kind (Kind, optional): offset corner transition. Defaults to Kind.ARC.
            side (Side, optional): side to place offset. Defaults to Side.BOTH.
            closed (bool, optional): if Side!=BOTH, close the LEFT or RIGHT
                offset of an open edge/wire. Defaults to True.
            plane (Plane, optional): plane of the offset. Needed for a straight
                edge/wire that is in neither the plane of its location nor
                Plane.XY, and to set which side is left where the normal can't
                be found. Defaults to None.
            as_bspline (bool, optional): replace the kernel's offset curves with
                B-splines; when False they are returned as they are, with a
                geom_type of GeomType.OFFSET. Defaults to True.
        Raises:
            RuntimeError: 2D offset calculation failed
            RuntimeError: Multiple Wires generated
            RuntimeError: Unexpected result type
            ValueError: Nothing is left of the offset on the requested side

        Returns:
            Wire: offset wire
        """
        # pylint: disable=too-many-locals, too-many-branches, too-many-statements
        if self.is_empty:
            raise ValueError("Can't offset an empty edge or wire")
        corner = "arc" if kind == Kind.ARC else "intersection"
        line = self if isinstance(self, Wire) else Wire([self])
        line_edges = line.edges()
        start = line.position_at(0)
        tangent = line.tangent_at(0)
        start_axis = Axis(start, tangent)
        is_straight = all(
            edge.geom_type == GeomType.LINE
            and Axis(edge @ 0, edge % 0).is_coaxial(start_axis)
            for edge in line_edges
        )

        # The normal of the plane of the offset. The edge/wire fixes the plane
        # but not which way its normal points, and a straight one doesn't fix
        # the plane either, so both are settled by the location the edge/wire
        # carries from the plane it was made on, or failing that by Plane.XY.
        # Free curves carry no location, so failing that the normal is the
        # one of Plane.XY, Plane.XZ or Plane.YZ the edge/wire lies in, or
        # that the plane's normal leans most towards
        references = [
            self.location.z_axis.direction,
            line_edges[0].location.z_axis.direction,
            Vector(0, 0, 1),
            Vector(0, -1, 0),
            Vector(1, 0, 0),
        ]
        normal: Vector | None = None
        if plane is not None:
            normal = plane.z_dir
        elif is_straight:
            for reference in references:
                if abs(reference.dot(tangent)) < TOLERANCE:
                    normal = reference
                    break
        else:
            own_plane = line.common_plane()
            if own_plane is not None:
                normal = own_plane.z_dir
                for reference in references:
                    if abs(normal.dot(reference)) > 1 - TOLERANCE:
                        normal = reference
                        break
                else:
                    for reference in references[2:]:
                        if abs(normal.dot(reference)) > TOLERANCE:
                            if normal.dot(reference) < 0:
                                normal = -normal
                            break
        if normal is None:
            raise RuntimeError(
                "2D offset failed: the edge/wire is not planar, or its plane "
                "can't be found - give a plane"
            )

        wire_value = _wire_value(_oriented_curves(line.wrapped), sequenced=True)
        if not isinstance(wire_value, kernel.sc.Wire):
            raise RuntimeError("2D offset needs one connected wire")

        def offsets(side_name: str, amount: float) -> list[Wire]:
            try:
                found = wire_value.offset_2d(
                    amount, side_name, corner, normal=_xyz(normal)
                )
            except kernel.sc.EmptyResultError:
                found = []  # the offset collapses away on this side
            except kernel.KernelError as exc:
                raise RuntimeError(
                    f"2D offset failed with distance {distance}"
                ) from exc
            # where two lines of the wire carry on straight, their offsets
            # meet at the offset of the point they share
            kept = []
            pieces = list(wire_value.curves)
            pairs = list(zip(pieces, pieces[1:]))
            if wire_value.is_closed and len(pieces) > 2:
                pairs.append((pieces[-1], pieces[0]))
            for first, second in pairs:
                if _collinear(first, second, TOLERANCE):
                    joint = Vector(*first.end_point)
                    across = normal.cross(Vector(*second.end_point) - joint)
                    across = across.normalized() * amount
                    kept += [np.asarray(tuple(joint + across)),
                             np.asarray(tuple(joint - across))]
            return [Wire(_merge_collinear(w, kept=kept)) for w in found]

        if line.is_closed:
            if side == Side.BOTH:
                # outside is to the right of a wire running anticlockwise
                # about the normal
                ring = [line.position_at(i / 64) for i in range(64)]
                turning = sum(
                    (a.cross(b) for a, b in zip(ring, ring[1:] + ring[:1])),
                    Vector(),
                ).dot(normal)
                outward = "right" if turning > 0 else "left"
                inward = "left" if turning > 0 else "right"
                side_name = outward if distance >= 0 else inward
            else:
                side_name = "left" if side == Side.LEFT else "right"
            found = offsets(side_name, abs(distance))
            if not found:
                raise ValueError(
                    f"Nothing is left of an offset of {distance} - reduce the "
                    "distance"
                )
            if len(found) > 1:
                raise RuntimeError("Multiple Wires generated")
            offset_wire = found[0]
        elif side == Side.BOTH:
            end, end_tangent = line.position_at(1), line.tangent_at(1)

            def side_ends(side_name: str) -> tuple[Vector, Vector, list[Edge]]:
                found = offsets(side_name, abs(distance))
                if len(found) == 1:
                    return found[0] @ 0, found[0] @ 1, list(found[0].edges())
                if not found:
                    # a side that closes up to a point, as inside a corner
                    # whose legs are as long as the distance
                    sign = 1 if side_name == "left" else -1
                    first = start + normal.cross(tangent) * (sign * abs(distance))
                    last = end + normal.cross(end_tangent) * (sign * abs(distance))
                    if (first - last).length <= TOLERANCE:
                        return first, first, []
                raise RuntimeError("Unexpected result type")

            left_start, left_end, left_edges = side_ends("left")
            right_start, right_end, right_edges = side_ends("right")
            # Forward along the right side first, the outline runs
            # anticlockwise about the normal. Upstream's runs anticlockwise
            # about the normal of the plane that leans towards +Z, then +Y,
            # then +X, whichever way the edge/wire runs
            leaning = next(
                (c for c in (normal.Z, normal.Y, normal.X) if abs(c) > TOLERANCE), 1
            )
            if leaning < 0:
                left_start, left_end, left_edges, right_start, right_end, right_edges = (
                    right_start, right_end, right_edges, left_start, left_end, left_edges
                )
            caps = [
                Edge.make_three_point_arc(
                    right_end, end + end_tangent * abs(distance), left_end
                ),
                Edge.make_three_point_arc(
                    left_start, start - tangent * abs(distance), right_start
                ),
            ]
            offset_wire = Wire(
                right_edges + caps[:1] + left_edges + caps[1:],
                sequenced=True,
            )
        else:
            found = offsets("left" if side == Side.LEFT else "right", abs(distance))
            if not found:
                raise ValueError(
                    f"Nothing is left of an offset of {distance} on the "
                    f"{side.name} side - reduce the distance or use the "
                    "other side"
                )
            offset_wire = found[0]
            if not closed and _one_sided_offset_reversed(
                side, distance, normal, is_straight
            ):
                curves = _oriented_curves(offset_wire.wrapped)
                offset_wire = Wire(
                    _wire_value([c.reversed() for c in reversed(curves)], sequenced=True)
                )
            if closed:
                self0 = line.position_at(0)
                self1 = line.position_at(1)
                end0 = offset_wire.position_at(0)  # pylint: disable=no-member
                end1 = offset_wire.position_at(1)  # pylint: disable=no-member
                if (self0 - end0).length - abs(distance) <= TOLERANCE:
                    edge0 = Edge.make_line(self0, end0)
                    edge1 = Edge.make_line(self1, end1)
                else:
                    edge0 = Edge.make_line(self0, end1)
                    edge1 = Edge.make_line(self1, end0)
                offset_wire = Wire(
                    line.edges() + offset_wire.edges() + ShapeList([edge0, edge1]),
                    sequenced=True,
                )

        offset_edges = offset_wire.edges()
        return offset_edges[0] if len(offset_edges) == 1 else offset_wire

    def perpendicular_line(
        self, length: float, u_value: float, plane: Plane = Plane.XY
    ) -> Edge:
        """perpendicular_line

        Create a line on the given plane perpendicular to and centered on beginning of self

        Args:
            length (float): line length
            u_value (float): position along line between 0.0 and 1.0
            plane (Plane, optional): plane containing perpendicular line. Defaults to Plane.XY.

        Returns:
            Edge: perpendicular line
        """
        start = self.position_at(u_value)
        local_plane = Plane(
            origin=start, x_dir=self.tangent_at(u_value), z_dir=plane.z_dir
        )
        line = Edge.make_line(
            start + local_plane.y_dir * length / 2,
            start - local_plane.y_dir * length / 2,
        )
        return line

    def position_at(
        self, position: float, position_mode: PositionMode = PositionMode.PARAMETER
    ) -> Vector:
        """Position At

        Generate a position along the underlying 1D shape.

        Args:
            position (float): normalized parameter or length value
            position_mode (PositionMode, optional): position calculation mode. Defaults to
                PositionMode.PARAMETER.

        Note:
            Numeric values are normally within the shape: ``[0.0, 1.0]`` in
            parameter mode or ``[0.0, length]`` in length mode. Values outside
            that range extrapolate or wrap on an Edge where its underlying curve
            supports it, while a Wire clamps them to its first or last point.

        Returns:
            Vector: position on the underlying curve
        """
        return Vector(
            *_ev.position(self.wrapped, position, position_mode == PositionMode.LENGTH)
        )

    def positions(
        self,
        distances: Iterable[float] | None = None,
        position_mode: PositionMode = PositionMode.PARAMETER,
        deflection: float | None = None,
    ) -> list[Vector]:
        """Positions along curve

        Generate positions along the underlying curve

        Args:
            distances (Iterable[float] | None, optional): distance or parameter values.
                Defaults to None.
            position_mode (PositionMode, optional): position calculation mode only applies
                when using distances. Defaults to PositionMode.PARAMETER.
            deflection (float | None, optional): maximum deflection between the curve and
                the polygon that results from the computed points. Defaults to None.


        Returns:
            list[Vector]: positions along curve
        """
        if deflection is not None:
            distances = self._deflection_parameters(deflection)
            position_mode = PositionMode.PARAMETER
        if distances is not None:
            return [self.position_at(d, position_mode) for d in distances]
        raise ValueError("Either distances or deflection must be provided")

    def _deflection_parameters(self, deflection: float) -> list[float]:
        """Fractions of the length along this edge/wire, in order, close enough
        together that the polygon through their points stays within
        ``deflection`` of it"""
        if deflection <= 0:
            raise ValueError("deflection must be positive")
        total = self.length
        fractions: list[float] = []
        before = 0.0
        for edge, forward in _ev.segments(self.wrapped):
            size = _ev.edge_length(edge)
            along = [
                _ev._length_to(edge, t)  # pylint: disable=protected-access
                for t in _sample_parameters(edge, deflection)
            ]
            if not forward:
                along = [size - a for a in reversed(along)]
            found = [(before + a) / total if total > 0 else 0.0 for a in along]
            fractions.extend(found[1:] if fractions else found)
            before += size
        return fractions

    @deprecated("project is deprecated; use project_to_shape instead.")
    def project(
        self, face: Face, direction: VectorLike, closest: bool = True
    ) -> Edge | Wire | ShapeList[Edge | Wire]:
        """Project onto a face along the specified direction

        .. deprecated::
            Use :meth:`project_to_shape` instead; ``[0]`` of its result is the
            nearest piece.

        Args:
          face: Face:
          direction: VectorLike:
          closest: bool:  (Default value = True)

        Returns:

        """
        if self.is_empty or not face:
            raise ValueError("Can't project an empty Edge or Wire onto empty Face")
        pieces = _project_curves(
            _oriented_curves(self.wrapped), face.wrapped, Vector(direction)
        )
        shapes = [Mixin1D.cast(w) for w in _chains(pieces)]
        if not closest:
            return ShapeList(shapes)
        if not shapes:
            raise ValueError("The projection misses the face")
        return min(shapes, key=self.distance_to)

    def drawing_view(
        self,
        viewpoint: VectorLike,
        up: VectorLike = (0, 0, 1),
        look_at: VectorLike | None = None,
        focus: float | None = None,
    ) -> DrawingViewOutput:
        """drawing_view

        The line drawing of this shape as seen from a viewpoint: its edges,
        split into visible and hidden by hidden-line removal.

        Each line of the drawing is returned once. Edges that lie on another
        visible edge are dropped, as are hidden edges that lie under a visible
        one, and the remaining edges that lie on the same curve and touch or
        overlap, such as the two copies of the join between unfused parts or
        the pieces of an edge split by hidden-line removal, are merged into
        one. Visible and hidden edges are merged separately.

        Edges that the kernel returns as splines but which are straight,
        circular or elliptical come back as lines, circles and ellipses.

        Args:
            viewpoint (VectorLike): where the view is taken from
            up (VectorLike, optional): direction of the view's y axis.
                Defaults to (0, 0, 1).
            look_at (VectorLike, optional): point the view is centred on.
                Defaults to None (center of shape).
            focus (float, optional): the focal length for a perspective view.
                Defaults to None (orthographic view).

        Returns:
            DrawingViewOutput: visible and hidden edges
        """

        if self.is_empty:
            raise ValueError("Can't project an empty shape")
        return _hidden_lines.drawing_view(self, viewpoint, up, look_at, focus)

    @deprecated("project_to_viewport is deprecated; use drawing_view instead.")
    def project_to_viewport(
        self,
        viewport_origin: VectorLike,
        viewport_up: VectorLike = (0, 0, 1),
        look_at: VectorLike | None = None,
        focus: float | None = None,
    ) -> DrawingViewOutput:
        """project_to_viewport

        .. deprecated::
            Use :meth:`drawing_view` instead.
        """
        return self.drawing_view(viewport_origin, viewport_up, look_at, focus)

    def start_point(self) -> Vector:
        """The start point of this edge

        Note that circles may have identical start and end points.
        """
        return Vector(*_ev.end_points(self.wrapped)[0])

    def tangent_angle_at(
        self,
        location_param: float = 0.5,
        position_mode: PositionMode = PositionMode.PARAMETER,
        plane: Plane = Plane.XY,
    ) -> float:
        """tangent_angle_at

        Compute the tangent angle at the specified location

        Args:
            location_param (float, optional): distance or parameter value. Defaults to 0.5.
            position_mode (PositionMode, optional): position calculation mode.
                Defaults to PositionMode.PARAMETER.
            plane (Plane, optional): plane line was constructed on. Defaults to Plane.XY.

        Returns:
            float: angle in degrees between 0 and 360
        """
        tan_vector = self.tangent_at(location_param, position_mode)
        angle = (plane.x_dir.get_signed_angle(tan_vector, plane.z_dir) + 360) % 360.0
        return angle

    def tangent_at(
        self,
        position: float | VectorLike = 0.5,
        position_mode: PositionMode = PositionMode.PARAMETER,
    ) -> Vector:
        """tangent_at

        Find the tangent at a given position on the 1D shape where the position
        is either a float (or int) parameter or a point that lies on the shape.

        Args:
            position (float |  VectorLike): distance, parameter value, or
                point on shape. Defaults to 0.5.
            position_mode (PositionMode, optional): position calculation mode.
                Defaults to PositionMode.PARAMETER.

        Note:
            Numeric positions are normally within the shape: ``[0.0, 1.0]`` in
            parameter mode or ``[0.0, length]`` in length mode. Values outside
            that range evaluate the tangent of an extrapolated or periodic Edge
            where supported, while a Wire uses its first or last tangent.

        Returns:
            Vector: tangent value
        """
        return self.derivative_at(position, 1, position_mode).normalized()


class Edge(Mixin1D[Any]):
    """An Edge in build123d is a fundamental element in the topological data structure
    representing a one-dimensional geometric entity within a 3D model. It encapsulates
    information about a curve, which could be a line, arc, or other parametrically
    defined shape. Edge is crucial in for precise modeling and manipulation of curves,
    facilitating operations like filleting, chamfering, and Boolean operations. It
    serves as a building block for constructing complex structures, such as wires
    and faces."""

    build123d_type: ClassVar[str] = "Edge"
    order = 1.0
    # ---- Constructor ----

    def __init__(
        self,
        obj: Any | Axis | None = None,
        label: str = "",
        color: Color | None = None,
        parent: Compound | None = None,
    ):
        """Build an Edge from a kernel edge value (a curve or an edge of a body)

        Args:
            obj (Any | Axis, optional): kernel edge value or Axis.
            label (str, optional): Defaults to ''.
            color (Color, optional): Defaults to None.
            parent (Compound, optional): assembly parent. Defaults to None.
        """

        if isinstance(obj, Axis):
            raise gap("infinite-curve", "an edge along an infinite axis")

        super().__init__(
            obj=obj,
            label=label,
            color=color,
            parent=parent,
        )

    # ---- Properties ----

    @property
    def arc_center(self) -> Vector:
        """center of an underlying circle or ellipse geometry."""
        found = kernel.curve_type(self.wrapped)
        if found.kind in ("circle", "ellipse") and found.origin is not None:
            return Vector(*found.origin)
        raise ValueError(f"{self.geom_type} has no arc center")

    # ---- Class Methods ----

    @classmethod
    def extrude(cls, obj: Vertex, direction: VectorLike) -> Edge:
        """extrude

        Extrude a Vertex into an Edge.

        Args:
            direction (VectorLike): direction and magnitude of extrusion

        Raises:
            ValueError: Unsupported class
            RuntimeError: Generated invalid result

        Returns:
            Edge: extruded shape
        """
        if obj is None or obj.is_empty:
            raise ValueError("Can't extrude empty vertex")
        start = Vector(obj)
        return Edge.make_line(start, start + Vector(direction))

    @classmethod
    def make_bezier(
        cls, *cntl_pnts: VectorLike, weights: list[float] | None = None
    ) -> Edge:
        """make_bezier

        Create a rational (with weights) or non-rational bezier curve.  The first and last
        control points represent the start and end of the curve respectively.  If weights
        are provided, there must be one provided for each control point.

        Args:
            cntl_pnts (sequence[VectorLike]): points defining the curve
            weights (list[float], optional): control point weights list. Defaults to None.

        Raises:
            ValueError: Too few control points
            ValueError: Too many control points
            ValueError: A weight is required for each control point

        Returns:
            Edge: bezier curve
        """
        if len(cntl_pnts) < 2:
            raise ValueError(
                "At least two control points must be provided (start, end)"
            )
        if len(cntl_pnts) > 25:
            raise ValueError("The maximum number of control points is 25")
        if weights:
            if len(cntl_pnts) != len(weights):
                raise ValueError("A weight must be provided for each control point")

        poles = [_xyz(cntl_pnt) for cntl_pnt in cntl_pnts]
        pole_weights = [float(w) for w in weights] if weights else None
        return cls(_curve_or_value_error(kernel.Curve.bezier, poles, pole_weights))

    @classmethod
    def make_circle(
        cls,
        radius: float,
        plane: Plane = Plane.XY,
        start_angle: float = 360.0,
        end_angle: float = 360,
        angular_direction: AngularDirection = AngularDirection.COUNTER_CLOCKWISE,
    ) -> Edge:
        """make circle

        Create a circle centered on the origin of plane

        Args:
            radius (float): circle radius
            plane (Plane, optional): base plane. Defaults to Plane.XY.
            start_angle (float, optional): start of arc angle. Defaults to 360.0.
            end_angle (float, optional): end of arc angle. Defaults to 360.
            angular_direction (AngularDirection, optional): arc direction.
                Defaults to AngularDirection.COUNTER_CLOCKWISE.

        Returns:
            Edge: full or partial circle
        """
        if radius <= 0:
            raise ValueError("radius must be positive")
        origin, z_dir = _xyz(plane.origin), _xyz(plane.z_dir)
        if start_angle == end_angle:  # full circle case
            return cls(kernel.Curve.circle(origin, z_dir, _xyz(plane.x_dir), radius))
        ccw = angular_direction == AngularDirection.COUNTER_CLOCKWISE
        sweep = (end_angle - start_angle) if ccw else (start_angle - end_angle)
        sweep %= 360.0
        if sweep == 0.0:
            sweep = 360.0

        def at(angle: float) -> tuple[float, float, float]:
            return _xyz(
                plane.origin
                + plane.x_dir * (radius * cos(radians(angle)))
                + plane.y_dir * (radius * sin(radians(angle)))
            )

        normal = z_dir if ccw else _xyz(-plane.z_dir)
        if sweep >= 360.0 - 1e-9:
            # a whole turn starting at start_angle
            x_dir = (Vector(at(start_angle)) - plane.origin).normalized()
            return cls(kernel.Curve.circle(origin, normal, _xyz(x_dir), radius))
        return cls(
            kernel.Curve.arc_about(origin, normal, at(start_angle), at(end_angle))
        )

    @overload
    @classmethod
    def make_constrained_arcs(
        cls,
        tangency_one: tuple[Axis | Edge, Tangency] | Axis | Edge | Vertex | VectorLike,
        tangency_two: tuple[Axis | Edge, Tangency] | Axis | Edge | Vertex | VectorLike,
        *,
        radius: float,
        sagitta: Sagitta = Sagitta.SHORT,
    ) -> ShapeList[Edge]:
        """
        Create all planar circular arcs of a given radius that are tangent to curve
        inputs or pass through point inputs on the XY plane.
        Args:
            tangency_one, tangency_two
                (tuple[Axis | Edge, PositionConstraint] | Axis | Edge | Vertex | VectorLike):
                Curve tangency targets or point-incidence targets for the circle(s)
            radius (float): arc radius
            sagitta (LengthConstraint, optional): returned arc selector
                (i.e. either the short, long or both arcs). Defaults to
                LengthConstraint.SHORT.

        Returns:
            ShapeList[Edge]: tangent arcs
        """

    @overload
    @classmethod
    def make_constrained_arcs(
        cls,
        tangency_one: tuple[Axis | Edge, Tangency] | Axis | Edge | Vertex | VectorLike,
        tangency_two: tuple[Axis | Edge, Tangency] | Axis | Edge | Vertex | VectorLike,
        *,
        center_on: Axis | Edge,
        sagitta: Sagitta = Sagitta.SHORT,
    ) -> ShapeList[Edge]:
        """
        Create all planar circular arcs whose circle is tangent to two objects and whose
        CENTER lies on a given locus (line/circle/curve) on the XY plane.

        Args:
            tangency_one, tangency_two
                (tuple[Axus | Edge, PositionConstraint] | Axis | Edge | Vertex | VectorLike):
                Curve tangency targets or point-incidence targets for the circle(s)
            center_on (Axis | Edge): center must lie on this object
            sagitta (LengthConstraint, optional): returned arc selector
                (i.e. either the short, long or both arcs). Defaults to
                LengthConstraint.SHORT.

        Returns:
            ShapeList[Edge]: tangent arcs
        """

    @overload
    @classmethod
    def make_constrained_arcs(
        cls,
        tangency_one: tuple[Axis | Edge, Tangency] | Axis | Edge,
        tangency_two: tuple[Axis | Edge, Tangency] | Axis | Edge,
        tangency_three: tuple[Axis | Edge, Tangency] | Axis | Edge,
        *,
        sagitta: Sagitta = Sagitta.SHORT,
    ) -> ShapeList[Edge]:
        """
        Create planar circular arc(s) on XY tangent to three provided objects.

        Args:
            tangency_one, tangency_two, tangency_three
                (tuple[Axis | Edge, PositionConstraint] | Axis | Edge):
                Curve tangency targets for the circle(s)
            sagitta (LengthConstraint, optional): returned arc selector
                (i.e. either the short, long or both arcs). Defaults to
                LengthConstraint.SHORT.

        Returns:
            ShapeList[Edge]: tangent arcs
        """

    @overload
    @classmethod
    def make_constrained_arcs(
        cls,
        tangency_one: tuple[Axis | Edge, Tangency] | Axis | Edge | Vertex | VectorLike,
        *,
        center: VectorLike,
    ) -> ShapeList[Edge]:
        """make_constrained_arcs

        Create planar circle(s) on XY whose center is fixed and that are tangent to a
        curve input or pass through a point input.

        Args:
            tangency_one
                (tuple[Axis | Edge, PositionConstraint] | Axis | Edge | Vertex | VectorLike):
                Curve tangency target or point-incidence target for the circle(s)
            center (VectorLike): center position

        Returns:
            ShapeList[Edge]: tangent arcs
        """

    @overload
    @classmethod
    def make_constrained_arcs(
        cls,
        tangency_one: tuple[Axis | Edge, Tangency] | Axis | Edge | Vertex | VectorLike,
        *,
        radius: float,
        center_on: Edge,
    ) -> ShapeList[Edge]:
        """make_constrained_arcs

        Create planar circle(s) on XY that:
        - are tangent to a curve input or pass through a point input, and
        - have a fixed radius, and
        - have their CENTER constrained to lie on a given locus curve.

        Args:
            tangency_one
                (tuple[Axis | Edge, PositionConstraint] | Axis | Edge | Vertex | VectorLike):
                Curve tangency target or point-incidence target for the circle(s)
            radius (float): arc radius
            center_on (Axis | Edge): center must lie on this object

        Returns:
            ShapeList[Edge]: tangent arcs
        """

    @classmethod
    # pylint: disable=missing-function-docstring
    def make_constrained_arcs(
        cls,
        *args,
        sagitta: Sagitta = Sagitta.SHORT,
        **kwargs,
    ) -> ShapeList[Edge]:

        tangency_one = args[0] if len(args) > 0 else None
        tangency_two = args[1] if len(args) > 1 else None
        tangency_three = args[2] if len(args) > 2 else None

        tangency_one = kwargs.pop("tangency_one", tangency_one)
        tangency_two = kwargs.pop("tangency_two", tangency_two)
        tangency_three = kwargs.pop("tangency_three", tangency_three)

        radius = kwargs.pop("radius", None)
        center = kwargs.pop("center", None)
        center_on = kwargs.pop("center_on", None)

        # Handle unexpected kwargs
        if kwargs:
            raise TypeError(f"Unexpected argument(s): {', '.join(kwargs.keys())}")

        tangency_args = [
            t for t in (tangency_one, tangency_two, tangency_three) if t is not None
        ]
        tangencies: list[tuple[Edge, Tangency] | Edge | Vector] = []
        for tangency_arg in tangency_args:
            if isinstance(tangency_arg, Axis):
                tangencies.append(tangency_arg)  # an infinite line
                continue
            if isinstance(tangency_arg, Edge):
                tangencies.append(tangency_arg)
                continue
            if isinstance(tangency_arg, tuple):
                if isinstance(tangency_arg[0], Axis):
                    tangencies.append(tangency_arg)
                    continue
                if isinstance(tangency_arg[0], Edge):
                    tangencies.append(tangency_arg)
                    continue
            if isinstance(tangency_arg, Vertex):
                tangencies.append(Vector(tangency_arg) + tangency_arg.position)
                continue

            # if not Axes, Edges, constrained Edges or Vertex convert to Vectors
            try:
                tangencies.append(Vector(tangency_arg))
            except Exception as exc:
                raise TypeError(f"Invalid tangency: {tangency_arg!r}") from exc

        # Sort the tangency inputs so points are always last, recording where the
        # first two land as the arcs run from the first tangency to the second
        order = sorted(
            range(len(tangencies)), key=lambda i: isinstance(tangencies[i], Vector)
        )
        tangencies = [tangencies[i] for i in order]
        arc_ends = (order.index(0), order.index(1)) if len(order) > 1 else (0, 1)

        tan_count = len(tangencies)
        if not 1 <= tan_count <= 3:
            raise TypeError("Provide 1 to 3 tangency targets.")

        # Radius sanity
        if radius is not None and radius <= 0:
            raise ValueError("radius must be > 0.0")


        # --- decide problem kind ---
        if (
            tan_count == 2
            and radius is not None
            and center is None
            and center_on is None
        ):
            return _make_2tan_rad_arcs(
                *tangencies,
                radius=radius,
                sagitta=sagitta,
                arc_ends=arc_ends,
                edge_factory=cls,
            )
        if (
            tan_count == 2
            and center_on is not None
            and radius is None
            and center is None
        ):
            return _make_2tan_on_arcs(
                *tangencies,
                center_on=center_on,
                sagitta=sagitta,
                arc_ends=arc_ends,
                edge_factory=cls,
            )
        if tan_count == 3 and radius is None and center is None and center_on is None:
            return _make_3tan_arcs(
                *tangencies, sagitta=sagitta, arc_ends=arc_ends, edge_factory=cls
            )
        if (
            tan_count == 1
            and center is not None
            and radius is None
            and center_on is None
        ):
            return _make_tan_cen_arcs(*tangencies, center=center, edge_factory=cls)
        if tan_count == 1 and center_on is not None and radius is not None:
            return _make_tan_on_rad_arcs(
                *tangencies, center_on=center_on, radius=radius, edge_factory=cls
            )

        raise ValueError("Unsupported or ambiguous combination of constraints.")

    @overload
    @classmethod
    def make_constrained_lines(
        cls,
        tangency_one: tuple[Edge, Tangency] | Axis | Edge,
        tangency_two: tuple[Edge, Tangency] | Axis | Edge,
    ) -> ShapeList[Edge]:
        """
        Create all planar line(s) on the XY plane tangent to two provided curves.

        Args:
            tangency_one, tangency_two
                (tuple[Edge, Tangency] | Axis | Edge):
                Curves to which the line(s) must be tangent.

        Returns:
            ShapeList[Edge]: tangent lines
        """

    @overload
    @classmethod
    def make_constrained_lines(
        cls,
        tangency_one: tuple[Edge, Tangency] | Edge,
        tangency_two: Vector,
    ) -> ShapeList[Edge]:
        """
        Create all planar line(s) on the XY plane tangent to one curve and passing
        through a fixed point.

        Args:
            tangency_one
                (tuple[Edge, Tangency] | Edge):
                Curve to which the line(s) must be tangent.
            tangency_two (Vector):
                Fixed point through which the line(s) must pass.

        Returns:
            ShapeList[Edge]: tangent lines
        """

    @overload
    @classmethod
    def make_constrained_lines(
        cls,
        tangency_one: tuple[Edge, Tangency] | Edge,
        tangency_two: Axis,
        *,
        angle: float | None = None,
        direction: VectorLike | None = None,
    ) -> ShapeList[Edge]:
        """
        Create all planar line(s) on the XY plane tangent to one curve with a
        fixed orientation, defined either by an angle measured from a reference
        axis or by a direction vector.

        Args:
            tangency_one (Edge): edge that line will be tangent to
            tangency_two (Axis): reference axis from which the angle is measured
            angle : float, optional
                Line orientation in degrees (measured CCW from the X-axis).
            direction : VectorLike, optional
                Direction vector for the line (only X and Y components are used).
            Note: one of angle or direction must be provided

        Returns:
            ShapeList[Edge]: tangent lines
        """

    @classmethod
    def make_constrained_lines(cls, *args, **kwargs) -> ShapeList[Edge]:
        """
        Create planar line(s) on XY subject to tangency, point-incidence, or
        orientation constraints.

        Supported cases
        ---------------
        1. Tangent to two curves
        2. Tangent to one curve and passing through a given point
        3. Tangent to one curve with a fixed orientation
        """
        tangency_one = args[0] if len(args) > 0 else None
        tangency_two = args[1] if len(args) > 1 else None

        tangency_one = kwargs.pop("tangency_one", tangency_one)
        tangency_two = kwargs.pop("tangency_two", tangency_two)

        angle = kwargs.pop("angle", None)
        direction = kwargs.pop("direction", None)
        direction = Vector(direction) if direction is not None else None

        is_ref = angle is not None or direction is not None
        # Handle unexpected kwargs
        if kwargs:
            raise TypeError(f"Unexpected argument(s): {', '.join(kwargs.keys())}")

        tangency_args = [t for t in (tangency_one, tangency_two) if t is not None]
        if len(tangency_args) != 2:
            raise TypeError("Provide exactly 2 tangency targets.")

        tangencies: list[tuple[Edge, Tangency] | Axis | Edge | Vector] = []
        for i, tangency_arg in enumerate(tangency_args):
            if isinstance(tangency_arg, Axis):
                tangencies.append(tangency_arg)  # an infinite line
                continue
            if isinstance(tangency_arg, Edge):
                tangencies.append(tangency_arg)
                continue
            if isinstance(tangency_arg, tuple) and isinstance(tangency_arg[0], Edge):
                tangencies.append(tangency_arg)
                continue
            # Fallback: treat as a point
            try:
                tangencies.append(Vector(tangency_arg))
            except Exception as exc:
                raise TypeError(f"Invalid tangency: {tangency_arg!r}") from exc

        # Sort so Vector (point) | Axis is always last
        tangencies = sorted(tangencies, key=lambda x: isinstance(x, (Axis, Vector)))

        # --- decide problem kind ---
        if angle is not None or direction is not None:
            if isinstance(tangencies[0], tuple):
                assert isinstance(
                    tangencies[0][0], Edge
                ), "Internal error - 1st tangency must be Edge"
            else:
                assert isinstance(
                    tangencies[0], Edge
                ), "Internal error - 1st tangency must be Edge"
            if angle is not None:
                ang_rad = radians(angle)
            else:
                assert direction is not None
                ang_rad = atan2(direction.Y, direction.X)
            assert isinstance(
                tangencies[1], Axis
            ), "Internal error - 2nd tangency must be an Axis"
            return _make_tan_oriented_lines(
                tangencies[0], tangencies[1], ang_rad, edge_factory=cls
            )

        assert not isinstance(
            tangencies[0], Vector
        ), "Internal error - 1st tangency can't be a Vector"

        # an Axis is a line, which no other line touches
        return _make_2tan_lines(tangencies[0], tangencies[1], edge_factory=cls)

    @classmethod
    def make_ellipse(
        cls,
        x_radius: float,
        y_radius: float,
        plane: Plane = Plane.XY,
        start_angle: float = 360.0,
        end_angle: float = 360.0,
        angular_direction: AngularDirection = AngularDirection.COUNTER_CLOCKWISE,
    ) -> Edge:
        """make ellipse

        Makes an ellipse centered at the origin of plane.

        Args:
            x_radius (float): x radius of the ellipse (along the x-axis of plane)
            y_radius (float): y radius of the ellipse (along the y-axis of plane)
            plane (Plane, optional): base plane. Defaults to Plane.XY.
            start_angle (float, optional): Defaults to 360.0.
            end_angle (float, optional): Defaults to 360.0.
            angular_direction (AngularDirection, optional): arc direction.
                Defaults to AngularDirection.COUNTER_CLOCKWISE.

        Returns:
            Edge: full or partial ellipse
        """
        if x_radius <= 0 or y_radius <= 0:
            raise ValueError("ellipse radii must be positive")
        if y_radius > x_radius:
            # the major axis along the plane's y axis: the curve's parameter is
            # then a quarter turn behind the angle around the plane
            correction_angle = 90.0 * DEG2RAD
            x_dir, y_dir = plane.y_dir, -plane.x_dir
            major, minor = y_radius, x_radius
        else:
            correction_angle = 0.0
            x_dir, y_dir = plane.x_dir, plane.y_dir
            major, minor = x_radius, y_radius
        curve = kernel.Curve.ellipse(
            _xyz(plane.origin), _xyz(x_dir), _xyz(y_dir), major, minor
        )

        if start_angle == end_angle:  # full ellipse case
            return cls(curve)
        a1 = (start_angle * DEG2RAD) - correction_angle
        a2 = (end_angle * DEG2RAD) - correction_angle
        if angular_direction == AngularDirection.COUNTER_CLOCKWISE:
            if a2 <= a1:
                a2 += 2 * pi
            return cls(curve.trimmed(a1, a2))
        if a2 >= a1:
            a2 -= 2 * pi
        return cls(curve.trimmed(a2, a1).reversed())

    @classmethod
    def make_parabola(
        cls,
        focal_length: float,
        plane: Plane = Plane.XY,
        start_angle: float = 0.0,
        end_angle: float = 90.0,
        angular_direction: AngularDirection = AngularDirection.COUNTER_CLOCKWISE,
    ) -> Edge:
        """make parabola

        Makes an parabola centered at the origin of plane.

        Args:
            focal_length (float): focal length the parabola (distance from the
                vertex to focus along the x-axis of plane)
            plane (Plane, optional): base plane. Defaults to Plane.XY.
            start_angle (float, optional): Defaults to 0.0.
            end_angle (float, optional): Defaults to 90.0.
            angular_direction (AngularDirection, optional): arc direction.
                Defaults to AngularDirection.COUNTER_CLOCKWISE.

        Returns:
            Edge: full or partial parabola
        """
        # the curve's parameter t is the distance along the plane's y axis
        # over twice the focal length
        t0 = start_angle * DEG2RAD / (2 * focal_length)
        t1 = end_angle * DEG2RAD / (2 * focal_length)
        low, high = min(t0, t1), max(t0, t1)
        curve = kernel.Curve.parabola(
            _xyz(plane.origin),
            _xyz(plane.x_dir),
            _xyz(plane.y_dir),
            focal_length,
            low,
            high,
        )
        forward = (t1 >= t0) == (
            angular_direction == AngularDirection.COUNTER_CLOCKWISE
        )
        return cls(curve if forward else curve.reversed())

    @classmethod
    def make_hyperbola(
        cls,
        x_radius: float,
        y_radius: float,
        plane: Plane = Plane.XY,
        start_angle: float = 360.0,
        end_angle: float = 360.0,
        angular_direction: AngularDirection = AngularDirection.COUNTER_CLOCKWISE,
    ) -> Edge:
        """make hyperbola

        Makes a hyperbola centered at the origin of plane.

        Args:
            x_radius (float): x radius of the hyperbola (along the x-axis of plane)
            y_radius (float): y radius of the hyperbola (along the y-axis of plane)
            plane (Plane, optional): base plane. Defaults to Plane.XY.
            start_angle (float, optional): Defaults to 360.0.
            end_angle (float, optional): Defaults to 360.0.
            angular_direction (AngularDirection, optional): arc direction.
                Defaults to AngularDirection.COUNTER_CLOCKWISE.

        Returns:
            Edge: full or partial hyperbola
        """
        if y_radius > x_radius:
            correction_angle = 90.0 * DEG2RAD
            x_dir, y_dir = plane.y_dir, -plane.x_dir
            major, minor = y_radius, x_radius
        else:
            correction_angle = 0.0
            x_dir, y_dir = plane.x_dir, plane.y_dir
            major, minor = x_radius, y_radius

        if start_angle == end_angle:  # full hyperbola case
            raise gap("infinite-curve", "a whole hyperbola, which has no ends")
        t0 = start_angle * DEG2RAD - correction_angle
        t1 = end_angle * DEG2RAD - correction_angle
        curve = kernel.Curve.hyperbola(
            _xyz(plane.origin),
            _xyz(x_dir),
            _xyz(y_dir),
            major,
            minor,
            min(t0, t1),
            max(t0, t1),
        )
        forward = (t1 >= t0) == (
            angular_direction == AngularDirection.COUNTER_CLOCKWISE
        )
        return cls(curve if forward else curve.reversed())

    @classmethod
    def make_helix(
        cls,
        pitch: float,
        height: float,
        radius: float,
        center: VectorLike = (0, 0, 0),
        normal: VectorLike = (0, 0, 1),
        angle: float = 0.0,
        lefthand: bool = False,
    ) -> Wire:
        """make_helix

        Make a helix with a given pitch, height and radius. By default a cylindrical surface is
        used to create the helix. If the :angle: is set (the apex given in degree) a conical
        surface is used instead.

        Args:
            pitch (float): distance per revolution along normal
            height (float): total height
            radius (float):
            center (VectorLike, optional): Defaults to (0, 0, 0).
            normal (VectorLike, optional): Defaults to (0, 0, 1).
            angle (float, optional): conical angle. Defaults to 0.0.
            lefthand (bool, optional): Defaults to False.

        Returns:
            Wire: helix
        """
        if pitch <= 0 or height <= 0 or radius < 0:
            raise ValueError("pitch and height must be positive")
        # the cone's half angle widens the radius along the axis
        end_radius = radius + height * np.tan(angle * DEG2RAD) if angle else None
        placement = _matrix_of(Plane(origin=center, z_dir=normal).location)
        curve = kernel.Curve.helix(
            height,
            radius,
            # the turns are counted along the cone's slant
            height / pitch / cos(angle * DEG2RAD),
            end_radius=end_radius,
            right_handed=not lefthand,
            tolerance=1e-6,
            placement=placement,
        )
        return cls(curve)

    @classmethod
    def make_line(cls, point1: VectorLike, point2: VectorLike) -> Edge:
        """Create a line between two points

        Args:
          point1: VectorLike: that represents the first point
          point2: VectorLike: that represents the second point

        Returns:
          A linear edge between the two provided points

        """
        start, end = Vector(point1), Vector(point2)
        if (end - start).length <= TOLERANCE:
            raise ValueError("A line needs two distinct points")
        return cls(kernel.Curve.line(_xyz(start), _xyz(end)))

    @classmethod
    def make_mid_way(cls, first: Edge, second: Edge, middle: float = 0.5) -> Edge:
        """make line between edges

        Create a new linear Edge between the two provided Edges. If the Edges run in
        opposite directions one Edge is flipped such that the mid way Edge isn't
        truncated.

        Args:
            first (Edge): first reference Edge
            second (Edge): second reference Edge
            middle (float, optional): factional distance between Edges. Defaults to 0.5.

        Returns:
            Edge: linear Edge between two Edges
        """
        # The ends are paired by the way each Edge runs, which position_at follows.
        # An Axis made from an Edge ignores a reversed orientation, so it can't be
        # used to decide this.
        first_run = first.position_at(1) - first.position_at(0)
        second_run = second.position_at(1) - second.position_at(0)
        flip = first_run.dot(second_run) < 0
        pnts = [
            Edge.make_line(
                first.position_at(i), second.position_at(1 - i if flip else i)
            ).position_at(middle)
            for i in [0, 1]
        ]
        return Edge.make_line(*pnts)

    @classmethod
    def make_spline(
        cls,
        points: list[VectorLike],
        tangents: list[VectorLike] | None = None,
        periodic: bool = False,
        parameters: list[float] | None = None,
        scale: bool = True,
        tol: float = 1e-6,
    ) -> Edge:
        """Spline

        Interpolate a spline through the provided points.

        Args:
            points (list[VectorLike]):  the points defining the spline
            tangents (list[VectorLike], optional): start and finish tangent.
                Defaults to None.
            periodic (bool, optional): creation of periodic curves. Defaults to False.
            parameters (list[float], optional): the value of the parameter at each
                interpolation point. (The interpolated curve is represented as a vector-valued
                function of a scalar parameter.) If periodic == True, then len(parameters)
                must be len(interpolation points) + 1, otherwise len(parameters)
                must be equal to len(interpolation points). Defaults to None.
            scale (bool, optional): whether to scale the specified tangent vectors before
                interpolating. Each tangent is scaled, so it's length is equal to the derivative
                of the Lagrange interpolated curve. I.e., set this to True, if you want to use
                only the direction of the tangent vectors specified by `tangents` , but not
                their magnitude. Defaults to True.
            tol (float, optional): tolerance of the algorithm (consult OCC documentation).
                Used to check that the specified points are not too close to each other, and
                that tangent vectors are not too short. (In either case interpolation may fail.).
                Defaults to 1e-6.

        Raises:
            ValueError: Parameter for each interpolation point
            ValueError: Tangent for each interpolation point
            ValueError: B-spline interpolation failed

        Returns:
            Edge: the spline
        """
        del tol  # the points are checked against the modelling tolerance
        point_vectors = [Vector(point) for point in points]
        if len(point_vectors) < 2:
            raise ValueError("B-spline interpolation needs at least two points")
        if parameters is not None and len(parameters) != (
            len(point_vectors) + periodic
        ):
            raise ValueError(
                "There must be one parameter for each interpolation point "
                "(plus one if periodic), or none specified. Parameter count: "
                f"{len(parameters)}, point count: {len(point_vectors)}"
            )
        if periodic:
            raise gap("spline-interpolation", "a periodic interpolated spline")
        tangent_list: list[Vector | None] | None = None
        if tangents:
            tangent_vectors = [None if v is None else Vector(v) for v in tangents]
            if len(tangent_vectors) == 2 and len(point_vectors) != 2:
                # only the end tangents
                tangent_list = (
                    tangent_vectors[:1]
                    + [None] * (len(point_vectors) - 2)
                    + tangent_vectors[1:]
                )
            elif len(tangent_vectors) == len(point_vectors):
                tangent_list = tangent_vectors
            else:
                raise ValueError(
                    f"There must be one tangent for each interpolation point, "
                    f"or just two end point tangents. Tangent count: "
                    f"{len(tangent_vectors)}, point count: {len(point_vectors)}"
                )
        return cls(
            _interpolated(
                point_vectors,
                tangent_list,
                scale,
                None if parameters is None else [float(p) for p in parameters],
            )
        )

    @classmethod
    def make_bspline(
        cls,
        control_points: Iterable[VectorLike],
        knots: Iterable[float],
        degree: int,
        weights: Iterable[float] | None = None,
        periodic: bool = False,
    ) -> Edge:
        """Create an exact B-spline edge from control points and knot data.

        Args:
            control_points (Iterable[VectorLike]): Control points (poles) defining
                the spline shape.
            knots (Iterable[float]): Knot sequence for the spline. Repeated knot
                values are converted to unique knot values plus multiplicities.
            degree (int): Polynomial degree of the spline.
            weights (Iterable[float] | None, optional): Optional per-control-point
                weights for rational B-splines. Defaults to ``None``.
            periodic (bool, optional): Whether to create a periodic spline.
                Defaults to ``False``.

        Raises:
            ValueError: B-spline requires at least one knot.

        Returns:
            Edge: the B-spline edge
        """

        knot_list = list(knots)
        if not knot_list:
            raise ValueError("B-spline requires at least one knot")

        poles = [_xyz(point) for point in control_points]
        if periodic:
            raise gap("periodic-bspline", "a periodic B-spline from its poles")
        if len(knot_list) != len(poles) + degree + 1:
            raise ValueError(
                f"A degree {degree} B-spline with {len(poles)} control points "
                f"needs {len(poles) + degree + 1} knots, not {len(knot_list)}"
            )
        weights_list = [float(w) for w in weights] if weights is not None else None
        return cls(
            _curve_or_value_error(
                kernel.Curve.bspline,
                poles,
                [float(k) for k in knot_list],
                weights_list or None,
            )
        )

    @classmethod
    def make_spline_approx(
        cls,
        points: list[VectorLike],
        tol: float = 1e-3,
        smoothing: tuple[float, float, float] | None = None,
        min_deg: int = 1,
        max_deg: int = 6,
    ) -> Edge:
        """make_spline_approx

        Approximate a spline through the provided points.

        Args:
            points (list[Vector]):
            tol (float, optional): tolerance of the algorithm. Defaults to 1e-3.
            smoothing (Tuple[float, float, float], optional): optional tuple of 3 weights
                use for variational smoothing. Defaults to None.
            min_deg (int, optional): minimum spline degree. Enforced only when smoothing
                is None. Defaults to 1.
            max_deg (int, optional): maximum spline degree. Defaults to 6. Raised
                to 6 when smoothing is used, the lowest degree that can meet the
                C2 continuity the smoothing algorithm requires.

        Raises:
            ValueError: B-spline approximation failed

        Returns:
            Edge: spline
        """
        if smoothing:
            raise gap("spline-approximation", "a smoothed spline approximation")
        degree = min(max(3, min_deg), max_deg, len(points) - 1)
        try:
            curve, _deviation = kernel.Curve.approximate(
                [_xyz(p) for p in points], tol, degree=degree
            )
        except kernel.KernelError as exc:
            raise ValueError("B-spline approximation failed") from exc
        return cls(curve)

    @classmethod
    def make_tangent_arc(
        cls, start: VectorLike, tangent: VectorLike, end: VectorLike
    ) -> Edge:
        """Tangent Arc

        Makes a tangent arc from point start, in the direction of tangent and ends at end.

        Args:
            start (VectorLike): start point
            tangent (VectorLike): start tangent
            end (VectorLike): end point

        Returns:
            Edge: circular arc
        """
        return cls(
            _curve_or_value_error(
                kernel.Curve.tangent_arc, _xyz(start), _xyz(tangent), _xyz(end)
            )
        )

    @classmethod
    def make_three_point_arc(
        cls, point1: VectorLike, point2: VectorLike, point3: VectorLike
    ) -> Edge:
        """Three Point Arc

        Makes a three point arc through the provided points

        Args:
            point1 (VectorLike): start point
            point2 (VectorLike): middle point
            point3 (VectorLike): end point

        Returns:
            Edge: a circular arc through the three points
        """
        return cls(
            _curve_or_value_error(
                kernel.Curve.arc_through, _xyz(point1), _xyz(point2), _xyz(point3)
            )
        )

    # ---- Instance Methods ----

    def close(self) -> Edge | Wire:
        """Close an Edge"""
        if not self.is_closed:
            return_value = Wire([self]).close()
        else:
            return_value = self

        return return_value

    def distribute_locations(
        self: Wire | Edge,
        count: int,
        start: float = 0.0,
        stop: float = 1.0,
        positions_only: bool = False,
    ) -> list[Location]:
        """Distribute Locations

        Distribute locations along edge or wire.

        Args:
          self: Wire:Edge:
          count(int): Number of locations to generate
          start(float): position along Edge|Wire to start. Defaults to 0.0.
          stop(float): position along Edge|Wire to end. Defaults to 1.0.
          positions_only(bool): only generate position not orientation. Defaults to False.

        Returns:
          list[Location]: locations distributed along Edge|Wire

        Raises:
          ValueError: count must be two or greater

        """
        if count < 2:
            raise ValueError("count must be two or greater")

        t_values = [start + i * (stop - start) / (count - 1) for i in range(count)]

        locations = self.locations(t_values)
        if positions_only:
            for loc in locations:
                loc.orientation = Vector(0, 0, 0)

        return locations

    def find_intersection_points(
        self, other: Axis | Edge | None = None, tolerance: float = TOLERANCE
    ) -> ShapeList[Vector]:
        """find_intersection_points

        Determine the points where a 2D edge crosses itself or another 2D edge

        Args:
            other (Axis | Edge): curve to compare with
            tolerance (float, optional): the precision of computing the intersection points.
                 Defaults to TOLERANCE.

        Raises:
            ValueError: empty edge

        Returns:
            ShapeList[Vector]: list of intersection points
        """
        if self.is_empty:
            raise ValueError("Can't find intersections of empty edge")

        # Convert an Axis into an edge at least as large as self and Axis start point
        if isinstance(other, Axis):
            pos = tcast(Vector, other.position)
            self_bbox_w_edge = self.bounding_box().add(Vertex(pos).bounding_box())
            other = Edge.make_line(
                pos + other.direction * (-1 * self_bbox_w_edge.diagonal),
                pos + other.direction * self_bbox_w_edge.diagonal,
            )
        if other is not None and not isinstance(other, Edge):
            raise ValueError("other must be an Axis or an Edge")
        if other is not None and other.is_empty:
            other = None

        # To determine the 2D plane to work on
        plane = self.common_plane(other)
        if plane is None:
            raise ValueError("All objects must be on the same plane")

        mine = _curve_of(self.wrapped)
        if other is None:
            found_points = _self_crossings(mine, tolerance)
        else:
            try:
                crossings = mine.intersections(_curve_of(other.wrapped), tolerance)
            except kernel.KernelError:
                crossings = []
            found_points = [Vector(*point) for _t, _u, point in crossings]
        points: list[Vector] = []
        for found in found_points:
            if all((found - p).length > tolerance for p in points):
                points.append(found)
        return ShapeList(
            p
            for p in points
            if self.distance_to(p) <= TOLERANCE
            and (other is None or other.distance_to(p) <= TOLERANCE)
        )

    def find_tangent(
        self,
        angle: float,
    ) -> list[float]:
        """find_tangent

        Find the parameter values of self where the tangent is equal to angle.

        Args:
            angle (float): target angle in degrees

        Returns:
            list[float]: u values between 0.0 and 1.0
        """
        angle = angle % 360  # angle needs to always be positive 0..360
        u_values: list[float]

        if self.geom_type == GeomType.LINE:
            if self.tangent_angle_at(0) == angle:
                u_values = [0]
            else:
                u_values = []
        else:
            # Solve this problem geometrically by creating a tangent curve and finding intercepts
            periodic = int(self.is_closed)  # if closed don't include end point
            tan_pnts: list[VectorLike] = []
            previous_tangent = None

            # When angles go from 360 to 0 a discontinuity is created so add 360 to these
            # values and intercept another line
            discontinuities = 0.0
            for i in range(101 - periodic):
                tangent = self.tangent_angle_at(i / 100) + discontinuities * 360
                if (
                    previous_tangent is not None
                    and abs(previous_tangent - tangent) > 300
                ):
                    discontinuities = copysign(1.0, previous_tangent - tangent)
                    tangent += 360 * discontinuities
                previous_tangent = tangent
                tan_pnts.append((i / 100, tangent))

            # Generate a first differential curve from the tangent points
            tan_curve = Edge.make_spline(tan_pnts)

            # Use the bounding box to find the min and max values
            tan_curve_bbox = tan_curve.bounding_box()
            min_range = 360 * (floor(tan_curve_bbox.min.Y / 360))
            max_range = 360 * (ceil(tan_curve_bbox.max.Y / 360))

            # Create a horizontal line for each 360 cycle and intercept it
            intercept_pnts: list[Vector] = []
            for i in range(min_range, max_range + 1, 360):
                line = Edge.make_line((0, angle + i, 0), (100, angle + i, 0))
                intercept_pnts.extend(tan_curve.find_intersection_points(line))

            u_values = [p.X for p in intercept_pnts]

        return u_values

    def geom_adaptor(self) -> Any:
        """Return the Geom Curve from this Edge: an OpenCASCADE object that this
        kernel has no counterpart of"""
        if self.is_empty:
            raise ValueError("Can't find adaptor for empty edge")
        raise gap("occt-adaptor", "an OpenCASCADE curve adaptor")

    def geom_equal(
        self,
        other: Edge,
        tol: float = 1e-6,
        num_interpolation_points: int = 5,
    ) -> bool:
        """Compare two edges for geometric equality within tolerance.

        This compares the geometric properties of two edges, not their topological
        identity. Two independently created edges with the same geometry will
        return True.

        Args:
            other: Edge to compare with
            tol: Tolerance for numeric comparisons. Defaults to 1e-6.
            num_interpolation_points: Number of points to sample for unknown
                curve types. Defaults to 5.

        Returns:
            bool: True if edges are geometrically equal within tolerance
        """
        # pylint: disable=too-many-return-statements
        if not isinstance(other, Edge):
            return False
        if self.is_empty or other.is_empty:
            return self.is_empty and other.is_empty

        # geom_type must match
        if self.geom_type != other.geom_type:
            return False

        # Common: start and end points
        if (self @ 0) != (other @ 0) or (self @ 1) != (other @ 1):
            return False

        match self.geom_type:
            case GeomType.LINE:
                # Line: fully defined by endpoints (already checked)
                return True
            case GeomType.CIRCLE | GeomType.ELLIPSE:
                first = kernel.curve_type(self.wrapped)
                second = kernel.curve_type(other.wrapped)
                if abs(first.radius - second.radius) >= tol:
                    return False
                if self.geom_type == GeomType.ELLIPSE and (
                    abs(first.minor_radius - second.minor_radius) >= tol
                ):
                    return False
                if Vector(*first.origin) != Vector(*second.origin):
                    return False
                if Vector(*first.axis) != Vector(*second.axis):
                    return False
                # the same circle: the same stretch of it if the middles agree
                return (self @ 0.5) == (other @ 0.5)
            case _:
                # B-splines and other curves: the same record, number for number
                first_record = _curve_record(self.wrapped)
                second_record = _curve_record(other.wrapped)
                if first_record is not None and second_record is not None:
                    return _records_equal(first_record, second_record, tol)
                for i in range(1, num_interpolation_points + 1):
                    t = i / (num_interpolation_points + 1)
                    if (self @ t) != (other @ t):
                        return False
                return True

    def is_subset_of(
        self,
        other: Edge,
        tolerance: float = TOLERANCE,
        deflection: float | None = None,
    ) -> bool:
        """is_subset_of

        Does this edge lie entirely on ``other``? The test is of where the
        edges are, not of how they were made: two separately created edges
        along the same stretch of the same curve are subsets of each other,
        whichever way each runs and whatever kind of curve the kernel has
        described them with.

        Both edges are first taken to their analytic form with
        :meth:`to_analytic`. Two lines, or two arcs of circles or ellipses, are
        then compared exactly: this edge must lie on the line or conic of
        ``other``, within the stretch of it that ``other`` covers. Any other
        pair is compared by sampling: points are taken along this edge, close
        enough that the polygon through them stays within ``deflection`` of
        it, and each of them, and a point between each two, must lie on
        ``other``. The stretch of ``other`` that this edge covers is sampled
        the same way, and must lie on this edge. Sampling can miss a departure
        smaller than the spacing of the points, so a result of True is then
        only as sure as ``deflection`` is small.

        Args:
            other (Edge): the edge that may contain this one
            tolerance (float, optional): how far off ``other`` a point of this
                edge may be and still count as on it. Defaults to TOLERANCE.
            deflection (float | None, optional): how closely the sampled points
                follow the edges, where sampling is used. Defaults to None, a
                thousandth of this edge's length.

        Raises:
            ValueError: either edge is empty

        Returns:
            bool: True if this edge lies on ``other``
        """
        if self.is_empty or other.is_empty:
            raise ValueError("Can't compare empty edges")
        if kernel.same(self.wrapped, other.wrapped):
            return True

        # Both ends of a subset lie on other, which rules most edges out cheaply
        if any(other.distance_to(self @ u) > tolerance for u in (0, 1)):
            return False

        inner, outer = self.to_analytic(tolerance), other.to_analytic(tolerance)
        conic_types = {GeomType.CIRCLE, GeomType.ELLIPSE}
        if (inner.geom_type == outer.geom_type == GeomType.LINE) or (
            inner.geom_type in conic_types and outer.geom_type in conic_types
        ):
            return _analytic_subset(inner, outer, tolerance)

        if deflection is None:
            deflection = inner.length / 1000
        outer_curve, inner_curve = _curve_of(outer.wrapped), _curve_of(inner.wrapped)
        fractions = inner._deflection_parameters(deflection)
        between = [(a + b) / 2 for a, b in zip(fractions, fractions[1:])]
        if any(
            not _on_curve(_xyz(inner @ u), outer_curve, tolerance)
            for u in between + fractions[1:-1]
        ):
            return False

        # Those points are where this edge bends, not where other does. The
        # stretch of other that this edge covers must lie on this edge too.
        low, middle, high = (
            outer.param_at_point(
                outer.distance_to_with_closest_points(inner @ u)[1]
            )
            for u in (0, 0.5, 1)
        )
        low, high = sorted((low, high))
        direct = low <= middle <= high  # or round the other way, if other is closed
        fractions = outer._deflection_parameters(deflection)
        between = [(a + b) / 2 for a, b in zip(fractions, fractions[1:])]
        return all(
            _on_curve(_xyz(outer @ u), inner_curve, tolerance)
            for u in between + fractions
            if (low < u < high) == direct
        )

    def merge(
        self,
        other: Edge,
        tolerance: float = TOLERANCE,
        deflection: float | None = None,
    ) -> Edge | None:
        """merge

        One edge in place of two that lie on the same curve and touch or
        overlap: collinear lines become one line, arcs of one circle or
        ellipse one arc or the whole of it, and pieces of one spline one
        piece. Where one of the edges already contains the other, that edge
        is the result.

        The result runs the way this edge does, and is one of the two edges
        themselves where no new edge was needed.

        Args:
            other (Edge): the edge to merge with this one
            tolerance (float, optional): how far apart the edges may be and
                still count as touching and as on the same curve. Defaults to
                TOLERANCE.
            deflection (float | None, optional): as for :meth:`is_subset_of`,
                where edges are compared by sampling. Defaults to None.

        Raises:
            ValueError: either edge is empty

        Returns:
            Edge | None: the merged edge, or None if the edges are apart or do
            not lie on the same curve
        """
        if self.is_empty or other.is_empty:
            raise ValueError("Can't merge empty edges")
        if self.distance_to(other) > tolerance:
            return None

        merged: Edge | None = None
        if other.is_subset_of(self, tolerance, deflection):
            return self
        if self.is_subset_of(other, tolerance, deflection):
            merged = other
        else:
            first, second = self.to_analytic(tolerance), other.to_analytic(tolerance)
            for base, extra in ((first, second), (second, first)):
                extended = _extended_to(base, extra, tolerance, deflection)
                if extended is not None and extra.is_subset_of(
                    Edge(extended), tolerance, deflection
                ):
                    merged = self._copied(lambda _: extended, keep_history=False)
                    break
        if merged is None:
            return None

        # Run the result the way this edge runs
        on_merged = merged.distance_to_with_closest_points(self.position_at(0.5))[1]
        along = merged.tangent_at(merged.param_at_point(on_merged))
        if along.dot(self.tangent_at(0.5)) < 0:
            merged = merged.reversed()
        return merged

    def param_at(self, position: float) -> float:
        """
        Map a normalized arc-length position to the underlying OCCT parameter.

        Returns the native OCCT curve parameter corresponding to the given
        normalized `position`, where 0.0 is the start of the edge and 1.0 its end
        as the edge is oriented, the same convention as `position_at`. On a
        reversed edge the position is therefore measured from the curve's last
        parameter, and `param_at(0)` is larger than `param_at(1)`; use
        `BRep_Tool.Range_s` for the curve's parameter range. For closed/periodic
        edges, OCCT may return a value **outside** the edge's nominal parameter
        range `[param_min, param_max]` (e.g., by adding/subtracting multiples of
        the period). If you require a value folded into the edge's range, apply a
        modulo with the parameter span.

        Args:
            position (float): Normalized arc-length position along the shape,
                where `0.0` is the start and `1.0` is the end. Values outside
                `[0.0, 1.0]` are not validated and yield OCCT-dependent results.

        Returns:
            float: OCCT curve parameter, the value `param_at_point` returns with
            `normalize=False` for the point at `position`.

        """
        edge, parameter, _ = _ev.locate(self.wrapped, position, False)
        return parameter

    def param_at_point(self, point: VectorLike, normalize: bool = True) -> float:
        """
        Return the parameter of the location on this edge closest to `point`.

        With `normalize=True`, return the arc-length fraction that `position_at` uses.
        With `normalize=False`, return the native OCCT curve parameter. The native
        parameter is not a linear rescaling of the normalized fraction.

        The method handles several OCCT quirks:

        1) Vertex snap (fast path)
        If `point` coincides (within tolerance) with one of the edge's vertices,
        that vertex's OCCT parameter is used. The normalized result is an arc-length
        fraction.
        Note: for a closed edge, a vertex may represent both start and end; the
        mapping is therefore ambiguous and either end may be chosen.

        2) Projection via GeomAPI_ProjectPointOnCurve
        The OCCT projector's `LowerDistanceParameter()` can legitimately return a
        value **outside** the edge's [param_min, param_max] (e.g., periodic curves
        or implementation behavior). The result is wrapped back into range using a
        modulo by the parameter span. The projected answer is accepted only if
        re-evaluating the 3D point at the normalized parameter is within tolerance
        of the input `point`.

        3) Fallback numeric search (robust path)
        If the projector fails the validation, a bounded 1D search is performed
        over [0, 1] using progressive subdivision and local minimization of the
        3D distance ‖edge(u) - point‖. The first minimum found under geometric
        resolution is returned.

        Args:
            point (VectorLike): A point expected to lie on this edge (within tolerance).
            normalize (bool): Return an arc-length fraction when True or the native
                OCCT curve parameter when False. Defaults to True.

        Raises:
            ValueError: If `point` is not on the edge within tolerance.
            ValueError: Can't find param on empty edge
            RuntimeError: If no parameter can be found (e.g., extremely pathological
                curves or numerical failure).
        Returns:
            float: Normalized arc-length fraction or native OCCT curve parameter for
            the point's closest location on the edge.
        """
        if self.is_empty:
            raise ValueError("Can't find param on empty edge")
        edge, parameter, distance = _ev.closest(self.wrapped, tuple(Vector(point)))
        if distance > TOLERANCE * 10:
            raise ValueError(f"point ({point}) is {distance} from edge")
        if not normalize:
            return parameter
        return _ev.fraction_at_point(self.wrapped, tuple(Vector(point)))

    def project_to_shape(
        self,
        target_object: Shape,
        direction: VectorLike | None = None,
        center: VectorLike | None = None,
        hit: Hit | Callable[[ShapeList[Wire]], Iterable[Wire]] = Hit.ALL,
    ) -> ShapeList[Edge]:
        """Project Edge

        Project an Edge onto a Shape generating new edges on the surfaces of the object
        one and only one of `direction` or `center` must be provided. Note that one or
        more edges may be generated depending on the topology of the target object and
        location/direction of projection; they come back nearest first, and ``hit``
        keeps all of them, the nearest, the farthest, or the visible ones. For any
        other selection ``hit`` may be a callable given the projections as wires,
        nearest first, that returns those to keep.

        To avoid flipping the normal of a face built with the projected wire the orientation
        of the output wires are forced to be the same as self.

        Args:
          target_object: Object to project onto
          direction: Parallel projection direction. Defaults to None.
          center: Conical center of projection. Defaults to None.
          hit (Hit | Callable, optional): which of the projections to keep, or a
              selector called with the projected wires, nearest first, returning
              those to keep. Defaults to Hit.ALL.

        Returns:
          : Projected Edge(s)

        Raises:
          ValueError: Only one of direction or center must be provided

        """
        projected_wires = Wire(self).project_to_shape(
            target_object, direction, center, hit
        )
        return projected_wires.edges()

    def reversed(self, reconstruct: bool = False) -> Edge:
        """reversed

        Return a copy of self with the opposite orientation.

        Args:
            reconstruct (bool, optional): kept for compatibility: the kernel's
                curves have no orientation flag, so the curve is always rebuilt
                to run the other way. Defaults to False.

        Returns:
            Edge: reversed
        """
        del reconstruct
        if self.is_empty:
            raise ValueError("An empty edge can't be reversed")
        curve = _curve_of(self.wrapped).reversed()
        return self._copied(lambda _: curve, keep_history=False)

    def to_analytic(self, tolerance: float = TOLERANCE) -> Edge:
        """to_analytic

        This edge as a line, a circular arc or an elliptical arc, if it is one.

        The kernel often describes a curve as a BSPLINE where a simpler one
        would do: a straight edge of a projected view, or an arc that has been
        through a conversion. Such an edge is replaced here by one of the same
        shape, ends and direction whose :attr:`geom_type` says what it is. A
        line is tried first, then a circle, then an ellipse.

        An edge that is not one of these within ``tolerance``, or is already a
        line or a conic, is returned as it is, so this can be applied to any
        edge.

        Args:
            tolerance (float, optional): how far the edge may be from the line,
                circle or ellipse that replaces it. Defaults to TOLERANCE.

        Raises:
            ValueError: the edge is empty

        Returns:
            Edge: the analytic edge, or this edge if it has no analytic form
        """
        if self.is_empty:
            raise ValueError("Can't find the analytic form of an empty edge")
        if self.geom_type in (
            GeomType.LINE,
            GeomType.CIRCLE,
            GeomType.ELLIPSE,
            GeomType.HYPERBOLA,
            GeomType.PARABOLA,
        ):
            return self
        found = self.wrapped.curve_type(max(tolerance, 1e-9))
        start, middle, end = (self.position_at(u) for u in (0, 0.5, 1))
        curve: kernel.Curve | None = None
        if found.kind == "line":
            curve = kernel.Curve.line(_xyz(start), _xyz(end))
        elif found.kind == "circle" and found.origin is not None:
            if self.is_closed:
                center = Vector(*found.origin)
                quarter = self.position_at(0.25)
                normal = (start - center).cross(quarter - center).normalized()
                curve = kernel.Curve.circle(
                    _xyz(center),
                    _xyz(normal),
                    _xyz((start - center).normalized()),
                    float(found.radius),
                )
            else:
                curve = kernel.Curve.arc_through(_xyz(start), _xyz(middle), _xyz(end))
        elif found.kind == "ellipse" and found.origin is not None:
            curve = _ellipse_arc(self, found)
        else:
            curve = _fitted_conic(self, tolerance)
        if curve is None:
            return self
        return self._copied(lambda _: curve, keep_history=False)

    def trim(self, start: float | VectorLike, end: float | VectorLike) -> Edge:
        """trim

        Create a new edge by keeping only the section between start and end.

        Args:
            start (float | VectorLike): 0.0 <= start < 1.0 or point on edge
            end (float  | VectorLike): 0.0 < end <= 1.0 or point on edge

        Raises:
            TypeError: invalid input, must be float or VectorLike
            ValueError: can't trim empty edge

        Returns:
            Edge: trimmed edge
        """
        if self.is_empty:
            raise ValueError("Can't trim empty edge")
        # Get the normalized edge parameters
        start_u = Mixin1D._to_param(self, start, "start")
        end_u = Mixin1D._to_param(self, end, "end")
        curve = _curve_of(self.wrapped)
        first = _param_at_fraction(curve, start_u)
        last = _param_at_fraction(curve, end_u)
        if abs(last - first) <= 1e-12:
            raise ValueError("Can't trim an edge to nothing")
        try:
            if first < last:
                trimmed = curve.trimmed(first, last)
            else:
                trimmed = curve.trimmed(last, first).reversed()
        except kernel.KernelError as exc:
            raise ValueError(f"Unable to trim the edge: {exc}") from exc
        return Edge(trimmed)

    def trim_to_length(self, start: float | VectorLike, length: float) -> Edge:
        """trim_to_length

        Create a new edge starting at the given normalized parameter of a
        given length.

        Args:
            start (float | VectorLike): 0.0 <= start < 1.0 or point on edge
            length (float): target length

        Raise:
            ValueError: can't trim empty edge

        Returns:
            Edge: trimmed edge
        """
        if self.is_empty:
            raise ValueError("Can't trim empty edge")

        start_u = Mixin1D._to_param(self, start, "start")
        total = self.length
        if total <= 0:
            raise ValueError("Can't trim an edge of no length")
        return self.trim(start_u, start_u + length / total)

    def trim_to_other(
        self: Edge,
        other: Shape | Axis | Location | Plane | VectorLike,
    ) -> Edge:
        """Return the shortest Edge of self trimmed by other, or the empty Edge if
        they don't intersect"""

        other_obj = Vector(other) if isinstance(other, Sequence) else other

        # Find all of the possible intersections: vertices and edges
        intersections = self.intersect(other_obj)

        if not intersections:
            return Edge()

        # Get the vertices from any edges and all of the other vertices
        intersection_pnts = intersections.vertices()

        # Trim to all of the intersection points
        self_trims = ShapeList([self.trim(0, pnt) for pnt in intersection_pnts])

        # Take the closest one
        shortest_trimmed_self = self_trims.sort_by(Edge.length)[0]

        return shortest_trimmed_self

    @property
    def is_infinite(self) -> bool:
        """Check if edge is infinite (LINE with length > 1e100)."""
        return self.geom_type == GeomType.LINE and self.length > 1e100

    def trim_infinite(self, half_length: float) -> Edge:
        """Trim an infinite line edge to a finite length.

        OCCT's boolean operations struggle with very long edges (length > 1e100).
        This method trims such edges to a reasonable size centered at edge.center().

        For non-infinite edges, returns self unchanged.

        Args:
            half_length: Half-length of the resulting edge

        Returns:
            Trimmed edge if infinite, otherwise self
        """
        if not self.is_infinite:
            return self

        origin = self.center()
        direction = (self.end_point() - self.start_point()).normalized()

        return Edge.make_line(
            origin - direction * half_length,
            origin + direction * half_length,
        )


class Wire(Mixin1D[Any]):
    """A Wire in build123d is a topological entity representing a connected sequence
    of edges forming a continuous curve or path in 3D space. Wires are essential
    components in modeling complex objects, defining boundaries for surfaces or
    solids. They store information about the connectivity and order of edges,
    allowing precise definition of paths within a 3D model."""

    build123d_type: ClassVar[str] = "Wire"
    order = 1.5
    # ---- Constructor ----

    @overload
    def __init__(
        self,
        obj: Any,
        label: str = "",
        color: Color | None = None,
        parent: Compound | None = None,
    ):
        """Build a wire from a kernel wire value

        Args:
            obj (Any, optional): kernel wire value.
            label (str, optional): Defaults to ''.
            color (Color, optional): Defaults to None.
            parent (Compound, optional): assembly parent. Defaults to None.
        """

    @overload
    def __init__(
        self,
        edge: Edge,
        label: str = "",
        color: Color | None = None,
        parent: Compound | None = None,
    ):
        """Build a Wire from an Edge

        Args:
            edge (Edge): Edge to convert to Wire
            label (str, optional): Defaults to ''.
            color (Color, optional): Defaults to None.
            parent (Compound, optional): assembly parent. Defaults to None.
        """

    @overload
    def __init__(
        self,
        wire: Wire,
        label: str = "",
        color: Color | None = None,
        parent: Compound | None = None,
    ):
        """Build a Wire from an Wire - used when the input could be an Edge or Wire.

        Args:
            wire (Wire): Wire to convert to another Wire
            label (str, optional): Defaults to ''.
            color (Color, optional): Defaults to None.
            parent (Compound, optional): assembly parent. Defaults to None.
        """

    @overload
    def __init__(
        self,
        wire: Curve,
        label: str = "",
        color: Color | None = None,
        parent: Compound | None = None,
    ):
        """Build a Wire from a Curve.

        Args:
            wire (Curve): Curve to convert to a Wire
            label (str, optional): Defaults to ''.
            color (Color, optional): Defaults to None.
            parent (Compound, optional): assembly parent. Defaults to None.
        """

    @overload
    def __init__(
        self,
        edges: Iterable[Edge],
        sequenced: bool = False,
        label: str = "",
        color: Color | None = None,
        parent: Compound | None = None,
    ):
        """Build a wire from Edges

        Build a Wire from the provided unsorted Edges. If sequenced is True the
        Edges are placed in such that the end of the nth Edge is coincident with
        the n+1th Edge forming an unbroken sequence. Note that sequencing a list
        is relatively slow.

        Args:
            edges (Iterable[Edge]): Edges to assemble
            sequenced (bool, optional): arrange in order. Defaults to False.
            label (str, optional): Defaults to ''.
            color (Color, optional): Defaults to None.
            parent (Compound, optional): assembly parent. Defaults to None.
        """

    def __init__(self, *args, **kwargs):
        curve, edge, edges, wire, sequenced, obj, label, color, parent = (None,) * 9

        if args:
            l_a = len(args)
            if isinstance(args[0], kernel.WIRES):
                obj, label, color, parent = args[:4] + (None,) * (4 - l_a)
            elif isinstance(args[0], Edge):
                edge, label, color, parent = args[:4] + (None,) * (4 - l_a)
            elif isinstance(args[0], Wire):
                wire, label, color, parent = args[:4] + (None,) * (4 - l_a)
            elif (
                hasattr(args[0], "wrapped")
                and isinstance(args[0].wrapped, kernel.Group)
                and kernel.dimension(args[0].wrapped) == 1
            ):  # Curve
                curve, label, color, parent = args[:4] + (None,) * (4 - l_a)
            elif isinstance(args[0], Iterable):
                edges, sequenced, label, color, parent = args[:5] + (None,) * (5 - l_a)

        unknown_args = ", ".join(
            set(kwargs.keys()).difference(
                [
                    "curve",
                    "wire",
                    "edge",
                    "edges",
                    "sequenced",
                    "obj",
                    "label",
                    "color",
                    "parent",
                ]
            )
        )
        if unknown_args:
            raise ValueError(f"Unexpected argument(s) {unknown_args}")

        obj = kwargs.get("obj", obj)
        edge = kwargs.get("edge", edge)
        edges = kwargs.get("edges", edges)
        sequenced = kwargs.get("sequenced", sequenced)
        label = kwargs.get("label", label)
        color = kwargs.get("color", color)
        parent = kwargs.get("parent", parent)
        wire = kwargs.get("wire", wire)
        curve = kwargs.get("curve", curve)

        if edge is not None:
            edges = [edge]
        elif curve is not None:
            edges = curve.edges()
        if wire is not None:
            obj = wire.wrapped
        elif edges:
            obj = Wire._make_wire(edges, False if sequenced is None else sequenced)

        super().__init__(
            obj=obj,
            label="" if label is None else label,
            color=color,
            parent=parent,
        )

    # ---- Class Methods ----

    @classmethod
    def _make_wire(cls, edges: Iterable[Edge], sequenced: bool = False) -> Any:
        """_make_wire

        Build a Wire from the provided unsorted Edges. If sequenced is True the
        Edges are placed in such that the end of the nth Edge is coincident with
        the n+1th Edge forming an unbroken sequence. Note that sequencing a list
        is relatively slow.

        Args:
            edges (Iterable[Edge]): Edges to assemble
            sequenced (bool, optional): arrange in order. Defaults to False.

        Raises:
            ValueError: Edges are disconnected and can't be sequenced.
            RuntimeError: Wire is empty

        Returns:
            Wire: assembled edges
        """

        def closest_to_end(current: Wire, unplaced_edges: list[Edge]) -> Edge:
            """Return the Edge closest to the end of last_edge"""
            target_point = current.position_at(1)

            sorted_edges = sorted(
                unplaced_edges,
                key=lambda e: min(
                    (target_point - e.position_at(0)).length,
                    (target_point - e.position_at(1)).length,
                ),
            )
            return sorted_edges[0]

        edges = list(edges)
        if sequenced:
            placed_edges = [edges.pop(0)]
            unplaced_edges = edges

            while unplaced_edges:
                next_edge = closest_to_end(Wire(placed_edges), unplaced_edges)
                next_edge_index = unplaced_edges.index(next_edge)
                placed_edges.append(unplaced_edges.pop(next_edge_index))

            edges = placed_edges

        values = [edge.wrapped for edge in edges if not edge.is_empty]
        if not values:
            raise RuntimeError("Wire is empty")
        parts: list[Any] = []
        for value in values:
            # a wire's edges are its own: a wire within it adds its edges
            parts.extend(
                kernel.wire_edges(value) if isinstance(value, kernel.WIRES) else [value]
            )
        if all(isinstance(p, kernel.Curve) for p in parts):
            return _wire_value(parts, sequenced)
        if all(isinstance(p, kernel.EdgeView) for p in parts):
            # edges of one body keep their neighbours as a chain of views
            return Chain(parts)
        return _wire_value([_curve_of(p) for p in parts], sequenced)

    @classmethod
    def combine(
        cls, wires: Iterable[Wire | Edge], tol: float = 1e-9
    ) -> ShapeList[Wire]:
        """combine

        Combine a list of wires and edges into a list of Wires.

        Args:
            wires (Iterable[Wire |  Edge]): unsorted
            tol (float, optional): tolerance. Defaults to 1e-9.

        Returns:
            ShapeList[Wire]: Wires
        """

        curves = [
            kernel.to_free(e.wrapped) for w in wires for e in w.edges() if not e.is_empty
        ]
        if not curves:
            return ShapeList()
        # OpenCASCADE joins ends that lie within the tolerance of their
        # vertices (1e-7), however small ``tol`` is
        tolerance = max(tol, 1e-7)
        chains = kernel.sc.Wire.chains(curves, tolerance=tolerance)
        return ShapeList(
            Wire(loop) for chain in chains for loop in _closed_loops(chain, tolerance)
        )

    @classmethod
    def extrude(cls, obj: Shape, direction: VectorLike) -> Wire:
        """extrude - invalid operation for Wire"""
        raise ValueError("Wires can't be created by extrusion")

    @classmethod
    def make_circle(cls, radius: float, plane: Plane = Plane.XY) -> Wire:
        """make_circle

        Makes a circle centered at the origin of plane

        Args:
            radius (float): circle radius
            plane (Plane): base plane. Defaults to Plane.XY

        Returns:
            Wire: a circle
        """
        circle_edge = Edge.make_circle(radius, plane=plane)
        return Wire([circle_edge])

    @classmethod
    def make_convex_hull(
        cls, limits: Iterable[Edge | Vertex | VectorLike], tolerance: float = 1e-3
    ) -> Wire:
        """make_convex_hull

        Create a wire of minimum length enclosing all of the provided edges and
        points. A point on the hull becomes a sharp corner.

        Note that edges can't overlap each other.

        Args:
            limits (Iterable[Edge | Vertex | VectorLike]): edges and points, given
                as vertices or as coordinates, defining the convex hull
            tolerance (float): allowable error as a fraction of each edge length.
                Defaults to 1e-3.

        Raises:
            ValueError: edges overlap

        Returns:
            Wire: convex hull perimeter
        """
        # Algorithm:
        # 1) create a cloud of points along all edges
        # 2) create a convex hull which returns facets/simplices as pairs of point indices
        # 3) find facets that are within an edge but not adjacent and store trim and
        #    new connecting edge data
        # 4) find facets between edges and store trim and new connecting edge data
        # 5) post process the trim data to remove duplicates and store in pairs
        # 6) create  connecting edges
        # 7) create trim edges from the original edges and the trim data
        # 8) return a wire version of all the edges

        # Possible enhancement: The accuracy of the result could be improved and the
        # execution time reduced by adaptively placing more points around where the
        # connecting edges contact the arc.

        # if any(
        #     [
        #         edge_pair[0].overlaps(edge_pair[1])
        #         for edge_pair in combinations(edges, 2)
        #     ]
        # ):
        #     raise ValueError("edges overlap")
        limits = list(limits)
        fragments_per_edge = int(2 / tolerance)
        points_lookup = {}  # lookup from point index to edge/position on edge
        points: list[Vector] = []  # convex hull point cloud

        # Create points along each edge and the lookup structure
        for edge_index, edge in enumerate(limits):
            if not isinstance(edge, Edge):
                # Never trimmed: both hull facets through a point share its index
                points_lookup[len(points)] = (edge_index, 0.0)
                points.append(Vector(edge))
                continue
            for i in range(fragments_per_edge):
                param = i / (fragments_per_edge - 1)
                points_lookup[len(points)] = (edge_index, param)
                points.append(edge.position_at(param))

        convex_hull = ConvexHull([tuple(point)[:2] for point in points])

        # Filter the fragments
        connecting_edge_data = []
        trim_points: dict[int, list[int]] = {}
        for simplice in convex_hull.simplices:
            edge0 = points_lookup[simplice[0]][0]
            edge1 = points_lookup[simplice[1]][0]
            # Look for connecting edges between edges
            if edge0 != edge1:
                if edge0 not in trim_points:
                    trim_points[edge0] = [simplice[0]]
                else:
                    trim_points[edge0].append(simplice[0])
                if edge1 not in trim_points:
                    trim_points[edge1] = [simplice[1]]
                else:
                    trim_points[edge1].append(simplice[1])
                connecting_edge_data.append(
                    (
                        (edge0, points_lookup[simplice[0]][1], simplice[0]),
                        (edge1, points_lookup[simplice[1]][1], simplice[1]),
                    )
                )
            # Look for connecting edges within an edge
            elif abs(simplice[0] - simplice[1]) != 1:
                start_pnt = min(simplice.tolist())
                end_pnt = max(simplice.tolist())
                if edge0 not in trim_points:
                    trim_points[edge0] = [start_pnt, end_pnt]
                else:
                    trim_points[edge0].extend([start_pnt, end_pnt])
                connecting_edge_data.append(
                    (
                        (edge0, points_lookup[start_pnt][1], start_pnt),
                        (edge0, points_lookup[end_pnt][1], end_pnt),
                    )
                )

        trim_data = {}
        for edge_index, start_end_pnts in trim_points.items():
            s_points = sorted(start_end_pnts)
            f_points = []
            for i in range(0, len(s_points) - 1, 2):
                if s_points[i] != s_points[i + 1]:
                    f_points.append(tuple(s_points[i : i + 2]))
            trim_data[edge_index] = f_points

        connecting_edges = [
            Edge.make_line(points[line[0][2]], points[line[1][2]])
            for line in connecting_edge_data
        ]
        trimmed_edges = [
            tcast(Edge, limits[edge_index]).trim(
                points_lookup[trim_pair[0]][1], points_lookup[trim_pair[1]][1]
            )
            for edge_index, trim_pairs in trim_data.items()
            for trim_pair in trim_pairs
        ]
        hull_wire = Wire(connecting_edges + trimmed_edges, sequenced=True)
        return hull_wire

    @classmethod
    def make_ellipse(
        cls,
        x_radius: float,
        y_radius: float,
        plane: Plane = Plane.XY,
        start_angle: float = 360.0,
        end_angle: float = 360.0,
        angular_direction: AngularDirection = AngularDirection.COUNTER_CLOCKWISE,
        closed: bool = True,
    ) -> Wire:
        """make ellipse

        Makes an ellipse centered at the origin of plane.

        Args:
            x_radius (float): x radius of the ellipse (along the x-axis of plane)
            y_radius (float): y radius of the ellipse (along the y-axis of plane)
            plane (Plane, optional): base plane. Defaults to Plane.XY.
            start_angle (float, optional): _description_. Defaults to 360.0.
            end_angle (float, optional): _description_. Defaults to 360.0.
            angular_direction (AngularDirection, optional): arc direction.
                Defaults to AngularDirection.COUNTER_CLOCKWISE.
            closed (bool, optional): close the arc. Defaults to True.

        Returns:
            Wire: an ellipse
        """
        ellipse_edge = Edge.make_ellipse(
            x_radius, y_radius, plane, start_angle, end_angle, angular_direction
        )

        if start_angle != end_angle and closed:
            line = Edge.make_line(ellipse_edge.end_point(), ellipse_edge.start_point())
            wire = Wire([ellipse_edge, line])
        else:
            wire = Wire([ellipse_edge])

        return wire

    @classmethod
    def make_polygon(cls, vertices: Iterable[VectorLike], close: bool = True) -> Wire:
        """make_polygon

        Create an irregular polygon by defining vertices

        Args:
            vertices (Iterable[VectorLike]):
            close (bool, optional): close the polygon. Defaults to True.

        Returns:
            Wire: an irregular polygon
        """
        vectors = [Vector(v) for v in vertices]
        # consecutive repeats make no side
        unique = [
            v
            for i, v in enumerate(vectors)
            if i == 0 or (v - vectors[i - 1]).length > TOLERANCE
        ]
        if close and len(unique) > 2 and (unique[0] - unique[-1]).length <= TOLERANCE:
            unique.pop()
        if len(unique) < 2:
            raise ValueError("A polygon needs at least two distinct points")
        if len(unique) == 2:
            close = False
        return cls(kernel.sc.Wire.polygon([_xyz(v) for v in unique], close))

    @classmethod
    def make_rect(
        cls,
        width: float,
        height: float,
        plane: Plane = Plane.XY,
    ) -> Wire:
        """Make Rectangle

        Make a Rectangle centered on center with the given normal

        Args:
            width (float): width (local x)
            height (float): height (local y)
            plane (Plane, optional): plane containing rectangle. Defaults to Plane.XY.

        Returns:
            Wire: The centered rectangle
        """
        corners_local = [
            (width / 2, height / 2),
            (width / 2, height / -2),
            (width / -2, height / -2),
            (width / -2, height / 2),
        ]
        corners_world = [plane.from_local_coords(c) for c in corners_local]
        return Wire.make_polygon(corners_world, close=True)

    # ---- Static Methods ----
    @staticmethod
    def order_chamfer_edges(
        reference_edge: Edge | None, edges: tuple[Edge, Edge]
    ) -> tuple[Edge, Edge]:
        """Order the edges of a chamfer relative to a reference Edge"""
        if reference_edge:
            edge1, edge2 = edges
            if edge1 == reference_edge:
                return edge1, edge2
            if edge2 == reference_edge:
                return edge2, edge1
            raise ValueError("reference edge not in edges")
        return edges

    # ---- Instance Methods ----

    def chamfer_2d(
        self,
        distance: float,
        distance2: float,
        vertices: Iterable[Vertex],
        edge: Edge | None = None,
    ) -> Wire:
        """chamfer_2d

        Apply 2D chamfer to a wire

        Args:
            distance (float): chamfer length
            distance2 (float): chamfer length
            vertices (Iterable[Vertex]): vertices to chamfer
            edge (Edge): identifies the side where length is measured. The vertices must be
                part of the edge

        Returns:
            Wire: chamfered wire
        """
        if self.is_empty:
            raise ValueError("Can't chamfer empty wire")
        wire_value, corners = self._corners(vertices)
        if not corners:
            return self
        if edge is not None:
            if not any(edge.distance_to(Vector(*p)) <= TOLERANCE for p in [
                wire_value.vertices()[i] for i in corners
            ]):
                raise ValueError("reference edge not in edges")
        result = wire_value
        # one corner at a time, from the last so the indices still hold
        for index in sorted(corners, reverse=True):
            first, second = distance, distance2
            if edge is not None:
                curves = result.curves
                outgoing = curves[index % len(curves)]
                if Edge(outgoing).is_subset_of(edge) or edge.is_subset_of(
                    Edge(outgoing)
                ):
                    first, second = distance2, distance
            try:
                result = result.chamfer_2d(first, [index], second)
            except kernel.KernelError as exc:
                raise ValueError(f"Unable to chamfer the wire: {exc}") from exc
        return Wire(result)

    def _corners(
        self, vertices: Iterable[Vertex], operation: str = "chamfer"
    ) -> tuple[Any, list[int]]:
        """This wire as the binding's wire, and the indices of its corners at
        ``vertices``; the ends of an open wire are not corners, and are passed
        over by a chamfer but refused by a fillet

        Raises:
            ValueError: a vertex is not on the wire
            ValueError: a fillet at an end of an open wire
        """
        wire_value = _wire_value(_oriented_curves(self.wrapped), sequenced=True)
        if not isinstance(wire_value, kernel.sc.Wire):
            raise ValueError("The wire is not one connected chain")
        points = [Vector(*p) for p in wire_value.vertices()]
        closed = wire_value.is_closed
        corners: list[int] = []
        for vertex in vertices:
            if vertex is None or vertex.is_empty:
                continue
            target = Vector(vertex)
            distances = [(p - target).length for p in points]
            index = int(np.argmin(distances))
            if distances[index] > TOLERANCE:
                raise ValueError(f"Could not find {operation} vertex on wire: {vertex}")
            if not closed and index in (0, len(points) - 1):
                if operation == "fillet":
                    raise ValueError(f"Vertex must connect exactly two edges: {vertex}")
                continue
            if index not in corners:
                corners.append(index)
        return wire_value, corners

    def close(self) -> Wire:
        """Close a Wire"""
        if not self.is_closed:
            edge = Edge.make_line(self.end_point(), self.start_point())
            return_value = Wire.combine((self, edge))[0]
        else:
            return_value = self

        return return_value

    def edges(self, select: Select = Select.ALL) -> ShapeList[Edge]:
        """edges - all the edges in this Shape, in connection order"""
        if self.is_empty:
            return ShapeList()
        edge_list: ShapeList[Edge] = ShapeList()
        for value in dict.fromkeys(kernel.wire_edges(self.wrapped)):
            next_edge = Edge(value)
            # pylint: disable=attribute-defined-outside-init
            next_edge._extracted_from(self)
            edge_list.append(next_edge)
        return self._select(edge_list, select)

    def fillet_2d(self, radius: float, vertices: Iterable[Vertex]) -> Wire:
        """fillet_2d

        Apply 2D fillet to a wire

        Args:
            radius (float):
            vertices (Iterable[Vertex]): vertices to fillet

        Raises:
            RuntimeError: Internal error
            ValueError: empty wire

        Returns:
            Wire: filleted wire
        """
        if self.is_empty:
            raise ValueError("Can't fillet an empty wire")
        wire_pln = self.common_plane()
        if wire_pln is None:
            raise ValueError(f"Wire is not planar {self}")
        vertices = list(vertices)
        wire_value, corners = self._corners(vertices, "fillet")
        # a corner where the wire runs straight on has nothing to round
        curves = list(wire_value.curves)
        count = len(curves)
        corners = [
            i
            for i in corners
            if np.linalg.norm(
                np.cross(
                    curves[(i - 1) % count].tangent_at(curves[(i - 1) % count].interval[1]),
                    curves[i % count].tangent_at(curves[i % count].interval[0]),
                )
            )
            > 1e-9
        ]
        if not corners:
            return self
        try:
            result = wire_value.fillet_2d(
                radius, corners, normal=_xyz(wire_pln.z_dir)
            )
        except kernel.KernelError as exc:
            points = wire_value.vertices()
            named = ", ".join(
                str(next(v for v in vertices if (Vector(v) - Vector(*points[i])).length <= TOLERANCE))
                for i in corners
            )
            raise ValueError(
                f"Fillet algorithm failed for {named} with radius {radius}: {exc}"
            ) from exc
        return Wire(result)

    def fix_degenerate_edges(self, precision: float) -> Wire:
        """fix_degenerate_edges

        Fix a Wire that contains degenerate (very small) edges

        Args:
            precision (float): minimum value edge length

        Returns:
            Wire: fixed wire
        """
        if self.is_empty:
            raise ValueError("Can't fix an empty edge")
        curves = _oriented_curves(self.wrapped)
        kept = [c for c in curves if c.length() >= precision]
        if len(kept) == len(curves):
            return self
        if not kept:
            raise ValueError("Every edge of the wire is shorter than the precision")
        # close each gap left by a dropped edge by moving the ends to meet
        joined: list[kernel.Curve] = []
        for curve in kept:
            if joined and np.linalg.norm(
                np.subtract(joined[-1].end_point, curve.start_point)
            ) > TOLERANCE:
                middle = tuple(
                    (np.asarray(joined[-1].end_point) + curve.start_point) / 2
                )
                joined[-1] = _with_ends(joined[-1], joined[-1].start_point, middle)
                curve = _with_ends(curve, middle, curve.end_point)
            joined.append(curve)
        if self.is_closed and np.linalg.norm(
            np.subtract(joined[-1].end_point, joined[0].start_point)
        ) > TOLERANCE:
            middle = tuple((np.asarray(joined[-1].end_point) + joined[0].start_point) / 2)
            joined[-1] = _with_ends(joined[-1], joined[-1].start_point, middle)
            joined[0] = _with_ends(joined[0], middle, joined[0].end_point)
        return Wire(_wire_value(joined, sequenced=True))

    def geom_adaptor(self) -> Any:
        """Return the Geom Comp Curve for this Wire: an OpenCASCADE object that
        this kernel has no counterpart of"""
        if self.is_empty:
            raise ValueError("Can't get geom adaptor of empty wire")
        raise gap("occt-adaptor", "an OpenCASCADE curve adaptor")

    def _continuous_location(
        self, distance: float, position_mode: PositionMode
    ) -> Location:
        """The corrected frame carried along the wire from its start

        The frame at the start of each edge has a roll of its own about the
        tangent, so the frames of two edges can't be compared directly. Along
        one edge the roll cancels: the motion from its start to a point on it
        is the same however its frame is rolled. The frame at the start of the
        wire is therefore carried by the motion along each edge in turn, which
        is how the kernel carries a section swept along the wire.
        """
        remaining = distance
        if position_mode == PositionMode.PARAMETER:
            remaining *= self.length
        remaining = min(max(remaining, 0.0), self.length)

        carried = self._continuous_frames()
        edge, frame = next(carried)
        for following in carried:
            if remaining <= edge.length:
                break
            remaining -= edge.length
            edge, frame = following
        start = edge.location_at(0, frame_method=FrameMethod.CORRECTED)
        here = edge.location_at(
            min(remaining, edge.length), PositionMode.LENGTH, FrameMethod.CORRECTED
        )
        return here * start.inverse() * frame

    def _continuous_frames(self) -> Iterator[tuple[Edge, Location]]:
        """Each edge of the wire in order, with the corrected frame carried to
        its start from the start of the wire, see :meth:`_continuous_location`"""
        frame = None
        for edge in self.order_edges():
            start = edge.location_at(0, frame_method=FrameMethod.CORRECTED)
            frame = start if frame is None else frame
            yield edge, frame
            end = edge.location_at(1, frame_method=FrameMethod.CORRECTED)
            frame = end * start.inverse() * frame

    def order_edges(self) -> ShapeList[Edge]:
        """Return the edges in self ordered by wire direction and orientation"""

        # Sorting by a reversed wire runs against the orientation of its edges
        sorted_edges = self.edges().sort_by(self, reverse=not self.is_forward)
        ordered_edges = ShapeList([sorted_edges[0]])

        for edge in sorted_edges[1:]:
            last_edge = ordered_edges[-1]
            if abs(last_edge @ 1 - edge @ 0) < TOLERANCE:
                ordered_edges.append(edge)
            else:
                ordered_edges.append(edge.reversed())

        return ordered_edges

    def geom_equal(
        self,
        other: Wire,
        tol: float = 1e-6,
        num_interpolation_points: int = 5,
    ) -> bool:
        """Compare two wires for geometric equality within tolerance.

        This compares the geometric properties of two wires by comparing their
        constituent edges pairwise. Two independently created wires with the
        same geometry will return True.

        Args:
            other: Wire to compare with
            tol: Tolerance for numeric comparisons. Defaults to 1e-6.
            num_interpolation_points: Number of points to sample for unknown
                curve types. Defaults to 5.

        Returns:
            bool: True if wires are geometrically equal within tolerance
        """
        if not isinstance(other, Wire):
            return False

        # Use order_edges to ensure consistent edge ordering and orientation
        edges1 = self.order_edges()
        edges2 = other.order_edges()
        if len(edges1) != len(edges2):
            return False
        return all(
            e1.geom_equal(e2, tol, num_interpolation_points)
            for e1, e2 in zip(edges1, edges2)
        )

    def param_at(self, position: float) -> float:
        """
        Return the OCCT comp-curve parameter corresponding to the given wire position.
        This is *not* the edge composite parameter; it is the parameter of the wire’s
        BRepAdaptor_CompCurve.
        """
        edge, parameter, _ = _ev.locate(self.wrapped, position, False)
        return parameter

    def param_at_point(self, point: VectorLike, normalize: bool = True) -> float:
        """
        Return the parameter for the point closest to this wire.

        This method projects the given point onto the wire, finds the nearest edge,
        and accumulates arc lengths to determine its position along the wire. With
        `normalize=True`, it returns an arc-length fraction in [0.0, 1.0], where:

        - 0.0 corresponds to the start of the wire
        - 1.0 corresponds to the end of the wire

        With `normalize=False`, it returns the native parameter of the wire's
        `BRepAdaptor_CompCurve`. This parameter is not a linear rescaling of the
        normalized fraction.

        Args:
            point (VectorLike): The point to project onto the wire.
            normalize (bool): Return an arc-length fraction when True or the native
                comp-curve parameter when False. Defaults to True.

        Raises:
            ValueError: Can't find point on empty wire

        Returns:
            float: Normalized arc-length fraction or native comp-curve parameter for
            the projected point.
        """
        if self.is_empty:
            raise ValueError("Can't find point on empty wire")
        target = _xyz(Vector(point))
        curves = _oriented_curves(self.wrapped)
        nearest = [curve.closest_point(target) for curve in curves]
        index = min(range(len(curves)), key=lambda i: nearest[i][2])
        separation = nearest[index][2]
        if separation > TOLERANCE:
            raise ValueError(f"point ({point}) is {separation} from wire")
        curve, parameter = curves[index], nearest[index][1]
        start, _end = curve.interval
        along = (
            float(curve.trimmed(start, parameter).length())
            if parameter > start + 1e-15
            else 0.0
        )
        before = sum(c.length() for c in curves[:index]) + along
        total = sum(c.length() for c in curves)
        fraction = before / total if total > 0 else 0.0
        return fraction if normalize else fraction * self.length

    def project_to_shape(
        self,
        target_object: Shape,
        direction: VectorLike | None = None,
        center: VectorLike | None = None,
        hit: Hit | Callable[[ShapeList[Wire]], Iterable[Wire]] = Hit.ALL,
    ) -> ShapeList[Wire]:
        """Project Wire

        Project a Wire onto a Shape generating new wires on the surfaces of the object
        one and only one of `direction` or `center` must be provided. Note that one or
        more wires may be generated depending on the topology of the target object and
        location/direction of projection; they come back nearest first, and ``hit``
        keeps all of them, the nearest, the farthest, or the visible ones, what a
        viewer behind the wire looking along the direction sees. For any other
        selection ``hit`` may be a callable given the wires, nearest first, that
        returns those to keep.

        To avoid flipping the normal of a face built with the projected wire the orientation
        of the output wires are forced to be the same as self.

        Args:
          target_object: Object to project onto
          direction: Parallel projection direction. Defaults to None.
          center: Conical center of projection. Defaults to None.
          hit (Hit | Callable, optional): which of the projections to keep, or a
              selector called with the wires, nearest first, returning those to
              keep. Defaults to Hit.ALL. Hit.VISIBLE needs a direction.

        Returns:
          : Projected wire(s)

        Raises:
          ValueError: Only one of direction or center must be provided
          ValueError: Hit.VISIBLE needs a direction

        """
        if self.is_empty or not target_object:
            raise ValueError("Can't project empty Wires or to empty Shapes")

        if direction is not None and center is None:
            direction_vector = Vector(direction).normalized()
        elif center is not None and direction is None:
            direction_vector = None
        else:
            raise ValueError("Provide exactly one of direction or center")

        if hit == Hit.VISIBLE:
            if direction_vector is None:
                raise ValueError("Hit.VISIBLE needs a direction, not a center")
            # The silhouette module builds its results from Edge and Wire, so
            # it sits above this one and cannot be imported at module level
            # pylint: disable-next=import-outside-toplevel
            from .silhouette import visible_curves

            return visible_curves(self, target_object, direction_vector)

        if direction_vector is None:
            raise gap("conical-projection", "projecting from a centre point")

        # Project the wire on the target object
        pieces = _project_curves(
            _oriented_curves(self.wrapped), target_object.wrapped, direction_vector
        )
        output_wires: ShapeList[Wire] = ShapeList(Wire(w) for w in _chains(pieces))
        # run each projection the way this wire runs
        for index, output_wire in enumerate(output_wires):
            middle = output_wire.position_at(0.5)
            here = self.param_at_point(
                self.distance_to_with_closest_points(middle)[1]
            )
            there = output_wire.param_at_point(middle)
            if self.tangent_at(here).dot(output_wire.tangent_at(there)) < 0:
                output_wires[index] = Wire(
                    _wire_value(
                        [c.reversed() for c in reversed(_oriented_curves(output_wire.wrapped))],
                        sequenced=True,
                    )
                )
        logger.debug("wire generated %d projected wires", len(output_wires))

        # Sort the projections by distance from the original wire along the
        # direction, nearest first, keeping only those in front of it
        if len(output_wires) > 1:
            output_wires_distances = []
            planar_wire_center = self.center()
            for output_wire in output_wires:
                output_wire_center = output_wire.center()
                output_wire_direction = (
                    output_wire_center - planar_wire_center
                ).normalized()
                if output_wire_direction.dot(direction_vector) >= 0:
                    output_wires_distances.append(
                        (
                            output_wire,
                            (output_wire_center - planar_wire_center).length,
                        )
                    )
            output_wires_distances.sort(key=lambda x: x[1])
            output_wires = ShapeList([w[0] for w in output_wires_distances])

        if callable(hit):
            output_wires = ShapeList(hit(output_wires))
        elif hit == Hit.NEAREST:
            output_wires = output_wires[:1]
        elif hit == Hit.FARTHEST:
            output_wires = output_wires[-1:]

        # Clean the wires remove cases where projection artificially split edges
        cleaned_wires = ShapeList([w.clean() for w in output_wires])

        return cleaned_wires

    def stitch(self, other: Wire) -> Wire:
        """Attempt to stitch wires

        Args:
            other (Wire): wire to combine

        Raises:
            ValueError: Can't stitch empty wires

        Returns:
            Wire: stitched wires
        """
        if self.is_empty or not other:
            raise ValueError("Can't stitch empty wires")
        curves = _oriented_curves(self.wrapped) + _oriented_curves(other.wrapped)
        return self.__class__(_wire_value(curves))

    def _to_bspline(self) -> Edge:
        """
        Collapse this wire into a single BSpline edge (internal use).

        Joins the wire's constituent edges, in order, into one B-spline: the
        junctions between the edges become knots of the spline (where it may
        have a corner) but not vertices.

        Raises:
            ValueError: Empty Wire
            RuntimeError: the edges could not be joined

        Returns:
            Edge: A single edge whose geometry is `GeomType.BSPLINE`.
        """
        if self.is_empty:
            raise ValueError("Can't convert an empty wire")
        curves = [c for c in _oriented_curves(self.wrapped) if c.length() > 0]
        try:
            value = _wire_value(curves, sequenced=True)
            if not isinstance(value, kernel.sc.Wire):
                raise RuntimeError("Failed to build bspline.")
            return Edge(value.to_curve())
        except (kernel.KernelError, ValueError) as exc:
            raise RuntimeError("Failed to build bspline.") from exc

    def trim(self: Wire, start: float | VectorLike, end: float | VectorLike) -> Wire:
        """Trim a wire between [start, end] normalized over total length.

        Args:
            start (float | VectorLike): normalized start position (0.0 to <1.0) or point
            end (float | VectorLike): normalized end position (>0.0 to 1.0) or point

        Returns:
            Wire: trimmed Wire
        """
        start_u = Mixin1D._to_param(self, start, "start")
        end_u = Mixin1D._to_param(self, end, "end")

        start_u, end_u = sorted([start_u, end_u])

        # Extract the edges in order
        ordered_edges = self.edges().sort_by(self)
        if not self.is_forward:
            # The edges of a reversed wire run against its positions, so turn
            # each around for the position along it to start where it is met
            ordered_edges = ShapeList(edge.reversed() for edge in ordered_edges)

        # If this is really just an edge, skip the complexity of a Wire
        if len(ordered_edges) == 1:
            ordered_edge = ordered_edges[0]  # pylint: disable=no-member
            t_edge = ordered_edge.trim(start_u, end_u)  # pylint: disable=no-member
            return Wire([t_edge])

        total_length = self.length
        start_len = start_u * total_length
        end_len = end_u * total_length

        trimmed_edges = []
        cur_length = 0.0

        for edge in ordered_edges:
            edge_len = edge.length
            edge_start = cur_length
            edge_end = cur_length + edge_len
            cur_length = edge_end

            if edge_end <= start_len or edge_start >= end_len:
                continue  # skip

            if edge_start >= start_len and edge_end <= end_len:
                trimmed_edges.append(edge)  # keep whole Edge
            else:
                # Normalize trim points relative to this edge
                trim_start_len = max(start_len, edge_start)
                trim_end_len = min(end_len, edge_end)

                u0 = (trim_start_len - edge_start) / edge_len
                u1 = (trim_end_len - edge_start) / edge_len

                if abs(u1 - u0) > TOLERANCE:
                    trimmed_edges.append(edge.trim(u0, u1))

        return Wire(trimmed_edges)


def edges_to_wires(edges: Iterable[Edge], tol: float = 1e-6) -> ShapeList[Wire]:
    """Convert edges to a list of wires.

    Args:
      edges: Iterable[Edge]:
      tol: float:  (Default value = 1e-6)

    Returns:

    """
    curves = [_curve_of(edge.wrapped) for edge in edges if not edge.is_empty]
    if not curves:
        return ShapeList()
    return ShapeList(
        Wire(w) for w in kernel.sc.Wire.chains(curves, tolerance=max(tol, 1e-9))
    )


def offset_topods_face(face: Any, amount: float) -> Any:
    """Offset a topods_face: an OpenCASCADE face, which this kernel does not hold"""
    del face, amount
    raise gap("occt-shape", "offsetting an OpenCASCADE face")


def topo_explore_connected_edges(
    edge: Edge,
    parent: Shape | None = None,
    continuity: ContinuityLevel = ContinuityLevel.C0,
) -> ShapeList[Edge]:
    """
    Find edges connected to the given edge with at least the requested continuity.

    Args:
        edge: The reference edge to explore from.
        parent: Optional parent Shape. If None, uses edge.topo_parent.
        continuity: Minimum required continuity (C0/G0, C1/G1, C2/G2).

    The edge may be a moved copy of one of the parent's edges - it shares that
    edge's TShape at another Location - in which case the connected edges are
    returned in the moved edge's frame.

    Returns:
        ShapeList[Edge]: Connected edges meeting the continuity requirement.
    """
    parent = parent if parent is not None else edge.topo_parent
    if parent is None:
        raise ValueError("edge has no valid parent")
    if not edge:
        raise ValueError("edge is empty")
    own = _own_edge(edge, parent)
    if own is None:
        return ShapeList()
    connected = []
    for vertex in own.vertices():
        point = np.asarray(vertex.point, dtype=float)
        for other in vertex.edges():
            if other == own or other in connected:
                continue
            if _continuity_at(own, other, point) >= continuity:
                connected.append(other)
    return ShapeList(Edge(e) for e in connected)


def _own_edge(edge: Edge, parent: Shape) -> Any | None:
    """The edge view that ``edge`` is, if it is one of the parent's edges or
    the same edge of a moved copy of the parent"""
    value = edge.wrapped
    if not isinstance(value, kernel.EdgeView):
        return None
    for candidate in kernel.bodies(parent.wrapped, "exploring"):
        if value.body is candidate or value.body.shares_kernel_body(candidate):
            return value
    return None


def _continuity_at(first: Any, second: Any, point: np.ndarray) -> ContinuityLevel:
    """How smoothly two edges meeting at ``point`` continue into each other"""

    def parameter(edge: Any) -> float:
        return float(edge.closest_point(tuple(point))[1])

    first_t, second_t = parameter(first), parameter(second)
    tangents = [
        _ev.edge_derivative(first, first_t),
        _ev.edge_derivative(second, second_t),
    ]
    norms = [float(np.linalg.norm(t)) for t in tangents]
    if min(norms) == 0.0:
        return ContinuityLevel.C0
    if np.linalg.norm(np.cross(tangents[0] / norms[0], tangents[1] / norms[1])) > (
        TOLERANCE
    ):
        return ContinuityLevel.C0
    curvatures = []
    for edge, t, tangent, norm in zip(
        (first, second), (first_t, second_t), tangents, norms
    ):
        second_derivative = _ev.edge_derivative(edge, t, 2)
        curvatures.append(
            np.linalg.norm(np.cross(tangent, second_derivative)) / norm**3
        )
    if abs(curvatures[0] - curvatures[1]) > 1e-3 * max(1.0, max(curvatures)):
        return ContinuityLevel.C1
    return ContinuityLevel.C2


def _frame_normal(
    value: Any, distance: float, by_length: bool, tangent: np.ndarray
) -> np.ndarray | None:
    """The principal normal of a curve: towards its centre of curvature, or
    None where it is straight"""
    bend = _ev.derivative(value, distance, by_length, 2)
    across = bend - np.dot(bend, tangent) * tangent
    size = float(np.linalg.norm(across))
    if size <= 1e-9 * max(1.0, float(np.linalg.norm(bend))):
        return None
    return across / size


def _edge_is_seam_of(edge: Any, face: Any) -> bool:
    """Does ``face`` meet itself along ``edge``, as a cylinder does at its seam?"""
    return sum(e == edge for loop in face.loops() for e in loop) > 1


def _dihedral_convexity(
    edge: Any,
    face1: Any,
    face2: Any,
    samples: int = 7,
    sin_tolerance: float = 1e-4,
) -> Convexity:
    """Classify the crease between two faces along their shared edge.

    At each sample the outward normal of the second face and the edge tangent
    give the direction leading from the edge into the second face. That direction dips behind the
    first face's tangent plane at a convex crease and rises above it at a
    concave one. Normals that agree within ``sin_tolerance`` are a smooth join.
    Samples where either surface is degenerate, as at a cone's apex, are
    skipped.
    """
    start, end = edge.interval
    body = edge.body if isinstance(edge, kernel.EdgeView) else None
    solid = body if body is not None and body.kind == "solid" else None
    kinds: set[Convexity] = set()
    for i in range(samples):
        param = start + (end - start) * (i + 0.5) / samples
        point = np.asarray(edge.point_at(param), dtype=float)
        tangent = np.asarray(edge.derivative_at(param), dtype=float)
        normal1 = _ev.face_normal_at_point(face1, point)
        normal2 = _ev.face_normal_at_point(face2, point)
        sizes = [np.linalg.norm(v) for v in (tangent, normal1, normal2)]
        if min(sizes) < 1e-12:
            continue
        tangent, normal1, normal2 = (
            v / n for v, n in zip((tangent, normal1, normal2), sizes)
        )
        if np.linalg.norm(np.cross(normal1, normal2)) < sin_tolerance:
            kinds.add(Convexity.SMOOTH)
            continue
        step = 1e-4 * max(1.0, float(np.linalg.norm(point)))
        if solid is not None:
            # a point just off the edge, on the side of neither face's normal, is
            # in the material only at a concave crease
            away = (normal1 - normal2) / np.linalg.norm(normal1 - normal2)
            inside = solid.classify_point(tuple(point + step * away)) == "inside"
            kinds.add(Convexity.CONCAVE if inside else Convexity.CONVEX)
            continue
        # the direction from the edge into the second face: across the edge,
        # within the face's tangent plane, on the side the face lies
        across = np.cross(normal2, tangent)
        ahead = face2.closest_point(tuple(point + step * across))[2]
        behind = face2.closest_point(tuple(point - step * across))[2]
        into_face2 = across if ahead <= behind else -across
        kinds.add(
            Convexity.CONVEX if np.dot(into_face2, normal1) < 0 else Convexity.CONCAVE
        )

    if not kinds:
        raise ValueError("the faces are degenerate along this edge")
    turning = kinds - {Convexity.SMOOTH}
    if not turning:
        return Convexity.SMOOTH
    if len(turning) == 1:
        return turning.pop()
    return Convexity.SADDLE


def topo_explore_connected_faces(
    edge: Edge, parent: Shape | None = None
) -> list[Any]:
    """Given an edge extracted from a Shape, return the faces connected to it

    The edge may be a moved copy of one of the parent's edges - it shares that
    edge's TShape at another Location - in which case the faces are returned in
    the moved edge's frame. An edge the parent doesn't contain has no faces.
    """
    if not edge:
        raise ValueError("Can't explore from an empty edge")
    parent = parent if parent is not None else edge.topo_parent
    if not parent:
        raise ValueError("edge has no valid parent")
    own = _own_edge(edge, parent)
    if own is None:
        return []
    return list(dict.fromkeys(own.faces()))


Shape.register_shape_constructor("Edge", Edge)
Shape.register_shape_constructor("Wire", Wire)
Shape.register_geometry_constructor(Axis, Edge)

