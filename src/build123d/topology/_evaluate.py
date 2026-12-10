"""
Evaluation of edge, wire and face values

name: _evaluate.py

desc:
    Positions, tangents, lengths and normals of the kernel values Edge, Wire
    and Face wrap. Edges are the kernel's edge views and free curves, which
    share an evaluation interface; a wire is a ``Chain`` of edges, oriented by
    how they connect. Positions are given either as a fraction of the
    shape (``"parameter"``) or as a distance along it (``"length"``), the two
    modes of build123d's ``PositionMode``.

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

from typing import Any

import json
import math

import numpy as np

from . import _kernel as kernel
from ._kernel import Chain

# how close two points are to be the same point of a wire
JOIN_TOLERANCE = 1e-6


# ---- edges ----


# Lengths of edge views and curves already measured. Both are immutable, and
# the key keeps each alive, so it names one curve for as long as it is here.
# Positions along an edge ask for its length several times.
_LENGTHS: dict[Any, float] = {}
_MOST_LENGTHS = 8192


def edge_length(edge: Any) -> float:
    """Length of an edge view or curve"""
    try:
        return _LENGTHS[edge]
    except (KeyError, TypeError):
        pass
    found = float(edge.length())
    try:
        if len(_LENGTHS) >= _MOST_LENGTHS:
            _LENGTHS.clear()
        _LENGTHS[edge] = found
    except TypeError:  # not hashable
        pass
    return found


def edge_parameter(edge: Any, fraction: float) -> float:
    """The curve parameter a fraction of the way through an edge's interval"""
    start, end = edge.interval
    return start + fraction * (end - start)


def edge_fraction(edge: Any, parameter: float) -> float:
    """The fraction of an edge's interval a curve parameter is at"""
    start, end = edge.interval
    return (parameter - start) / (end - start) if end != start else 0.0


def edge_parameter_at_length(edge: Any, distance: float) -> float:
    """The curve parameter ``distance`` along an edge from its start"""
    length = edge_length(edge)
    if length <= 0.0:
        return edge.interval[0]
    if distance <= 0.0 or distance >= length:
        # outside the edge: carry on along the interval in proportion
        return edge_parameter(edge, distance / length)
    on_circle = _circle_parameter(edge, distance, True)
    if on_circle is not None:
        # by angle, as a point at the same distance is found: a trim there
        # ends where that point is
        return on_circle
    curve = edge if isinstance(edge, kernel.Curve) else edge.to_curve()
    if kernel.has_constant_speed(edge):
        # the parameter is proportional to length
        return edge_parameter(edge, distance / length)
    found = _parameter_by_newton(curve, distance, length)
    if found is not None:
        return found
    parameter = float(curve.point_at_length(distance)[1])
    # refine the kernel's search against its own exact stretch lengths, so a
    # parameter and the length up to it agree
    start, end = curve.interval
    for _ in range(3):
        if not start < parameter < end:
            break
        try:
            error = float(curve.trimmed(start, parameter).length()) - distance
        except kernel.KernelError:
            break
        speed = float(np.linalg.norm(curve.derivative_at(parameter)))
        if speed <= 0.0 or abs(error) <= 1e-13 * length:
            break
        parameter = min(max(parameter - error / speed, start), end)
    return parameter


def _parameter_by_newton(curve: Any, distance: float, length: float) -> float | None:
    """The parameter ``distance`` along a curve, found by Newton's method on
    the kernel's exact stretch lengths and kept within a shrinking bracket;
    None if it does not settle

    Measuring a stretch is quick on a spline of many spans, where the
    kernel's own search by length is slow.
    """
    start, end = curve.interval
    low, high = start, end
    parameter = start + (end - start) * distance / length
    for _ in range(40):
        try:
            error = float(curve.trimmed(start, parameter).length()) - distance
        except kernel.KernelError:
            return None
        if abs(error) <= 1e-13 * length:
            return parameter
        if error > 0:
            high = parameter
        else:
            low = parameter
        speed = float(np.linalg.norm(curve.derivative_at(parameter)))
        step = parameter - error / speed if speed > 0.0 else (low + high) / 2
        if not low < step < high:
            step = (low + high) / 2
        if step == parameter:
            return parameter
        parameter = step
    return None


def edge_point(edge: Any, parameter: float) -> np.ndarray:
    return np.asarray(edge.point_at(parameter), dtype=float)


def edge_derivative(edge: Any, parameter: float, order: int = 1) -> np.ndarray:
    """The ``order``th derivative of an edge's curve at a parameter"""
    if order == 1:
        return np.asarray(edge.derivative_at(parameter), dtype=float)
    start, end = edge.interval
    step = max(abs(end - start), 1.0) * 1e-4
    ahead = edge_derivative(edge, parameter + step, order - 1)
    behind = edge_derivative(edge, parameter - step, order - 1)
    return (ahead - behind) / (2.0 * step)


# ---- wires ----


def segments(value: Any) -> list[tuple[Any, bool]]:
    """The edges of an edge or wire value, each with whether it runs forward
    along the wire"""
    if isinstance(value, kernel.sc.Wire):
        return [(curve, True) for curve in value.curves]
    if not isinstance(value, Chain):
        return [(value, True)]
    edges = list(value)
    if len(edges) == 1:
        return [(edges[0], True)]
    ends = [(edge_point(e, e.interval[0]), edge_point(e, e.interval[1])) for e in edges]

    def near(a: np.ndarray, b: np.ndarray) -> bool:
        return float(np.linalg.norm(a - b)) <= JOIN_TOLERANCE * max(
            1.0, float(np.linalg.norm(a))
        )

    first_start, first_end = ends[0]
    second_start, second_end = ends[1]
    forward = [
        near(first_end, second_start)
        or near(first_end, second_end)
        or not (near(first_start, second_start) or near(first_start, second_end))
    ]
    position = first_end if forward[0] else first_start
    for start, end in ends[1:]:
        ahead = near(start, position) or not near(end, position)
        forward.append(ahead)
        position = end if ahead else start
    return list(zip(edges, forward))


def length(value: Any) -> float:
    """Length of an edge or wire value"""
    return sum(_measured_length(e) for e, _ in segments(value))


def _measured_length(edge: Any) -> float:
    """The length of an edge: for a line between two vertices, the distance
    between them, which the line's parameter range gives only to within its
    rounding (the sides of an equilateral triangle could then measure
    differently)"""
    if isinstance(edge, kernel.EdgeView):
        found = edge.curve_type(kernel.GEOM_TYPE_TOLERANCE)
        if found.source == "label" and found.kind == "line":
            ends = edge.vertices()
            if len(ends) == 2:
                return math.dist(ends[0].point, ends[1].point)
    return edge_length(edge)


def locate(value: Any, position: float, by_length: bool) -> tuple[Any, float, bool]:
    """The edge, curve parameter and direction at a position along a value

    ``position`` is a fraction of the shape, or a distance along it when
    ``by_length``. A single edge extrapolates beyond its ends where its
    curve can; a wire is clamped to its ends.
    """
    parts = segments(value)
    if len(parts) == 1 and not isinstance(value, kernel.WIRES):
        edge = parts[0][0]
        on_circle = _circle_parameter(edge, position, by_length)
        if on_circle is not None:
            return edge, on_circle, True
        if by_length:
            return edge, edge_parameter_at_length(edge, position), True
        if kernel.has_constant_speed(edge) or position in (0, 1):
            return edge, edge_parameter(edge, position), True
        # a fraction of the length, as position_at measures it
        return edge, edge_parameter_at_length(edge, position * edge_length(edge)), True
    lengths = [edge_length(e) for e, _ in parts]
    total = sum(lengths)
    distance = position if by_length else position * total
    distance = min(max(distance, 0.0), total)
    for (edge, forward), size in zip(parts, lengths):
        if distance <= size or edge is parts[-1][0]:
            along = distance if forward else size - distance
            along = min(max(along, 0.0), size)
            return edge, edge_parameter_at_length(edge, along), forward
        distance -= size
    raise AssertionError("unreachable")


def _circle_parameter(edge: Any, position: float, by_length: bool) -> float | None:
    """The curve parameter of a circular edge at a fraction of its length,
    or a distance along it, within the edge; None for other edges and
    positions

    A circle is stored as a rational quadratic spline, whose speed is not
    constant. Each of its spans is an arc of angle 2a with middle weight
    cos(a), on which the angle t from the span's middle and the span's own
    parameter s are related by tan(t/2) = tan(a/2) (2s - 1); the parameter
    is found from the angle by that, exactly, so that a point at a knot (a
    quarter or a half of a whole circle) is the spline's own pole there, as
    OpenCASCADE's circle gives it, where finding it by length is only as
    close as the solver's tolerance.
    """
    if kernel.curve_type(edge).kind != "circle":
        return None
    try:
        curve = edge.to_curve() if isinstance(edge, kernel.EdgeView) else edge
        record = json.loads(curve.to_record_json())
    except (AttributeError, ValueError, kernel.KernelError):
        return None
    if list(curve.interval) != list(edge.interval):
        return None
    body = record.get("curve", {})
    homogeneous, knots = body.get("homogeneous"), body.get("knots")
    if body.get("kind") != "rational_spline" or not homogeneous or not knots:
        return None
    poles = np.asarray(homogeneous, dtype=float)
    if len(knots) != len(poles) + 3:  # quadratic only
        return None
    weights = poles[:, 3]
    points = poles[:, :3] / weights[:, None]
    start, end = edge.interval
    length = edge_length(edge)
    if length <= 0.0:
        return None
    fraction = position / length if by_length else position
    if not 0.0 <= fraction <= 1.0:
        return None
    if fraction in (0.0, 1.0):
        return start if fraction == 0.0 else end
    found = kernel.curve_type(edge)
    centre = np.asarray(found.origin, dtype=float)
    axis = np.asarray(found.axis, dtype=float)
    axis /= np.linalg.norm(axis)

    def angle_of(point: np.ndarray, base: np.ndarray) -> float:
        """The angle from base to point about the axis, in [0, 2 pi)"""
        a, b = base - centre, point - centre
        found_angle = float(np.arctan2(np.dot(np.cross(a, b), axis), np.dot(a, b)))
        return found_angle if found_angle >= 0.0 else found_angle + 2.0 * np.pi

    first = edge_point(edge, start)
    # the circle turns positively about its axis as the parameter grows
    ahead = np.asarray(edge.derivative_at(start), dtype=float)
    if np.dot(np.cross(first - centre, ahead), axis) < 0.0:
        axis = -axis
    last = edge_point(edge, end)
    sweep = 2.0 * np.pi if is_closed(edge) else angle_of(last, first)
    target = fraction * sweep
    # the spans (between distinct knots) the edge's interval covers
    distinct = sorted(set(knots))
    for low, high in zip(distinct, distinct[1:]):
        if high <= start or low >= end:
            continue
        # the span's poles: index .. index + 2, from the last knot at its start
        index = len(knots) - 1 - knots[::-1].index(low) - 2
        if index < 0 or index + 2 >= len(points):
            return None
        q0, q2 = points[index], points[index + 2]
        if abs(weights[index] - weights[index + 2]) > 1e-12:
            return None
        middle = weights[index + 1] / weights[index]
        half = float(np.arccos(min(max(middle, -1.0), 1.0)))
        from_start = angle_of(q0, first)
        if from_start > np.pi and low <= start:
            from_start -= 2.0 * np.pi  # the span begins before the edge
        span_end = from_start + angle_of(q2, q0)
        if half <= 0.0 or not from_start - 1e-12 <= target <= span_end + 1e-12:
            continue
        theta = target - from_start - half
        if abs(abs(theta) - half) <= 1e-12:
            # at the span's end: the knot itself, as the centre the angles
            # are measured about is known only to rounding
            ratio = 1.0 if theta > 0.0 else -1.0
        else:
            ratio = np.tan(theta / 2.0) / np.tan(half / 2.0)
        parameter = low + (high - low) * (ratio + 1.0) / 2.0
        return float(min(max(parameter, max(low, start)), min(high, end)))
    return None


def _round_circle(
    value: Any, where: float, by_length: bool
) -> tuple[np.ndarray, np.ndarray] | None:
    """The point and first derivative at a position beyond the ends of a
    single circular edge, carried on round its circle as a circle's own
    parameter goes (a circle is stored as a rational spline, which runs off
    the circle beyond its interval); None for any other position or value"""
    parts = segments(value)
    if len(parts) != 1:
        return None
    edge = parts[0][0]
    total = edge_length(edge)
    distance = where if by_length else where * total
    if total <= 0.0 or 0.0 <= distance <= total:
        return None
    found = kernel.curve_type(edge)
    if found.kind != "circle" or not found.radius:
        return None
    centre = np.asarray(found.origin, dtype=float)
    axis = np.asarray(found.axis, dtype=float)
    axis /= np.linalg.norm(axis)
    end = edge.interval[0] if distance < 0.0 else edge.interval[1]
    beyond = distance if distance < 0.0 else distance - total
    base = edge_point(edge, end) - centre
    tangent = edge_derivative(edge, end)
    turn = 1.0 if np.dot(np.cross(axis, base), tangent) > 0.0 else -1.0
    angle = turn * beyond / found.radius
    rotated = (
        base * np.cos(angle)
        + np.cross(axis, base) * np.sin(angle)
        + axis * np.dot(axis, base) * (1.0 - np.cos(angle))
    )
    direction = turn * np.cross(axis, rotated)
    direction /= np.linalg.norm(direction)
    return centre + rotated, direction * np.linalg.norm(tangent)


def position(value: Any, where: float, by_length: bool = False) -> np.ndarray:
    beyond = _round_circle(value, where, by_length)
    if beyond is not None:
        return beyond[0]
    edge, parameter, _ = locate(value, where, by_length)
    return edge_point(edge, parameter)


def derivative(
    value: Any, where: float, by_length: bool = False, order: int = 1
) -> np.ndarray:
    if order == 1:
        beyond = _round_circle(value, where, by_length)
        if beyond is not None:
            return beyond[1]
    edge, parameter, forward = locate(value, where, by_length)
    found = edge_derivative(edge, parameter, order)
    return found if forward or order % 2 == 0 else -found


def end_points(value: Any) -> tuple[np.ndarray, np.ndarray]:
    """The start and end of an edge or wire value, as it is oriented"""
    parts = segments(value)
    first, first_forward = parts[0]
    last, last_forward = parts[-1]
    start = edge_point(first, first.interval[0 if first_forward else 1])
    end = edge_point(last, last.interval[1 if last_forward else 0])
    return start, end


def is_closed(value: Any) -> bool:
    """Do the start and end of an edge or wire value meet"""
    if isinstance(value, kernel.EdgeView):
        return bool(value.is_closed)
    start, end = end_points(value)
    return float(np.linalg.norm(start - end)) <= JOIN_TOLERANCE * max(
        1.0, float(np.linalg.norm(start))
    )


def closest(value: Any, point: Any) -> tuple[Any, float, float]:
    """The edge, its curve parameter, and the distance of the point of a value
    nearest ``point``"""
    best = None
    for edge, _ in segments(value):
        found, parameter, distance = edge.closest_point(tuple(point))
        if best is None or distance < best[2]:
            best = (edge, float(parameter), float(distance))
    assert best is not None
    return best


def fraction_at_point(value: Any, point: Any) -> float:
    """The fraction of length along a value of the point nearest ``point``"""
    parts = segments(value)
    edge, parameter, _ = closest(value, point)
    before = 0.0
    for candidate, forward in parts:
        if candidate == edge:
            along = _length_to(candidate, parameter)
            size = edge_length(candidate)
            before += along if forward else size - along
            break
        before += edge_length(candidate)
    total = length(value)
    return before / total if total > 0 else 0.0


def _length_to(edge: Any, parameter: float) -> float:
    """The length of an edge from its start to a curve parameter"""
    start, _end = edge.interval
    if parameter == start:
        return 0.0
    if kernel.has_constant_speed(edge):
        return edge_fraction(edge, parameter) * edge_length(edge)
    _start, end = edge.interval
    if start < parameter < end:
        # the kernel's arc length of the stretch, exact where the curve's
        # speed changes from one span to the next
        curve = edge if isinstance(edge, kernel.Curve) else edge.to_curve()
        try:
            return float(curve.trimmed(start, parameter).length())
        except kernel.KernelError:
            pass
    elif parameter == end:
        return edge_length(edge)
    nodes, weights = np.polynomial.legendre.leggauss(16)
    pieces = 8
    step = (parameter - start) / pieces
    total = 0.0
    for piece in range(pieces):
        low = start + piece * step
        for node, weight in zip(nodes, weights):
            t = low + (node + 1.0) * step / 2.0
            total += weight * float(np.linalg.norm(edge.derivative_at(t))) * step / 2.0
    return abs(total)


def plane_normal(points: np.ndarray, tolerance: float) -> np.ndarray | None:
    """The normal of the plane through points, if they lie in one"""
    centred = points - points.mean(axis=0)
    _, singular, vectors = np.linalg.svd(centred)
    if singular[1] <= tolerance:
        return None  # collinear: no single plane
    if singular[2] > tolerance * max(1.0, np.sqrt(len(points))):
        return None
    return vectors[2]


def samples(value: Any, count: int = 16) -> np.ndarray:
    """Points spread along each edge of a value"""
    points = []
    for edge, _ in segments(value):
        start, end = edge.interval
        for t in np.linspace(start, end, count):
            points.append(edge.point_at(float(t)))
    return np.asarray(points, dtype=float)


# ---- faces ----


def face_parameters(face: Any, u: float, v: float) -> tuple[float, float]:
    """Surface parameters a fraction of the way through a face's ranges"""
    (u0, u1), (v0, v1) = kernel.face_view(face).uv_bounds()
    return u0 + u * (u1 - u0), v0 + v * (v1 - v0)


def face_point(face: Any, u: float, v: float) -> np.ndarray:
    view = kernel.face_view(face)
    return np.asarray(view.point_at(*face_parameters(view, u, v)), dtype=float)


def face_normal(face: Any, u: float, v: float) -> np.ndarray:
    view = kernel.face_view(face)
    return np.asarray(view.normal_at(*face_parameters(view, u, v)), dtype=float)


def face_normal_at_point(face: Any, point: Any) -> np.ndarray:
    view = kernel.face_view(face)
    # The kernel's normal at a point of the face; off the face, the normal
    # where the surface is nearest (a search that does not stop at the far
    # side of a closed surface)
    try:
        found = view.normal_at_point(tuple(point))
    except kernel.KernelError:
        found = None
    if found is not None:
        return np.asarray(found, dtype=float)
    from . import _sheets  # pylint: disable=import-outside-toplevel

    (u, v), _distance = _sheets.surface_parameters(view, tuple(point))
    return np.asarray(view.normal_at(u, v), dtype=float)


def face_curvatures(face: Any, u: float, v: float) -> tuple[float, float] | None:
    """The principal curvatures of a face at fractions of its parameter ranges,
    signed towards its outward normal (negative bends away from it), lowest
    first; None where the surface is degenerate"""
    view = kernel.face_view(face)
    (u0, u1), (v0, v1) = view.uv_bounds()
    u_val, v_val = u0 + u * (u1 - u0), v0 + v * (v1 - v0)
    hu, hv = 1e-3 * (u1 - u0), 1e-3 * (v1 - v0)

    def at(du: float, dv: float) -> np.ndarray:
        return np.asarray(view.point_at(u_val + du, v_val + dv), dtype=float)

    centre = at(0, 0)
    xu = (at(hu, 0) - at(-hu, 0)) / (2 * hu)
    xv = (at(0, hv) - at(0, -hv)) / (2 * hv)
    xuu = (at(hu, 0) - 2 * centre + at(-hu, 0)) / hu**2
    xvv = (at(0, hv) - 2 * centre + at(0, -hv)) / hv**2
    xuv = (at(hu, hv) - at(hu, -hv) - at(-hu, hv) + at(-hu, -hv)) / (4 * hu * hv)
    normal = np.asarray(view.normal_at(u_val, v_val), dtype=float)
    size = float(np.linalg.norm(normal))
    first = np.array([[xu @ xu, xu @ xv], [xu @ xv, xv @ xv]])
    if size < 1e-12 or abs(np.linalg.det(first)) < 1e-24:
        return None
    normal /= size
    second = np.array([[xuu @ normal, xuv @ normal], [xuv @ normal, xvv @ normal]])
    curvatures = np.linalg.eigvals(np.linalg.solve(first, second)).real
    return float(min(curvatures)), float(max(curvatures))
