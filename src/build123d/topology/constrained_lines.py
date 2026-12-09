"""
build123d topology

name: constrained_lines.py
by:   Gumyr
date: September 07, 2025

desc:

This module generates lines and arcs that are constrained against other objects.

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

from collections.abc import Callable, Sequence
from math import atan2, cos, pi, sin
from typing import TYPE_CHECKING, Any

import numpy as np

from build123d.build_enums import Sagitta, Tangency
from build123d.geometry import Axis, TOLERANCE, Vector, VectorLike
from . import _kernel as kernel
from ._kernel import gap
from .shape_core import ShapeList
from .zero_d import Vertex

if TYPE_CHECKING:
    from build123d.topology.one_d import Edge  # pragma: no cover

# How finely a solution is searched for along its driving object, and the
# largest error of a solution polished by bisection, relative to the size of
# the problem
_SAMPLES = 4096
_ACCEPT = 1e-9

Target = Any  # tuple[Edge | Axis, Tangency] | Edge | Axis | Vector


# ---------------------------
# Tangency targets
# ---------------------------
class _Target:
    """A line, circle or point on Plane.XY a solution must touch, with the
    edge, if any, its point of tangency must lie on"""

    def __init__(self, obj: Edge | Axis | Vector, qualifier: Tangency):
        self.qualifier = qualifier
        self.edge = None
        self.kind: str
        if isinstance(obj, Axis):
            if abs(abs(obj.direction.Z) - 1) < TOLERANCE:
                raise ValueError("Axis can't be perpendicular to Plane.XY")
            self.kind = "line"
            self.origin = np.array([obj.position.X, obj.position.Y])
            direction = np.array([obj.direction.X, obj.direction.Y])
            self.direction = direction / np.linalg.norm(direction)
            self.length = None
            return
        if isinstance(obj, Vector):
            self.kind = "point"
            self.origin = np.array([obj.X, obj.Y])
            return
        if obj is None or obj.is_empty:
            raise TypeError("Can't create a qualified curve from empty edge")
        # pylint: disable=import-outside-toplevel
        from build123d.build_enums import GeomType

        self.edge = obj
        if obj.geom_type == GeomType.LINE:
            self.kind = "line"
            start, end = obj @ 0, obj @ 1
            self.origin = np.array([start.X, start.Y])
            direction = np.array([end.X - start.X, end.Y - start.Y])
            self.length = float(np.linalg.norm(direction))
            self.direction = direction / self.length
        elif obj.geom_type == GeomType.CIRCLE:
            self.kind = "circle"
            center = obj.arc_center
            self.origin = np.array([center.X, center.Y])
            self.radius = obj.radius
        else:
            raise gap(
                "tangent-constructions",
                f"a tangency to a {obj.geom_type.name.lower()} edge",
            )

    @property
    def normal(self) -> np.ndarray:
        """The left normal of a line"""
        return np.array([-self.direction[1], self.direction[0]])

    def branches(self) -> list[str]:
        """The ways a circle can touch this target, as its qualifier allows

        A line's interior is to its left, so a circle ENCLOSED by a line is on
        its left and one OUTSIDE it on its right.
        """
        q = self.qualifier
        if self.kind == "point":
            return ["point"]
        if self.kind == "line":
            return {
                Tangency.ENCLOSED: ["left"],
                Tangency.OUTSIDE: ["right"],
                Tangency.ENCLOSING: [],  # a circle can't enclose a line
            }.get(q, ["left", "right"])
        return {
            Tangency.OUTSIDE: ["outside"],
            Tangency.ENCLOSED: ["enclosed"],
            Tangency.ENCLOSING: ["enclosing"],
        }.get(q, ["outside", "enclosed", "enclosing"])

    def radius_to(self, centers: np.ndarray, branch: str) -> np.ndarray:
        """The radius of a circle about each of ``centers`` that touches this
        target in the way ``branch`` names (not positive where it can't)"""
        offset = centers - self.origin
        if branch == "point":
            return np.linalg.norm(offset, axis=-1)
        if branch in ("left", "right"):
            side = offset @ self.normal
            return side if branch == "left" else -side
        distance = np.linalg.norm(offset, axis=-1)
        if branch == "outside":
            return distance - self.radius
        if branch == "enclosed":
            return self.radius - distance
        return distance + self.radius  # enclosing

    def foot(self, center: np.ndarray, branch: str) -> np.ndarray:
        """Where a circle about ``center`` touches this target"""
        if branch == "point":
            return self.origin
        if branch in ("left", "right"):
            return center - ((center - self.origin) @ self.normal) * self.normal
        offset = center - self.origin
        distance = np.linalg.norm(offset)
        if distance < TOLERANCE:
            return self.origin + self.radius * np.array([1.0, 0.0])
        towards = offset / distance
        if branch == "enclosing":
            return self.origin - self.radius * towards
        return self.origin + self.radius * towards

    def holds(self, point: np.ndarray) -> bool:
        """Is a point of tangency on the edge, not only on its line or circle"""
        if self.edge is None:
            return True
        return self.edge.distance_to(Vector(point[0], point[1])) <= TOLERANCE

    def driven(self, t: np.ndarray, branch: str) -> tuple[np.ndarray, np.ndarray]:
        """Points of tangency along this target, by parameter ``t`` in
        (-pi/2, pi/2), and the direction from each to the centre of a circle
        touching it there"""
        if branch == "point":
            angle = 2 * t
            ones = np.ones_like(t)
            return (
                np.column_stack([self.origin[0] * ones, self.origin[1] * ones]),
                np.column_stack([np.cos(angle), np.sin(angle)]),
            )
        if branch in ("left", "right"):
            middle = (self.length or 0.0) / 2
            reach = max(self.length or 0.0, 1.0)
            along = middle + reach * np.tan(t)
            feet = self.origin + np.outer(along, self.direction)
            towards = self.normal if branch == "left" else -self.normal
            return feet, np.tile(towards, (len(t), 1))
        angle = 2 * t
        radial = np.column_stack([np.cos(angle), np.sin(angle)])
        feet = self.origin + self.radius * radial
        return feet, (radial if branch == "outside" else -radial)

    def radius_through(
        self, feet: np.ndarray, towards: np.ndarray, branch: str
    ) -> np.ndarray:
        """The radius of the circle that touches another target at ``feet``,
        its centre in direction ``towards`` from there, and touches this
        target the way ``branch`` names"""
        offset = feet - self.origin
        dot = np.einsum("ij,ij->i", towards, offset)
        square = np.einsum("ij,ij->i", offset, offset)
        with np.errstate(divide="ignore", invalid="ignore"):
            if branch == "point":
                return square / (-2 * dot)
            if branch in ("left", "right"):
                sign = 1.0 if branch == "left" else -1.0
                return sign * (offset @ self.normal) / (1 - sign * (towards @ self.normal))
            if branch == "outside":
                return (square - self.radius**2) / (2 * (self.radius - dot))
            return (self.radius**2 - square) / (2 * (dot + self.radius))


def _targets(tangencies: Sequence[Target]) -> list[_Target]:
    """The targets of the tangency arguments, each with its qualifier"""
    found = []
    for t in tangencies:
        obj, qualifier = t if isinstance(t, tuple) else (t, Tangency.UNQUALIFIED)
        found.append(_Target(obj, qualifier))
    return found


def _scale(targets: Sequence[_Target], extra: float = 0.0) -> float:
    """The size of a problem, to make its tolerances relative"""
    size = max([extra] + [float(np.linalg.norm(t.origin)) for t in targets])
    for t in targets:
        size = max(size, getattr(t, "radius", 0.0), t.__dict__.get("length") or 0.0)
    return max(size, 1.0)


# ---------------------------
# Root finding
# ---------------------------
def _roots(
    function: Callable[[np.ndarray], np.ndarray], low: float, high: float, scale: float
) -> list[float]:
    """The parameters in (low, high) where ``function`` (vectorised, NaN where
    undefined) is zero: sign changes polished by bisection and touching zeros
    found by minimising its size"""
    t = np.linspace(low, high, _SAMPLES + 1)[1:-1]
    values = function(t)
    found: list[float] = []

    def value(x: float) -> float:
        return float(function(np.array([x]))[0])

    finite = np.isfinite(values)
    if np.count_nonzero(np.abs(values[finite]) <= _ACCEPT * scale) > 16:
        return []  # zero all along: a family of solutions, not single ones
    pairs = finite[:-1] & finite[1:]
    for i in np.nonzero(pairs & (values[:-1] == 0))[0]:
        found.append(float(t[i]))
    for i in np.nonzero(pairs & (values[:-1] * values[1:] < 0))[0]:
        lo, hi, f_lo = float(t[i]), float(t[i + 1]), values[i]
        for _ in range(80):
            mid = (lo + hi) / 2
            f_mid = value(mid)
            if not np.isfinite(f_mid):
                break
            if f_mid * f_lo <= 0:
                hi = mid
            else:
                lo, f_lo = mid, f_mid
        root = (lo + hi) / 2
        if abs(value(root)) <= _ACCEPT * scale * 1e3:
            found.append(root)
    # zeros the function only touches
    size = np.abs(values)
    middle = size[1:-1]
    candidates = (
        finite[:-2]
        & finite[1:-1]
        & finite[2:]
        & (middle <= size[:-2])
        & (middle <= size[2:])
        & (middle < 1e-2 * scale)
        & (values[:-2] * values[2:] >= 0)  # not a crossing, found above
    )
    for i in np.nonzero(candidates)[0] + 1:
        lo, hi = float(t[i - 1]), float(t[i + 1])
        golden = (5**0.5 - 1) / 2
        for _ in range(100):
            x1, x2 = hi - golden * (hi - lo), lo + golden * (hi - lo)
            if abs(value(x1)) < abs(value(x2)):
                hi = x2
            else:
                lo = x1
        root = (lo + hi) / 2
        if abs(value(root)) <= _ACCEPT * scale:
            found.append(root)
    return found


def _same_circle(
    circles: list[tuple[np.ndarray, float, list[np.ndarray]]],
    center: np.ndarray,
    radius: float,
    scale: float,
) -> bool:
    return any(
        np.linalg.norm(c - center) <= 1e-7 * scale and abs(r - radius) <= 1e-7 * scale
        for c, r, _ in circles
    )


def _circle_value(center: np.ndarray, radius: float) -> Any:
    """A whole circle on Plane.XY, starting on its +X side"""
    return kernel.Curve.circle(
        (float(center[0]), float(center[1]), 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), radius
    )


def _two_arcs(
    center: np.ndarray, start: np.ndarray, end: np.ndarray
) -> list[Any]:
    """Both arcs of a circle from ``start`` to ``end``: anticlockwise, then
    clockwise; none where the points coincide"""
    radius = float(np.linalg.norm(start - center))
    if np.linalg.norm(end - start) <= TOLERANCE or radius <= TOLERANCE:
        return []
    c3 = (float(center[0]), float(center[1]), 0.0)
    s3 = (float(start[0]), float(start[1]), 0.0)
    e3 = (float(end[0]), float(end[1]), 0.0)
    return [
        kernel.Curve.arc_about(c3, (0.0, 0.0, 1.0), s3, e3),
        kernel.Curve.arc_about(c3, (0.0, 0.0, -1.0), s3, e3),
    ]


def _arcs(
    circles: list[tuple[np.ndarray, float, list[np.ndarray]]],
    sagitta: Sagitta,
    arc_ends: tuple[int, int],
    edge_factory: Callable[[Any], Edge],
) -> ShapeList[Edge]:
    """The arcs of each solution circle between two of its points of tangency"""
    solutions = []
    for center, _radius, feet in circles:
        arcs = _two_arcs(center, feet[arc_ends[0]], feet[arc_ends[1]])
        if not arcs:
            continue
        if sagitta == Sagitta.BOTH:
            solutions.extend(arcs)
        else:
            solutions.append(sorted(arcs, key=lambda a: a.length())[sagitta.value])
    return ShapeList([edge_factory(a) for a in solutions])


# ---------------------------
# Circles
# ---------------------------
def _make_2tan_rad_arcs(
    *tangencies: Target,  # 2
    radius: float,
    sagitta: Sagitta = Sagitta.SHORT,
    arc_ends: tuple[int, int] = (0, 1),
    edge_factory: Callable[[Any], Edge],
) -> ShapeList[Edge]:
    """
    Create all planar circular arcs of a given radius that are tangent to curve
    inputs or pass through point inputs on the XY plane.

    Args:
        tangencies (tuple[Edge, Tangency] | Edge | Axis | Vector): the two
            lines, circles or points the arcs touch
        radius (float): Circle radius for all candidate solutions.
        sagitta (Sagitta): the shorter, the longer or both arcs of each circle
        arc_ends (tuple[int, int]): indices into ``tangencies`` of the tangency
            each arc starts on and the one it ends on. Defaults to (0, 1).

    Raises:
        RuntimeError: no valid circle solutions found

    Returns:
        ShapeList[Edge]: the arcs between the two tangency points of every
            solution circle
    """
    first, second = _targets(tangencies)
    scale = _scale([first, second], radius)
    circles: list[tuple[np.ndarray, float, list[np.ndarray]]] = []
    carried = 0
    for b1 in first.branches():
        for b2 in second.branches():

            def miss(t: np.ndarray, b1=b1, b2=b2) -> np.ndarray:
                feet, towards = first.driven(t, b1)
                centers = feet + radius * towards
                own = first.radius_to(centers, b1)
                return np.where(
                    np.abs(own - radius) <= 1e-6 * max(radius, 1.0),
                    second.radius_to(centers, b2) - radius,
                    np.nan,
                )

            for t in _roots(miss, -pi / 2, pi / 2, scale):
                feet, towards = first.driven(np.array([t]), b1)
                center = feet[0] + radius * towards[0]
                carried += 1
                touches = [feet[0], second.foot(center, b2)]
                if not all(g.holds(f) for g, f in zip((first, second), touches)):
                    continue
                if not _same_circle(circles, center, radius, scale):
                    circles.append((center, radius, touches))
    if carried == 0:
        raise RuntimeError("Unable to find a tangent arc")
    return _arcs(circles, sagitta, arc_ends, edge_factory)


def _centers_along(
    center_on: Edge | Axis,
) -> tuple[Callable[[np.ndarray], np.ndarray], float, float]:
    """Points along the curve a centre must lie on, by a parameter, and the
    parameter's range"""
    if isinstance(center_on, Axis):
        origin = np.array([center_on.position.X, center_on.position.Y])
        direction = np.array([center_on.direction.X, center_on.direction.Y])

        def on_axis(t: np.ndarray) -> np.ndarray:
            return origin + np.outer(np.tan(t), direction)

        return on_axis, -pi / 2, pi / 2
    if getattr(center_on, "_dim", None) != 1 or isinstance(center_on.wrapped, kernel.WIRES):
        raise TypeError("center_on must be an Edge (line/circle/curve) or an Axis")
    if center_on.is_empty:
        raise TypeError("center_on must be an Edge (line/circle/curve) or an Axis")
    curve = center_on.wrapped
    curve = curve if isinstance(curve, kernel.Curve) else curve.to_curve()
    low, high = curve.interval
    span = high - low

    def on_curve(t: np.ndarray) -> np.ndarray:
        return np.array([curve.point_at(float(x))[:2] for x in t]).reshape(-1, 2)

    return on_curve, low - span * 1e-9, high + span * 1e-9


def _make_2tan_on_arcs(
    *tangencies: Target,  # 2
    center_on: Edge | Axis,
    sagitta: Sagitta = Sagitta.SHORT,
    arc_ends: tuple[int, int] = (0, 1),
    edge_factory: Callable[[Any], Edge],
) -> ShapeList[Edge]:
    """
    Create planar circular arcs tangent to two inputs (lines, circles or
    points) whose centres lie on ``center_on``.

    Raises:
        RuntimeError: no valid circle solutions found

    Returns:
        ShapeList[Edge]: the arcs between the two tangency points of every
            solution circle
    """
    first, second = _targets(tangencies)
    along, low, high = _centers_along(center_on)
    scale = _scale([first, second])
    circles: list[tuple[np.ndarray, float, list[np.ndarray]]] = []
    carried = 0
    for b1 in first.branches():
        for b2 in second.branches():

            def miss(t: np.ndarray, b1=b1, b2=b2) -> np.ndarray:
                centers = along(t)
                r1 = first.radius_to(centers, b1)
                r2 = second.radius_to(centers, b2)
                return np.where((r1 > TOLERANCE) & (r2 > TOLERANCE), r1 - r2, np.nan)

            for t in _roots(miss, low, high, scale):
                center = along(np.array([t]))[0]
                radius = float(first.radius_to(center[None, :], b1)[0])
                carried += 1
                touches = [first.foot(center, b1), second.foot(center, b2)]
                if not all(g.holds(f) for g, f in zip((first, second), touches)):
                    continue
                if not _same_circle(circles, center, radius, scale):
                    circles.append((center, radius, touches))
    if carried == 0:
        raise RuntimeError("Unable to find a tangent arc with center_on constraint")
    return _arcs(circles, sagitta, arc_ends, edge_factory)


def _make_3tan_arcs(
    *tangencies: Target,  # 3
    sagitta: Sagitta = Sagitta.SHORT,
    arc_ends: tuple[int, int] = (0, 1),
    edge_factory: Callable[[Any], Edge],
) -> ShapeList[Edge]:
    """
    Create planar circular arcs tangent to three inputs (lines, circles or
    points).

    Raises:
        RuntimeError: no valid circle solutions found

    Returns:
        ShapeList[Edge]: the arcs between two of the tangency points of every
            solution circle
    """
    targets = _targets(tangencies)
    first, second, third = targets
    scale = _scale(targets)
    circles: list[tuple[np.ndarray, float, list[np.ndarray]]] = []
    carried = 0
    for b1 in first.branches():
        for b2 in second.branches():
            for b3 in third.branches():

                def solve(t: np.ndarray, b1=b1, b2=b2) -> tuple[np.ndarray, np.ndarray]:
                    """The circles touching the first two targets at t"""
                    feet, towards = first.driven(t, b1)
                    radius = second.radius_through(feet, towards, b2)
                    centers = feet + radius[:, None] * towards
                    slack = 1e-6 * np.maximum(radius, 1.0)
                    good = (
                        np.isfinite(radius)
                        & (radius > TOLERANCE)
                        & (np.abs(second.radius_to(centers, b2) - radius) <= slack)
                        & (np.abs(first.radius_to(centers, b1) - radius) <= slack)
                    )
                    return np.where(good, radius, np.nan), centers

                def miss(t: np.ndarray, b3=b3, solve=solve) -> np.ndarray:
                    radius, centers = solve(t)
                    return third.radius_to(centers, b3) - radius

                for t in _roots(miss, -pi / 2, pi / 2, scale):
                    radius_a, centers = solve(np.array([t]))
                    radius, center = float(radius_a[0]), centers[0]
                    if not np.isfinite(radius):
                        continue
                    carried += 1
                    touches = [
                        target.foot(center, branch)
                        for target, branch in zip(targets, (b1, b2, b3))
                    ]
                    if not all(g.holds(f) for g, f in zip(targets, touches)):
                        continue
                    if not _same_circle(circles, center, radius, scale):
                        circles.append((center, radius, touches))
    if carried == 0:
        raise RuntimeError("Unable to find a circle tangent to all three objects")
    return _arcs(circles, sagitta, arc_ends, edge_factory)


def _make_tan_cen_arcs(
    tangency: Target,
    *,
    center: VectorLike | Vertex,
    edge_factory: Callable[[Any], Edge],
) -> ShapeList[Edge]:
    """
    Create the full circles about ``center`` tangent to a line or circle, or
    through a point.

    Returns:
        ShapeList[Edge]: the circles
    """
    if isinstance(center, Vertex):
        loc_xyz = center.position if center.position is not None else Vector(0, 0)
        middle = Vector(center) + loc_xyz
    else:
        middle = Vector(center)
    at = np.array([middle.X, middle.Y])
    (target,) = _targets([tangency])
    solutions = []
    for branch in target.branches():
        radius = float(target.radius_to(at[None, :], branch)[0])
        if radius <= TOLERANCE:
            continue
        if not target.holds(target.foot(at, branch)):
            continue
        if any(abs(radius - r) <= TOLERANCE for r in solutions):
            continue
        solutions.append(radius)
    return ShapeList([edge_factory(_circle_value(at, r)) for r in solutions])


def _make_tan_on_rad_arcs(
    tangency: Target,
    *,
    center_on: Edge | Axis,
    radius: float,
    edge_factory: Callable[[Any], Edge],
) -> ShapeList[Edge]:
    """
    Create the full circles of ``radius`` tangent to a line or circle, or
    through a point, whose centres lie on ``center_on``.

    Raises:
        RuntimeError: no solution circles found

    Returns:
        ShapeList[Edge]: the circles
    """
    (target,) = _targets([tangency])
    on_obj = center_on[0] if isinstance(center_on, tuple) else center_on
    along, low, high = _centers_along(on_obj)
    scale = _scale([target], radius)
    circles: list[tuple[np.ndarray, float, list[np.ndarray]]] = []
    for branch in target.branches():

        def miss(t: np.ndarray, branch=branch) -> np.ndarray:
            return target.radius_to(along(t), branch) - radius

        for t in _roots(miss, low, high, scale):
            center = along(np.array([t]))[0]
            if not target.holds(target.foot(center, branch)):
                continue
            if not _same_circle(circles, center, radius, scale):
                circles.append((center, radius, []))
    if not circles:
        raise RuntimeError("Unable to find circle(s) for TanOnRad constraints")
    return ShapeList([edge_factory(_circle_value(c, r)) for c, r, _ in circles])


# ---------------------------
# Lines
# ---------------------------
def _line_value(start: np.ndarray, end: np.ndarray) -> Any:
    """A line on Plane.XY between two points"""
    if np.linalg.norm(end - start) <= TOLERANCE:
        raise RuntimeError("Failed to build edge from line contacts")
    return kernel.Curve.line(
        (float(start[0]), float(start[1]), 0.0), (float(end[0]), float(end[1]), 0.0)
    )


def _edge_from_line(p1: VectorLike, p2: VectorLike) -> Any:
    """A finite line between two points of Plane.XY"""
    a, b = Vector(p1), Vector(p2)
    return _line_value(np.array([a.X, a.Y]), np.array([b.X, b.Y]))


def _line_side_ok(target: _Target, start: np.ndarray, end: np.ndarray) -> bool:
    """Is a circle on the side of a line running from start to end that its
    qualifier asks for: ENCLOSING puts it to the left, the line's interior,
    OUTSIDE to the right"""
    direction = end - start
    offset = target.origin - start
    left = direction[0] * offset[1] - direction[1] * offset[0] > 0
    if target.qualifier == Tangency.ENCLOSING:
        return left
    if target.qualifier == Tangency.OUTSIDE:
        return not left
    return True


def _make_2tan_lines(
    tangency1: Target,
    tangency2: Target,
    *,
    edge_factory: Callable[[Any], Edge],
) -> ShapeList[Edge]:
    """
    Construct the lines tangent to a circle and to another circle or through
    a point, each from its point of tangency on the first to that on the
    second (or the point).

    Raises:
        RuntimeError: no tangent lines

    Returns:
        ShapeList[Edge]: the tangent lines
    """
    first, second = _targets([tangency1, tangency2])
    if first.kind == "point":
        first, second = second, first
    if first.kind != "circle" or second.kind == "line":
        raise RuntimeError("Unable to find common tangent line(s)")
    o1, r1 = first.origin, first.radius
    o2 = second.origin
    r2 = second.radius if second.kind == "circle" else 0.0
    between = o2 - o1
    distance = float(np.linalg.norm(between))
    found: list[tuple[np.ndarray, np.ndarray]] = []
    if distance <= TOLERANCE:
        if abs(r1 - r2) <= TOLERANCE:
            return ShapeList()  # the same circle: no line between two points
        raise RuntimeError("Unable to find common tangent line(s)")
    along = between / distance
    across = np.array([-along[1], along[0]])
    for s2 in (1.0, -1.0) if r2 > 0 else (1.0,):
        # a line nu.x + k = 0 with each centre at its signed distance
        a = (s2 * r2 - r1) / distance
        if abs(a) > 1 + 1e-12:
            continue
        b = np.sqrt(max(0.0, 1 - a * a))
        for sign in (1.0, -1.0) if b > 1e-12 else (1.0,):
            nu = -a * along + sign * b * across
            nu = -nu  # so that the signed distance of o1 is r1
            foot1 = o1 - r1 * nu
            foot2 = o2 - s2 * r2 * nu
            if any(
                np.linalg.norm(foot1 - f1) <= TOLERANCE
                and np.linalg.norm(foot2 - f2) <= TOLERANCE
                for f1, f2 in found
            ):
                continue
            found.append((foot1, foot2))
    if not found:
        raise RuntimeError("Unable to find common tangent line(s)")
    lines = []
    for foot1, foot2 in found:
        if np.linalg.norm(foot2 - foot1) < TOLERANCE:
            continue
        if not (first.holds(foot1) and _line_side_ok(first, foot1, foot2)):
            continue
        if second.kind == "circle" and not (
            second.holds(foot2) and _line_side_ok(second, foot1, foot2)
        ):
            continue
        lines.append(_line_value(foot1, foot2))
    return ShapeList([edge_factory(line) for line in lines])


def _make_tan_oriented_lines(
    tangency: Target,
    reference: Axis,
    angle: float,  # radians; absolute angle offset from `reference`
    *,
    edge_factory: Callable[[Any], Edge],
) -> ShapeList[Edge]:
    """
    Construct the lines tangent to a circle at ``angle`` to ``reference``,
    each from its point of tangency to where it meets the reference.

    Raises:
        ValueError: the reference is perpendicular to Plane.XY

    Returns:
        ShapeList[Edge]: the tangent lines
    """
    if abs(abs(reference.direction.Z) - 1) < TOLERANCE:
        raise ValueError("reference Axis can't be perpendicular to Plane.XY")
    (target,) = _targets([tangency])
    if target.kind != "circle":
        raise RuntimeError("Unable to find a tangent line")
    theta = atan2(reference.direction.Y, reference.direction.X) + angle
    direction = np.array([cos(theta), sin(theta)])
    ref_origin = np.array([reference.position.X, reference.position.Y])
    ref_direction = np.array([reference.direction.X, reference.direction.Y])
    ref_direction /= np.linalg.norm(ref_direction)
    left = np.array([-direction[1], direction[0]])
    out = []
    for side in (1.0, -1.0):
        foot = target.origin + side * target.radius * left
        if not target.holds(foot):
            continue
        # where the line through the foot meets the reference
        cross = direction[0] * ref_direction[1] - direction[1] * ref_direction[0]
        if abs(cross) < 1e-12:
            continue
        offset = ref_origin - foot
        along = (offset[0] * ref_direction[1] - offset[1] * ref_direction[0]) / cross
        meet = foot + along * direction
        if np.linalg.norm(meet - foot) < TOLERANCE:
            continue
        if not _line_side_ok(target, foot, foot + direction):
            continue
        out.append(_line_value(foot, meet))
    return ShapeList([edge_factory(line) for line in out])
