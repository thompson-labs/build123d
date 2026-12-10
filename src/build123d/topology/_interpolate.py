"""
Spline interpolation through points

name: _interpolate.py

desc:
    The B-spline ``Edge.make_spline`` makes: the curve through a list of
    points, optionally with tangents, at given or chord-length parameters,
    open or periodic. It follows OpenCASCADE's ``GeomAPI_Interpolate`` rule
    for rule, so that a spline has the same poles, knots and parameter
    range as upstream:

    - parameters are the running sum of the distances between the points
      (for a periodic curve, closing back to the first) unless given;
    - two points make a line of degree 1 and three a single quadratic span;
      anything else, or any tangent, a cubic with a knot at each parameter;
    - the tangents at the ends, when not given, are the derivatives there of
      the polynomial through the first (or last) four points, three when
      there are only three; a periodic curve takes the one at its start;
    - a tangent at an inner point doubles the knot there;
    - with ``scale``, each given tangent is scaled so that the sum of the
      absolute values of its coordinates is that of the derivative, at its
      point, of the quadratic through three of the points: the first three
      for the first tangents, moving on by one point for each tangent given
      after the first point, and never past the last three;
    - a periodic curve is C1 where it closes and C2 elsewhere (C1 at a
      point with a tangent).

    The poles are found by solving the collocation system in numpy. A
    periodic curve is made as the open curve with the same knots that
    closes on itself with the same tangent, which is the same curve.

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

import bisect
from collections.abc import Sequence

import numpy as np


class InterpolationError(ValueError):
    """The points, parameters or tangents cannot be interpolated"""


def _basis(knots: Sequence[float], degree: int, u: float, order: int):
    """The index of the first non-zero basis function at ``u`` and the
    values (``order`` 0) or first derivatives (``order`` 1) of the
    ``degree + 1`` non-zero ones"""
    count = len(knots) - degree - 1
    span = bisect.bisect_right(knots, u) - 1
    span = min(max(span, degree), count - 1)
    # Cox-de Boor, keeping the table of the degree below for the derivative
    values = [1.0]
    lower: list[float] = values
    for p in range(1, degree + 1):
        lower = values
        values = [0.0] * (p + 1)
        for j, value in enumerate(lower):
            i = span - p + 1 + j  # index of the basis function of degree p - 1
            left, right = knots[i], knots[i + p]
            share = 0.0 if right == left else value / (right - left)
            values[j] += share * (right - u)
            values[j + 1] += share * (u - left)
    if order == 0:
        return span - degree, np.array(values)
    derivatives = [0.0] * (degree + 1)
    for j, value in enumerate(lower):
        i = span - degree + 1 + j
        width = knots[i + degree] - knots[i]
        if width:
            derivatives[j] -= degree * value / width
            derivatives[j + 1] += degree * value / width
    return span - degree, np.array(derivatives)


def _lagrange_derivative(u: float, params: np.ndarray, points: np.ndarray) -> np.ndarray:
    """The derivative at ``u`` of the polynomial through the points at the
    parameters"""
    result = np.zeros(points.shape[1])
    for i, point in enumerate(points):
        others = [params[j] for j in range(len(params)) if j != i]
        denominator = float(np.prod([params[i] - other for other in others]))
        numerator = sum(
            float(np.prod([u - o for k, o in enumerate(others) if k != skip]))
            for skip in range(len(others))
        )
        result += point * numerator / denominator
    return result


def _solve(degree: int, knots: list[float], rows: list[tuple[float, int, np.ndarray]]):
    """The poles of the spline on ``knots`` meeting each condition (parameter,
    derivative order, value)"""
    count = len(knots) - degree - 1
    matrix = np.zeros((len(rows), count))
    values = np.zeros((len(rows), 3))
    for row, (u, order, value) in enumerate(rows):
        first, basis = _basis(knots, degree, u, order)
        matrix[row, first : first + degree + 1] = basis
        values[row] = value
    try:
        poles = np.linalg.solve(matrix, values)
    except np.linalg.LinAlgError as exc:
        raise InterpolationError("the interpolation system is singular") from exc
    if not np.all(np.isfinite(poles)):
        raise InterpolationError("the interpolation system is singular")
    return poles


def interpolate(
    points: Sequence[Sequence[float]],
    tangents: Sequence[Sequence[float] | None] | None = None,
    periodic: bool = False,
    parameters: Sequence[float] | None = None,
    scale: bool = True,
    tolerance: float = 1e-6,
) -> tuple[list[tuple[float, float, float]], list[float]]:
    """The poles and flat knots of the spline through ``points``

    ``tangents`` is either one per point (``None`` where there is none) or
    the two end tangents; ``parameters`` one per point, plus one for the
    closing point of a periodic curve.
    """
    pts = np.array([[float(c) for c in p] for p in points], dtype=float)
    count = len(pts)
    if count < 2 or (periodic and count < 3):
        raise InterpolationError("too few points")
    if np.any(np.linalg.norm(np.diff(pts, axis=0), axis=1) <= tolerance) or (
        periodic and np.linalg.norm(pts[-1] - pts[0]) <= tolerance
    ):
        raise InterpolationError("two points in a row coincide")
    if parameters is None:
        loop = np.vstack([pts, pts[:1]]) if periodic else pts
        steps = np.linalg.norm(np.diff(loop, axis=0), axis=1)
        params = np.concatenate([[0.0], np.cumsum(steps)])
    else:
        params = np.array([float(p) for p in parameters], dtype=float)
        if len(params) != count + periodic:
            raise InterpolationError("one parameter is needed for each point")
        if np.any(np.diff(params) <= 0):
            raise InterpolationError("the parameters do not increase")

    given = np.zeros((count, 3))
    flags = [False] * count
    if tangents is not None:
        if len(tangents) == 2 and count != 2:
            pairs = [(0, tangents[0]), (count - 1, tangents[1])]
        elif len(tangents) == count:
            pairs = list(enumerate(tangents))
        else:
            raise InterpolationError("one tangent is needed for each point, or two")
        for index, tangent in pairs:
            if tangent is None:
                continue
            given[index] = [float(c) for c in tangent]
            flags[index] = True
            if np.linalg.norm(given[index]) <= tolerance:
                raise InterpolationError("a tangent is too short")
    requested = any(flags)
    if requested and scale:
        low = 1 if count == 2 else 2
        start = 0
        for index in range(count):
            if not flags[index]:
                continue
            window = slice(start, start + low + 1)
            reference = _lagrange_derivative(params[index], params[window], pts[window])
            given[index] *= np.abs(reference).sum() / np.abs(given[index]).sum()
            if index > 0 and start < count - 1 - low:
                start += 1

    if not periodic:
        if count == 2 and not requested:
            return [tuple(p) for p in pts], [params[0]] * 2 + [params[1]] * 2
        if count == 3 and not requested:
            knots = [params[0]] * 3 + [params[2]] * 3
            poles = _solve(2, knots, [(params[i], 0, pts[i]) for i in range(3)])
            return [tuple(p) for p in poles], knots
    if count < 3 and not all(flags):
        raise InterpolationError("an end tangent cannot be worked out from two points")
    if count >= 3:
        reach = 3 if count == 3 else 4
        if not flags[0]:
            given[0] = _lagrange_derivative(params[0], params[:reach], pts[:reach])
            flags[0] = True
        if not periodic and not flags[-1]:
            given[-1] = _lagrange_derivative(params[count - 1], params[count - reach : count], pts[-reach:])
            flags[-1] = True

    rows = [(params[i], 0, pts[i]) for i in range(count)]
    rows += [(params[i], 1, given[i]) for i in range(count) if flags[i]]
    inner = range(1, count - 1)
    if periodic:
        # closed on itself, with the start's tangent at the end too
        inner = range(1, count)
        rows += [(params[count], 0, pts[0]), (params[count], 1, given[0])]
    knots = [params[0]] * 4
    for i in inner:
        knots += [params[i]] * (2 if flags[i] else 1)
    knots += [params[-1]] * 4
    poles = _solve(3, knots, rows)
    return [tuple(p) for p in poles], [float(k) for k in knots]
