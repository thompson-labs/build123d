"""
build123d topology

name: _surface_fit.py
by:   Gumyr
date: December 10, 2026

desc:

    B-spline surfaces through a grid of points.

    The surface is interpolated: global interpolation along one direction of
    the grid and then the other, each with the points' averaged chord-length
    parameters and knots averaged from them, so it passes through every
    point. The face is made over the whole patch.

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

from __future__ import annotations

import json
from collections.abc import Sequence

import numpy as np

from ._kernel import KernelError, sc


def _parameters(rows: np.ndarray) -> np.ndarray:
    """Chord-length parameters along the second axis of a grid of points,
    averaged over its rows, from 0 to 1"""
    steps = np.linalg.norm(np.diff(rows, axis=1), axis=2)
    totals = steps.sum(axis=1)
    usable = totals > 1e-12
    if not usable.any():
        raise ValueError("B-spline approximation failed: the points coincide")
    cumulative = np.cumsum(steps[usable] / totals[usable, None], axis=1)
    found = np.concatenate([[0.0], cumulative.mean(axis=0)])
    found[-1] = 1.0
    return found


def _knots(params: np.ndarray, degree: int) -> np.ndarray:
    """A clamped knot vector averaged from interpolation parameters"""
    count = len(params) - 1
    inner = [float(np.mean(params[j : j + degree])) for j in range(1, count - degree + 1)]
    return np.array([0.0] * (degree + 1) + inner + [1.0] * (degree + 1))


def _basis_matrix(params: np.ndarray, knots: np.ndarray, degree: int) -> np.ndarray:
    """The B-spline basis functions at each parameter, one row each"""
    # pylint: disable-next=import-outside-toplevel
    from .uv_write import _basis

    count = len(params) - 1
    return np.array([_basis(knots, degree, count, float(t)) for t in params])


def interpolated_surface(
    points: Sequence[Sequence[Sequence[float]]], min_degree: int, max_degree: int
) -> sc.Body:
    """The B-spline surface through a grid of points, its first index along
    u and its second along v, over its whole domain: a one-face sheet

    Each direction has the highest degree from ``min_degree`` to
    ``max_degree`` that its number of points allows.

    Raises:
        ValueError: the grid is too small, ragged, or its points coincide
    """
    grid = np.asarray(points, dtype=float)
    if grid.ndim != 3 or grid.shape[2] != 3 or min(grid.shape[:2]) < 2:
        raise ValueError(
            "B-spline approximation failed: need a grid of at least 2 by 2 points"
        )
    rows = grid
    u_params = _parameters(np.transpose(rows, (1, 0, 2)))
    v_params = _parameters(rows)
    u_count, v_count = rows.shape[:2]
    u_degree = max(1, min(max_degree, u_count - 1))
    v_degree = max(1, min(max_degree, v_count - 1))
    if u_degree < min_degree or v_degree < min_degree:
        raise ValueError(
            "B-spline approximation failed: too few points for the minimum degree"
        )
    u_knots, v_knots = _knots(u_params, u_degree), _knots(v_params, v_degree)
    u_basis = _basis_matrix(u_params, u_knots, u_degree)
    v_basis = _basis_matrix(v_params, v_knots, v_degree)
    # along u for each v, then along v for each row of those
    across = np.stack(
        [np.linalg.solve(u_basis, rows[:, j]) for j in range(v_count)], axis=1
    )
    poles = np.stack(
        [np.linalg.solve(v_basis, across[i]) for i in range(u_count)], axis=0
    )

    return spline_face(poles, u_knots, v_knots)


def spline_face(
    poles: np.ndarray | Sequence[Sequence[Sequence[float]]],
    u_knots: Sequence[float],
    v_knots: Sequence[float],
) -> sc.Body:
    """A one-face sheet over the whole of a B-spline surface, its poles
    indexed by u then v, and its knots clamped

    Raises:
        ValueError: the kernel cannot make the face
    """
    poles = np.asarray(poles, dtype=float)
    # over [0, 1] each way, which moves no point of the surface
    u_knots = np.asarray(u_knots, dtype=float)
    v_knots = np.asarray(v_knots, dtype=float)
    u_knots = (u_knots - u_knots[0]) / (u_knots[-1] - u_knots[0])
    v_knots = (v_knots - v_knots[0]) / (v_knots[-1] - v_knots[0])

    def curve(control: np.ndarray, knots: np.ndarray) -> sc.Curve:
        return sc.Curve.bspline(
            [tuple(float(c) for c in p) for p in control], [float(k) for k in knots]
        )

    # a ruled surface between the patch's first and last curves along u has
    # the patch's topology; its surface and side edges are then put in the
    # record as the patch's own
    try:
        template = sc.ruled_surface(
            curve(poles[:, 0], u_knots), curve(poles[:, -1], u_knots)
        )
    except KernelError as err:
        raise ValueError(f"B-spline approximation failed: {err}") from err
    record = json.loads(template.to_record_json())
    face = record["faces"][0]
    face["surface"] = {
        "kind": "spline",
        "u_knots": [float(k) for k in u_knots],
        "v_knots": [float(k) for k in v_knots],
        "points": [[[float(c) for c in p] for p in row] for row in poles],
    }
    for use in face["loops"][0]["edges"]:
        edge = record["edges"][use["edge"]]
        ends = use["pcurve"].get("points") or []
        if len(ends) != 2 or abs(ends[0][0] - ends[1][0]) > 1e-12:
            continue  # not a side at constant u
        side = poles[0] if ends[0][0] < 0.5 else poles[-1]
        edge["curve"] = json.loads(curve(side, v_knots).to_record_json())["curve"]
        edge["interval"] = [0.0, 1.0]
    try:
        return sc.Body.from_record_json(json.dumps(record))
    except KernelError as err:
        raise ValueError(f"B-spline approximation failed: {err}") from err
