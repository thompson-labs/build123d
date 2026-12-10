# SPDX-License-Identifier: Apache-2.0
"""Where two faces meet: curves where they cross and points where they touch."""

from __future__ import annotations

import math

import solidcore_py as sc


def translation(x: float, y: float, z: float) -> list[list[float]]:
    return [[1, 0, 0, x], [0, 1, 0, y], [0, 0, 1, z], [0, 0, 0, 1]]


def near(p, q, tol=1e-9):
    return all(abs(a - b) <= tol for a, b in zip(p, q))


def meetings(first: sc.Body, second: sc.Body):
    """Every face pair's curves and points, by face index pair"""
    found = {}
    for i in range(len(first.faces())):
        for j in range(len(second.faces())):
            curves, points = sc.face_intersections(first, i, second, j)
            if curves or points:
                found[(i, j)] = (curves, points)
    return found


def test_plane_cuts_a_sphere_in_circles():
    sphere = sc.make_sphere(1.0)
    slab = sc.make_box(4, 4, 1, placement=translation(-2, -2, -0.5))
    found = meetings(slab, sphere)
    # the slab's top and bottom faces each cut the sphere in a circle of
    # radius sqrt(1 - 0.5**2)
    assert len(found) == 2
    circumference = 2 * math.pi * math.sqrt(0.75)
    for curves, points in found.values():
        assert not points
        assert math.isclose(sum(c.length() for c in curves), circumference, rel_tol=1e-6)
        for curve in curves:
            for end in (curve.start_point, curve.end_point):
                assert math.isclose(abs(end[2]), 0.5, abs_tol=1e-9)
                assert math.isclose(math.hypot(end[0], end[1]), math.sqrt(0.75), rel_tol=1e-9)


def test_touching_faces_give_a_point():
    sphere = sc.make_sphere(1.0)
    lid = sc.make_box(2, 2, 1, placement=translation(-1, -1, 1))
    found = meetings(lid, sphere)
    assert len(found) == 1
    ((curves, points),) = found.values()
    assert not curves
    assert len(points) == 1 and near(tuple(points[0]), (0, 0, 1))


def test_apart_faces_meet_nowhere():
    sphere = sc.make_sphere(1.0)
    far = sc.make_box(1, 1, 1, placement=translation(5, 5, 5))
    assert not meetings(far, sphere)


def test_faces_of_one_body():
    box = sc.make_box(1, 1, 1)
    # two faces of one box meet along their common edge
    lengths = []
    for j in range(1, len(box.faces())):
        curves, _points = sc.face_intersections(box, 0, box, j)
        lengths.extend(c.length() for c in curves)
    assert lengths and all(math.isclose(length, 1.0, rel_tol=1e-9) for length in lengths)
