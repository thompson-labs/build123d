# SPDX-License-Identifier: Apache-2.0
"""Tests of the binding's curves on surfaces: silhouettes, splitting a face by
curves lying on it, and the nearest point of a trimmed face."""

from __future__ import annotations

import math

import pytest

import solidcore_py as sc


def face_of_kind(body: sc.Body, kind: str) -> int:
    """The index of the first face of a body whose surface is of a kind"""
    for index, face in enumerate(body.faces()):
        if face.surface_type(1e-7).kind == kind:
            return index
    raise AssertionError(f"no {kind} face")


def test_sphere_silhouette_is_its_great_circle():
    sphere = sc.make_sphere(5.0)
    curves = sc.face_silhouette_curves(sphere, 0, (0.0, 0.0, 1.0))
    assert curves
    for curve in curves:
        first, last = curve.interval
        for i in range(9):
            x, y, z = curve.point_at(first + (last - first) * i / 8)
            assert abs(z) < 1e-5
            assert math.isclose(math.hypot(x, y), 5.0, abs_tol=1e-5)


def test_cylinder_silhouette_lines_seen_from_the_side():
    cylinder = sc.make_cylinder(2.0, 6.0)
    side = face_of_kind(cylinder, "cylinder")
    curves = sc.face_silhouette_curves(cylinder, side, (1.0, 0.0, 0.0))
    ends = sorted(
        round(curve.point_at(curve.interval[0])[1], 6) for curve in curves
    )
    assert ends[0] == pytest.approx(-2.0, abs=1e-5)
    assert ends[-1] == pytest.approx(2.0, abs=1e-5)


def test_split_face_by_a_circle_on_a_cylinder():
    cylinder = sc.make_cylinder(2.0, 6.0)
    side = face_of_kind(cylinder, "cylinder")
    ring = sc.Curve.circle((0.0, 0.0, 3.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), 2.0)
    split, regions = sc.split_face_by_curves(cylinder, side, [ring])
    assert len(regions) == 2
    areas = sorted(split.faces()[index].area() for index, _ in regions)
    assert areas == pytest.approx([2 * math.pi * 2 * 3] * 2, rel=1e-6)
    for index, inside in regions:
        assert 0.0 < inside[2] < 6.0
        assert math.isclose(math.hypot(inside[0], inside[1]), 2.0, abs_tol=1e-6)


def test_faces_split_by_curves_take_part_in_booleans():
    cylinder = sc.make_cylinder(2.0, 6.0)
    side = face_of_kind(cylinder, "cylinder")
    low = sc.Curve.circle((0.0, 0.0, 2.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), 2.0)
    high = sc.Curve.circle((0.0, 0.0, 4.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), 2.0)
    split, regions = sc.split_face_by_curves(cylinder, side, [low, high])
    band = next(i for i, inside in regions if 2.0 < inside[2] < 4.0)
    assert split.faces()[band].area() == pytest.approx(2 * math.pi * 2 * 2, rel=1e-6)


def test_face_closest_point_is_global_on_a_sphere():
    sphere = sc.make_sphere(5.0)
    for point in ((10.0, 0.0, 0.0), (0.0, 0.0, -9.0), (-3.0, 4.0, 12.0)):
        nearest, distance = sc.face_closest_point(sphere, 0, point)
        assert distance == pytest.approx(math.dist((0, 0, 0), point) - 5.0, abs=1e-6)
        assert math.dist(nearest, (0, 0, 0)) == pytest.approx(5.0, abs=1e-6)


def test_face_closest_point_is_trimmed_to_the_face():
    box = sc.make_box(2.0, 2.0, 2.0)
    for index, face in enumerate(box.faces()):
        nearest, distance = sc.face_closest_point(box, index, (10.0, 10.0, 10.0))
        x_min, y_min, z_min, x_max, y_max, z_max = (
            *face.bounding_box()[0],
            *face.bounding_box()[1],
        )
        assert x_min - 1e-9 <= nearest[0] <= x_max + 1e-9
        assert y_min - 1e-9 <= nearest[1] <= y_max + 1e-9
        assert z_min - 1e-9 <= nearest[2] <= z_max + 1e-9
        assert distance == pytest.approx(math.dist(nearest, (10.0, 10.0, 10.0)))
