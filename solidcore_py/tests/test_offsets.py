# SPDX-License-Identifier: Apache-2.0
"""Offsets of bodies and faces."""

import math

import pytest

import solidcore_py as sc


def close(a, b, tol=1e-6):
    return abs(a - b) <= tol * max(1.0, abs(b))


def test_offset_solid_grows_and_shrinks():
    b = sc.make_box(2, 3, 4)
    grown = sc.offset_solid(b, 0.5)
    assert close(grown.volume(), 3 * 4 * 5)
    assert len(grown.faces()) == 6
    assert close(sc.offset_solid(b, -0.5).volume(), 1 * 2 * 3)
    assert close(b.volume(), 24)  # the input is left as it was


def test_offset_solid_rounded():
    b = sc.make_box(2, 3, 4)
    rounded = sc.offset_solid(b, 0.5, True)
    r = 0.5
    expected = 24 + r * 52 + math.pi * r * r / 4 * 36 + 4 / 3 * math.pi * r**3
    assert close(rounded.volume(), expected, 1e-5)


def test_offset_faces_moves_one_face():
    b = sc.make_box(2, 2, 2)
    top = max(b.faces(), key=lambda f: f.center()[2])
    assert close(sc.offset_faces(b, [top.index], 1.0).volume(), 12)


def test_thicken_a_sheet():
    b = sc.make_box(2, 2, 1)
    top = max(b.faces(), key=lambda f: f.center()[2])
    solid = sc.thicken(top.to_sheet(), 1.0)
    assert solid.kind == "solid"
    assert close(solid.volume(), 4)
    low, high = solid.bounding_box()
    assert close(low[2], 1) and close(high[2], 2)


def test_draft_side_faces():
    b = sc.make_box(10, 10, 10)
    sides = [f.index for f in b.faces() if abs(f.normal_at(*_mid(f))[2]) < 1e-9]
    drafted = sc.draft(b, sides, (0, 0, 0), (0, 0, 1), (0, 0, 1), math.radians(5))
    assert drafted.volume() < 1000
    with pytest.raises(sc.KernelError):
        bottom = min(b.faces(), key=lambda f: f.center()[2])
        sc.draft(b, [bottom.index], (0, 0, 0), (0, 0, 1), (0, 0, 1), 0.1)


def _mid(face):
    (u0, u1), (v0, v1) = face.uv_bounds()
    return (u0 + u1) / 2, (v0 + v1) / 2
