# SPDX-License-Identifier: Apache-2.0
"""Tests of Body.kernel_id: a hashable name for the kernel body a body places."""

from __future__ import annotations

import solidcore_py as sc


def translation(x: float, y: float, z: float) -> list[list[float]]:
    return [[1, 0, 0, x], [0, 1, 0, y], [0, 0, 1, z], [0, 0, 0, 1]]


def test_moved_copies_share_the_kernel_id():
    box = sc.make_box(1, 2, 3)
    moved = box.moved(translation(5, 0, 0)).moved(translation(0, 7, 0))
    assert isinstance(box.kernel_id, int)
    assert moved.kernel_id == box.kernel_id
    # the views of a moved body name the same kernel body
    assert moved.faces()[2].body.kernel_id == box.kernel_id


def test_distinct_bodies_have_distinct_kernel_ids():
    first = sc.make_box(1, 2, 3)
    second = sc.make_box(1, 2, 3)
    assert first.kernel_id != second.kernel_id
    # resolving a placement makes a new kernel body
    resolved = first.moved(translation(1, 0, 0)).resolve()
    assert resolved.kernel_id != first.kernel_id
