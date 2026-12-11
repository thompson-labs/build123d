"""
build123d topology

name: _coaxial_blend.py
by:   Gumyr
date: December 10, 2026

desc:
    Chamfers of full circles where a plane, a cylinder or a cone meets another
    of them about the same axis (the end of a shaft, the rim of a hole, the
    foot of a boss), made as a boolean with a revolved tool instead of by the
    kernel's blend.

    The section of such a chamfer through the axis is the same at every
    angle: a triangle in the corner between the two faces' straight sections.
    Turned about the axis, it is a ring the chamfer removes from a convex edge
    or adds to a concave one, and the boolean leaves the one conical face a
    chamfer makes. Without its fix ``fillet_chamfer_cone_on_arc`` the
    kernel's general blend takes up to seconds on such an edge, the boolean a
    fraction of that. (Its rounds are quick: a fillet is left to it.) With the
    fix, on by default, the kernel builds the cone itself, quicker than the
    boolean, and the boolean is not used.

    Every result is checked before it is used: the tool must add exactly its
    blend face, the body must keep every face it had, and the volume must
    change by what the section turned about the axis sweeps out (Pappus).
    Anything else returns None, and the caller blends with the kernel.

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

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import _kernel as kernel
from ._kernel import Body, KernelError, sc
from .history import ShapeHistory

# off, every chamfer goes to the kernel's blend (to compare the two)
ENABLED = True
# the kernel's fix that makes a chamfer round a circle its cone
_KERNEL_CONE_FIX = "fillet_chamfer_cone_on_arc"
# the surfaces whose section through a coaxial circle is a straight line
_STRAIGHT_SECTIONS = ("plane", "cylinder", "cone")
# within this angle (radians) two directions are taken as parallel
_ANGLE = 1e-9
# each face is checked to reach the blend's far side at this many angles
_MERIDIANS = 4


def wanted() -> bool:
    """Whether coaxial circles are chamfered by the boolean: unless the
    kernel builds a chamfer round a circle as its cone itself"""
    return ENABLED and _KERNEL_CONE_FIX not in sc.fixes()


@dataclass
class CircleBlend:
    """The revolved tool that blends one circular edge"""

    edge: Any  # the edge, a view of the body blended
    tool: Body  # the ring to cut away (convex edge) or add (concave edge)
    convex: bool
    volume: float  # the volume of the ring
    probe: tuple[float, float, float]  # a point inside the chamfer face


def _unit(vector: Any) -> np.ndarray:
    array = np.asarray(vector, dtype=float)
    length = float(np.linalg.norm(array))
    if length == 0:
        raise ValueError("no direction")
    return array / length


def _turned(vector: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    """``vector`` turned ``angle`` about the unit ``axis`` (Rodrigues)"""
    cos, sin = math.cos(angle), math.sin(angle)
    return (
        vector * cos
        + np.cross(axis, vector) * sin
        + axis * np.dot(axis, vector) * (1 - cos)
    )


def _coaxial(face: Any, centre: np.ndarray, axis: np.ndarray) -> bool:
    """Is a face a plane square to ``axis``, or a cylinder or cone about it,
    stored as such (not a spline that is close to one)"""
    found = face.surface_type(kernel.GEOM_TYPE_TOLERANCE)
    if found.kind not in _STRAIGHT_SECTIONS or found.stored != found.kind:
        return False
    if found.axis is None or found.origin is None:
        return False
    own = _unit(found.axis)
    if np.linalg.norm(np.cross(own, axis)) > _ANGLE * 1e3:
        return False
    if found.kind == "plane":
        # the circle's centre lies in the plane
        offset = np.dot(np.asarray(found.origin, dtype=float) - centre, own)
        return abs(offset) <= kernel.GEOM_TYPE_TOLERANCE
    # the surface's axis is the circle's
    to_origin = np.asarray(found.origin, dtype=float) - centre
    off_axis = to_origin - axis * np.dot(to_origin, axis)
    return float(np.linalg.norm(off_axis)) <= kernel.GEOM_TYPE_TOLERANCE


def _section(
    edge: Any, faces: list, distances: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]] | None:
    """The centre and axis of a circular edge, a point on it and, for each
    face, the unit direction from that point straight into the face and the
    face's outward normal there. None if either face does not reach its
    distance from the edge all round (sampled at a few angles)."""
    found = edge.curve_type(kernel.GEOM_TYPE_TOLERANCE)
    if found.kind != "circle" or found.stored != "circle" or found.axis is None:
        return None
    centre = np.asarray(found.origin, dtype=float)
    axis = _unit(found.axis)
    if not all(_coaxial(face, centre, axis) for face in faces):
        return None
    start = edge.interval[0]
    point = np.asarray(edge.point_at(start), dtype=float)
    radial = point - centre
    radial -= axis * np.dot(radial, axis)
    if np.linalg.norm(radial) <= kernel.GEOM_TYPE_TOLERANCE:
        return None
    tangent = _unit(np.cross(axis, radial))
    inwards, normals = [], []
    for face, distance in zip(faces, distances):
        normal = face.normal_at_point(tuple(point))
        if normal is None:
            return None
        normal = _unit(normal)
        across = _unit(np.cross(normal, tangent))
        sides = [
            sign
            for sign in (1.0, -1.0)
            if face.normal_at_point(tuple(point + sign * distance * across))
            is not None
        ]
        if len(sides) != 1:
            return None
        across = sides[0] * across
        for turn in range(1, _MERIDIANS):
            angle = 2 * math.pi * turn / _MERIDIANS
            there = centre + _turned(point - centre, axis, angle)
            reach = there + distance * _turned(across, axis, angle)
            if face.normal_at_point(tuple(reach)) is None:
                return None
        inwards.append(across)
        normals.append(normal)
    return centre, axis, [point, inwards[0], inwards[1]], normals


def _radius(point: np.ndarray, centre: np.ndarray, axis: np.ndarray) -> float:
    offset = point - centre
    return float(np.linalg.norm(offset - axis * np.dot(offset, axis)))


def circle_blend(
    edge: Any, size: float, size2: float | None = None, side: Any = None
) -> CircleBlend | None:
    """The tool that chamfers a full circle between coaxial planes, cylinders
    and cones, or None where the edge is not one or the chamfer would not stay
    on its two faces

    Args:
        edge: the edge, a view of a body
        size: the chamfer's distance along each face, or along ``side`` when
            ``size2`` is given
        size2: an asymmetric chamfer's distance along the other face
        side: the face ``size`` is measured along, for an asymmetric chamfer
    """
    if not edge.is_closed or size <= 0 or (size2 is not None and size2 <= 0):
        return None
    faces = list(dict.fromkeys(edge.faces()))
    if len(faces) != 2:
        return None
    if size2 is None:
        size2 = size
    elif side is not None and side == faces[1]:
        faces.reverse()
    try:
        found = _section(edge, faces, (size, size2))
        if found is None:
            return None
        centre, axis, (point, first, second), normals = found
        if abs(float(np.dot(first, second))) > 1 - 1e-6:
            return None  # the faces meet tangentially or fold back
        convex = float(np.dot(normals[0], second)) < 0
        corner_a = point + size * first
        corner_b = point + size2 * second
        # run the tool's other two sides out from the edge, away from the
        # body (convex) or into it (concave), so that they cross the faces
        # rather than lie on them; never across the axis
        nearest = min(_radius(p, centre, axis) for p in (point, corner_a, corner_b))
        if nearest <= kernel.GEOM_TYPE_TOLERANCE:
            return None
        out = max(size, size2)
        while True:
            outer = point - out * (first + second)
            if _radius(outer, centre, axis) > 0.25 * nearest:
                break
            out /= 2
            if out < 1e-3 * max(size, size2):
                return None
        line = sc.Curve.line
        profile = [
            line(tuple(outer), tuple(corner_a)),
            line(tuple(corner_a), tuple(corner_b)),
            line(tuple(corner_b), tuple(outer)),
        ]
        tool = sc.revolve(profile, tuple(centre), tuple(axis))
    except (KernelError, ValueError):
        return None
    # the ring's volume by Pappus: the area of the triangle edge, a, b times
    # the path of its centroid
    area = 0.5 * float(np.linalg.norm(np.cross(corner_a - point, corner_b - point)))
    path = 2 * math.pi * _radius((point + corner_a + corner_b) / 3, centre, axis)
    middle = (corner_a + corner_b) / 2
    return CircleBlend(edge, tool, convex, area * path, tuple(float(v) for v in middle))


def _checked_boolean(
    body: Body, operation: str, blends: list[CircleBlend]
) -> tuple[Body, Any, int] | None:
    """``body`` with the blends' tools cut away or added, its record, and the
    number of faces it had; None unless the result is the body with exactly
    one new face per tool, every old face still there once, and no other
    piece of a tool"""
    answer = sc.boolean(operation, body, [b.tool for b in blends], history=True)
    if answer is None or answer[0] is None or answer[0].kind != "solid":
        return None
    result, record = answer
    if result.solid_count() != body.solid_count():
        return None
    # which face of each tool is its blend face
    blend_faces = []
    for blend in blends:
        found = [
            face.index
            for face in blend.tool.faces()
            if face.normal_at_point(blend.probe) is not None
        ]
        if len(found) != 1:
            return None
        blend_faces.append(found[0])
    old = len(body.faces())
    from_body: dict[int, int] = {}
    from_tool = [0] * len(blends)
    for origins in record.face_origins:
        if len(origins) != 1:
            return None
        ((operand, relation, index),) = origins
        if relation != "face":
            return None
        if operand == 0:
            from_body[index] = from_body.get(index, 0) + 1
        elif index == blend_faces[operand - 1]:
            from_tool[operand - 1] += 1
        else:
            return None  # a tool reached past its blend: it met something else
    if len(from_body) != old or any(n != 1 for n in from_body.values()):
        return None
    if any(n != 1 for n in from_tool):
        return None
    # each chamfer face is a whole ring: bounded by its two circles (and a
    # seam), not trimmed by any other face
    for face, origins in zip(result.faces(), record.face_origins):
        if origins[0][0] == 0:
            continue
        rims = [edge for edge in face.edges() if len(set(edge.faces())) == 2]
        if len(rims) != 2 or not all(edge.is_closed for edge in rims):
            return None
    return result, record, old


class _Record:
    """A kernel record rewritten to speak of the blended body alone: a face
    made from a tool is generated from the edge it blends, and an edge made
    from a tool is left to be generated from the faces it lies between"""

    def __init__(self, record: Any, edges: list):
        self.face_changes = list(record.face_changes)
        self.face_origins = []
        for number, origins in enumerate(record.face_origins):
            (operand, _relation, _index) = origins[0]
            if operand == 0:
                self.face_origins.append(list(origins))
            else:
                self.face_changes[number] = "generated"
                self.face_origins.append([(0, "along_edge", edges[operand - 1].index)])
        self.edge_changes = list(record.edge_changes)
        self.edge_origins = []
        for number, origins in enumerate(record.edge_origins):
            own = [o for o in origins if o[0] == 0]
            if len(own) != len(origins):
                self.edge_changes[number] = "generated"
                own = []
            self.edge_origins.append(own)


def blend_circles(
    body: Body, blends: list[CircleBlend], others: list, sides: list | None
) -> tuple[Body, list, list | None, list] | None:
    """``body`` with ``blends`` made by booleans, and ``others`` (edges of
    ``body`` left for the kernel to blend, which touch none of the blends'
    faces) and their ``sides`` found again on the result

    Returns:
        the result, the other edges and sides on it, and the record of each
        boolean, as :class:`ShapeHistory` steps from ``body`` on; None if a
        check failed
    """
    before = body.mass_properties()["volume"]
    expected = before
    current = body
    steps = []
    last: tuple[Any, Body] | None = None
    for operation, group in (
        ("cut", [b for b in blends if b.convex]),
        ("fuse", [b for b in blends if not b.convex]),
    ):
        if not group:
            continue
        # the group's edges on the current body: kept by the earlier boolean
        if last is not None:
            group = [_on(last, b) for b in group]
            if any(b is None for b in group):
                return None
        done = _checked_boolean(current, operation, group)
        if done is None:
            return None
        result, record, _old = done
        rewritten = _Record(record, [b.edge for b in group])
        steps.append(ShapeHistory.from_kernel(rewritten, [current], result).steps[0])
        kept = _kept_edges(record)
        others = [_moved_view(result.edges(), kept, view) for view in others]
        if sides is not None:
            kept_faces = _kept_faces(record)
            sides = [_moved_view(result.faces(), kept_faces, face) for face in sides]
        if any(o is None for o in others) or (
            sides is not None and any(s is None for s in sides)
        ):
            return None
        change = sum(b.volume for b in group)
        expected += -change if operation == "cut" else change
        last = (record, result)
        current = result
    after = current.mass_properties()["volume"]
    if abs(after - expected) > 1e-6 * max(before, 1.0) + 1e-4 * abs(before - expected):
        return None
    return current, others, sides, steps


def _kept_edges(record: Any) -> dict[int, int]:
    """Old edge index -> new edge index, for the body's edges the boolean kept"""
    found = {}
    for number, (change, origins) in enumerate(
        zip(record.edge_changes, record.edge_origins)
    ):
        if change == "kept" and len(origins) == 1 and origins[0][0] == 0:
            found[origins[0][2]] = number
    return found


def _kept_faces(record: Any) -> dict[int, int]:
    """Old face index -> new face index, for faces of the body found once"""
    found: dict[int, int] = {}
    for number, origins in enumerate(record.face_origins):
        if len(origins) == 1 and origins[0][0] == 0:
            index = origins[0][2]
            found[index] = -1 if index in found else number
    return {k: v for k, v in found.items() if v >= 0}


def _moved_view(new_views: list, kept: dict[int, int], view: Any) -> Any:
    number = kept.get(view.index)
    return None if number is None else new_views[number]


def _on(last: tuple[Any, Body], blend: CircleBlend) -> CircleBlend | None:
    """A blend whose edge was on the body before the last boolean, with its
    edge found again on ``current``"""
    record, result = last
    edge = _moved_view(result.edges(), _kept_edges(record), blend.edge)
    if edge is None:
        return None
    return CircleBlend(edge, blend.tool, blend.convex, blend.volume, blend.probe)
