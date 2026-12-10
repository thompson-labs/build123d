"""
Sheet Metal Utilities

name: sheet_utils.py
by:   Gumyr
date: September 3rd 2026

desc:
    This module defines shared sheet-metal parameters, calculations, and
    low-level surface development utilities.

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
from collections import deque
from dataclasses import dataclass, field
from math import acos, atan2, degrees, pi, radians
from typing import TYPE_CHECKING, Any, Generic, NamedTuple, TypeVar

import numpy as np

from build123d.build_enums import GeomType, SheetSurface
from build123d.geometry import TOLERANCE, Location, Plane, Vector
from build123d.topology import _kernel as kernel
from build123d.topology import _sheets
from build123d.topology._kernel import sc
from build123d.topology.one_d import Edge
from build123d.topology.shape_core import _matrix_of
from build123d.topology.utils import (
    _topods_face_normal,
    _topods_face_position,
    _topods_material_side,
)

if TYPE_CHECKING:
    from build123d.topology.two_d import Face, Shell

__all__ = ["FaceMap", "SheetMetalParameters", "UnfoldOutput", "UnfoldedFace"]

T = TypeVar("T")


class FaceMap(dict[int, T], Generic[T]):
    """A dict looked up by Face.

    The key is the face's underlying kernel shape, so a face found again with
    ``faces()`` matches the entry made for it, wherever the shell has been
    moved to and whichever way the face is oriented. An operation that
    rebuilds faces - a boolean, ``clean``, ``mirror``, ``scale`` - gives them
    new kernel shapes, so look faces up before doing any of that. A deep copy
    of the map keeps the keys, so it matches the shell it was made for or a
    shallow copy of it, not a deep copy of the shell. Iterating the map gives
    the keys; iterate ``values()`` for the entries.
    """

    @staticmethod
    def key(face: Face) -> int:
        """The key a face is stored under"""
        view = kernel.face_view(face.wrapped)
        return hash((view.body.kernel_id, view.index))

    def __getitem__(self, face: Face) -> T:  # type: ignore[override]
        return super().__getitem__(self.key(face))

    def __setitem__(self, face: Face, value: T) -> None:  # type: ignore[override]
        super().__setitem__(self.key(face), value)

    def __contains__(self, face: object) -> bool:
        try:
            return super().__contains__(self.key(face))  # type: ignore[arg-type]
        except (AttributeError, ValueError):
            return False

    def get(self, face: Face, default=None):  # type: ignore[override]
        """The entry for a face, or ``default`` when it has none"""
        return super().get(self.key(face), default)

    def __reduce__(self):
        # copy, deepcopy and pickle rebuild a dict subclass by assigning each
        # item through __setitem__, which expects a Face, not a stored key.
        # Rebuilding from a plain dict fills the map without going through it.
        return (self.__class__, (dict(dict.items(self)),))


@dataclass(frozen=True)
class UnfoldedFace:
    """What a face of a flat pattern developed from.

    A flat is developed as it is, and only ``sheet_face`` says anything. A
    bend is a cylinder developed into a strip, and the rest describes the
    bend the press brake has to put back: the angle, the inside radius, the
    neutral radius the strip's width was taken at, the bend line through the
    middle of the strip, and which way the sheet folds as the blank lies on
    ``Plane.XY``.

    Args:
        sheet_face (Face): the face of the folded sheet, in 3D, that this face
            of the pattern is the development of
        is_bend (bool): the sheet face is a cylinder
        angle (float): bend angle in degrees. 0 for a flat.
        inside_radius (float): physical inside radius of the bend. 0 for a flat.
        neutral_radius (float): the radius the bend was developed at. 0 for
            a flat.
        bend_line (Edge | None): the centre line of the strip, on the flat
            pattern, spanning the material from end to end; a hole across the
            bend does not interrupt it. None for a flat.
        up (bool): the bend folds toward +Z of the flat pattern. False for a
            flat.
    """

    sheet_face: Face
    is_bend: bool
    angle: float = 0.0
    inside_radius: float = 0.0
    neutral_radius: float = 0.0
    bend_line: Edge | None = None
    up: bool = False


@dataclass
class _Development:
    """An :class:`UnfoldedFace` before its sheet face is wrapped: the kernel
    face of the folded sheet and the bend fields. Unfolding works on kernel
    shapes throughout; :meth:`~topology.Shell.unfold` makes the Faces."""

    source: Any
    is_bend: bool
    angle: float = 0.0
    inside_radius: float = 0.0
    neutral_radius: float = 0.0
    bend_line: Edge | None = None
    up: bool = False

    def unfolded(self, sheet_face: Face) -> UnfoldedFace:
        """The record for the user, with the sheet face wrapped"""
        return UnfoldedFace(
            sheet_face,
            self.is_bend,
            self.angle,
            self.inside_radius,
            self.neutral_radius,
            self.bend_line,
            self.up,
        )


class UnfoldOutput(NamedTuple):
    """What unfolding a sheet gives back: the flat pattern and, for each of
    its faces, what it developed from.

    ``flat, face_map = sheet.unfold(parameters)`` unpacks it, and the fields
    are there by name too.

    Args:
        flat (Shell): the flat pattern on ``Plane.XY``
        face_map (FaceMap[UnfoldedFace]): looked up by a face of ``flat``
    """

    flat: Shell
    face_map: FaceMap[UnfoldedFace]


# The smallest inside radius a bend is modelled with. A fold with no gap, such
# as a flat hem, would otherwise have an inside radius of zero and legs lying
# on one another, which neither a surface nor a solid can represent. See the
# hem documentation for what this looks like on the finished part.
MIN_BEND_RADIUS = 1e-3

# How far from parallel the normals of two faces may be at their shared edge
# before the fold between them counts as a kink rather than a tangent join:
# the length of the normals' cross product, the sine of the angle between
# them, so about 0.006 degrees.
TANGENT_TOLERANCE = 1e-4


@dataclass(frozen=True)
class SheetMetalParameters:
    """Parameters relating a reference shell to its physical material.

    Args:
        thickness: Sheet material thickness.
        bend_radius: Default physical inside bend radius. When omitted, the
            sheet thickness is used.
        k_factor: Neutral-axis position from the locally concave material
            surface, from 0 to 1. Defaults to 0.5.
        sheet_surface: Reference surface represented by the shell. Defaults to
            ``SheetSurface.INSIDE``.
    """

    thickness: float
    bend_radius: float | None = None
    k_factor: float = 0.5
    sheet_surface: SheetSurface = SheetSurface.INSIDE

    def __post_init__(self):
        """Validate sheet-metal parameters."""
        if self.thickness <= 0:
            raise ValueError("thickness must be positive")
        if self.bend_radius is not None and self.bend_radius < 0:
            raise ValueError("bend_radius can't be negative")
        if not 0.0 <= self.k_factor <= 1.0:
            raise ValueError("k_factor must be between 0 and 1")
        if not isinstance(self.sheet_surface, SheetSurface):
            raise TypeError("sheet_surface must be a SheetSurface")

    @property
    def resolved_bend_radius(self) -> float:
        """Default inside bend radius, using thickness when unspecified."""
        return self.thickness if self.bend_radius is None else self.bend_radius


def material_offsets(parameters: SheetMetalParameters) -> tuple[float, float]:
    """Return signed inside and outside offsets from a reference shell."""
    thickness = parameters.thickness
    if parameters.sheet_surface == SheetSurface.INSIDE:
        return 0.0, -thickness
    if parameters.sheet_surface == SheetSurface.OUTSIDE:
        return thickness, 0.0
    if parameters.sheet_surface == SheetSurface.MID:
        return thickness / 2, -thickness / 2
    return (
        parameters.k_factor * thickness,
        -(1 - parameters.k_factor) * thickness,
    )


def side_faces_split(material: Any, sheet: Shell, thickness: float) -> Any:
    """``material`` thickened from ``sheet`` with a side face per sheet face.

    Where faces of the sheet meet at its rim, the side faces thickened from
    their rim edges lie in one plane - a flat's side and the end of the bend
    beside it - and thickening merges them into one face. They are split back
    along the line through the material from each such meeting, so the
    material has a side face for each rim edge, the way a thickened sheet is
    usually given. ``material`` comes back unchanged if any split fails.
    """
    bodies = kernel.bodies(material.wrapped, "thicken")
    faces = sheet.faces()
    if len(bodies) != 1 or len(faces) < 2:
        return material
    body = bodies[0]
    depth = abs(thickness)
    tolerance = max(TOLERANCE, 1e-6 * depth)

    def users(edge: Edge) -> list[Face]:
        return [face for face in faces if any(edge.is_same(e) for e in face.edges())]

    edges = sheet.edges()
    rim_ends = [
        vertex.center()
        for edge in edges
        if len(users(edge)) == 1
        for vertex in edge.vertices()
    ]

    def at_rim(point: Vector) -> bool:
        return any((point - end).length <= tolerance for end in rim_ends)

    def is_vertex(point: Vector, of: Any) -> bool:
        return any(
            (Vector(*vertex.point) - point).length <= tolerance
            for vertex in of.vertices()
        )

    def joined(start: Vector, end: Vector, of: Any) -> bool:
        for edge in of.edges():
            ends = [Vector(*vertex.point) for vertex in edge.vertices()]
            if len(ends) == 2 and any(
                (ends[0] - a).length <= tolerance and (ends[1] - b).length <= tolerance
                for a, b in ((start, end), (end, start))
            ):
                return True
        return False

    result = body
    for edge in edges:
        neighbours = users(edge)
        if len(neighbours) != 2 or edge.geom_type != GeomType.LINE:
            continue
        start, end = edge.position_at(0), edge.position_at(1)
        normal = neighbours[0].normal_at(start)
        rims, splits = [], []
        for point in (start, end):
            across = [point + normal * depth, point - normal * depth]
            # the far end is a corner of the material, along a line on its
            # side (a hem's other leg may have a corner the other way)
            across = [
                other
                for other in across
                if is_vertex(other, result)
                and result.classify_point(tuple((point + other) / 2)) == "on"
            ]
            on_rim = at_rim(point) and len(across) == 1
            rims.append(across[0] - point if on_rim else None)
            splits.append(on_rim and not joined(point, across[0], result))
        if not any(splits):
            continue
        # the strip of the plane through the edge and across the material
        # that the edge sweeps: it meets the material's top and bottom along
        # whole edges, and its side faces across them at the rim
        through = next(way for way in rims if way is not None).normalized()
        span, margin = edge.length, 0.1 * depth
        plane = Plane(origin=start, x_dir=through, z_dir=through.cross(end - start))
        corners = [
            tuple(plane.from_local_coords((x, y)))
            for x, y in (
                (-margin, 0.0),
                (depth + margin, 0.0),
                (depth + margin, span),
                (-margin, span),
            )
        ]
        try:
            tool = sc.planar_face(
                [sc.Curve.line(corners[i], corners[(i + 1) % 4]) for i in range(4)]
            )
            result, _done = sc.imprint(result, tool)
        except sc.KernelError:
            return material
    if result is body:
        return material
    volume = body.volume()
    if (
        result.kind != "solid"
        or not result.check().valid
        or abs(result.volume() - volume) > 1e-9 * max(1.0, volume)
    ):
        return material
    return material.__class__(result)


def surface_offset(parameters: SheetMetalParameters, positive_bend: bool) -> float:
    """How far the reference surface sits from the inside face of a bend.

    The inside of a bend is the face of the sheet nearer the bend's axis, which
    is one face for a positive bend and the other for a negative one. The
    reference surface is a fixed layer of the sheet, so its distance from the
    inside face depends on which way the sheet is bent: the ``NEUTRAL`` surface
    sits k·t from the inside of a positive bend and (1 - k)·t from the inside
    of a negative one.
    """
    thickness = parameters.thickness
    if parameters.sheet_surface == SheetSurface.MID:
        return thickness / 2
    if parameters.sheet_surface == SheetSurface.NEUTRAL:
        k_factor = parameters.k_factor
        return (k_factor if positive_bend else 1 - k_factor) * thickness
    if parameters.sheet_surface == SheetSurface.INSIDE:
        return 0.0 if positive_bend else thickness
    return thickness if positive_bend else 0.0


def reference_radius(
    inside_radius: float,
    parameters: SheetMetalParameters,
    bend_angle: float,
) -> float:
    """Convert a physical inside radius to a reference-surface radius."""
    offset = surface_offset(parameters, bend_angle > 0)
    return max(inside_radius + offset, MIN_BEND_RADIUS)


def neutral_radius(
    source_radius: float,
    parameters: SheetMetalParameters,
    positive_bend: bool,
) -> float:
    """The neutral radius of a bend, from the radius of its reference face.

    The neutral fibre - the layer of the sheet whose length a bend leaves
    unchanged - lies k·t from the inside face whichever way the sheet is bent,
    since the k-factor is defined from the compressed side. The reference face
    is a fixed layer of the sheet, so the neutral fibre is found from it by
    going back to the inside face first.
    """
    inside_radius = source_radius - surface_offset(parameters, positive_bend)
    radius = inside_radius + parameters.k_factor * parameters.thickness
    if radius <= 0:
        raise ValueError("Sheet parameters produce a non-positive neutral radius")
    return radius


def bend_allowance(
    inside_radius: float, bend_angle: float, parameters: SheetMetalParameters
) -> float:
    """The length of flat sheet a bend consumes: the arc of its neutral fibre.

    This is what ``bend`` takes out of the blank and what ``unfold`` gives
    back, and it does not depend on which surface the shell is drawn at.
    """
    neutral = inside_radius + parameters.k_factor * parameters.thickness
    return radians(abs(bend_angle)) * neutral




# ---- developing one face ----
#
# A face is developed into a planar face on Plane.XY, its normal along +Z: a
# plane by the rigid move that lays its surface's frame on XY, a cylinder by
# the map that takes the angle about its axis, times the development radius,
# to x and the distance along the axis to y. Lines and circles of a cylinder
# (its rulings and parallels) develop to lines; any other curve on it is
# developed through samples of it.

# samples of a curve on a cylinder that is neither a ruling nor a parallel
_CURVE_SAMPLES = 129


def _vector_of(point: Any) -> np.ndarray:
    return np.asarray(tuple(point), dtype=float)


@dataclass
class _CylinderMap:
    """The development of a cylindrical face: x the angle about the axis times
    ``radius`` (the sign chosen so the face's normal develops to +Z), y the
    distance along the axis. Angles are unwrapped, so a point near another
    develops next to it rather than a turn away."""

    origin: np.ndarray
    axis: np.ndarray
    x_dir: np.ndarray
    y_dir: np.ndarray
    radius: float
    sign: float
    reference: float

    @classmethod
    def of(cls, face: Any, radius: float | None = None) -> _CylinderMap:
        """The map of a cylindrical face value, at ``radius`` (the cylinder's
        own when None)"""
        view = kernel.face_view(face)
        found = view.surface_type(kernel.GEOM_TYPE_TOLERANCE)
        # the frame depends only on the cylinder, not on how the face's
        # surface is parameterised, so that every face on one cylinder - a
        # bend and the bend recut from it - develops alike
        axis = _vector_of(found.axis)
        axis = axis / np.linalg.norm(axis)
        if axis[int(np.argmax(np.abs(axis)))] < 0:
            axis = -axis
        origin = _vector_of(found.origin)
        origin = origin - np.dot(origin, axis) * axis
        x_dir = _sheets.default_x_dir(axis)
        y_dir = np.cross(axis, x_dir)
        surface = _vector_of(_topods_face_position(face, 0.5, 0.5))
        radial = surface - origin - np.dot(surface - origin, axis) * axis
        normal = _vector_of(_topods_face_normal(face))
        sign = 1.0 if np.dot(normal, radial) >= 0 else -1.0
        centre = _vector_of(view.center()) - origin
        reference = atan2(float(np.dot(centre, y_dir)), float(np.dot(centre, x_dir)))
        if abs(float(np.dot(centre, x_dir))) + abs(float(np.dot(centre, y_dir))) < 1e-9:
            reference = atan2(float(np.dot(radial, y_dir)), float(np.dot(radial, x_dir)))
        return cls(
            origin,
            axis,
            x_dir,
            y_dir,
            float(found.radius) if radius is None else radius,
            sign,
            reference,
        )

    def angle(self, point: np.ndarray, near: float | None = None) -> float:
        """The angle of a point about the axis, the turn of it nearest ``near``
        (the face's middle when None)"""
        offset = point - self.origin
        angle = atan2(float(np.dot(offset, self.y_dir)), float(np.dot(offset, self.x_dir)))
        target = self.reference if near is None else near
        return angle + 2 * pi * round((target - angle) / (2 * pi))

    def flat(self, angle: float, point: np.ndarray) -> tuple[float, float, float]:
        """Where a point at an angle lands on the development"""
        along = float(np.dot(point - self.origin, self.axis))
        return (self.sign * self.radius * angle, along, 0.0)


def _is_ruling_or_parallel(curve: Any, cylinder: _CylinderMap) -> str | None:
    """"ruling" for a line along the cylinder's axis, "parallel" for a circle
    about it, else None"""
    found = kernel.curve_type(curve)
    if found.kind == "line":
        return "ruling"
    if found.kind == "circle" and found.axis is not None:
        axis = _vector_of(found.axis)
        if np.linalg.norm(np.cross(axis / np.linalg.norm(axis), cylinder.axis)) < 1e-6:
            return "parallel"
    return None


def _developed_curve(
    curve: Any, cylinder: _CylinderMap, near: float | None
) -> tuple[Any, float, float]:
    """A curve on a cylinder developed onto the flat, with the unwrapped angles
    of its start and end. A ruling or a parallel develops to a line; any other
    curve to a spline through samples of it."""
    low, high = curve.interval
    kind = _is_ruling_or_parallel(curve, cylinder)
    count = 2 if kind == "ruling" else 17 if kind == "parallel" else _CURVE_SAMPLES
    points = [
        _vector_of(curve.point_at(low + (high - low) * i / (count - 1)))
        for i in range(count)
    ]
    angles = []
    for point in points:
        angles.append(cylinder.angle(point, angles[-1] if angles else near))
    flat = [cylinder.flat(a, p) for a, p in zip(angles, points)]
    if kind is not None:
        developed = sc.Curve.line(flat[0], flat[-1])
    else:
        developed, _error = sc.Curve.interpolate(flat, 3)
    return developed, angles[-1], flat


def _uv_topods_edge(source_face: Any, source_edge: Any, radius: float = 1.0) -> Any:
    """The development of one edge of a face as a free curve on Plane.XY,
    running as the edge does: the rigid image of a planar face's edge, or for
    a cylinder the angle about the axis times ``radius`` along x."""
    curve = source_edge if isinstance(source_edge, sc.Curve) else kernel.to_free(source_edge)
    if kernel.surface_type(source_face).kind == "cylinder":
        developed, _, _ = _developed_curve(
            curve, _CylinderMap.of(source_face, radius), None
        )
        return developed
    return kernel.moved(curve, _plane_development(source_face))


def _plane_development(face: Any) -> kernel.Matrix4:
    """The rigid move that lays a planar face's surface frame on Plane.XY"""
    frame = _sheets.face_frame(face)
    if frame is None:  # pragma: no cover
        raise ValueError("unfold only supports planes and cylinders")
    return kernel.inverse(_sheets.frame_matrix(frame))


def _edge_points(edge: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """An edge's start, middle and end"""
    low, high = edge.interval
    return tuple(  # type: ignore[return-value]
        _vector_of(edge.point_at(t)) for t in (low, (low + high) / 2, high)
    )


def _edges_match(first: Any, second: Any, reverse: bool = False) -> bool:
    """Do two edge or curve values trace the same curve, the second optionally
    the other way round: their ends coincide and the middle of each lies on
    the other"""
    a_start, a_middle, a_end = _edge_points(first)
    b_start, b_middle, b_end = _edge_points(second)
    if reverse:
        b_start, b_end = b_end, b_start
    if (
        np.linalg.norm(a_start - b_start) > TOLERANCE
        or np.linalg.norm(a_end - b_end) > TOLERANCE
    ):
        return False
    return (
        first.closest_point(tuple(b_middle))[2] <= TOLERANCE
        and second.closest_point(tuple(a_middle))[2] <= TOLERANCE
    )


@dataclass
class _DevelopedFace:
    """A developed face, its source-edge provenance and where it was placed.

    ``face`` is a planar face value on Plane.XY. ``edges`` maps each edge of
    the source face to ``(source edge, developed edge, forward)``: the edge of
    ``face`` it developed to, and whether that runs as the source edge does.
    ``placement`` takes the face from the frame it was developed in, where a
    cylinder's x is the arc length around it and y the distance along it, to
    where it lies in the flat pattern. ``bend`` keeps, for a cylinder, the
    developed extent of its outer loop: (x min, x max, y min, y max).
    """

    face: Any
    edges: dict[Any, tuple[Any, Any, bool]]
    placement: Location = field(default_factory=Location)
    bend: tuple[float, float, float, float] | None = None


def _matched_edges(
    face: Any, expected: list[tuple[Any, Any]]
) -> dict[Any, tuple[Any, Any, bool]]:
    """Each source edge mapped to the edge of the developed face it became,
    from ``(source edge, developed curve)`` pairs"""
    available = list(kernel.face_view(face).edges())
    found: dict[Any, tuple[Any, Any, bool]] = {}
    for source_edge, developed in expected:
        matches = []
        for candidate in available:
            if _edges_match(candidate, developed):
                matches.append((candidate, True))
            elif _edges_match(candidate, developed, reverse=True):
                matches.append((candidate, False))
        if len(matches) != 1:
            raise ValueError(
                "Expected exactly one assembled UV edge for each source edge, "
                f"found {len(matches)}"
            )
        candidate, forward = matches[0]
        found[source_edge] = (source_edge, candidate, forward)
        available.remove(candidate)
    return found


def _uv_topods_face_with_map(
    source_face: Any, radius: float | None = None
) -> tuple[Any, dict[Any, tuple[Any, Any, bool]]]:
    """Develop a planar or cylindrical face value onto Plane.XY, and map its
    edges to the developed face's.

    A plane is laid on XY by its surface frame. A cylinder is developed at
    ``radius`` (its own when None), with its normal along +Z.
    """
    view = kernel.face_view(source_face)
    loops = view.loops()
    if kernel.surface_type(view).kind != "cylinder":
        move = _plane_development(view)
        developed_face = kernel.moved(kernel.to_free(view), move)
        expected = [
            (edge, kernel.moved(kernel.to_free(edge), move))
            for loop in loops
            for edge in loop
        ]
        return developed_face, _matched_edges(developed_face, expected)

    developed_face, expected, _extent = _developed_cylinder(view, radius)
    return developed_face, _matched_edges(developed_face, expected)


def _runs_along(curve: Any, edge: Any) -> bool:
    """Does a curve traced from an edge run the edge's own way: a point a
    quarter of the way along the edge is nearer the curve's first quarter
    than its last"""
    def at(value: Any, fraction: float) -> np.ndarray:
        low, high = value.interval
        return _vector_of(value.point_at(low + fraction * (high - low)))

    probe = at(edge, 0.25)
    return np.linalg.norm(at(curve, 0.25) - probe) <= np.linalg.norm(
        at(curve, 0.75) - probe
    )


def _developed_cylinder(view: Any, radius: float | None):
    """A cylindrical face developed onto Plane.XY: the face, its
    ``(source edge, developed curve)`` pairs and the outer loop's extent"""
    cylinder = _CylinderMap.of(view, radius)
    expected: list[tuple[Any, Any]] = []
    wires = []
    extent = None
    for number, loop in enumerate(_sheets.oriented_loops(view)):
        curves = []
        angle = None
        points = []
        for edge, curve in loop:
            developed, angle, flat = _developed_curve(curve, cylinder, angle)
            curves.append(developed)
            points.extend(flat)
            # the pairs follow the edge's own direction, not the loop's
            along_edge = _runs_along(curve, edge)
            expected.append((edge, developed if along_edge else developed.reversed()))
        if number == 0:
            xs = [p[0] for p in points]
            ys = [p[1] for p in points]
            extent = (min(xs), max(xs), min(ys), max(ys))
        wires.append(sc.Wire(curves, TOLERANCE))
    try:
        developed_face = _sheets.planar_face(wires[0], wires[1:])
    except ValueError as err:
        raise ValueError(f"Unable to assemble UV face: {err}") from err
    return developed_face, expected, extent


def is_positive_bend(face: Any) -> bool:
    """Return whether a cylindrical face bends toward its oriented normal."""
    found = kernel.surface_type(face)
    surface_point = _topods_face_position(face, 0.5, 0.5)
    axis_position = Vector(*found.origin)
    axis_direction = Vector(*found.axis).normalized()
    axis_point = axis_position + axis_direction * (
        (surface_point - axis_position).dot(axis_direction)
    )
    return _topods_face_normal(face).dot(surface_point - axis_point) < 0


def _develop_face(
    source_face: Any,
    sheet_parameters: SheetMetalParameters | None,
) -> _DevelopedFace:
    """Create a metric XY development of a planar or cylindrical source face."""
    view = kernel.face_view(source_face)
    if kernel.surface_type(view).kind != "cylinder":
        flat_face, edge_map = _uv_topods_face_with_map(view)
        return _DevelopedFace(flat_face, edge_map)
    radius = float(kernel.surface_type(view).radius)
    if sheet_parameters is not None:
        radius = neutral_radius(radius, sheet_parameters, is_positive_bend(view))
    flat_face, expected, extent = _developed_cylinder(view, radius)
    return _DevelopedFace(flat_face, _matched_edges(flat_face, expected), bend=extent)


def _ordered_developed_edge_points(
    edge_record: tuple[Any, Any, bool],
    reference_edge: Any,
) -> tuple[Vector, Vector]:
    """Return developed endpoints ordered like a source edge occurrence."""
    source_edge, developed_edge, forward = edge_record
    low, high = reference_edge.interval
    reference_start = Vector(*reference_edge.point_at(low))
    source_low, source_high = source_edge.interval
    source_start = Vector(*source_edge.point_at(source_low))
    source_end = Vector(*source_edge.point_at(source_high))
    d_low, d_high = developed_edge.interval
    start = Vector(*developed_edge.point_at(d_low))
    end = Vector(*developed_edge.point_at(d_high))
    if not forward:
        start, end = end, start
    if (source_start - reference_start).length <= TOLERANCE:
        return start, end
    if (source_end - reference_start).length <= TOLERANCE:
        return end, start
    raise ValueError("Unable to associate shared-edge endpoints")


def _move_developed_face(
    developed: _DevelopedFace, placement: Location
) -> _DevelopedFace:
    """Rigidly place a developed face and all of its mapped edges."""
    moved = kernel.moved(developed.face, _matrix_of(placement))
    edges = kernel.face_view(moved).body.edges()
    return _DevelopedFace(
        moved,
        {
            source_key: (source_edge, edges[developed_edge.index], forward)
            for source_key, (
                source_edge,
                developed_edge,
                forward,
            ) in developed.edges.items()
        },
        placement * developed.placement,
        developed.bend,
    )


def _flat_normal(face: Any) -> Vector:
    """The normal of a planar face value"""
    return _topods_face_normal(face)


def _place_adjacent_developed_face(
    parent: _DevelopedFace,
    child: _DevelopedFace,
    shared_edge: Any,
) -> _DevelopedFace:
    """Place a child against its parent along their shared source edge."""
    edge_key = shared_edge
    try:
        parent_edge_record = parent.edges[edge_key]
        child_edge_record = child.edges[edge_key]
    except KeyError as exc:
        raise ValueError(
            "A shared source edge is missing from a developed-face map"
        ) from exc

    parent_start, parent_end = _ordered_developed_edge_points(
        parent_edge_record, shared_edge
    )
    child_start, child_end = _ordered_developed_edge_points(
        child_edge_record, shared_edge
    )
    child_frame = Plane(
        origin=child_start,
        x_dir=child_end - child_start,
        z_dir=_flat_normal(child.face),
    )

    def candidate(parent_normal: Vector) -> _DevelopedFace:
        parent_frame = Plane(
            origin=parent_start,
            x_dir=parent_end - parent_start,
            z_dir=parent_normal,
        )
        placement = parent_frame.location * child_frame.location.inverse()
        return _move_developed_face(child, placement)

    placed = candidate(_flat_normal(parent.face))
    # the child belongs on the far side of the shared edge from the parent
    parent_side = _topods_material_side(parent.face, parent_edge_record[1])
    child_side = _topods_material_side(placed.face, placed.edges[edge_key][1])
    if parent_side.dot(child_side) >= 0:
        placed = candidate(-_flat_normal(parent.face))
    placed_start, placed_end = _ordered_developed_edge_points(
        placed.edges[edge_key], shared_edge
    )

    if (placed_start - parent_start).length > TOLERANCE or (
        placed_end - parent_end
    ).length > TOLERANCE:
        raise ValueError("Unable to align adjacent developed faces")
    return placed


def _face_signature(face: Any) -> tuple[np.ndarray, float]:
    view = kernel.face_view(face)
    return _vector_of(view.center()), float(view.area())


def _sew_developed_faces(faces: list[Any]) -> tuple[Any, list[Any]]:
    """Sew the placed developments into the flat shell.

    Sewing rebuilds the faces it joins, so the faces of the shell are not the
    faces given. The second result is the face of the shell each given face
    became, in the order given.
    """
    if len(faces) == 1:
        body = kernel.to_free(faces[0])
        return body, [kernel.face_view(body)]
    sewn = _sheets.sew(faces, TOLERANCE)
    if sewn.kind != "sheet" or len(sewn.shells()) != 1:
        raise ValueError("the faces do not sew into one connected shell")
    available = list(sewn.faces())
    found = []
    for face in faces:
        centre, area = _face_signature(face)
        best = min(
            available,
            key=lambda view: float(np.linalg.norm(_vector_of(view.center()) - centre))
            + abs(float(view.area()) - area),
        )
        found.append(best)
        available.remove(best)
    # sewing orients the shell as it finds it; keep the first face's side up
    if _flat_normal(found[0]).dot(_flat_normal(faces[0])) < 0:
        sewn = _sheets.reversed_sheet(sewn)
        found = [sewn.faces()[view.index] for view in found]
    return sewn, found


def _is_valid(value: Any) -> bool:
    """Does the kernel find a flat shell value valid"""
    body = value.body if isinstance(value, kernel.VIEWS) else value
    return bool(body.check())


def _unfolded_face(
    source_face: Any,
    placed: _DevelopedFace,
    flat_face: Any,
    sheet_parameters: SheetMetalParameters | None,
) -> _Development:
    """The record of a face of the flat pattern: a flat as it is, a bend with
    its angle, radii, bend line and direction."""
    found = kernel.surface_type(source_face)
    if found.kind != "cylinder" or placed.bend is None:
        return _Development(source_face, is_bend=False)

    radius = float(found.radius)
    positive = is_positive_bend(source_face)
    if sheet_parameters is None:
        inside_radius = neutral = radius
    else:
        inside_radius = radius - surface_offset(sheet_parameters, positive)
        neutral = neutral_radius(radius, sheet_parameters, positive)

    # the strip was developed with x the arc length at the development radius
    # and y the distance along the bend, then placed; its centre line is the
    # mid-angle line of the cylinder. The line is one physical bend line, so
    # it spans the material from the first point it meets to the last: ends
    # that are not square or are notched are trimmed, while a hole across the
    # bend interrupts the strip but not the line
    x_min, x_max, y_min, y_max = placed.bend
    x_middle = (x_min + x_max) / 2
    bend_line = Edge.make_line((x_middle, y_min, 0), (x_middle, y_max, 0)).moved(
        placed.placement
    )
    line = bend_line.wrapped
    start = bend_line.position_at(0)
    along = (bend_line.position_at(1) - start).normalized()
    reach = []
    for edge in kernel.face_view(flat_face).edges():
        for _t_line, _t_edge, point in line.intersections(edge.to_curve(), 1e-7):
            reach.append((Vector(*point) - start).dot(along))
    if reach:
        bend_line = Edge.make_line(
            start + along * min(reach), start + along * max(reach)
        )

    # the sheet folds toward the side the cylinder's axis is on: the side the
    # face's normal points to for a positive bend, and the normal developed
    # to +Z or -Z as the strip lies in the pattern
    up = positive == (_flat_normal(flat_face).Z > 0)
    return _Development(
        source_face,
        is_bend=True,
        angle=degrees(abs(x_max - x_min) / neutral),
        inside_radius=inside_radius,
        neutral_radius=neutral,
        bend_line=bend_line,
        up=up,
    )


def _normal_at(face: Any, point: Vector) -> Vector:
    """The normal of a planar or cylindrical face at a point of its surface,
    from the recognised surface rather than a search for the point"""
    if kernel.surface_type(face).kind != "cylinder":
        return _topods_face_normal(face)
    cylinder = _CylinderMap.of(face)
    offset = _vector_of(point) - cylinder.origin
    radial = offset - np.dot(offset, cylinder.axis) * cylinder.axis
    return Vector(*(radial * cylinder.sign)).normalized()


def _require_tangent(edge: Any, first: Any, second: Any):
    """Refuse a fold with no bend in it.

    Unfolding develops bends; two faces meeting along an edge at an angle,
    with no cylindrical bend between them, would be hinged there and the
    pattern would come out short by the allowance a real bend consumes, with
    no bend recorded for the fold. The faces' normals at the edge must be
    parallel, in either orientation: a flat meeting a flat is a sharp fold,
    a flat leaving a bend before its tangent is the same fold hidden in a
    bend that stops short.

    Raises:
        ValueError: the faces meet at an angle along the edge
    """
    low, high = edge.interval
    middle = Vector(*edge.point_at((low + high) / 2))
    kinds = [kernel.surface_type(face).kind for face in (first, second)]
    normals = [_normal_at(face, middle) for face in (first, second)]
    if normals[0].cross(normals[1]).length < TANGENT_TOLERANCE:
        return
    angle = degrees(acos(min(1.0, abs(normals[0].dot(normals[1])))))
    at = tuple(round(coordinate, 3) for coordinate in middle)
    if all(kind == "plane" for kind in kinds):
        what = f"joins two flats at {angle:.4g}° with no bend between them"
    else:
        what = f"joins a flat to a bend {angle:.4g}° off its tangent"
    raise ValueError(
        f"unfold develops bends, and the edge at {at} {what}: give the fold "
        "a bend radius"
    )


def _unfold_shell(
    shell: Any,
    sheet_parameters: SheetMetalParameters | None,
) -> tuple[Any, list[tuple[Any, _Development]]]:
    """Develop a planar/cylindrical shell value onto the XY plane.

    Returns the flat shell and, for each of its faces, that face with what it
    developed from.
    """
    if sheet_parameters is not None and not isinstance(
        sheet_parameters, SheetMetalParameters
    ):
        raise TypeError("sheet_parameters must be a SheetMetalParameters")

    source_faces = [
        kernel.face_view(face) for face in kernel.entities(shell, "Face")
    ]
    if not source_faces:
        raise ValueError("unfold requires a non-empty Shell")
    kinds = {face: kernel.surface_type(face).kind for face in source_faces}
    if not all(kind in ("plane", "cylinder") for kind in kinds.values()):
        raise ValueError("unfold only supports planes and cylinders")

    planar_faces = [face for face in source_faces if kinds[face] == "plane"]
    if not planar_faces:
        raise ValueError("unfold requires at least one planar face")

    adjacency: dict[Any, list[tuple[Any, Any]]] = {face: [] for face in source_faces}
    edges = []
    for face in source_faces:
        for edge in face.edges():
            if edge not in edges:
                edges.append(edge)
    for edge in edges:
        connected = [face for face in edge.faces() if face in adjacency]
        connected = list(dict.fromkeys(connected))
        if len(connected) > 2:
            raise ValueError("unfold doesn't support non-manifold edges")
        if len(connected) == 2:
            _require_tangent(edge, connected[0], connected[1])
            adjacency[connected[0]].append((connected[1], edge))
            adjacency[connected[1]].append((connected[0], edge))

    developments = {
        face: _develop_face(face, sheet_parameters) for face in source_faces
    }

    root = max(planar_faces, key=lambda face: face.area())
    placed = {root: developments[root]}
    queue = deque([root])
    while queue:
        parent = queue.popleft()
        for child, shared_edge in adjacency[parent]:
            if child not in placed:
                placed[child] = _place_adjacent_developed_face(
                    placed[parent], developments[child], shared_edge
                )
                queue.append(child)
                continue

            parent_points = _ordered_developed_edge_points(
                placed[parent].edges[shared_edge], shared_edge
            )
            child_points = _ordered_developed_edge_points(
                placed[child].edges[shared_edge], shared_edge
            )
            if any(
                (parent_point - child_point).length > TOLERANCE
                for parent_point, child_point in zip(parent_points, child_points)
            ):
                raise ValueError(
                    "The sheet contains a cycle that requires a cut before "
                    "unfolding. Faces that meet along an edge are sewn "
                    "together, so walls touching at a corner close one."
                )

    if len(placed) != len(source_faces):
        raise ValueError("The Shell contains disconnected face groups")

    keys = list(placed)
    result, flat_faces = _sew_developed_faces([placed[key].face for key in keys])
    if not _is_valid(result):
        raise ValueError("Unfolding produced an invalid flat Shell")

    unfolded = [
        (
            flat_face,
            _unfolded_face(key, placed[key], flat_face, sheet_parameters),
        )
        for key, flat_face in zip(keys, flat_faces)
    ]
    return result, unfolded


# ---- faces in their developed frames ----
#
# Operations that reshape a sheet's faces - reliefs, miters through bends -
# work on a face laid out flat in its development, where a profile drawn on
# the blank is an affine image, and then put the result back on the face's
# surface. A plane develops by its frame; a cylinder with x the arc length at
# its own radius and y the distance along its axis. Both are metric and
# exact, and the face's normal develops to +Z.


class _Developable:
    """The development of a planar or cylindrical face value"""

    def __init__(self, face: Any):
        self.face = face
        view = kernel.face_view(face)
        kind = view.surface_type(kernel.GEOM_TYPE_TOLERANCE).kind
        if kind == "cylinder":
            self.cylinder: _CylinderMap | None = _CylinderMap.of(view)
            self.frame = None
        elif kind == "plane":
            self.cylinder = None
            # as for a cylinder, a frame fixed by the plane alone
            origin, _, _ = _sheets.face_frame(view)  # type: ignore[misc]
            normal = _vector_of(_topods_face_normal(view))
            origin = np.dot(origin, normal) * normal
            x_dir = _sheets.default_x_dir(normal)
            self.frame = (origin, x_dir, np.cross(normal, x_dir))
        else:
            raise ValueError("only planar and cylindrical faces develop")

    def uv(self, point: Any) -> tuple[float, float]:
        """Where a point of the surface lies on the development"""
        point = _vector_of(point)
        if self.cylinder is None:
            origin, x_dir, y_dir = self.frame  # type: ignore[misc]
            return float(np.dot(point - origin, x_dir)), float(
                np.dot(point - origin, y_dir)
            )
        x, y, _ = self.cylinder.flat(self.cylinder.angle(point), point)
        return x, y

    def derivatives(self, point: Any) -> tuple[Vector, Vector]:
        """The unit directions in which u and v increase at a point"""
        if self.cylinder is None:
            _, x_dir, y_dir = self.frame  # type: ignore[misc]
            return Vector(*x_dir), Vector(*y_dir)
        cylinder = self.cylinder
        angle = cylinder.angle(_vector_of(point))
        tangent = -np.sin(angle) * cylinder.x_dir + np.cos(angle) * cylinder.y_dir
        return Vector(*(tangent * cylinder.sign)), Vector(*cylinder.axis)

    def developed(self) -> Any:
        """The face laid out flat on Plane.XY: a planar face value"""
        if self.cylinder is None:
            frame = self.frame
            return kernel.moved(
                kernel.to_free(self.face),
                kernel.inverse(_sheets.frame_matrix(frame)),  # type: ignore[arg-type]
            )
        developed, _, _ = _developed_cylinder(
            kernel.face_view(self.face), self.cylinder.radius
        )
        return developed

    def on_surface(self, developed: Any) -> Any:
        """A planar face value on Plane.XY put back on the surface: the face
        whose development it is"""
        if self.cylinder is None:
            return kernel.moved(
                kernel.to_free(developed),
                _sheets.frame_matrix(self.frame),  # type: ignore[arg-type]
            )
        cylinder = self.cylinder
        return _rolled_sheet(
            developed,
            lambda x, y: (x / (cylinder.sign * cylinder.radius), y),
            cylinder.origin,
            cylinder.axis,
            cylinder.x_dir,
            cylinder.y_dir,
            cylinder.radius,
            cylinder.sign,
        )


def _with_tolerance_of(made: Any, source: Any) -> Any:
    """A body trimmed from another, with that body's tolerance

    Trimming a surface by curves leaves a body with a much looser tolerance
    than its faces and edges hold to, and a sewing takes the tolerance of the
    first body sewn - so a sheet sewn starting from such a face is out of
    tolerance with the faces of every other one.
    """
    if made.tolerance() <= source.tolerance():
        return made
    record = json.loads(made.to_record_json())
    record["tolerance"] = json.loads(source.to_record_json())["tolerance"]
    return sc.Body.from_record_json(json.dumps(record))


def _rolled_sheet(
    flat: Any,
    to_angle: Any,
    origin: Any,
    axis: Any,
    x_dir: Any,
    y_dir: Any,
    radius: float,
    sign: float = 1.0,
) -> Any:
    """A planar face value on Plane.XY rolled onto a cylinder: ``to_angle``
    takes a flat (x, y) to (angle about the axis from ``x_dir`` toward
    ``y_dir``, distance along it) and must be affine, x giving the angle and
    y the distance. Each edge of the outline is written onto the cylinder: one
    along y becomes a line of the cylinder, one along x an arc about the axis,
    any other the curve through its rolled points. The face's normal is the
    cylinder's outward one for ``sign`` 1, inward for -1."""
    origin, axis = _vector_of(origin), _vector_of(axis)
    x_dir, y_dir = _vector_of(x_dir), _vector_of(y_dir)

    def rolled(x: float, y: float) -> tuple[float, float, float]:
        angle, along = to_angle(x, y)
        return tuple(  # type: ignore[return-value]
            origin
            + radius * (np.cos(angle) * x_dir + np.sin(angle) * y_dir)
            + along * axis
        )

    def rolled_curve(curve: Any) -> Any:
        low, high = curve.interval
        start = curve.point_at(low)
        end = curve.point_at(high)
        if kernel.curve_type(curve).kind == "line":
            if abs(start[0] - end[0]) <= 2 * TOLERANCE:
                return sc.Curve.line(rolled(*start[:2]), rolled(*end[:2]))
            if abs(start[1] - end[1]) <= 2 * TOLERANCE:
                first, _ = to_angle(start[0], start[1])
                last, along = to_angle(end[0], end[1])
                return sc.Curve.arc_about(
                    tuple(origin + along * axis),
                    tuple(axis if last > first else -axis),
                    rolled(*start[:2]),
                    rolled(*end[:2]),
                )
        points = [
            rolled(*curve.point_at(low + (high - low) * i / (_CURVE_SAMPLES - 1))[:2])
            for i in range(_CURVE_SAMPLES)
        ]
        made, _error = sc.Curve.interpolate(points, 3)
        return made

    wires = [
        sc.Wire([rolled_curve(curve) for curve in loop.curves], TOLERANCE)
        for loop in _sheets.face_loops(flat)
    ]
    (x0, y0, _), (x1, y1, _) = kernel.face_view(flat).bounding_box()
    angles = [to_angle(x, y)[0] for x in (x0, x1) for y in (y0, y1)]
    alongs = [to_angle(x, y)[1] for x in (x0, x1) for y in (y0, y1)]
    middle = (min(angles) + max(angles)) / 2
    # a cylinder to trim, its seam on the far side from the face
    seam = -(np.cos(middle) * x_dir + np.sin(middle) * y_dir)
    margin = 1.0 + max(alongs) - min(alongs)
    base = origin + (min(alongs) - margin) * axis
    carrier = sc.make_cylinder(
        radius,
        max(alongs) - min(alongs) + 2 * margin,
        placement=_sheets.frame_matrix((base, seam, np.cross(axis, seam))),
    )
    surface = next(
        face
        for face in carrier.faces()
        if face.surface_type(kernel.GEOM_TYPE_TOLERANCE).kind == "cylinder"
    )
    made = _with_tolerance_of(
        _sheets.face_on_surface(surface, wires[0], wires[1:]), carrier
    )
    # face the way asked: outward from the axis for sign 1
    view = kernel.face_view(made)
    point = _vector_of(_topods_face_position(made, 0.5, 0.5))
    radial = point - origin - np.dot(point - origin, axis) * axis
    if np.dot(_vector_of(_topods_face_normal(view)), radial) * sign < 0:
        made = _sheets.reversed_sheet(made)
    return made
