"""
build123d topology

name: silhouette.py
by:   Gumyr
date: October 20, 2026

desc:
    The silhouette of a shape as seen along a direction or from an eye point,
    and what follows from it: the faces split along their contours, the
    fragments that face the viewer, and the shadows faces and curves cast on
    a plane. Internal; the projection operations build on these.

    The contour of each face comes from the kernel's silhouette tracer, which
    walks the curves where the surface's normal is square to the line of
    sight and fits them within a millionth of the surface; a sphere's is the
    exact circle. The traced curves cover the surface's parameter box, so
    they are cut down to the face's own material. Faces are split along them
    by the kernel's merge of curves on a surface.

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

from collections import Counter
from dataclasses import dataclass
from math import sqrt
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from build123d.build_enums import GeomType
from build123d.geometry import (
    TOLERANCE,
    Axis,
    Location,
    Plane,
    Vector,
    VectorLike,
)

from .history import KEPT, MODIFIED, ShapeHistory, _key
from . import _kernel as kernel
from . import _sheets
from ._kernel import sc
from .one_d import Edge, Wire, _curve_of, _projected_along
from .shape_core import Shape, ShapeList
from .utils import find_max_dimension
from .zero_d import Vertex

if TYPE_CHECKING:  # pragma: no cover
    from .two_d import Face, Shell

_TRACE_TOLERANCE = 1e-7
"""How near the surface the kernel's silhouette tracer fits a contour"""

_ON_FACE = 1e-6
"""How near a face a point of a traced contour is to be on its material"""


def _as_face(obj: Any) -> Face:
    """The kernel face wrapped. Faces are made through the class registry
    rather than by importing ``Face``, so that this module sits below two_d
    and the Face methods built on it can import it."""
    return cast("Face", Shape.cast(obj))


@dataclass(frozen=True)
class Viewer:
    """Where a shape is seen from: along a direction (parallel) or from an
    eye point (perspective).

    Args:
        direction (Vector | None): the viewing direction, from the viewer
            toward the shape. Parallel projection.
        eye (Vector | None): the eye point. Perspective projection; the
            direction at a point of the shape runs from the eye to it.
    """

    direction: Vector | None = None
    eye: Vector | None = None

    @classmethod
    def along(cls, direction: VectorLike) -> Viewer:
        """A parallel view along ``direction``."""
        return cls(direction=Vector(direction).normalized())

    @classmethod
    def at(cls, eye: VectorLike) -> Viewer:
        """A perspective view from ``eye``."""
        return cls(eye=Vector(eye))

    def __post_init__(self):
        if (self.direction is None) == (self.eye is None):
            raise ValueError("one of direction or eye must be given")

    def direction_at(self, point: VectorLike) -> Vector:
        """The viewing direction through ``point``, toward the shape."""
        if self.direction is not None:
            return self.direction
        assert self.eye is not None
        return (Vector(point) - self.eye).normalized()


def contour_edges(face: Face, viewer: Viewer) -> ShapeList[Edge]:
    """The contour of ``face`` for the view, as edges on its surface.

    The contour is where the surface normal is perpendicular to the viewing
    direction. The kernel's silhouette tracer walks it over the surface's
    parameter box and fits each curve within a millionth of the surface; the
    curves are then cut down to the face's material, so that a hole in the
    face takes its part of the contour with it. A sphere's contour is a
    circle and is built as one. A plane has none.
    """
    if face.is_empty or face.is_planar is not None:
        return ShapeList()
    view = kernel.face_view(face.wrapped)
    exact = _sphere_contour(view, viewer)
    if exact is not None:
        curves = exact
    else:
        if viewer.direction is not None:
            looking, perspective = tuple(viewer.direction), False
        else:
            assert viewer.eye is not None
            looking, perspective = tuple(viewer.eye), True
        curves = sc.face_silhouette_curves(
            view.body, view.index, looking, perspective, _TRACE_TOLERANCE
        )
    edges: ShapeList[Edge] = ShapeList()
    for curve in curves:
        for piece in _on_the_face(view, curve):
            edges.append(Edge(piece))
    return edges


def _sphere_contour(view: Any, viewer: Viewer) -> list[Any] | None:
    """The contour of a spherical face, the circle where the cone of sight
    touches the sphere; None for any other surface or an eye inside it"""
    found = view.surface_type(1e-9)
    if found.kind != "sphere" or found.origin is None or found.radius is None:
        return None
    centre = np.asarray(found.origin, dtype=float)
    radius = float(found.radius)
    if viewer.direction is not None:
        normal = np.asarray(tuple(viewer.direction), dtype=float)
        middle, ring = centre, radius
    else:
        assert viewer.eye is not None
        offset = np.asarray(tuple(viewer.eye), dtype=float) - centre
        distance = float(np.linalg.norm(offset))
        if distance <= radius * (1 + 1e-9):
            return None
        normal = offset / distance
        middle = centre + normal * (radius * radius / distance)
        ring = radius * sqrt(1 - (radius / distance) ** 2)
    normal = normal / np.linalg.norm(normal)
    x_dir = np.cross(normal, (0.0, 0.0, 1.0))
    if np.linalg.norm(x_dir) < 1e-9:
        x_dir = np.cross(normal, (1.0, 0.0, 0.0))
    x_dir /= np.linalg.norm(x_dir)
    return [sc.Curve.circle(tuple(middle), tuple(normal), tuple(x_dir), ring)]


def _on_the_face(view: Any, curve: Any) -> list[Any]:
    """The pieces of a curve on a face's surface that lie on its material

    The curve is sampled, the runs of samples on the face kept, and each end
    of a run found by bisection where the curve leaves the face.
    """
    low, high = curve.interval
    count = 64

    def on(t: float) -> bool:
        return view.project_point(curve.point_at(t), _ON_FACE) is not None

    params = [low + (high - low) * i / count for i in range(count + 1)]
    inside = [on(t) for t in params]
    if all(inside):
        return [curve]
    pieces = []
    i = 0
    while i <= count:
        if not inside[i]:
            i += 1
            continue
        j = i
        while j + 1 <= count and inside[j + 1]:
            j += 1
        start = params[i] if i == 0 else _boundary(on, params[i - 1], params[i])
        end = params[j] if j == count else _boundary(on, params[j + 1], params[j])
        if end - start > 1e-9 * (high - low):
            pieces.append(curve.trimmed(start, end))
        i = j + 1
    if len(pieces) > 1 and inside[0] and inside[-1] and curve.is_closed():
        # a closed curve whose seam is on the face: its first and last runs
        # are one piece
        first, last = pieces[0], pieces.pop()
        pieces[0] = last.joined(first)
    return pieces


def _boundary(on: Any, outside: float, inside: float) -> float:
    """Where between two parameters, one off the face and one on it, the
    curve crosses the face's boundary"""
    for _ in range(50):
        middle = (outside + inside) / 2
        if on(middle):
            inside = middle
        else:
            outside = middle
    return inside


def silhouette_edges(face: Face, viewer: Viewer) -> ShapeList[Edge]:
    """The silhouette of ``face`` for the view: its contour edges, less any
    running along an edge the face already has.

    A face whose normal turns through the viewing direction but received no
    contour is a kernel failure the caller cannot recover from, and raises.

    Raises:
        RuntimeError: a face that should carry a contour has none
    """
    edges = _off_the_boundary(face, contour_edges(face, viewer))
    if not edges and _normal_turns_through(face, viewer):
        raise RuntimeError(
            f"a {face.geom_type.name} face turns through the viewing direction "
            "but the kernel found no contour on it"
        )
    return edges


_ALONG_THE_BOUNDARY = 10 * TOLERANCE
"""How near its boundary a contour edge runs along it: the traced contour and
a B-spline face's own edges are each fitted within a tolerance, and on a
fitted surface they part by a few of them"""


def _off_the_boundary(face: Face, edges: ShapeList[Edge]) -> ShapeList[Edge]:
    """The contour edges that do not run along an edge the face already has,
    as the silhouette of a fragment split along it does: there is nothing to
    split there. A sliver of contour shorter than a hundred tolerances,
    where the contour meets the boundary, is noise of the clipping and is
    left out too"""
    boundary = face.edges()
    kept: ShapeList[Edge] = ShapeList()
    for edge in edges:
        if edge.length < 100 * TOLERANCE:
            continue
        on_boundary = bool(boundary) and all(
            min(bound.distance_to(edge.position_at(t)) for bound in boundary)
            < _ALONG_THE_BOUNDARY
            for t in (0.0, 0.25, 0.5, 0.75, 1.0)
        )
        if not on_boundary:
            kept.append(edge)
    return kept


_GRAZING = 1e-3
"""A normal this nearly perpendicular to the view is taken as perpendicular"""


def _poles(face: Face) -> list[Vector]:
    """The points of a face's surface where it has no normal: a sphere's
    poles and a cone's apex"""
    found = kernel.surface_type(face.wrapped)
    if found.kind == "sphere" and found.origin and found.axis and found.radius:
        centre, axis = Vector(found.origin), Vector(found.axis)
        return [centre + axis * found.radius, centre - axis * found.radius]
    if found.kind == "cone" and found.apex is not None:
        return [Vector(found.apex)]
    return []


def _normal_turns_through(face: Face, viewer: Viewer) -> bool:
    """Does the face's normal change sign against the viewing direction?

    Tested at the face's vertices, edge midpoints and interior point and over
    a grid of its parameters. A planar face never turns.
    """
    if face.is_planar is not None:
        return False
    signs: set[bool] = set()
    poles = _poles(face)

    def note(normal: Vector, point: Vector) -> None:
        # Along an edge that is itself the contour the normal is perpendicular
        # to the view, up to the noise of the surface's evaluation
        along = normal.dot(viewer.direction_at(point))
        if abs(along) > _GRAZING:
            signs.add(along > 0)

    def on_a_pole(point: Vector) -> bool:
        return any((point - pole).length < TOLERANCE for pole in poles)

    anchors = [face.interior_point()] + [
        edge.position_at(t) for edge in face.edges() for t in (0.0, 0.5, 1.0)
    ]
    for point in anchors:
        if not on_a_pole(point):
            note(face.normal_at(point), point)
    count = 12
    for i in range(count + 1):
        for j in range(count + 1):
            u, v = i / count, j / count
            if face.is_inside(u, v):
                point = face.position_at(u, v)
                if not on_a_pole(point):
                    note(face.normal_at(u, v), point)
    return len(signs) == 2


def _probe(face: Any) -> np.ndarray:
    """A point on a face view's material, away from its boundary"""
    return np.asarray(tuple(_as_face(face).interior_point()), dtype=float)


def _face_at(body: Any, point: np.ndarray) -> Any:
    """The face of a body a point lies on"""
    best, nearest = None, None
    for face in body.faces():
        distance = sc.face_closest_point(face.body, face.index, tuple(point))[1]
        if nearest is None or distance < nearest:
            best, nearest = face, distance
    assert best is not None
    return best


def _split_units(shape: Shape) -> list[tuple[Any, list[Any] | None]]:
    """The bodies to split for a shape, each with the faces of it to split,
    or None for all of them. A face that cannot be taken out of its body on
    its own, the only face of a closed body such as a sphere's, is split in
    its body."""
    units: list[tuple[Any, list[Any] | None]] = []
    for item in kernel.top_level(shape.wrapped):
        if isinstance(item, kernel.FaceView):
            try:
                units.append((kernel.to_free(item), None))
            except kernel.KernelGapError:
                units.append((item.body, [item]))
            continue
        units.extend((body, None) for body in kernel.bodies(item, "split by silhouette"))
    return units


def split_by_silhouette(shape: Shape, viewer: Viewer) -> tuple[Shape, ShapeHistory]:
    """``shape`` with each face split along its contour, and the record of
    which face became which fragments.

    A face with no contour is left as it is. Each face is cut along its
    contour edges by the kernel's merge of curves on a surface, face by face
    in a copy of its body.
    """
    if shape.is_empty:
        return shape, ShapeHistory(before=[shape.wrapped])
    results: list[Any] = []
    step: dict[Any, list[tuple[Any, str]]] = {}
    changed = False
    for body, selected in _split_units(shape):
        originals = list(body.faces()) if selected is None else selected
        cuts = {}
        for original in originals:
            edges = silhouette_edges(_as_face(original), viewer)
            if edges:
                cuts[original] = (_probe(original), [_curve_of(e.wrapped) for e in edges])
        if not cuts:
            results.extend([body] if selected is None else selected)
            continue
        current = body
        for original, (probe, curves) in cuts.items():
            target = _face_at(current, probe)
            try:
                current, _regions = sc.split_face_by_curves(
                    current, target.index, curves, 1e-6
                )
            except kernel.KernelError as error:
                raise RuntimeError(
                    f"a {_as_face(original).geom_type.name} face could not be "
                    f"split along its silhouette: {error}"
                ) from error
        changed = True
        fragments = []
        for face in current.faces():
            source = _face_at(body, _probe(face))
            if selected is None or source in selected:
                step[_key(face)] = [(source, MODIFIED if source in cuts else KEPT)]
                fragments.append(face)
        results.extend([current] if selected is None else fragments)
    if not changed:
        return shape, ShapeHistory(before=[shape.wrapped])
    value = results[0] if len(results) == 1 else kernel.Group(results)
    return Shape.cast(value), ShapeHistory([step], before=[shape.wrapped])


def front_facing(faces: ShapeList[Face], viewer: Viewer) -> ShapeList[Face]:
    """The faces that look toward the viewer: the normal has a component
    against the viewing direction. A face seen edge-on, its normal
    perpendicular to the view but for noise, looks neither way.

    A face split along the silhouette looks one way all over, so a curved one
    is judged where its normal lies most nearly along the view. Its interior
    point alone can lie beside the silhouette, where the normal is all but
    perpendicular to the view: half a sphere seen from a degree off its
    equator would look neither way.
    """
    kept: ShapeList[Face] = ShapeList()
    for face in faces:
        point = face.interior_point()
        most = face.normal_at(point).dot(viewer.direction_at(point))
        if face.is_planar is None:
            for u, v in ((u, v) for u in (0.2, 0.5, 0.8) for v in (0.2, 0.5, 0.8)):
                if face.is_inside(u, v):
                    along = face.normal_at(u, v).dot(
                        viewer.direction_at(face.position_at(u, v))
                    )
                    most = max(most, along, key=abs)
        if most < -_GRAZING:
            kept.append(face)
    return kept


def visible_faces(shape: Shape, viewer: Viewer) -> ShapeList[Face]:
    """The faces of ``shape``, split along its silhouette, that look toward
    the viewer; the surfaces a viewer could see, before one hides another."""
    split, _ = split_by_silhouette(shape, viewer)
    return front_facing(split.faces(), viewer)


def _edge_on(face: Face, direction: VectorLike, tolerance: float = TOLERANCE) -> bool:
    """Whether a face casts no shadow along a direction.

    Only a surface swept along the direction has its normal perpendicular to
    it everywhere: a plane containing the direction, a cylinder with its axis
    along it, or a linear extrusion swept along it. Every other surface tilts
    somewhere and casts a shadow there, so it is never edge-on. The normal of
    a curved face is tested over a grid of the face's parameters, to within
    ``tolerance``: a fitted surface is edge-on only within its fit.
    """
    if face.is_empty:
        return False
    direction = Vector(direction).normalized()
    plane = face.is_planar
    if plane is not None:
        return abs(plane.z_dir.dot(direction)) < TOLERANCE
    view = kernel.face_view(face.wrapped)
    (u0, u1), (v0, v1) = view.uv_bounds()
    count = 8
    for i in range(count + 1):
        for j in range(count + 1):
            normal = view.normal_at(
                u0 + (u1 - u0) * i / count, v0 + (v1 - v0) * j / count
            )
            if abs(Vector(*normal).dot(direction)) > tolerance:
                return False
    return True


def _extruded(face: Face, vector: Vector) -> Shape:
    """A face swept straight along a vector into a solid

    A curved face is closed off by its own copy moved along the vector and the
    sheets its boundary edges sweep, sewn into a solid; a seam edge, which the
    face meets on both sides, sweeps nothing. The face must not fold back on
    itself along the vector, as no fragment split along its silhouette does.
    """
    from .three_d import Solid  # pylint: disable=import-outside-toplevel

    if face.is_planar is not None:
        return Solid.extrude(face, vector)
    view = kernel.face_view(face.wrapped)
    sheets: list[Any] = [face.wrapped, face.moved(Location(vector)).wrapped]
    for loop in view.loops():
        uses = Counter(edge.index for edge in loop)
        sheets.extend(
            _sheets.extruded(edge, tuple(vector)) for edge in loop if uses[edge.index] == 1
        )
    bodies = [body for sheet in sheets for body in kernel.bodies(sheet, "extrude")]
    try:
        sewn, closed, _open = sc.sew(bodies, TOLERANCE)
    except kernel.KernelError as error:
        raise RuntimeError(f"Unable to extrude a curved face: {error}") from error
    if not closed:
        raise RuntimeError("Unable to extrude a curved face: its sides do not close")
    return Shape.cast(sewn)


def _project_profile_by_extrusion(
    profile: Face, target: Shape, direction: VectorLike, keep_edge_on: bool = False
) -> ShapeList[Face | Shell]:
    """The regions of a target's surface that a profile covers when swept along a
    direction, nearest first.

    The profile is extruded far enough to pass right through the target and the
    extrusion is intersected with the target. The faces of the result that lie
    on the target's surface, whether the boolean trimmed them or left them
    whole inside the column, are sewn into the surfaces the column passes
    through, one Face or Shell each, and ordered by distance along
    ``direction`` from the profile. This is the core of
    :meth:`Face.project_to_shape`.

    A target face lying along the direction, inside the column or on its wall,
    has no area for a projection to land on, and sewing joins the surfaces on
    either side of it into one region. Such faces are dropped unless
    ``keep_edge_on`` asks for them.

    Args:
        profile (Face): the face swept along the direction
        target (Shape): the shape whose surface is sampled
        direction (VectorLike): the sweep direction; only surfaces ahead of the
            profile are found
        keep_edge_on (bool, optional): keep the target faces lying along the
            direction. Defaults to False.

    Raises:
        TypeError: the target is a Vertex

    Returns:
        ShapeList[Face | Shell]: the surfaces met, nearest first; empty when the
        column misses the target
    """
    if isinstance(target, Vertex):
        raise TypeError("projection to a vertex is not supported")
    direction = Vector(direction)
    max_dimension = find_max_dimension([profile, target])
    extrusion = _extruded(profile, direction.normalized() * max_dimension)
    common = target.intersect(extrusion)
    if common is None:
        return ShapeList()
    common_faces = (
        [face for piece in common for face in piece.faces()]
        if isinstance(common, list)
        else common.faces()
    )
    surfaces = [f for f in target.faces() if not f.is_empty]
    # Whatever the column covers lies within it. A column too thin for the
    # kernel, swept from a sliver lying nearly along the direction, could come
    # back with a whole face of the target instead, which is no projection
    column = extrusion.bounding_box(optimal=False)
    target_faces: list[Face] = []
    for face in common_faces:
        if face.area < TOLERANCE**2:
            continue
        probe = face.interior_point()
        if not any(surface.distance_to(probe) < TOLERANCE for surface in surfaces):
            continue
        if not keep_edge_on and _edge_on(face, direction):
            continue
        if not column.covers(face.bounding_box()):
            continue
        target_faces.append(face)
    if not target_faces:
        return ShapeList()

    from .two_d import Face as FaceClass  # pylint: disable=import-outside-toplevel
    from .two_d import Shell as ShellClass  # pylint: disable=import-outside-toplevel

    regions: ShapeList[Face | Shell] = ShapeList()
    groups = (
        [ShapeList(target_faces)]
        if len(target_faces) == 1
        else FaceClass.sew_faces(target_faces)
    )
    for group in groups:
        if len(group) == 1:
            regions.append(group[0])
        else:
            regions.append(ShellClass(list(group)))
    return regions.sort_by(Axis(profile.center(), direction))


def _as_one_shape(faces: ShapeList[Face]) -> Shape:
    """The faces bundled as a single shape, for operations that take one"""
    return Shape.cast(kernel.Group(f.wrapped for f in faces))


def _shadows(faces: ShapeList[Face], direction: Vector, reach: float) -> list[Shape]:
    """The volume behind each face along the direction, as far as ``reach``:
    what the face hides from a viewer looking along the direction."""
    return [_extruded(face, direction * reach) for face in faces]


def visible_regions(
    profile: Face, target: Shape, direction: VectorLike
) -> ShapeList[Face]:
    """The parts of ``target``'s surface that ``profile`` covers and that a
    viewer behind the profile, looking along ``direction``, sees.

    The target is split along its silhouette and only the faces looking back
    at the viewer are projected onto; of the regions found, each loses what
    lies in the shadow another casts along the direction. Nearest first.
    """
    viewer = Viewer.along(direction)
    assert viewer.direction is not None
    front = visible_faces(target, viewer)
    if not front:
        return ShapeList()
    regions = _project_profile_by_extrusion(
        profile, _as_one_shape(front), viewer.direction
    )
    faces = ShapeList(face for region in regions for face in region.faces())
    reach = find_max_dimension([profile, target])
    shadows = _shadows(faces, viewer.direction, reach)
    kept: ShapeList[Face] = ShapeList()
    for index, face in enumerate(faces):
        others = [shadow for other, shadow in enumerate(shadows) if other != index]
        remain: Shape = face.cut(*others) if others else face
        kept.extend(piece for piece in remain.faces() if piece.area > TOLERANCE)
    return kept.sort_by(Axis(profile.center(), viewer.direction))


def visible_curves(
    curve: Wire, target: Shape, direction: VectorLike
) -> ShapeList[Wire]:
    """The projection of ``curve`` onto the parts of ``target`` a viewer
    behind the curve, looking along ``direction``, sees.

    The curve is projected onto the faces of the target that look back at
    the viewer, and each piece loses what lies in the shadow of any other
    such face.
    """
    viewer = Viewer.along(direction)
    assert viewer.direction is not None
    front = visible_faces(target, viewer)
    if not front:
        return ShapeList()
    # The kernel projects a curve both ways along the direction; only what
    # lies ahead of the curve is in view
    pieces = [
        piece
        for piece in curve.project_to_shape(
            _as_one_shape(front), direction=viewer.direction
        )
        if (piece.center() - curve.center()).dot(viewer.direction) >= 0
    ]
    reach = find_max_dimension([curve, target])
    shadows = _shadows(front, viewer.direction, reach)
    kept_edges: list[Edge] = []
    for edge in (edge for piece in pieces for edge in piece.edges()):
        middle = edge.position_at(0.5)
        distances = [face.distance_to(middle) for face in front]
        host = distances.index(min(distances))
        others = [shadow for index, shadow in enumerate(shadows) if index != host]
        remain: Shape = edge.cut(*others) if others else edge
        kept_edges.extend(piece for piece in remain.edges() if piece.length > TOLERANCE)
    return ShapeList(Wire.combine(kept_edges)) if kept_edges else ShapeList()


def silhouette_on_plane(shape: Shape, plane: Plane) -> ShapeList[Face]:
    """The silhouette of ``shape`` on ``plane``, seen from the shape's side:
    the faces that look toward the plane, projected onto it and fused.

    Returns:
        ShapeList[Face]: planar faces lying in ``plane``, holes included
    """
    from .two_d import Face as FaceClass  # pylint: disable=import-outside-toplevel

    above = plane.to_local_coords(shape.center()).Z > 0
    direction = -plane.z_dir if above else plane.z_dir
    front = visible_faces(shape, Viewer.along(direction))
    if not front:
        return ShapeList()
    # Project onto a screen behind the whole shape, so that no part of it is
    # already past the plane, and move the result back onto the plane
    footprint = plane.to_local_coords(shape).bounding_box(optimal=False)
    depth = footprint.min.Z - 1 if above else footprint.max.Z + 1
    width, height = 2 * footprint.size.X + 1, 2 * footprint.size.Y + 1
    screen = plane.from_local_coords(
        FaceClass.make_rect(width, height).moved(
            Location((footprint.center().X, footprint.center().Y, depth))
        )
    )
    flat = [
        face
        for fragment in front
        for region in _project_profile_by_extrusion(fragment, screen, direction)
        for face in region.faces()
    ]
    if not flat:
        return ShapeList()
    union = flat[0].fuse(*flat[1:]).clean() if len(flat) > 1 else flat[0]
    return union.moved(Location(plane.z_dir * -depth)).faces()


def face_shadow(face: Face, screen: Face, direction: Vector) -> ShapeList[Face]:
    """The shadow a face casts on a screen along a direction.

    A curved face can fold back on itself along the direction, in which case
    sweeping it as one piece self-intersects and yields nothing. The face is
    split along its silhouette, where its normal turns through the direction,
    each fragment is swept onto the screen, and the shadows are fused. Unlike
    a body, a lone face has no hidden side: every fragment casts a shadow,
    except one edge-on to the direction, which has no area to cast.
    """
    if face.is_planar is not None:
        fragments: list[Face] = [face]
    else:
        pieces, _ = split_by_silhouette(face, Viewer.along(direction))
        fragments = list(pieces.faces())
    shadows = [
        piece
        for fragment in fragments
        if not _edge_on(fragment, direction)
        for piece in fragment.project_to_shape(screen, direction).faces()
    ]
    if len(shadows) > 1:
        return shadows[0].fuse(*shadows[1:]).clean().faces()
    return ShapeList(shadows)


def _ordered_in_plane(local: Vector) -> tuple[float, float]:
    """Sort key placing points along a plane's x then y direction, with noise
    below the tolerance ignored."""
    return (
        round(local.X / TOLERANCE) * TOLERANCE,
        round(local.Y / TOLERANCE) * TOLERANCE,
    )


def curve_shadow(edge: Edge, plane: Plane, direction: Vector) -> list[Edge]:
    """The shadow an edge casts on a plane along a direction.

    The curve itself is projected onto the plane, so a shadow that crosses
    itself is no obstacle. A planar curve whose plane contains the direction
    is edge-on and would retrace itself on the plane; its shadow is the
    segment spanning its extent across the direction. A curve parallel to
    the direction casts no shadow.
    """
    curve_plane = edge.common_plane()
    if curve_plane is not None and abs(curve_plane.z_dir.dot(direction)) < TOLERANCE:
        across = curve_plane.z_dir.cross(direction).normalized()
        frame = Plane(edge.position_at(0), x_dir=across, z_dir=direction)
        extent = frame.to_local_coords(edge).bounding_box(optimal=True)
        if extent.size.X < TOLERANCE:
            return []
        edge = Edge.make_line(
            frame.from_local_coords(Vector(extent.min.X, 0, 0)),
            frame.from_local_coords(Vector(extent.max.X, 0, 0)),
        )
    try:
        shadow = Edge(
            _projected_along(
                _curve_of(edge.wrapped), plane.origin, plane.z_dir, direction
            )
        )
    except kernel.KernelError:
        return []  # the curve collapsed to a point
    if shadow.length < TOLERANCE:
        return []
    if shadow.geom_type == GeomType.LINE:
        # Collinear shadows only fuse into one when they run the same way, so
        # every line runs along the plane's x then y direction
        ends = [shadow.position_at(0), shadow.position_at(1)]
        ends.sort(key=lambda pnt: _ordered_in_plane(plane.to_local_coords(pnt)))
        shadow = Edge.make_line(*ends)
    return [shadow]
