"""Where shapes meet: the curves along which faces cross, the points where
they touch, and where an edge meets a face

The curves and touching points of two faces come from the kernel's face/face
intersection (``sc.face_intersections``), which trims them to both faces.
Where a curve meets a face is found from the face's closest points along the
curve: stretches where the curve stays on the face, and the points where its
distance to the face has a minimum of zero (it crosses or touches the face).

An infinite ``Axis`` or ``Plane`` cannot be held by the kernel; where one
meets a bounded shape it is stood in for by a stretch of it, or a square of
it, that reaches past the whole shape (``bounded``), which meets the shape
exactly where the infinite one does.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
from scipy.optimize import minimize_scalar

from build123d.geometry import Axis, Plane, Vector

from . import _kernel as kernel
from ._kernel import gap, sc

Point = tuple[float, float, float]

#: Samples taken along a curve to find where it meets a face
CURVE_SAMPLES = 65


def bounded(obj: Any, reach: Any) -> Any:
    """``obj`` as a Shape; an Axis or a Plane as a stretch or a square of it
    that reaches past the whole of the shape ``reach``"""
    # pylint: disable=import-outside-toplevel
    from .one_d import _axis_edge
    from .shape_core import Shape
    from .two_d import Face

    if isinstance(obj, Axis):
        return _axis_edge(obj, reach)
    if isinstance(obj, Plane):
        box = reach.bounding_box(optimal=False)
        center = Vector(box.center())
        origin = Vector(obj.origin)
        normal = obj.z_dir
        foot = center - normal * (center - origin).dot(normal)
        size = 2 * (box.diagonal + (foot - origin).length + 1.0)
        square = Plane(origin=foot, x_dir=obj.x_dir, z_dir=obj.z_dir)
        return Face.make_rect(size, size, square)
    return Shape.as_shape(obj)


def face_views(shape: Any) -> list[sc.Face]:
    """The kernel face views of a Face's or a Shell's faces"""
    return [kernel.face_view(face.wrapped) for face in shape.faces()]


def _box_of(view: sc.Face) -> tuple[np.ndarray, np.ndarray]:
    low, high = view.bounding_box()
    return np.asarray(low, dtype=float), np.asarray(high, dtype=float)


def _boxes_meet(first: tuple, second: tuple, tolerance: float) -> bool:
    return bool(
        np.all(first[0] <= second[1] + tolerance)
        and np.all(second[0] <= first[1] + tolerance)
    )


def _samples(curve: Any, count: int = 5) -> np.ndarray:
    low, high = curve.interval
    return np.asarray(
        [curve.point_at(float(t)) for t in np.linspace(low, high, count)], dtype=float
    )


def same_curve(first: Any, second: Any, tolerance: float) -> bool:
    """Do two curves run between the same points along the same path (either
    way round)"""
    a, b = _samples(first), _samples(second)
    reach = max(tolerance, 1e-6) * 10
    return bool(
        np.all(np.linalg.norm(a - b, axis=1) <= reach)
        or np.all(np.linalg.norm(a - b[::-1], axis=1) <= reach)
    )


def unique_points(points: Iterable[Point], tolerance: float) -> list[Point]:
    """The points, each kept once"""
    kept: list[Point] = []
    for point in points:
        if all(np.linalg.norm(np.subtract(point, k)) > tolerance for k in kept):
            kept.append(tuple(float(c) for c in point))
    return kept


def face_crossings(
    first: Any, second: Any, tolerance: float
) -> tuple[list[Any], list[Point]]:
    """Where the faces of two Faces or Shells meet

    Returns:
        the free curves along which they meet, each once, and the isolated
        points where they touch without crossing
    """
    curves: list[Any] = []
    points: list[Point] = []
    seconds = [(view, _box_of(view)) for view in face_views(second)]
    for view in face_views(first):
        box = _box_of(view)
        for other, other_box in seconds:
            if not _boxes_meet(box, other_box, tolerance):
                continue
            try:
                found, touching = sc.face_intersections(
                    view.body, view.index, other.body, other.index
                )
            except kernel.KernelGapError:
                raise
            except kernel.KernelError as err:
                raise gap("section", f"where two faces meet ({err})") from err
            if _is_planar(view) and _is_planar(other):
                along: list[Any] = []
            else:
                # the kernel leaves out where a curved face ends on the other
                along = _edges_on_face(view, other, tolerance) + _edges_on_face(
                    other, view, tolerance
                )
            for curve in list(found) + along:
                middle = _point_curve(curve, tolerance)
                if middle is not None:
                    # where the faces only touch the kernel may give a curve
                    # of no length: a point where they touch
                    points.append(middle)
                elif not any(_covered(curve, kept, tolerance) for kept in curves):
                    curves.append(curve)
            points.extend(touching)
    return curves, unique_points(points, max(tolerance, 1e-7))


def _point_curve(curve: Any, tolerance: float) -> Point | None:
    """The point a curve stays at, if it has no length within ``tolerance``"""
    samples = _samples(curve)
    middle = samples[len(samples) // 2]
    if np.max(np.linalg.norm(samples - middle, axis=1)) > max(tolerance, 1e-7):
        return None
    return tuple(float(c) for c in middle)


def _is_planar(view: sc.Face) -> bool:
    return kernel.surface_type(view).kind == "plane"


def _covered(curve: Any, other: Any, tolerance: float) -> bool:
    """Does a curve lie along another"""
    reach = max(tolerance, 1e-6) * 10
    return all(other.closest_point(tuple(p))[2] <= reach for p in _samples(curve))


def _edges_on_face(view: sc.Face, other: sc.Face, tolerance: float) -> list[Any]:
    """The stretches of a face's edges that lie on another face"""
    from ._sheets import curve_on_planar_face  # pylint: disable=import-outside-toplevel

    found: list[Any] = []
    box = _box_of(other)
    reach = max(tolerance, 1e-7)
    planar = _is_planar(other)
    sheet = None if planar else _sheet_of(other)
    for edge in view.edges():
        curve = edge.to_curve()
        low, high = curve.bounding_box()
        if not _boxes_meet((np.asarray(low), np.asarray(high)), box, reach):
            continue
        if planar:
            pieces = curve_on_planar_face(other, curve, reach)[0]
        else:
            pieces = curve_face_contacts(curve, sheet, reach)[0]
        found.extend(pieces)
    return found


def _distance_along(curve: Any, sheet: Any) -> Any:
    def distance(t: float) -> float:
        return sheet.closest_point(curve.point_at(float(t)))[1]

    return distance


def curve_face_contacts(
    curve: Any, sheet: Any, tolerance: float
) -> tuple[list[Any], list[Point]]:
    """Where a free curve meets a face, given as a one-face sheet body

    Returns:
        the pieces of the curve lying on the face, and the points where it
        crosses or touches the face elsewhere
    """
    distance = _distance_along(curve, sheet)
    low, high = curve.interval
    params = np.linspace(low, high, CURVE_SAMPLES)
    gaps = np.asarray([distance(t) for t in params])
    on = gaps <= tolerance
    pieces: list[Any] = []
    points: list[Point] = []

    def edge_of_run(inside: float, outside: float) -> float:
        """Where the curve leaves the face between two parameters"""
        for _ in range(60):
            middle = (inside + outside) / 2
            if distance(middle) <= tolerance:
                inside = middle
            else:
                outside = middle
        return inside

    index = 0
    count = len(params)
    while index < count:
        if on[index]:
            end = index
            while end + 1 < count and on[end + 1]:
                end += 1
            start_t = params[index] if index == 0 else edge_of_run(
                params[index], params[index - 1]
            )
            end_t = params[end] if end == count - 1 else edge_of_run(
                params[end], params[end + 1]
            )
            if end > index and end_t - start_t > 1e-9 * max(1.0, high - low):
                pieces.append(
                    curve
                    if (start_t, end_t) == (low, high)
                    else curve.trimmed(float(start_t), float(end_t))
                )
            else:
                found = minimize_scalar(
                    distance,
                    bounds=(params[max(index - 1, 0)], params[min(index + 1, count - 1)]),
                    method="bounded",
                    options={"xatol": 1e-12},
                )
                where = float(found.x) if found.fun <= gaps[index] else params[index]
                points.append(tuple(curve.point_at(float(where))))
            index = end + 1
            continue
        # a minimum between samples that may reach the face
        before = gaps[index - 1] if index > 0 else np.inf
        after = gaps[index + 1] if index + 1 < count else np.inf
        if gaps[index] <= before and gaps[index] <= after:
            found = minimize_scalar(
                distance,
                bounds=(params[max(index - 1, 0)], params[min(index + 1, count - 1)]),
                method="bounded",
                options={"xatol": 1e-12},
            )
            if found.fun <= tolerance:
                points.append(tuple(curve.point_at(float(found.x))))
        index += 1
    # points at the ends of pieces are part of them
    points = [
        p
        for p in unique_points(points, max(tolerance, 1e-7))
        if not any(
            piece.closest_point(p)[2] <= max(tolerance, 1e-7) for piece in pieces
        )
    ]
    return pieces, points


def _sheet_of(view: sc.Face) -> Any:
    """A face as a body whose boundary is that face alone"""
    if len(view.body.faces()) == 1:
        return view.body  # the only face of a body: a sheet, or a closed one
    return view.to_sheet()


def curves_face_contacts(
    curves: Iterable[Any], faces: Iterable[Any], tolerance: float
) -> tuple[list[Any], list[Point]]:
    """:func:`curve_face_contacts` of several curves with several Faces"""
    pieces: list[Any] = []
    points: list[Point] = []
    curves = list(curves)
    for view in (kernel.face_view(face.wrapped) for face in faces):
        box = _box_of(view)
        sheet = _sheet_of(view)
        for curve in curves:
            low, high = curve.bounding_box()
            if not _boxes_meet(
                (np.asarray(low), np.asarray(high)), box, max(tolerance, 1e-7)
            ):
                continue
            found, touching = curve_face_contacts(curve, sheet, tolerance)
            for piece in found:
                if not any(same_curve(piece, kept, tolerance) for kept in pieces):
                    pieces.append(piece)
            points.extend(touching)
    reach = max(tolerance, 1e-7)
    points = [
        p
        for p in unique_points(points, reach)
        if not any(piece.closest_point(p)[2] <= reach for piece in pieces)
    ]
    return pieces, points
