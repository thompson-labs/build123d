"""
build123d topology

name: uv_write.py
by:   Gumyr
date: September 19, 2026

desc:

    Write flat shapes into a face's parameter space.

    A planar Edge, Wire or Face drawn on Plane.XY is mapped into the (u, v)
    parameters of a target face and rebuilt there as edges and faces lying on
    its surface.

    The parameters are the surface's analytic ones, whatever form the kernel
    stores it in: a plane's are coordinates in its frame, a cylinder's the
    angle about its axis and the height along it, a cone's the angle and the
    distance along a generatrix from its reference circle, a sphere's the
    longitude and latitude and a torus's the angles about its axis and about
    its tube. Each angle is measured from the surface's seam, so its own
    range is [0, 2 pi). Any other surface is written in the kernel's own
    parameters.

    A UVFrame is a flat coordinate system laid onto a face at a Location:
    the flat origin lands on the location's position and the flat x axis runs
    along its x direction. Behind the frame is a map from flat (x, y) to
    (u, v), of one of two kinds:

    * a Matrix, for surfaces whose development is affine. A plane's map is
      rigid; a cylinder's is the isometry that unrolls it, with u running at
      1/radius per unit of arc. The image of any curve is exact: the poles of
      its NURBS form are transformed, as NURBS are affinely invariant.
    * a callable, for anything else. A cone unrolls exactly into a sector
      about its apex, a sphere takes an azimuthal equidistant projection
      about the origin, and every other surface takes its exponential map:
      a flat point at bearing b and distance d lands d along the geodesic
      that leaves the origin at bearing b, found by integrating the geodesic
      equation. That is the same construction as the sphere's projection,
      and on a developable surface it is the exact unrolling. The image of
      a curve is interpolated through mapped samples and refined until its
      3D error is under a tolerance.

    The mapped shape is first laid out on the uv plane, Plane.XY with x as u
    and y as v, as a planar shape in its own right. Its edges are then put on
    the surface: a span along one parameter is the surface's own line or
    circle there, exactly; on a plane every curve is exact; any other curve
    is interpolated in 3D through points of the surface at its parameters
    and refined until it is within a tenth of a micron of them. A face is
    cut out of a copy of the surface along those curves by the kernel, a
    copy whose seam lies where the face does not, so a face across the seam
    of a periodic surface comes back whole.

    A face that goes exactly once round the surface, a band about a
    cylinder, meets itself along its two sides; the copy it is cut from has
    its seam there, and the face keeps that as its seam edge.

    A face spanning more than a whole turn may do so without meeting itself
    when it is sheared along the surface, as a helical band is, and is then
    cut along the seam into one face per period it reaches into; the pieces
    meet along the seam, so once thickened they are best joined into one
    tool before a boolean with the target solid. A wire standing alone is cut
    at the seam too and gets a vertex where it crosses. A shape that would
    overlap itself once wrapped, or one reaching a pole, is refused.

    The frame writes edges, wires and faces, and can punch an outline into
    the face it sits on.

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

import itertools
import json
from collections.abc import Callable, Sequence
from functools import cache
from math import asin, atan2, ceil, cos, floor, hypot, pi, sin
from typing import TYPE_CHECKING, Any, NamedTuple, TypeVar, cast

import numpy as np
from scipy.integrate import solve_ivp

from build123d.build_enums import Keep
from build123d.geometry import TOLERANCE, Location, Matrix, Plane, Vector, VectorLike

from . import _kernel as kernel
from . import _sheets
from ._kernel import sc
from .one_d import Edge, Wire, _curve_of, _oriented_curves
from .shape_core import Shape, ShapeList

if TYPE_CHECKING:  # pragma: no cover
    from .two_d import Face

PointMap = Callable[[float, float], tuple[float, float]]
"""A map from flat (x, y) to the (u, v) parameters of a surface"""

_ORDERS = ((1, 0), (0, 1), (2, 0), (0, 2), (1, 1))
"""The (u, v) orders of a surface's derivatives S_u, S_v, S_uu, S_vv, S_uv"""

Period = tuple[Vector, float, float]
"""A periodic direction of a surface on the uv plane: its unit vector there,
where the surface's own range starts along it, and the period"""

Piece = TypeVar("Piece", Edge, "Face")
"""An edge or a face of a mapped shape on the uv plane"""

_ON_LINE = 1e-7
"""How close, in parameter, a mapped edge lies to a parameter line to be on it"""

_SAME_POINT = 1e-6
"""How close two ends of written edges are to share a vertex"""

_ON_SURFACE = 1e-7
"""How far from the surface a curve interpolated onto it may stray"""

_CUT_TOLERANCE = 1e-6
"""How near the surface the kernel takes the curves it cuts a face along"""

_ONTO_SEAM = 5e-5
"""How near, on the surface, the sides of a face going once round lie to
the seam to be moved onto it: the kernel takes vertices this much closer
together as one, and cannot cut off a strip a few times as thin"""

_ANALYTIC = ("plane", "cylinder", "cone", "sphere", "torus")
"""The surfaces written in their analytic parameters"""


def _as_face(obj: Any) -> Face:
    """A kernel face value wrapped. Faces are made through the class registry
    rather than by importing ``Face``, so that this module sits below two_d
    and ``Face.uv_frame`` can import it."""
    return cast("Face", Shape.cast(obj))


def _unit(vector: Sequence[float]) -> np.ndarray:
    """A vector made unit"""
    found = np.asarray(vector, dtype=float)
    return found / np.linalg.norm(found)


# ---------------------------------------------------------------------------
# the surface in its analytic parameters
# ---------------------------------------------------------------------------


def _recognised(face: Face) -> dict[str, Any] | None:
    """The label of an analytic surface the kernel keeps in another form, a
    blend's torus held as a rational spline say, that it recognises exactly:
    a cylinder, sphere or torus, its angle starting at the face's seam or,
    without one, at its middle; None for any other"""
    try:
        found = kernel.surface_type(face.wrapped)
    except kernel.KernelError:
        return None
    if not found.exact or found.kind not in ("cylinder", "sphere", "torus"):
        return None
    origin = np.asarray(found.origin, dtype=float)
    axis = _unit(found.axis)
    seams = face.seams
    towards = np.asarray(
        tuple(seams[0].position_at(0.5) if seams else face.center()), dtype=float
    )
    radial = (towards - origin) - float((towards - origin) @ axis) * axis
    if np.linalg.norm(radial) < 1e-9:
        if found.x_axis is None:
            return None
        radial = np.asarray(found.x_axis, dtype=float)
    x_dir = _unit(radial)
    frame = {
        "origin": tuple(origin),
        "x_axis": tuple(x_dir),
        "y_axis": tuple(np.cross(axis, x_dir)),
    }
    label: dict[str, Any] = {"kind": found.kind, "frame": frame}
    if found.kind == "torus":
        label["major_radius"] = found.radius
        label["minor_radius"] = found.minor_radius
    else:
        label["radius"] = found.radius
    return label


class _Surface:
    """A face's surface in the parameters a UVFrame writes in

    A plane, cylinder, cone, sphere or torus is evaluated in its analytic
    parameters, from the frame and sizes the kernel keeps for it; any other
    surface in the kernel's own parameters, which the face's view evaluates.
    """

    def __init__(self, face: Face):
        self.face = face
        self.view = kernel.face_view(face.wrapped)
        record = json.loads(self.view.body.to_record_json())["faces"][self.view.index]
        label = record["surface"]
        if label.get("kind") not in _ANALYTIC:
            label = _recognised(face) or label
        self.kind = label.get("kind") if label.get("kind") in _ANALYTIC else "other"
        self.periods: list[Period] = []
        self.radius = self.minor = self.angle = 0.0
        if self.kind != "other":
            frame = label.get("frame") or {
                "origin": label["origin"],
                "x_axis": label["u_axis"],
                "y_axis": label["v_axis"],
            }
            self.origin = np.asarray(frame["origin"], dtype=float)
            self.x_dir = _unit(frame["x_axis"])
            self.y_dir = _unit(frame["y_axis"])
            self.z_dir = np.cross(self.x_dir, self.y_dir)
            self.radius = float(label.get("radius", label.get("major_radius", 0.0)))
            self.minor = float(label.get("minor_radius", 0.0))
            if self.kind == "cone":
                self.radius = float(label["radius_at_origin"])
                self.angle = float(label["half_angle"])
            if self.kind != "plane":
                self.periods.append((Vector(1, 0, 0), 0.0, 2 * pi))
            if self.kind == "torus":
                self.periods.append((Vector(0, 1, 0), 0.0, 2 * pi))
        # which way the face's normal runs against S_u x S_v: the same
        # everywhere on the surface, so anywhere on it will do
        self.sign = _normal_sign(self.view, self)

    # ---- evaluation ----

    def _ring(self, u: float) -> tuple[np.ndarray, np.ndarray]:
        """The radial unit vector at angle u about the axis, and its turn"""
        radial = cos(u) * self.x_dir + sin(u) * self.y_dir
        around = -sin(u) * self.x_dir + cos(u) * self.y_dir
        return radial, around

    def point(self, u: float, v: float) -> np.ndarray:
        """The point at (u, v)"""
        kind = self.kind
        if kind == "other":
            return np.asarray(self.view.point_at(u, v), dtype=float)
        if kind == "plane":
            return self.origin + u * self.x_dir + v * self.y_dir
        radial, _ = self._ring(u)
        if kind == "cylinder":
            return self.origin + self.radius * radial + v * self.z_dir
        if kind == "cone":
            return (
                self.origin
                + (self.radius + v * sin(self.angle)) * radial
                + v * cos(self.angle) * self.z_dir
            )
        if kind == "sphere":
            return self.origin + self.radius * (cos(v) * radial + sin(v) * self.z_dir)
        return (
            self.origin
            + (self.radius + self.minor * cos(v)) * radial
            + self.minor * sin(v) * self.z_dir
        )

    def derivatives(self, u: float, v: float) -> tuple[np.ndarray, ...]:
        """S_u, S_v, S_uu, S_vv and S_uv at (u, v)"""
        kind = self.kind
        if kind == "other":
            return tuple(
                np.asarray(
                    _sheets.surface_derivative(self.view, u, v, *order), dtype=float
                )
                for order in _ORDERS
            )
        zero = np.zeros(3)
        if kind == "plane":
            return self.x_dir, self.y_dir, zero, zero, zero
        radial, around = self._ring(u)
        if kind == "cylinder":
            r = self.radius
            return r * around, self.z_dir, -r * radial, zero, zero
        if kind == "cone":
            s, c = sin(self.angle), cos(self.angle)
            r = self.radius + v * s
            return (
                r * around,
                s * radial + c * self.z_dir,
                -r * radial,
                zero,
                s * around,
            )
        if kind == "sphere":
            r = self.radius
            return (
                r * cos(v) * around,
                r * (-sin(v) * radial + cos(v) * self.z_dir),
                -r * cos(v) * radial,
                -r * (cos(v) * radial + sin(v) * self.z_dir),
                -r * sin(v) * around,
            )
        ring = self.radius + self.minor * cos(v)
        small = self.minor
        return (
            ring * around,
            small * (-sin(v) * radial + cos(v) * self.z_dir),
            -ring * radial,
            -small * (cos(v) * radial + sin(v) * self.z_dir),
            -small * sin(v) * around,
        )

    def natural_normal(self, u: float, v: float) -> np.ndarray:
        """S_u x S_v made unit; the face's normal is ``sign`` times it

        Raises:
            ValueError: the surface has no normal there, at a pole
        """
        s_u, s_v = self.derivatives(u, v)[:2]
        normal = np.cross(s_u, s_v)
        size = float(np.linalg.norm(normal))
        if size < 1e-14:
            raise ValueError("the surface has no normal there: it is at a pole")
        return normal / size

    def normal(self, u: float, v: float) -> np.ndarray:
        """The face's unit normal where its surface is at (u, v)"""
        return self.sign * self.natural_normal(u, v)

    def params(
        self, point: Sequence[float], near: tuple[float, float] | None = None
    ) -> tuple[float, float]:
        """The parameters of a point on the surface; an angle is taken
        within half a turn of ``near``, or within its own range"""
        p = np.asarray(point, dtype=float)
        kind = self.kind
        if kind == "other":
            (u, v), _distance = _sheets.surface_parameters(self.view, tuple(p))
            return u, v
        d = p - self.origin
        if kind == "plane":
            return float(d @ self.x_dir), float(d @ self.y_dir)
        u = atan2(float(d @ self.y_dir), float(d @ self.x_dir))
        radial, _ = self._ring(u)
        if kind == "cylinder":
            v = float(d @ self.z_dir)
        elif kind == "cone":
            s, c = sin(self.angle), cos(self.angle)
            v = (float(d @ radial) - self.radius) * s + float(d @ self.z_dir) * c
        elif kind == "sphere":
            size = float(np.linalg.norm(d))
            v = asin(max(-1.0, min(1.0, float(d @ self.z_dir) / size))) if size else 0.0
        else:
            q = d - self.radius * radial
            v = atan2(float(q @ self.z_dir), float(q @ radial))
        if near is None:
            u %= 2 * pi
            if kind == "torus":
                v %= 2 * pi
        else:
            u += 2 * pi * round((near[0] - u) / (2 * pi))
            if kind == "torus":
                v += 2 * pi * round((near[1] - v) / (2 * pi))
        return u, v

    def bounds(self) -> tuple[float, float, float, float]:
        """The surface's parameter ranges, u min, u max, v min and v max,
        infinite where it carries on for ever; a surface the kernel keeps
        no closed form for is taken to end where its face does"""
        inf = float("inf")
        if self.kind == "other":
            (u_min, u_max), (v_min, v_max) = self.view.uv_bounds()
            return u_min, u_max, v_min, v_max
        if self.kind == "plane":
            return -inf, inf, -inf, inf
        if self.kind == "sphere":
            return 0.0, 2 * pi, -pi / 2, pi / 2
        if self.kind == "torus":
            return 0.0, 2 * pi, 0.0, 2 * pi
        return 0.0, 2 * pi, -inf, inf

    def poles(self) -> list[float]:
        """The values of v where the surface has no normal: a sphere's poles,
        a cone's apex"""
        if self.kind == "sphere":
            return [-pi / 2, pi / 2]
        if self.kind == "cone" and abs(sin(self.angle)) > 1e-12:
            return [-self.radius / sin(self.angle)]
        return []

    # ---- exact curves ----

    def iso_curve(
        self, along_v: bool, fixed: float, start: float, end: float
    ) -> sc.Curve | None:
        """The surface's own curve where u (``along_v``) or v is ``fixed``,
        from the other parameter's ``start`` to its ``end``; None where the
        surface has no exact one"""
        kind = self.kind
        if kind == "other" or abs(end - start) < 1e-12:
            return None
        if along_v:
            a, b = self.point(fixed, start), self.point(fixed, end)
        else:
            a, b = self.point(start, fixed), self.point(end, fixed)
        if kind == "plane" or (kind in ("cylinder", "cone") and along_v):
            return sc.Curve.line(tuple(a), tuple(b))
        if along_v:
            # a meridian of a sphere, or the circle of a torus's tube
            radial, _ = self._ring(fixed)
            centre = self.origin + (self.radius * radial if kind == "torus" else 0.0)
            axis = np.cross(radial, self.z_dir)
        else:
            if kind == "cylinder":
                height = fixed
            elif kind == "cone":
                height = fixed * cos(self.angle)
            elif kind == "sphere":
                height = self.radius * sin(fixed)
            else:
                height = self.minor * sin(fixed)
            centre = self.origin + height * self.z_dir
            axis = self.z_dir
        radius = float(np.linalg.norm(a - centre))
        if radius < 1e-9:
            return None  # a circle shrunk to a point, at a pole or the apex
        normal = axis if end > start else -axis
        if abs(end - start) >= 2 * pi - 1e-12:
            return sc.Curve.circle(
                tuple(centre), tuple(normal), tuple(_unit(a - centre)), radius
            )
        return sc.Curve.arc_about(tuple(centre), tuple(normal), tuple(a), tuple(b))

    # ---- what a face is cut from ----

    def _whole(self) -> tuple[Any, int]:
        """A body with a face over the whole of a B-spline surface, and the
        face's index; the face itself for any other surface"""
        record = json.loads(self.view.body.to_record_json())["faces"][self.view.index]
        label = record["surface"]
        if label.get("kind") == "spline":
            # pylint: disable-next=import-outside-toplevel
            from ._surface_fit import spline_face

            try:
                return (
                    spline_face(label["points"], label["u_knots"], label["v_knots"]),
                    0,
                )
            except ValueError:
                pass
        return self.view.body, self.view.index

    def carrier(
        self, u_seam: float, v_seam: float, v_low: float, v_high: float
    ) -> tuple[Any, int]:
        """A body with a face on this surface reaching from ``v_low`` to
        ``v_high``, its seam where u is ``u_seam`` and, on a torus, its other
        seam where v is ``v_seam``; and the face's index

        A face whose material lies off the seams is cut out of it whole.
        """
        kind = self.kind
        if kind == "other":
            return self._whole()
        radial, _ = self._ring(u_seam)
        across = np.cross(self.z_dir, radial)
        span = v_high - v_low
        margin = 1.0 + 0.1 * span
        if kind == "cylinder":
            base = v_low - margin
            body = sc.make_cylinder(
                self.radius,
                span + 2 * margin,
                placement=_placement(self.origin + base * self.z_dir, radial, across),
            )
        elif kind == "cone":
            s, c = sin(self.angle), cos(self.angle)

            def radius_at(v: float) -> float:
                return self.radius + v * s

            start, end = v_low - margin, v_high + margin
            # short of the apex: no nearer than half way to it from the face
            least = 0.5 * min(radius_at(v_low), radius_at(v_high))
            while radius_at(start) < least:
                start = (start + v_low) / 2
            while radius_at(end) < least:
                end = (end + v_high) / 2
            body = sc.make_cone(
                radius_at(start),
                radius_at(end),
                (end - start) * c,
                placement=_placement(
                    self.origin + start * c * self.z_dir, radial, across
                ),
            )
        elif kind == "sphere":
            body = sc.make_sphere(
                self.radius, placement=_placement(self.origin, radial, across)
            )
        else:
            # the tube's circle starts at v_seam, which is where the copy's
            # seam that way then lies
            tube_start = cos(v_seam) * radial + sin(v_seam) * self.z_dir
            profile = sc.Curve.circle(
                tuple(self.origin + self.radius * radial),
                tuple(-across),
                tuple(tube_start),
                self.minor,
            )
            body = sc.revolve(
                [profile], tuple(self.origin), tuple(self.z_dir), 2 * pi, cap=False
            )
        index = next(
            i
            for i, face in enumerate(body.faces())
            if face.surface_type(kernel.GEOM_TYPE_TOLERANCE).kind == kind
        )
        return body, index


def _normal_sign(view: Any, surface: _Surface) -> float:
    """Whether a face's normal runs along (1.0) or against (-1.0) S_u x S_v
    of a surface it lies on, read where the face's surface is in the middle
    of its parameters, or nearby off a pole"""
    (u0, u1), (v0, v1) = view.uv_bounds()
    for a, b in ((0.5, 0.5), (0.31, 0.63), (0.72, 0.27)):
        u, v = u0 + a * (u1 - u0), v0 + b * (v1 - v0)
        point = view.point_at(u, v)
        try:
            natural = surface.natural_normal(*surface.params(point))
        except ValueError:
            continue  # at a pole
        along = float(np.dot(view.normal_at(u, v), natural))
        return 1.0 if along >= 0 else -1.0
    raise ValueError("the face's normal could not be found")


def _placement(origin: np.ndarray, x_dir: np.ndarray, y_dir: np.ndarray) -> list:
    """A placement matrix with these axes, z their cross product"""
    z_dir = np.cross(x_dir, y_dir)
    return [
        [float(x_dir[0]), float(y_dir[0]), float(z_dir[0]), float(origin[0])],
        [float(x_dir[1]), float(y_dir[1]), float(z_dir[1]), float(origin[1])],
        [float(x_dir[2]), float(y_dir[2]), float(z_dir[2]), float(origin[2])],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _surface_periods(face: Face) -> list[Period]:
    """The periodic directions of a face's surface on the uv plane, in the
    parameters a UVFrame writes in"""
    return _Surface(face).periods


def surface_parameters(face: Face, point: VectorLike) -> tuple[float, float]:
    """The parameters a UVFrame writes in, of a point on a face's surface

    The surface's analytic ones for a plane, cylinder, cone, sphere or torus,
    each angle within its own range from the seam; the kernel's for any
    other surface.
    """
    return _Surface(face).params(tuple(Vector(point)))


class Developed(NamedTuple):
    """A face's outline in the parameters a UVFrame writes in"""

    face: Face
    """The outline as a planar face on the uv plane, x as u and y as v"""
    boundary: list[tuple[Edge, sc.Curve]]
    """Each edge bounding the face's material, seams left out, with its
    image on the uv plane, running the way the face's loop does"""
    at_pole: bool
    """Whether a loop of the face passes through a pole of its surface"""


def developed_face(face: Face) -> Face:
    """A face's outline in the parameters a UVFrame writes in, as a planar
    face on the uv plane: x is u and y is v

    See :func:`developed_outline`.
    """
    return developed_outline(face).face


def developed_outline(face: Face) -> Developed:
    """A face's outline in the parameters a UVFrame writes in

    The outline is followed round each of the face's loops, its parameters
    kept continuous, so a seam edge appears once at each end of the period
    it closes and a face across its surface's seam runs on past the end of
    the surface's range; the outline is then moved whole periods so that
    its lowest point is inside the surface's own range. A line of the uv
    plane is kept a line; any other curve is interpolated through the
    parameters of points along its edge, refined until the surface at the
    curve is within a tenth of a micron of the edge. Where a loop passes
    through a pole, the outline runs along the line of the pole between the
    edges that meet there.

    Raises:
        ValueError: an edge's image cannot be brought within the tolerance
    """
    from .two_d import Face as FaceClass  # pylint: disable=import-outside-toplevel

    surface = _Surface(face)
    poles = surface.poles()

    def at_pole(v: float) -> bool:
        return any(abs(v - pole) < 1e-7 for pole in poles)

    def laid_out(
        uses: list[tuple[int, sc.Curve]],
        start: tuple[float, float] | None,
        shifts: Sequence[int],
    ) -> tuple[list[tuple[int | None, sc.Curve]], float, int]:
        """A loop's curves on the uv plane, each with its edge or None for
        a line along a pole that joins two, the length of those lines, and
        how many seam edges came back on themselves; the n-th of those is
        moved ``shifts[n]`` periods"""
        found: list[tuple[int | None, sc.Curve]] = []
        first_use: dict[int, sc.Curve] = {}
        here, bridged, retraced = start, 0.0, 0
        for index, curve in uses:
            image, end = _developed_curve(surface, curve, here, at_pole)
            if index in first_use and _retraces(first_use[index], image):
                shift = shifts[retraced] if retraced < len(shifts) else 1
                retraced += 1
                step = _seam_step(surface, image)
                if step is not None and here is not None:
                    near = (here[0] + shift * step[0], here[1] + shift * step[1])
                    image, end = _developed_curve(surface, curve, near, at_pole)
            first_use.setdefault(index, image)
            if found:
                previous = found[-1][1].end_point
                gap = float(np.linalg.norm(np.subtract(image.start_point, previous)))
                if gap > 1e-9:
                    found.append((None, sc.Curve.line(previous, image.start_point)))
                    bridged += gap
            found.append((index, image))
            here = end
        start_point, end_point = found[0][1].start_point, found[-1][1].end_point
        gap = float(np.linalg.norm(np.subtract(start_point, end_point)))
        if gap > 1e-9:
            found.append((None, sc.Curve.line(end_point, start_point)))
            bridged += gap
        return found, bridged, retraced

    def loop(
        uses: list[tuple[int, sc.Curve]], start: tuple[float, float] | None
    ) -> list[tuple[int | None, sc.Curve]]:
        # A seam edge used twice comes back on itself where the loop passes
        # through a pole, which says nothing of which way round it goes: the
        # second use belongs a period away, on the side that leaves the
        # least to join along poles.
        found, bridged, retraced = laid_out(uses, start, ())
        if retraced:
            for shifts in itertools.product((1, -1), repeat=min(retraced, 3)):
                other, other_bridged, _ = laid_out(uses, start, shifts)
                if other_bridged < bridged - 1e-9:
                    found, bridged = other, other_bridged
        return found

    view = surface.view
    record = json.loads(view.body.to_record_json())
    body_edges = view.body.edges()
    loops = [
        [
            (
                use["edge"],
                (
                    body_edges[use["edge"]].to_curve()
                    if use.get("forward", True)
                    else body_edges[use["edge"]].to_curve().reversed()
                ),
            )
            for use in found["edges"]
        ]
        for found in record["faces"][view.index]["loops"]
    ]
    outer = loop(loops[0], None)
    centre = Wire([Edge(curve) for _, curve in outer]).center()
    inners = [loop(uses, (centre.X, centre.Y)) for uses in loops[1:]]
    # each hole whole periods round from where it was laid out, into the
    # stretch the outer loop covers
    outer_low = np.min([np.asarray(c.bounding_box()[0]) for _, c in outer], axis=0)
    for n, inner in enumerate(inners):
        lows = np.min([np.asarray(c.bounding_box()[0]) for _, c in inner], axis=0)
        highs = np.max([np.asarray(c.bounding_box()[1]) for _, c in inner], axis=0)
        middle = (lows + highs) / 2
        step = np.zeros(3)
        for axis, _, period in surface.periods:
            which = 0 if axis.X > 0.5 else 1
            step[which] = -floor((middle[which] - outer_low[which]) / period) * period
        if step.any():
            matrix = np.column_stack((np.eye(3), step))
            inners[n] = [
                (index, _affine_curve(curve, matrix)) for index, curve in inner
            ]
    # whole periods from the start of each periodic range to the outline's
    # lowest point, which is then inside it
    low = np.min([np.asarray(c.bounding_box()[0]) for _, c in outer], axis=0)
    shift = np.zeros(3)
    for axis, start, period in surface.periods:
        which = 0 if axis.X > 0.5 else 1
        shift[which] = -floor((low[which] - start + 1e-9) / period) * period
    matrix = np.column_stack((np.eye(3), shift))
    moved = [
        [(index, _affine_curve(curve, matrix)) for index, curve in curves]
        for curves in (outer, *inners)
    ]
    wires = [Wire([Edge(curve) for _, curve in curves]) for curves in moved]
    uses_of: dict[int, int] = {}
    for curves in moved:
        for index, _ in curves:
            if index is not None:
                uses_of[index] = uses_of.get(index, 0) + 1
    boundary = [
        (Edge(body_edges[index]), curve)
        for curves in moved
        for index, curve in curves
        if index is not None and uses_of[index] == 1
    ]
    bridged = any(index is None for curves in moved for index, _ in curves)
    return Developed(FaceClass(wires[0], wires[1:]), boundary, bridged)


def _retraces(first: sc.Curve, second: sc.Curve) -> bool:
    """Whether a curve of the uv plane runs back along another"""
    return bool(
        np.linalg.norm(np.subtract(first.start_point, second.end_point)) < 1e-9
        and np.linalg.norm(np.subtract(first.end_point, second.start_point)) < 1e-9
    )


def _seam_step(surface: _Surface, image: sc.Curve) -> tuple[float, float] | None:
    """A period across a seam edge's image on the uv plane: along u for one
    where u is fixed, along v for one where v is"""
    start, end = image.start_point, image.end_point
    for axis, _, period in surface.periods:
        which = 0 if axis.X > 0.5 else 1
        if abs(start[which] - end[which]) < 1e-9:
            return (period, 0.0) if which == 0 else (0.0, period)
    return None


def _developed_curve(
    surface: _Surface,
    curve: sc.Curve,
    near: tuple[float, float] | None,
    at_pole: Callable[[float], bool],
) -> tuple[sc.Curve, tuple[float, float]]:
    """One edge's curve laid on the uv plane, its parameters continuous with
    ``near``, and where it ends there

    Each piece of the curve between knots where it may turn a corner, as
    one interpolated piece by piece does by a hair, is laid out on its own
    and the pieces are joined, as :func:`_fitted_image` does.
    """
    breaks = _spans(curve)
    if len(breaks) > 2:
        pieces = []
        here = near
        for start, end in zip(breaks, breaks[1:]):
            piece = curve.trimmed(start, end)
            image, here = _developed_curve(surface, piece, here, at_pole)
            first, last = image.interval
            if _degree(image) < 3:  # a line: as a cubic, to join the rest
                image = _interpolated(
                    [image.point_at(first + (last - first) * i / 3) for i in range(4)],
                    [i / 3 for i in range(4)],
                )
            pieces.append((image, float(piece.length())))
        return _joined(pieces), here

    def params_at(count: int) -> tuple[list[float], list[tuple], list[tuple]]:
        points = _samples(curve, count)
        fractions = _chord_fractions(points)
        found: list[tuple[float, float]] = []
        here = near
        for point in points:
            uv = surface.params(point, near=here)
            if here is not None and at_pole(uv[1]):
                uv = (here[0], uv[1])  # u means nothing there
            found.append(uv)
            here = uv
        # at a pole u means nothing: take it from the neighbour
        for i, (_, v) in enumerate(found):
            if at_pole(v):
                other = found[i + 1] if i < count else found[i - 1]
                found[i] = (other[0], v)
        return fractions, points, found

    count = 16
    fractions, _, uvs = params_at(count)
    chord = np.subtract(uvs[-1], uvs[0])
    size = float(np.linalg.norm(chord))
    if size > 1e-12 and all(
        abs(chord[0] * (p[1] - uvs[0][1]) - chord[1] * (p[0] - uvs[0][0])) / size
        < 1e-10
        for p in uvs
    ):
        return sc.Curve.line((*uvs[0], 0.0), (*uvs[-1], 0.0)), uvs[-1]
    while True:
        fractions, _, uvs = params_at(2 * count)
        image = _interpolated([(u, v, 0.0) for u, v in uvs[::2]], fractions[::2])
        # measured against the surface's points at the samples' parameters,
        # not the samples, which an edge made by a boolean leaves off the
        # surface by its tolerance
        error = max(
            float(
                np.linalg.norm(
                    surface.point(*image.point_at(fractions[i])[:2])
                    - surface.point(*uvs[i])
                )
            )
            for i in range(1, 2 * count, 2)
        )
        if error <= _ON_SURFACE or count >= 512:
            break
        count *= 2
    if error > 10 * _ON_SURFACE:
        raise ValueError(
            f"an edge's image in its surface's parameters is still {error:.3g} "
            "from the edge"
        )
    return image, uvs[-1]


# ---------------------------------------------------------------------------
# curves
# ---------------------------------------------------------------------------


def _interpolated(
    points: Sequence[Sequence[float]], params: Sequence[float], degree: int = 3
) -> sc.Curve:
    """The B-spline of a degree, cubic by default, through points at the
    given parameters, its own parameter running from 0 to 1 over them

    Global interpolation, with knots averaged from the parameters so that
    the system is well conditioned; a curve through too few points for the
    degree is of the degree they allow.
    """
    pts = np.asarray(points, dtype=float)
    t = np.asarray(params, dtype=float)
    t = (t - t[0]) / (t[-1] - t[0])
    count = len(pts) - 1
    degree = min(degree, count)
    inner = [float(np.mean(t[j : j + degree])) for j in range(1, count - degree + 1)]
    knots = np.array([0.0] * (degree + 1) + inner + [1.0] * (degree + 1))
    basis = np.array([_basis(knots, degree, count, float(x)) for x in t])
    poles = np.linalg.solve(basis, pts)
    return sc.Curve.bspline([tuple(p) for p in poles], [float(k) for k in knots])


def _basis(knots: np.ndarray, degree: int, count: int, x: float) -> np.ndarray:
    """The values at x of the count + 1 B-spline basis functions on knots"""
    values = np.zeros(count + 1)
    if x >= knots[count + 1]:
        values[count] = 1.0
        return values
    span = int(np.searchsorted(knots, x, side="right") - 1)
    span = min(max(span, degree), count)
    local = np.zeros(degree + 1)
    local[0] = 1.0
    left = np.zeros(degree + 1)
    right = np.zeros(degree + 1)
    for j in range(1, degree + 1):
        left[j] = x - knots[span + 1 - j]
        right[j] = knots[span + j] - x
        saved = 0.0
        for r in range(j):
            term = local[r] / (right[r + 1] + left[j - r])
            local[r] = saved + right[r + 1] * term
            saved = left[j - r] * term
        local[j] = saved
    values[span - degree : span + 1] = local
    return values


def _affine_curve(curve: sc.Curve, matrix: np.ndarray) -> sc.Curve:
    """A curve's image under an affine map (a 3 x 4 matrix), exactly: a line
    stays a line, and any other curve's NURBS poles are mapped"""
    linear, shift = matrix[:, :3], matrix[:, 3]
    record = json.loads(curve.to_record_json())
    found = record["curve"]
    if found.get("kind") == "line":
        found["start"] = list(linear @ np.asarray(found["start"]) + shift)
        found["end"] = list(linear @ np.asarray(found["end"]) + shift)
        return sc.Curve.from_record_json(json.dumps(record))
    record = json.loads(curve.to_nurbs().to_record_json())
    found = record["curve"]
    if "homogeneous" in found:
        found["homogeneous"] = [
            [*(linear @ np.asarray(h[:3]) + shift * h[3]), h[3]]
            for h in found["homogeneous"]
        ]
    else:
        found["points"] = [
            list(linear @ np.asarray(p) + shift) for p in found["points"]
        ]
    return sc.Curve.from_record_json(json.dumps(record))


def _samples(curve: sc.Curve, count: int) -> list[tuple]:
    """Points of a curve at ``count`` equal steps of its parameter"""
    first, last = curve.interval
    return [
        curve.point_at(first + (last - first) * i / count) for i in range(count + 1)
    ]


def _chord_fractions(points: Sequence[Sequence[float]]) -> list[float]:
    """Fractions of the way along a polyline at each of its points

    Interpolation is given these rather than the parameters the points were
    sampled at: a curve's parameter can change speed abruptly, as a rational
    circle's does between its quarters, and an interpolant through such
    parameters converges slowly; its shape does not.
    """
    steps = np.linalg.norm(np.diff(np.asarray(points, dtype=float), axis=0), axis=1)
    total = float(steps.sum())
    if total <= 0:
        return [i / (len(points) - 1) for i in range(len(points))]
    found = np.concatenate([[0.0], np.cumsum(steps) / total])
    found[-1] = 1.0
    return [float(f) for f in found]


def _spans(curve: sc.Curve, most: int = 16) -> list[float]:
    """Where a curve's derivatives may jump, with its ends: the knots its
    polynomial pieces meet at, if there are at most ``most`` of those, else
    only the repeated knots, where it is less smooth than elsewhere (an
    interpolated curve has a knot at every few points, and its pieces meet
    smoothly)"""
    first, last = curve.interval
    try:
        record = json.loads(curve.to_nurbs().to_record_json())
    except (kernel.KernelError, ValueError):
        return [first, last]
    knots = [float(k) for k in record.get("curve", {}).get("knots", [])]
    inner = [k for k in knots if first + 1e-12 < k < last - 1e-12]
    distinct = sorted(set(inner))
    if len(distinct) > most:
        distinct = [k for k in distinct if inner.count(k) > 1]
    # a sliver of a piece, left where the curve was cut near a knot, is
    # taken with its neighbour
    least = 1e-3 * (last - first)
    found = [first]
    for knot in distinct:
        if knot - found[-1] >= least and last - knot >= least:
            found.append(knot)
    return [*found, last]


def _fitted_image(
    curve: sc.Curve,
    image: Callable[[np.ndarray], np.ndarray],
    measure: Callable[[np.ndarray], np.ndarray],
    tolerance: float,
    jumps: Callable[[list[np.ndarray]], bool] | None = None,
) -> tuple[sc.Curve | None, float, bool]:
    """A cubic B-spline through the images of a curve's points

    Each polynomial piece of the curve is interpolated on its own, through
    images of points at equal steps of its parameter, at chord-length
    fractions of where ``measure`` puts them, doubling the points until the
    interpolant is within ``tolerance`` of the images between them, there
    measured too. A curve's derivatives jump where its pieces meet, and an
    interpolant across such a joint converges slowly; within a piece it
    converges fast. The pieces are joined into one curve whose knots there
    are of full multiplicity.

    Returns:
        the curve (None if a piece cannot be brought within the tolerance),
        the largest error found, and whether ``jumps`` held of the images of
        a piece at the finest step tried.
    """
    breaks = _spans(curve)
    pieces: list[tuple[sc.Curve, float]] = []
    worst = 0.0
    for start, end in zip(breaks, breaks[1:]):
        segments = 4
        error = float("inf")
        jumped = False
        for _ in range(9):
            count = 2 * segments
            images = [
                np.asarray(
                    image(np.asarray(curve.point_at(start + (end - start) * i / count)))
                )
                for i in range(count + 1)
            ]
            jumped = jumps is not None and jumps(images)
            if not jumped:
                spatial = [np.asarray(measure(p)) for p in images]
                fractions = _chord_fractions(spatial)
                fitted = _interpolated(images[::2], fractions[::2])
                error = max(
                    float(
                        np.linalg.norm(
                            spatial[i]
                            - measure(np.asarray(fitted.point_at(fractions[i])))
                        )
                    )
                    for i in range(1, count, 2)
                )
                if error <= tolerance:
                    length = sum(
                        float(np.linalg.norm(b - a))
                        for a, b in zip(spatial, spatial[1:])
                    )
                    pieces.append((fitted, length))
                    break
            segments *= 2
        else:
            return None, error, jumped
        worst = max(worst, error)
    return _joined(pieces), worst, False


def _degree(curve: sc.Curve) -> int:
    """The degree of a curve's B-spline form"""
    knots = json.loads(curve.to_nurbs().to_record_json())["curve"]["knots"]
    return knots.count(knots[0]) - 1


def _joined(pieces: list[tuple[sc.Curve, float]]) -> sc.Curve:
    """Clamped B-splines of one degree, each with its parameter over [0, 1]
    and meeting the next end to start, as one curve; each takes a share of
    its parameter in proportion to the length given with it"""
    if len(pieces) == 1:
        return pieces[0][0]
    total = sum(length for _, length in pieces)
    shares = [length / total if total > 0 else 1 / len(pieces) for _, length in pieces]
    poles: list[list[float]] = []
    knots: list[float] = []
    low = 0.0
    for index, ((piece, _), share) in enumerate(zip(pieces, shares)):
        last = index == len(pieces) - 1
        high = 1.0 if last else low + share
        record = json.loads(piece.to_nurbs().to_record_json())["curve"]
        own = record["knots"]
        degree = own.count(own[0]) - 1
        scaled = [low + (high - low) * k for k in own]
        if index == 0:
            knots += scaled[:-1]
            poles += record["points"]
        else:
            # the pieces share the pole at the joint, whose knot is then
            # repeated degree times
            knots += scaled[degree + 1 : -1]
            poles += record["points"][1:]
        if last:
            knots.append(high)
        low = high
    return sc.Curve.bspline([tuple(p) for p in poles], knots)


def _ends_meet(curve: sc.Curve) -> bool:
    """Whether a curve ends where it starts"""
    gap = np.subtract(curve.start_point, curve.end_point)
    return bool(np.linalg.norm(gap) < 1e-9)


def _halves(curve: sc.Curve) -> list[sc.Curve]:
    """A curve as two, each half its parameter range"""
    first, last = curve.interval
    middle = (first + last) / 2
    return [curve.trimmed(first, middle), curve.trimmed(middle, last)]


# ---------------------------------------------------------------------------
# the frame
# ---------------------------------------------------------------------------


class UVFrame:
    """A flat coordinate system laid onto a face

    The frame writes planar shapes drawn on ``Plane.XY`` into the parameter
    space of ``face``, so that they lie on its surface. ``mapping`` takes a
    flat (x, y) to the face's (u, v): a ``Matrix`` applied to
    ``Vector(x, y, 0)`` and read back as (u, v), for surfaces whose
    development is affine, or any callable for the rest. The parameters are
    the surface's analytic ones, as :func:`surface_parameters` gives them: a
    cylinder's u is the angle about its axis from its seam and its v the
    height along the axis.

    Most callers want :meth:`at` or :meth:`~topology.Face.uv_frame`, which
    choose the map from the face's geometry. The constructor is for a map of
    one's own, such as the unrolled frame of a sheet-metal bend or another
    projection onto a sphere. Seams are handled in parameter space, so any
    map takes part; a map must be continuous over the shape it writes.

    Args:
        face (Face): the face written onto
        mapping (Matrix | PointMap): flat (x, y) to (u, v)
        tolerance (float, optional): largest 3D error allowed when a curve's
            image has to be interpolated rather than mapped exactly. Defaults
            to 1e-4.
    """

    def __init__(
        self,
        face: Face,
        mapping: Matrix | PointMap,
        tolerance: float = 1e-4,
    ):
        if tolerance <= 0:
            raise ValueError("tolerance must be positive")
        self.face = face
        self.mapping = mapping
        self.tolerance = tolerance
        self._surface = _Surface(face)
        self._periods = self._surface.periods
        # the kernel keeps a face's surface where it lies: nothing to place
        self._placement = Location()

    # ---- construction ----

    @classmethod
    def at(cls, face: Face, location: Location, tolerance: float = 1e-4) -> UVFrame:
        """The frame of a face whose flat origin sits at a location

        The location's position is where the flat origin lands and its x
        direction, projected onto the surface, is where the flat x axis runs;
        flat y is the face normal crossed with x. The map is chosen from the
        face's geometry: exact for planes and cylinders, the exact unrolling
        for cones, an azimuthal equidistant projection for spheres, and the
        exponential map, integrated along geodesics, for everything else.

        Args:
            face (Face): the face written onto
            location (Location): where the flat origin lands, and which way
                flat x runs; ``face.location_at(u, v)`` is the usual source
            tolerance (float, optional): largest 3D error allowed for an
                interpolated image. Defaults to 1e-4.

        Raises:
            ValueError: the location is not on the face's surface

        Returns:
            UVFrame: the frame
        """
        surface = _Surface(face)
        position = np.array(tuple(location.position))
        separation = float(
            np.linalg.norm(surface.point(*surface.params(position)) - position)
        )
        if separation > TOLERANCE:
            raise ValueError(
                f"point ({location.position}) is {separation:.6g} from the "
                "face's surface"
            )
        kind = surface.kind
        if kind in ("plane", "cylinder"):
            return cls(face, _affine_map(face, location), tolerance)
        if kind == "cone":
            return cls(face, _cone_map(face, location), tolerance)
        if kind == "sphere":
            return cls(face, _sphere_map(face, location), tolerance)
        return cls(face, _geodesic_map(face, location, tolerance), tolerance)

    # ---- points ----

    def to_uv(self, x: float, y: float) -> Vector:
        """The parameters a flat point lands on

        Args:
            x (float): flat x
            y (float): flat y

        Returns:
            Vector: (u, v) on the face's surface, as a point of the uv plane
        """
        if isinstance(self.mapping, Matrix):
            return self.mapping.multiply(Vector(x, y, 0))
        return Vector(*self.mapping(x, y), 0)

    def lift(self, planar: Face) -> Face:
        """A planar face's image on the uv plane

        The face laid out where it lands in the surface's parameters, as a
        planar face on ``Plane.XY`` with x as u and y as v, before anything is
        written. A shape on that plane can be combined with the image of the
        face itself and written back through an identity frame, which is how
        a face is reshaped in its own parameter space.

        Args:
            planar (Face): a planar face on ``Plane.XY``

        Returns:
            Face: the image, on the uv plane
        """
        return self._lift_face(planar)

    # ---- writing ----

    def write_edge(self, edge: Edge) -> Edge:
        """The planar edge written onto the face

        The edge is written whole, moved by whole periods so that its middle
        lies in the surface's own parameter range; it is not cut at a seam.

        Args:
            edge (Edge): a planar edge on ``Plane.XY``

        Returns:
            Edge: an edge on the face's surface
        """
        (curve,) = _oriented_curves(edge.wrapped)
        lifted = self._in_range(Edge(self._lift_curve(curve)))
        return Edge(self._on_surface(_curve_of(lifted.wrapped)))

    def write_wire(self, wire: Wire) -> Wire:
        """The planar wire written onto the face, its vertices shared

        Edges are cut where they cross the surface's seam, and each piece is
        written inside the surface's own parameter range.

        Args:
            wire (Wire): a planar wire on ``Plane.XY``

        Raises:
            ValueError: the wire would overlap itself wrapped around the
                surface, or surrounds a pole

        Returns:
            Wire: a wire on the face's surface
        """
        lifted = self._lift_wire(wire)
        cutters = self._seam_cutters(lifted)
        written = [
            Edge(self._on_surface(_curve_of(self._in_range(piece).wrapped)))
            for curve in _oriented_curves(lifted.wrapped)
            for piece in _edge_pieces(Edge(curve), cutters)
        ]
        return Wire(written)

    def write_face(self, planar: Face) -> ShapeList[Face]:
        """The planar face written onto the face, holes included

        The result is on the target's own surface with the target's normal,
        so it combines with the target in booleans and thickens along the
        target's normal. The list holds one face - across the seam of a
        periodic surface or not, and all the way round one, where its two
        sides meet in a seam edge - unless the shape spans more than a whole
        turn, as a helical band can; that is cut along the seam into one
        face per period it reaches into.

        In a face across the seam of a cone, a closed edge such as a circle
        is written as two edges; the kernel's booleans between faces of the
        cone go wrong on one.

        Args:
            planar (Face): a planar face on ``Plane.XY``

        Raises:
            ValueError: the shape would overlap itself wrapped around the
                surface, or reaches a pole
            ValueError: the shape goes once round the surface but its two
                sides do not meet along their whole length, or it also lies
                across the surface's other seam

        Returns:
            ShapeList[Face]: faces on the target's surface
        """
        lifted = self._lift_face(planar)
        around = self._whole_turns(lifted)
        if around:
            lifted = self._fitted(planar, lifted, around[0])
            return ShapeList([self._write_around(lifted, around)])
        cutters = self._seam_cutters(lifted)  # refuses a shape that overlaps
        self._refuse_poles(lifted)
        box = lifted.bounding_box()
        if any(
            (box.max - box.min).dot(axis) >= period - 1e-9
            for axis, _, period in self._periods
        ):
            pieces = [lifted]
            for cutter in cutters:
                pieces = [
                    part for piece in pieces for part in _split_all(piece, cutter)
                ]
            return ShapeList(
                face
                for piece in pieces
                for face in self._write_piece(self._in_range(piece))
            )
        return ShapeList(self._write_piece(self._in_range(lifted)))

    def punch(self, planar: Face) -> ShapeList[Face]:
        """The frame's face with a planar face's outline cut out of it

        Returns the punched face first. The planar face's own holes are
        material that survives inside the cut, so each comes back as a
        separate island face on the same surface.

        Only outlines lying wholly inside the face are handled; an outline
        crossing the face's boundary, its seam included, is not.

        Args:
            planar (Face): a planar face on ``Plane.XY`` to cut out

        Raises:
            ValueError: the outline crosses the surface's seam

        Returns:
            ShapeList[Face]: the punched face, then any islands
        """
        lifted = self._lift_face(planar)
        if len(self._pieces(lifted)) > 1:
            raise ValueError("an outline crossing the face's seam cannot be punched")
        lifted = self._in_range(lifted)
        outline = _as_face(_sheets.outer_only(lifted.wrapped))
        curves = [
            self._on_surface(curve)
            for wire in (lifted.outer_wire(), *lifted.inner_wires())
            for curve in _oriented_curves(wire.wrapped)
        ]
        view = self._surface.view
        try:
            made, regions = sc.split_face_by_curves(
                view.body, view.index, curves, _CUT_TOLERANCE
            )
        except kernel.KernelError as error:
            raise RuntimeError(f"could not punch the face: {error}") from error
        centre = lifted.center()
        punched, islands = [], []
        for index, inside in regions:
            u, v = self._surface.params(inside, near=(centre.X, centre.Y))
            point = Vector(u, v, 0)
            if not outline.is_inside(point):
                punched.append(index)
            elif not lifted.is_inside(point):
                islands.append(index)
        if len(punched) != 1:
            raise RuntimeError(
                "could not punch the face: the outline does not lie inside it"
            )
        return ShapeList(
            _as_face(self._oriented(kernel.to_free(made.faces()[index])))
            for index in punched + islands
        )

    # ---- the uv plane ----

    def _lift_curve(self, curve: sc.Curve) -> sc.Curve:
        """A planar curve's image laid on the uv plane

        Exact under a ``Matrix`` map. Otherwise interpolated through mapped
        samples and refined until it is within the tolerance in 3D.

        Raises:
            ValueError: the map jumps along the curve, as it does along the
                outline of a shape surrounding a pole of the face
            ValueError: the interpolated image cannot be brought within the
                tolerance
        """
        if isinstance(self.mapping, Matrix):
            matrix = np.array(self.mapping._matrix[:3])
            matrix[2] = 0.0
            return _affine_curve(curve, matrix)

        def image(point: np.ndarray) -> np.ndarray:
            uv = self.to_uv(point[0], point[1])
            return np.array([uv.X, uv.Y, 0.0])

        def jumps(uvs: list[np.ndarray]) -> bool:
            return any(
                abs(float(np.dot(b - a, tuple(axis)))) > period / 2
                for a, b in zip(uvs, uvs[1:])
                for axis, _, period in self._periods
            )

        # checked between samples in 3D
        lifted, error, jumped = _fitted_image(
            curve,
            image,
            lambda uv: np.asarray(tuple(self._point(Vector(*uv)))),
            self.tolerance,
            jumps,
        )
        if lifted is not None:
            return lifted
        if jumped:
            raise ValueError(
                "the map jumps along an edge of the shape: it surrounds a pole "
                "of the face, or reaches the far side of the surface"
            )
        raise ValueError(
            f"the image of an edge is still {error:.3g} from the mapped curve, "
            f"over the tolerance of {self.tolerance}"
        )

    def _lift_wire(self, wire: Wire) -> Wire:
        """The planar wire's image on the uv plane, traversed the same way"""
        return Wire([Edge(self._lift_curve(c)) for c in _oriented_curves(wire.wrapped)])

    def _lift_face(self, planar: Face) -> Face:
        """The planar face's image on the uv plane, holes included"""
        from .two_d import Face as FaceClass  # pylint: disable=import-outside-toplevel

        return FaceClass(
            self._lift_wire(planar.outer_wire()),
            [self._lift_wire(wire) for wire in planar.inner_wires()],
        )

    def _point(self, uv: Vector) -> Vector:
        """The point of the surface at a uv-plane point"""
        return Vector(*self._surface.point(uv.X, uv.Y))

    def _seam_cutters(self, lifted: Shape) -> list[Plane]:
        """Planes across the uv plane along the seam lines a mapped shape
        crosses: the parameter lines a whole number of periods from the start
        of the surface's range

        Raises:
            ValueError: the shape would overlap itself wrapped around the
                surface
        """
        box = lifted.bounding_box()
        cutters = []
        for axis, start, period in self._periods:
            low, high = box.min.dot(axis) - start, box.max.dot(axis) - start
            if high - low >= period - 1e-9 and _overlaps_wrapped(
                lifted, axis, period, high - low
            ):
                raise ValueError(
                    "the shape would overlap itself wrapped around the face: it "
                    "spans a whole turn or more where it is not sheared"
                )
            cutters += [
                Plane(axis * (start + k * period), z_dir=axis)
                for k in _periods_crossed(low, high, period)
            ]
        return cutters

    def _pieces(self, lifted: Face) -> list[Face]:
        """The mapped face split along every seam line that crosses it"""
        pieces = [lifted]
        for cutter in self._seam_cutters(lifted):
            pieces = [part for piece in pieces for part in _split_all(piece, cutter)]
        return pieces

    def _in_range(self, piece: Piece) -> Piece:
        """A mapped piece moved by whole periods so that its middle lies in
        the surface's own parameter range"""
        centre = piece.center()
        shift = Vector()
        for axis, start, period in self._periods:
            shift += axis * (floor((centre.dot(axis) - start) / period) * period)
        return piece.moved(Location(-shift)) if shift.length else piece

    def _refuse_poles(self, lifted: Face) -> None:
        """Refuse a mapped face that reaches a pole of the surface

        Raises:
            ValueError: the face reaches a pole
        """
        box = lifted.bounding_box()
        for pole in self._surface.poles():
            if box.min.Y - 1e-9 <= pole <= box.max.Y + 1e-9:
                raise ValueError("the shape reaches a pole of the face")

    # ---- all the way round ----

    def _whole_turns(self, lifted: Face) -> list[Period]:
        """The periods a mapped face spans exactly: where it goes once round
        the surface and its two sides, a period apart, are the same curve

        Measured between the face's vertices, which the ends of two straight
        sides are, with the face's box - a little loose - to rule out an
        outline that bulges past them. A period apart means on the surface:
        the ends of the sides come near enough there to share the seam's
        vertices. In parameter that is nearer on a large surface than on a
        small one, where :meth:`_fitted` makes up the difference.

        The sides must share some length once one is moved a period onto the
        other. A face that only reaches the two lines, a helical band a
        period long or a diamond whose tips touch, or one whose sides lie
        apart along them, does not meet itself and is written like any other
        shape.
        """
        box = lifted.bounding_box()
        around = []
        along_all = [Vector(vertex) for vertex in lifted.vertices()]
        for period in self._periods:
            axis, _, length = period
            along = [vertex.dot(axis) for vertex in along_all]
            if not along:
                continue
            width = max(along) - min(along)
            if (
                # a whole period more or less is the same place on the surface
                abs(width - length) < length / 2
                and (box.max - box.min).dot(axis) <= width + _SAME_POINT
                and self._moved_on_surface(lifted, axis, max(along), width - length)
                < _SAME_POINT
                and any(
                    min(high, other_high) - max(low, other_low) > TOLERANCE
                    for low, high in _spans_on_line(lifted, axis, min(along))
                    for other_low, other_high in _spans_on_line(
                        lifted, axis, max(along)
                    )
                )
            ):
                around.append(period)
        return around

    def _fitted(self, planar: Face, lifted: Face, turn: Period) -> Face:
        """A mapped face that goes once round the surface, with its sides a
        period apart exactly

        Sides that meet on the surface can be further from a period apart in
        parameter than edges are told to lie along a line by, and on a small
        surface they are. The planar face is then lifted again through the
        map scaled along the turn about the face's low side, which moves
        nothing further on the surface than the sides were apart.
        """
        axis, _, length = turn
        along = [Vector(vertex).dot(axis) for vertex in lifted.vertices()]
        low, width = min(along), max(along) - min(along)
        if abs(width - length) <= _ON_LINE:
            return lifted
        scale = length / width
        scales = Vector(1, 1, 0) + axis * (scale - 1)
        offset = axis * (low * (1 - scale))
        fit = Matrix(
            [[scales.X, 0, 0, offset.X], [0, scales.Y, 0, offset.Y], [0, 0, 1, 0]]
        )
        fitted: Matrix | PointMap
        if isinstance(self.mapping, Matrix):
            fitted = fit.multiply(self.mapping)
        else:
            unfitted = self.mapping

            def fitted(x: float, y: float) -> tuple[float, float]:
                uv = fit.multiply(Vector(*unfitted(x, y), 0))
                return uv.X, uv.Y

        return UVFrame(self.face, fitted, self.tolerance)._lift_face(planar)

    def _moved_on_surface(
        self, lifted: Face, axis: Vector, line: float, distance: float
    ) -> float:
        """How far on the surface a move of ``distance`` in the parameter
        along ``axis`` takes the vertices of a mapped face on the line where
        that parameter is ``line``: the furthest any of them goes"""
        return max(
            (
                (self._point(uv) - self._point(uv - axis * distance)).length
                for uv in map(Vector, lifted.vertices())
                if abs(uv.dot(axis) - line) <= _ON_LINE
            ),
            default=0.0,
        )

    def _write_around(self, lifted: Face, around: list[Period]) -> Face:
        """A mapped face that goes once round the surface, written as one
        face with a seam edge where its two sides meet

        The face is cut out of a copy of the surface whose seam is the
        target's, along every edge of its outline but its two sides, which
        are one line on the surface and no boundary: the face keeps the
        copy's seam edge, divided where a hole crosses it.

        Raises:
            ValueError: the face goes round both ways, lies across the other
                seam, or its two sides do not meet along their whole length

        Sides a hair off the target's seam are moved onto it, the whole face
        with them (see ``_ONTO_SEAM``).
        """
        if len(around) > 1:
            raise ValueError(
                "a shape going all the way round the face both ways cannot be written"
            )
        axis, start, period = around[0]
        sides = min(Vector(vertex).dot(axis) for vertex in lifted.vertices())
        off_seam = (sides - start + period / 2) % period - period / 2
        if off_seam and (
            self._moved_on_surface(lifted, axis, sides, off_seam) < _ONTO_SEAM
        ):
            lifted = lifted.moved(Location(axis * -off_seam))
            sides -= off_seam
        box = lifted.bounding_box()
        for other, other_start, other_period in self._periods:
            if other.X == axis.X:
                continue
            low = box.min.dot(other)
            turns = floor((low - other_start + _SAME_POINT) / other_period)
            if box.max.dot(other) - turns * other_period > (
                other_start + other_period + _SAME_POINT
            ):
                raise ValueError(
                    "a shape going all the way round the face one way and "
                    "lying across its seam the other cannot be written"
                )
        self._refuse_poles(lifted)
        if not _same_spans(
            _spans_on_line(lifted, axis, sides),
            _spans_on_line(lifted, axis, sides + period),
        ):
            raise ValueError(
                "the shape goes once round the face but its two sides do not "
                "meet along their whole length"
            )
        which = 0 if axis.X > 0.5 else 1
        bases = self._bases(lifted, {which: start})
        written = self._cut_out(
            lifted,
            bases,
            skip=(axis, (sides, sides + period)),
            window={**bases, which: sides},
        )
        if len(written) != 1:
            raise ValueError(
                "the shape goes once round the face but its two sides do not "
                "meet along their whole length"
            )
        return written[0]

    # ---- the surface ----

    def _on_surface(self, lifted: sc.Curve) -> sc.Curve:
        """A uv-plane curve put on the surface

        A span along one parameter is one of the surface's own lines or
        circles, built exactly; a plane takes any curve exactly, its map
        being affine; any other curve is interpolated through points of the
        surface at its parameters until it is within a tenth of a micron of
        them.

        Raises:
            ValueError: the curve cannot be brought onto the surface
        """
        surface = self._surface
        if surface.kind == "plane":
            matrix = np.column_stack(
                (surface.x_dir, surface.y_dir, np.zeros(3), surface.origin)
            )
            return _affine_curve(lifted, matrix)
        first, last = lifted.interval
        samples = [lifted.point_at(first + (last - first) * i / 8) for i in range(9)]
        del first, last
        along_v = all(abs(p[0] - samples[0][0]) < 1e-9 for p in samples)
        along_u = all(abs(p[1] - samples[0][1]) < 1e-9 for p in samples)
        if along_v != along_u:
            index = 1 if along_v else 0
            start, end = samples[0][index], samples[-1][index]
            # a span a hair over a whole turn is the whole turn
            if surface.periods and 0 < abs(end - start) - 2 * pi <= _ON_LINE:
                end = start + 2 * pi * (1 if end > start else -1)
            exact = surface.iso_curve(along_v, samples[0][1 - index], start, end)
            if exact is not None:
                return exact
        fitted, error, _ = _fitted_image(
            lifted,
            lambda uv: surface.point(uv[0], uv[1]),
            lambda point: point,
            _ON_SURFACE,
        )
        if fitted is not None:
            return fitted
        if error <= 10 * _ON_SURFACE:
            # slow to converge, as near a pole: within the kernel's precision
            fitted, error, _ = _fitted_image(
                lifted,
                lambda uv: surface.point(uv[0], uv[1]),
                lambda point: point,
                10 * _ON_SURFACE,
            )
            if fitted is not None:
                return fitted
        raise ValueError(
            f"an edge cannot be brought onto the surface: still {error:.3g} from it"
        )

    def _bases(self, lifted: Face, fixed: dict[int, float]) -> dict[int, float]:
        """Where along each periodic parameter the copy of the surface a
        mapped face is cut from starts its turn: as ``fixed`` says, at the
        seam line a face reaching a whole period starts at, or half a turn
        before the middle of any other face, so that its seam is opposite it"""
        box = lifted.bounding_box()
        bases = {}
        for index, (axis, start, period) in enumerate(self._periods):
            which = 0 if axis.X > 0.5 else 1
            low, high = box.min.dot(axis), box.max.dot(axis)
            if which in fixed:
                bases[which] = fixed[which]
            elif high - low >= period - 1e-9:
                middle = (low + high) / 2
                bases[which] = start + floor((middle - start) / period) * period
            else:
                bases[which] = (low + high) / 2 - period / 2
            del index
        return bases

    def _write_piece(self, lifted: Face) -> list[Face]:
        """A uv-plane face, within a period of each periodic parameter,
        written onto the surface"""
        surface = self._surface
        if surface.kind == "plane":
            loops = [
                [self._on_surface(c) for c in _oriented_curves(wire.wrapped)]
                for wire in (lifted.outer_wire(), *lifted.inner_wires())
            ]
            try:
                body = _sheets.planar_face(loops[0], loops[1:])
            except ValueError as error:
                raise RuntimeError(
                    f"could not build the written face: {error}"
                ) from error
            return [_as_face(self._oriented(body))]
        if surface.kind == "other":
            self._refuse_closed_seam(lifted)
        bases = self._bases(lifted, {})
        box = lifted.bounding_box()
        skip = None
        for axis, _start, period in self._periods:
            which = 0 if axis.X > 0.5 else 1
            if box.max.dot(axis) - box.min.dot(axis) >= period - 1e-9:
                skip = (axis, (bases[which], bases[which] + period))
        return self._cut_out(lifted, bases, skip)

    def _refuse_closed_seam(self, lifted: Face) -> None:
        """Refuse a uv-plane face that runs off a surface the kernel keeps
        no closed form for, across a side where the surface closes on
        itself, as a revolved spline does

        Raises:
            KernelGapError: the face crosses the surface's seam
        """
        surface = self._surface
        u_min, u_max, v_min, v_max = surface.bounds()
        box = lifted.bounding_box()
        margin = 1e-9 * max(1.0, u_max - u_min, v_max - v_min)
        shares = (0.0, 0.25, 0.5, 0.75, 1.0)
        for low, high, lowest, highest, end_point in (
            (
                u_min,
                u_max,
                box.min.X,
                box.max.X,
                lambda u, f: (u, v_min + f * (v_max - v_min)),
            ),
            (
                v_min,
                v_max,
                box.min.Y,
                box.max.Y,
                lambda v, f: (u_min + f * (u_max - u_min), v),
            ),
        ):
            if lowest >= low - margin and highest <= high + margin:
                continue
            closed = all(
                np.linalg.norm(
                    surface.point(*end_point(low, f))
                    - surface.point(*end_point(high, f))
                )
                <= TOLERANCE
                for f in shares
            )
            if closed:
                raise kernel.gap(
                    "uv-write", "writing across the seam of a closed B-spline surface"
                )

    def _cut_out(
        self,
        lifted: Face,
        bases: dict[int, float],
        skip: tuple[Vector, tuple[float, float]] | None,
        window: dict[int, float] | None = None,
    ) -> list[Face]:
        """The faces cut along a uv-plane face's outline out of a copy of the
        surface whose turns start at ``bases``, that lie inside it

        The edges along the lines ``skip`` names are left out: they are where
        the face meets itself round the surface. Whether a region lies inside
        is read with each periodic parameter in the period from ``window``,
        ``bases`` unless given.

        Raises:
            RuntimeError: the kernel could not cut the surface, or no part of
                it lies inside the face
        """
        surface = self._surface
        box = lifted.bounding_box()
        # a closed curve across the target's seam on a cone, in two
        crossing = any(
            _periods_crossed(
                box.min.dot(axis) - start, box.max.dot(axis) - start, period
            )
            for axis, start, period in self._periods
        )
        curves = []
        for wire in (lifted.outer_wire(), *lifted.inner_wires()):
            for curve in _oriented_curves(wire.wrapped):
                if skip is not None and any(
                    _on_line(Edge(curve), skip[0], line) for line in skip[1]
                ):
                    continue
                if surface.kind == "cone" and crossing and _ends_meet(curve):
                    curves.extend(self._on_surface(half) for half in _halves(curve))
                else:
                    curves.append(self._on_surface(curve))
        body, index = surface.carrier(
            bases.get(0, 0.0), bases.get(1, 0.0), box.min.Y, box.max.Y
        )
        if surface.kind == "other":
            # the carrier ends where the surface does, and a curve along its
            # boundary does not cut it
            whole = _as_face(kernel.to_free(body.faces()[index]))
            curves = [curve for curve in curves if not _along_boundary(curve, whole)]
            if not curves:
                middle = _clear_inside(developed_face(whole))
                if middle is not None:
                    # in the carrier's own parameters
                    on_surface = _Surface(whole).point(middle.X, middle.Y)
                    middle = Vector(*surface.params(on_surface), 0)
                if middle is None or not lifted.is_inside(middle):
                    raise RuntimeError(
                        "could not build the written face: nothing was cut out"
                    )
                return [whole]
        try:
            made, regions = sc.split_face_by_curves(body, index, curves, _CUT_TOLERANCE)
        except kernel.KernelError as error:
            raise RuntimeError(f"could not build the written face: {error}") from error
        window = bases if window is None else window

        def in_window(u: float, v: float) -> Vector:
            if 0 in window:
                u = window[0] + (u - window[0]) % (2 * pi)
            if 1 in window:
                v = window[1] + (v - window[1]) % (2 * pi)
            return Vector(u, v, 0)

        outline = lifted.edges()
        kept = []
        for face_index, inside in regions:
            point = in_window(*surface.params(inside, near=None))
            if min(edge.distance_to(point) for edge in outline) < _SAME_POINT:
                # the kernel's point is on the outline, which says nothing:
                # take one clear inside the region's own outline instead
                region = _as_face(kernel.to_free(made.faces()[face_index]))
                found = _clear_inside(developed_face(region))
                if found is not None:
                    # in the region's own parameters, which are the copy's
                    on_surface = _Surface(region).point(found.X, found.Y)
                    point = in_window(*surface.params(on_surface, near=None))
            if lifted.is_inside(point):
                kept.append(face_index)
        if not kept:
            raise RuntimeError("could not build the written face: nothing was cut out")
        return [
            _as_face(self._oriented(kernel.to_free(made.faces()[face_index])))
            for face_index in kept
        ]

    def _oriented(self, body: Any) -> Any:
        """A one-face sheet turned over if need be so that its normal is the
        target face's"""
        view = body.faces()[0]
        if _normal_sign(view, self._surface) != self._surface.sign:
            return _sheets.reversed_sheet(body)
        return body


# ---------------------------------------------------------------------------
# curves on the uv plane
# ---------------------------------------------------------------------------


def _along_boundary(curve: sc.Curve, face: Face, samples: int = 8) -> bool:
    """Whether a curve on a face's surface runs along the face's boundary"""
    edges = face.edges()
    first, last = curve.interval
    return all(
        min(
            edge.distance_to(
                Vector(*curve.point_at(first + (last - first) * i / samples))
            )
            for edge in edges
        )
        <= _SAME_POINT
        for i in range(samples + 1)
    )


def _clear_inside(flat: Face, tries: int = 8) -> Vector | None:
    """A point inside a uv-plane face and clear of its outline, a tenth of
    the way across it at least where it can be; None if none is found"""
    box = flat.bounding_box()
    outline = flat.edges()
    best, clearance = None, 0.0
    for count in range(1, tries + 1):
        for i in range(count):
            for j in range(count):
                point = Vector(
                    box.min.X + (box.max.X - box.min.X) * (i + 0.5) / count,
                    box.min.Y + (box.max.Y - box.min.Y) * (j + 0.5) / count,
                    0,
                )
                if not flat.is_inside(point):
                    continue
                away = min(edge.distance_to(point) for edge in outline)
                if away > clearance:
                    best, clearance = point, away
        if best is not None and clearance > 0.1 * min(
            box.max.X - box.min.X, box.max.Y - box.min.Y
        ):
            break
    return best if clearance > _SAME_POINT else None


def _on_line(edge: Edge, axis: Vector, value: float) -> bool:
    """Whether a uv-plane edge lies along the line where the parameter along
    ``axis`` is ``value``"""
    return all(
        abs(edge.position_at(i / 4).dot(axis) - value) < _ON_LINE for i in range(5)
    )


def _spans_on_line(
    shape: Shape, axis: Vector, value: float
) -> list[tuple[float, float]]:
    """The spans of the other parameter covered by a uv-plane shape's edges
    along the line where the parameter along ``axis`` is ``value``"""
    across = Vector(axis.Y, axis.X, 0)  # the other parameter's direction
    spans = []
    for edge in shape.edges():
        if _on_line(edge, axis, value):
            ends = edge.position_at(0).dot(across), edge.position_at(1).dot(across)
            spans.append((min(ends), max(ends)))
    return spans


def _merged(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Spans of a parameter joined where they touch"""
    merged: list[list[float]] = []
    for low, high in sorted(spans):
        if merged and low - merged[-1][1] <= _ON_LINE:
            merged[-1][1] = max(merged[-1][1], high)
        else:
            merged.append([low, high])
    return [(span[0], span[1]) for span in merged]


def _same_spans(
    one: list[tuple[float, float]], other: list[tuple[float, float]]
) -> bool:
    """Whether two sets of spans cover the same stretches of a parameter"""
    one, other = _merged(one), _merged(other)
    return len(one) == len(other) and all(
        abs(a - c) <= _SAME_POINT and abs(b - d) <= _SAME_POINT
        for (a, b), (c, d) in zip(one, other)
    )


def _overlaps_wrapped(shape: Shape, axis: Vector, period: float, extent: float) -> bool:
    """Whether a uv-plane shape spanning ``extent`` along a periodic ``axis``
    would overlap itself once wrapped: whether it meets its own image, moved
    by any whole number of periods it spans, in more than isolated points

    A shape sheared along the axis, a helical band say, can span several
    periods and wrap without meeting itself. One wider than a period meets
    itself in a region, and one exactly a period wide along its own edge.
    Either way some length of the moved image's outline lies inside the
    shape or on its outline, which is what is looked for: two neighbouring
    points of the image's edges, a short step apart, both on the shape.
    """
    for k in range(1, ceil(extent / period) + 1):
        moved = shape.moved(Location(axis * (k * period)))
        for edge in moved.edges():
            count = 64
            on_shape = [
                shape.is_inside(edge.position_at(i / count), tolerance=_ON_LINE)
                for i in range(count + 1)
            ]
            if any(a and b for a, b in zip(on_shape, on_shape[1:])):
                return True
    return False


def _periods_crossed(low: float, high: float, period: float) -> list[int]:
    """The multiples of the period between two parameter values"""
    # touching a seam is not crossing it
    return [
        k
        for k in range(ceil(low / period), floor(high / period) + 1)
        if low + 1e-9 < k * period < high - 1e-9
    ]


def _split_all(shape: Piece, cutter: Plane) -> list[Piece]:
    """Every piece of a shape either side of a cutter, the shape itself when
    the cutter misses it"""
    pieces = shape.split(cutter, keep=Keep.ALL)
    return list(pieces) if pieces else [shape]


def _edge_pieces(edge: Edge, cutters: list[Plane]) -> list[Edge]:
    """An edge cut by the given planes, pieces in order along it, each
    running the way it does"""
    pieces = [edge]
    for cutter in cutters:
        pieces = [part for piece in pieces for part in _split_all(piece, cutter)]
    if len(pieces) == 1:
        return pieces
    ordered = []
    for piece in pieces:
        at = edge.param_at_point(piece.position_at(0.5))
        forward = edge.tangent_at(at).dot(piece.tangent_at(0.5)) > 0
        ordered.append((at, piece if forward else piece.reversed()))
    return [piece for _, piece in sorted(ordered, key=lambda item: item[0])]


# ---------------------------------------------------------------------------
# maps for each kind of surface
# ---------------------------------------------------------------------------


def _frame_directions(face: Face, location: Location) -> tuple[Vector, Vector, Vector]:
    """Origin, flat x direction and flat y direction in 3D, on the face"""
    origin = location.position
    normal = face.normal_at(origin)
    x_dir = location.x_axis.direction
    x_dir = (x_dir - normal * x_dir.dot(normal)).normalized()
    y_dir = normal.cross(x_dir)
    return origin, x_dir, y_dir


def _affine_map(face: Face, location: Location) -> Matrix:
    """The flat-to-uv map of a plane or cylinder as a Matrix

    The surface's u and v directions are orthogonal, so a flat direction's
    rate of change of u is its component along the u derivative divided by
    that derivative's squared length, and likewise for v. For a plane that
    is the identity in the plane's own axes; for a cylinder u runs at
    1/radius per unit of arc. Both are constant over the surface, so the map
    is the exact unrolling everywhere, not only at the origin.
    """
    surface = _Surface(face)
    origin, x_dir, y_dir = _frame_directions(face, location)
    u0, v0 = surface.params(tuple(origin))
    d_u, d_v = (Vector(*d) for d in surface.derivatives(u0, v0)[:2])
    d_u, d_v = d_u / d_u.dot(d_u), d_v / d_v.dot(d_v)
    return Matrix(
        [
            [x_dir.dot(d_u), y_dir.dot(d_u), 0, u0],
            [x_dir.dot(d_v), y_dir.dot(d_v), 0, v0],
            [0, 0, 1, 0],
        ]
    )


class _ConeSector(NamedTuple):
    """A cone unrolled into a sector about its apex, with a frame's flat axes
    laid in the sector's plane

    In the cone's parameters u is the angle about the axis and v the distance
    along a generatrix from the reference circle of radius R at half-angle a.
    The radius at v is R + v sin(a), so the apex sits at v = -R / sin(a) and
    a point at v is |v - v_apex| from it; unrolled, it sits at that distance
    from the sector's centre at sector angle u |sin(a)|. sin(a) is negative
    when the cone narrows with increasing v, and then the apex lies at
    larger v.
    """

    scale: float
    """Sector angle per radian of u"""
    sign: float
    """+1 when the cone widens with increasing v, -1 when it narrows"""
    v_apex: float
    """The apex's v"""
    phi0: float
    """The sector angle of the frame's origin"""
    base: Vector
    """The frame's origin in the sector's plane, the apex at its centre"""
    sector_x: Vector
    """Flat x in the sector's plane"""
    sector_y: Vector
    """Flat y in the sector's plane"""


def _cone_sector(face: Face, location: Location) -> _ConeSector:
    """The sector a cone unrolls into, for the frame at a location"""
    surface = _Surface(face)
    s = sin(surface.angle)
    sign = 1.0 if s > 0 else -1.0
    v_apex = -surface.radius / s
    scale = abs(s)

    origin, x_dir, y_dir = _frame_directions(face, location)
    u0, v0 = surface.params(tuple(origin))
    rho0 = (v0 - v_apex) * sign  # distance from the apex
    phi0 = u0 * scale
    # flat axes in the sector plane, from the 3D directions' components
    # along the circumferential (u) and generatrix (v) directions
    d_u, d_v = (Vector(*d) for d in surface.derivatives(u0, v0)[:2])
    e_u, e_v = d_u.normalized(), d_v.normalized()
    around = Vector(-sin(phi0), cos(phi0), 0)  # increasing u
    radial = Vector(cos(phi0), sin(phi0), 0) * sign  # increasing v
    return _ConeSector(
        scale,
        sign,
        v_apex,
        phi0,
        Vector(cos(phi0), sin(phi0), 0) * rho0,
        around * x_dir.dot(e_u) + radial * x_dir.dot(e_v),
        around * y_dir.dot(e_u) + radial * y_dir.dot(e_v),
    )


def _cone_map(face: Face, location: Location) -> PointMap:
    """The exact unrolling of a cone: a sector about the apex

    A flat point is placed in the sector's plane and read back as its angle
    about the apex, which gives u, and its distance from it, which gives v.
    """
    sector = _cone_sector(face, location)

    def to_uv(x: float, y: float) -> tuple[float, float]:
        q = sector.base + sector.sector_x * x + sector.sector_y * y
        # sector angle, continuous with the origin's
        phi = atan2(q.Y, q.X)
        phi += 2 * pi * round((sector.phi0 - phi) / (2 * pi))
        return phi / sector.scale, sector.v_apex + sector.sign * q.length

    return to_uv


def _cone_inverse_map(face: Face, location: Location) -> PointMap:
    """:func:`_cone_map` run backwards: (u, v) to the flat (x, y) of the
    frame at a location

    The unrolling is an isometry, so this lays the cone out flat exactly.
    A circle about the axis becomes an arc about the image of the apex,
    which is the image of any u at the apex's v, and a generatrix a line
    through it. u is taken as given rather than brought into one turn, so
    parameters a period apart land a sector apart, as successive turns of the
    cone rolled along the plane do.
    """
    sector = _cone_sector(face, location)

    def to_flat(u: float, v: float) -> tuple[float, float]:
        rho, phi = (v - sector.v_apex) * sector.sign, u * sector.scale
        q = Vector(cos(phi), sin(phi), 0) * rho - sector.base
        return q.dot(sector.sector_x), q.dot(sector.sector_y)

    return to_flat


def _sphere_map(face: Face, location: Location) -> PointMap:
    """Azimuthal equidistant projection about the location

    A flat point at distance d and bearing b is placed d along the great
    circle leaving the origin at bearing b. Lengths along rays from the
    origin are exact; a circle of radius d about the origin is scaled by
    sin(d/R) / (d/R). No map from a plane to a sphere preserves everything.
    """
    surface = _Surface(face)
    radius = surface.radius
    centre = Vector(*surface.origin)
    origin, x_dir, y_dir = _frame_directions(face, location)
    n0 = (origin - centre) / radius
    u0, _ = surface.params(tuple(origin))
    sphere_x = Vector(*surface.x_dir)
    sphere_y = Vector(*surface.y_dir)
    sphere_z = Vector(*surface.z_dir)

    def to_uv(x: float, y: float) -> tuple[float, float]:
        d = hypot(x, y)
        if d < 1e-15:
            point = n0
        else:
            heading = (x_dir * x + y_dir * y) / d
            point = n0 * cos(d / radius) + heading * sin(d / radius)
        u = atan2(point.dot(sphere_y), point.dot(sphere_x))
        u += 2 * pi * round((u0 - u) / (2 * pi))
        v = asin(max(-1.0, min(1.0, point.dot(sphere_z))))
        return u, v

    return to_uv


def _geodesic_map(face: Face, location: Location, tolerance: float) -> PointMap:
    """The exponential map of a surface about the frame's origin

    A flat point at bearing b and distance d from the origin is placed d
    along the geodesic that leaves the origin in the tangent direction at
    bearing b. Lengths along rays from the origin are exact and directions
    at the origin are kept; away from it the surface's curvature distorts,
    as it must, since only developable surfaces flatten without distortion.
    On those, and on a sphere, this is the same map as the closed forms.

    The geodesic is integrated in parameter space: with S the surface, its
    first derivatives S_u, S_v and the second derivatives folded with the
    velocity into W = S_uu u'^2 + 2 S_uv u'v' + S_vv v'^2, a geodesic
    satisfies (u'', v'') = -(the components of W along S_u, S_v), the
    acceleration that keeps the velocity in the tangent plane. scipy's
    Dormand-Prince integrator does the stepping, with steps capped so that
    its error estimate stays trustworthy against the surface's features.

    Values are cached by flat point, since the sampled image of a curve
    revisits its points as it refines.
    """
    surface = _Surface(face)
    origin, x_dir, y_dir = _frame_directions(face, location)
    u0, v0 = surface.params(tuple(origin))
    s_u0, s_v0 = (Vector(*d) for d in surface.derivatives(u0, v0)[:2])
    # the tolerance is in 3D; the integrator's in parameters
    parameter_tolerance = tolerance / 10 / max(s_u0.length, s_v0.length)

    def derivatives(u: float, v: float) -> tuple[Vector, ...]:
        return tuple(Vector(*d) for d in surface.derivatives(u, v))

    @cache
    def to_uv(x: float, y: float) -> tuple[float, float]:
        length = hypot(x, y)
        if length < 1e-15:
            return u0, v0
        heading = (x_dir * x + y_dir * y) / length
        return _geodesic_end(
            derivatives,
            (u0, v0),
            _components(s_u0, s_v0, heading),
            length,
            parameter_tolerance,
        )

    return to_uv


def _geodesic_end(
    derivatives: Callable[[float, float], tuple[Vector, ...]],
    start: tuple[float, float],
    velocity: tuple[float, float],
    length: float,
    tolerance: float,
) -> tuple[float, float]:
    """The parameters a geodesic reaches after ``length`` along a surface

    It leaves the parameters ``start`` with the parameter ``velocity`` of a
    unit tangent, on the surface whose ``derivatives`` at (u, v) are S_u,
    S_v, S_uu, S_vv and S_uv; :func:`_geodesic_map` has the equation.
    ``tolerance`` is the integrator's, in parameters.

    Raises:
        ValueError: the geodesic runs into a pole
    """

    def geodesic(_: float, state) -> list[float]:
        """The geodesic equation as a first order system in (u, v, u', v')"""
        u, v, d_u, d_v = state
        s_u, s_v, s_uu, s_vv, s_uv = derivatives(u, v)
        w = s_uu * (d_u * d_u) + s_uv * (2 * d_u * d_v) + s_vv * (d_v * d_v)
        acceleration = _components(s_u, s_v, w)
        return [d_u, d_v, -acceleration[0], -acceleration[1]]

    solution = solve_ivp(
        geodesic,
        (0.0, length),
        [*start, *velocity],
        method="RK45",
        rtol=1e-9,
        atol=tolerance,
        max_step=length / 8,
    )
    if not solution.success:
        raise ValueError("a geodesic from the frame's origin runs into a pole")
    return solution.y[0, -1], solution.y[1, -1]


def _components(s_u: Vector, s_v: Vector, vector: Vector) -> tuple[float, float]:
    """(a, b) such that a S_u + b S_v is the part of ``vector`` in the
    tangent plane spanned by the surface derivatives

    Raises:
        ValueError: the derivatives are parallel or one vanishes, as at a
            pole of the surface
    """
    e, f, g = s_u.dot(s_u), s_u.dot(s_v), s_v.dot(s_v)
    det = e * g - f * f
    if det <= 1e-16 * max(e, g) ** 2:
        raise ValueError("the frame's origin or a geodesic from it is at a pole")
    p, q = vector.dot(s_u), vector.dot(s_v)
    return (g * p - f * q) / det, (e * q - f * p) / det
