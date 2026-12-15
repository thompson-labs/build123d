"""
build123d topology

name: three_d.py
by:   Gumyr
date: January 07, 2025

desc:

This module defines the `Solid` class and associated methods for creating, manipulating, and
querying three-dimensional solid geometries in the build123d CAD system. It provides powerful tools
for constructing complex 3D models, including operations such as extrusion, sweeping, filleting,
chamfering, and Boolean operations. The module integrates with OpenCascade to leverage its robust
geometric kernel for precise 3D modeling.

Key Features:
- **Solid Class**:
  - Represents closed, bounded 3D shapes with methods for volume calculation, bounding box
    computation, and validity checks.
  - Includes constructors for primitive solids (e.g., box, cylinder, cone, torus) and advanced
    operations like lofting, revolving, and sweeping profiles along paths.

- **Mixin3D**:
  - Adds shared methods for operations like filleting, chamfering, splitting, and hollowing solids.
  - Supports advanced workflows such as finding maximum fillet radii and extruding with rotation or
    taper.

- **Boolean Operations**:
  - Provides utilities for union, subtraction, and intersection of solids.

- **Thickening and Offsetting**:
  - Allows transformation of faces or shells into solids through thickening.

This module is essential for generating and manipulating complex 3D geometries in the build123d
library, offering a comprehensive API for CAD modeling.

license:

    Copyright 2025 Gumyr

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

import copy
import json
import math
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, ClassVar, cast, overload

import numpy as np
from typing_extensions import Self, deprecated
from scipy.interpolate import BSpline
from scipy.sparse.linalg import splu

from bd_materials import FinishedMaterial

from build123d import strict
from build123d.build_enums import (
    CenterOf,
    GeomType,
    Keep,
    Kind,
    Transition,
    Until,
    Unit,
)
from build123d.geometry import (
    DEG2RAD,
    TOLERANCE,
    Axis,
    BoundBox,
    Color,
    Location,
    OrientedBoundBox,
    Plane,
    Vector,
    VectorLike,
)

from .one_d import Edge, Mixin1D, DrawingViewOutput, Wire
from .silhouette import Viewer, front_facing, split_by_silhouette
from .history import ShapeHistory
from . import _kernel as kernel
from . import _coaxial_blend, _contacts, _hidden_lines, _sheets
from ._coaxial_blend import CircleBlend, blend_circles, circle_blend
from ._user_warnings import warn_chamfer_sides
from ._kernel import (
    Body,
    Group,
    KernelError,
    KernelGapError,
    KernelRefusalError,
    blend_gap,
    gap,
    sc,
)
from .shape_core import (
    TOPODS,
    Joint,
    JointDict,
    Shape,
    ShapeList,
    _bounds,
    _kernel_fault,
    _mass_properties,
    _matrix_of,
)
from .two_d import (
    Face,
    Mixin2D,
    Shell,
    sort_wires_by_build_order,
)

from .zero_d import Vertex

if TYPE_CHECKING:  # pragma: no cover
    from .composite import Compound, Part  # pylint: disable=R0801


# Upstream's blends take two faces as tangent where their normals are within
# 0.1 rad of each other all along the edge, and leave such an edge sharp: in
# a list of edges it is passed over, and on its own there is nothing to blend.
_TANGENT_FACES = math.cos(0.1)


def _is_smooth(edge: Any) -> bool:
    """Do the two faces at an edge meet tangentially (no crease, or one too
    shallow for upstream's blends to round), all along it"""
    faces = list(dict.fromkeys(edge.faces()))
    if len(faces) != 2:
        return False
    start, end = edge.interval
    for fraction in (0.25, 0.5, 0.75):
        point = edge.point_at(start + (end - start) * fraction)
        normals = []
        for face in faces:
            normal = _face_normal_near(face, point)
            if normal is None:
                return False  # unknown: take it as a crease, for the blend to judge
            normals.append(normal)
        cosine = sum(a * b for a, b in zip(*normals))
        if cosine < _TANGENT_FACES:
            return False
    return True


def _face_normal_near(face: Any, point: Any) -> Any:
    """The outward normal of ``face`` at the point of it nearest ``point``, a
    point on one of its edges; None where the kernel finds no such point"""
    try:
        _, (u, v), _ = face.closest_point(point)
        return face.normal_at(u, v)
    except KernelGapError:
        raise
    except KernelError:
        # the search for the nearest point over the whole surface can fail
        # where a point of the face itself is still found
        try:
            return face.normal_at_point(point)
        except KernelGapError:
            raise
        except KernelError:
            return None


def _crease_fades(edge: Any) -> bool:
    """Is the crease at an edge clear somewhere along it: a round the kernel
    refuses as too small for it then fades out where the faces meet almost
    tangentially, rather than being too shallow all along"""
    if not isinstance(edge, kernel.EdgeView):
        return False
    faces = list(dict.fromkeys(edge.faces()))
    if len(faces) != 2:
        return False
    start, end = edge.interval
    turns = []
    for fraction in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0):
        point = edge.point_at(start + (end - start) * fraction)
        normals = [face.normal_at_point(point) for face in faces]
        if any(normal is None for normal in normals):
            continue
        cosine = max(-1.0, min(1.0, sum(a * b for a, b in zip(*normals))))
        turns.append(math.degrees(math.acos(cosine)))
    return bool(turns) and max(turns) > 5.0


def _tangent_chains(edges: list) -> list:
    """The edges with those running on from them tangentially: as upstream's
    blends do, a blend follows an edge on through each vertex where another
    crease continues it smoothly (the straight sides of a slot from one of
    its rounded ends, say)"""
    chosen = list(dict.fromkeys(edges))
    pending = list(chosen)
    parallel = math.cos(math.radians(0.5))
    while pending:
        edge = pending.pop()
        for vertex in edge.vertices():
            corner = Vector(*vertex.point)
            here = min(
                edge.interval, key=lambda t: (Vector(*edge.point_at(t)) - corner).length
            )
            tangent = Vector(*edge.tangent_at(here))
            for other in vertex.edges():
                if other in chosen or len(set(other.faces())) < 2 or _is_smooth(other):
                    continue
                there = min(
                    other.interval,
                    key=lambda t: (Vector(*other.point_at(t)) - corner).length,
                )
                onward = Vector(*other.tangent_at(there))
                if tangent.length == 0 or onward.length == 0:
                    continue
                if abs(tangent.normalized().dot(onward.normalized())) > parallel:
                    chosen.append(other)
                    pending.append(other)
    return chosen


#: A fillet or chamfer the kernel fails to build is tried again at these
#: fractions of its size, to tell a failure caused by the size from one that
#: does not depend on it
_SMALLER_BLENDS = (0.1, 0.01)

#: The smallest size a failed fillet or chamfer is tried again at: far above
#: the kernel's tolerance, so a failure there is not one of resolution
_SMALLEST_BLEND = 1e-4

#: The kind of the error for a fillet or chamfer of edges none of which has a
#: crease to blend
_NO_CREASE = "NoCrease"

#: The kind of the error for a fillet or chamfer the kernel built but whose
#: result is not valid
_NOT_VALID = "NotValid"


def _tighter_arcs(edges: Iterable[Edge], radius: float) -> list[float]:
    """The radii of the open circular arcs among ``edges`` smaller than ``radius``

    A fillet wider than such an arc is what OCCT builds and the kernel
    refuses as too large; a whole circle (the rim of a cylinder) is left out,
    as no fillet that wide fits there on either kernel.
    """
    found = []
    for edge in edges:
        try:
            if edge.geom_type != GeomType.CIRCLE or edge.is_closed:
                continue
            if edge.radius < radius - TOLERANCE:
                found.append(edge.radius)
        except (ValueError, KernelError):
            continue
    return found


def _round_fits_smooth_loops(solid: Shape, edges: list[Edge], radius: float) -> bool:
    """Do ``edges`` form closed loops without corners, along which a round of
    ``radius`` has room on every face it joins

    Such a round has no end and no corner, so only its size can stop it: it
    must fit inside the curvature of each face (a cylinder, sphere or torus
    tighter than the round leaves no room) and each face must be at least as
    wide as the round. Where all this holds and the
    kernel still refuses the round as too large, the limit is the kernel's:
    OCCT builds it.
    """
    if not edges:
        return False
    try:
        # each end of a selected edge meets exactly one other end, tangentially
        ends: list[tuple[Vector, Vector]] = []
        for edge in edges:
            ends.append((edge.position_at(0), edge.tangent_at(0)))
            ends.append((edge.position_at(1), edge.tangent_at(1)))
        for index, (point, tangent) in enumerate(ends):
            partners = [
                other
                for j, other in enumerate(ends)
                if j != index and (other[0] - point).length < TOLERANCE
            ]
            if len(partners) != 1:
                return False
            if abs(abs(tangent.dot(partners[0][1])) - 1) > 1e-6:
                return False
        faces = [
            face
            for face in solid.faces()
            if any(any(edge == own for own in face.edges()) for edge in edges)
        ]
        for face in faces:
            found = kernel.surface_type(face.wrapped)
            limit = {
                "cylinder": found.radius,
                "sphere": found.radius,
                "torus": found.minor_radius,
            }.get(found.kind)
            if limit is not None and limit < radius + TOLERANCE:
                return False
            # the width of a strip, the radius of a disc: twice its area over
            # the length of its boundary
            width = 2 * face.area / sum(edge.length for edge in face.edges())
            if width < radius + TOLERANCE:
                return False
    except (ValueError, KernelError):
        return False
    return True


class Mixin3D(Shape[TOPODS]):
    """Additional methods to add to 3D Shape classes"""

    joints: JointDict

    # ---- Operators ----

    # Only 3D shapes hold joints, so only their + accepts them. mypy refuses a
    # wider operand type on an overloaded operator override, hence the ignore.
    @overload  # type: ignore[override]
    def __add__(self, other: None) -> Self: ...
    @overload
    def __add__(
        self, other: Shape | Joint | Iterable[Shape | Joint]
    ) -> Self | Compound: ...
    def __add__(self, other):
        """fuse shape to self operator +; joints among other are bound to the result"""
        joints, shapes = Mixin3D._joint_operands(other)
        result = super().__add__(shapes)
        return result._with_joints(joints) if joints else result

    @staticmethod
    def _joint_operands(
        other: None | Shape | Joint | Iterable[Shape | Joint],
    ) -> tuple[list[Joint], None | Shape | list[Shape]]:
        """Separate the joints from the shapes in a ``+`` operand"""
        if isinstance(other, Joint):
            return [other], None
        if other is None or isinstance(other, Shape):
            return [], other
        items = list(other)
        return (
            [o for o in items if isinstance(o, Joint)],
            [o for o in items if not isinstance(o, Joint)],
        )

    def _with_joints(self, joints: Iterable[Joint]) -> Self:
        """A copy of self, sharing its geometry, with copies of ``joints`` bound to
        it. A joint under a label self already has replaces that joint in the copy.

        Raises:
            ValueError: a joint has no label, or two of the joints share a label
        """
        joints = list(joints)
        labels = [joint.label for joint in joints]
        if len(set(labels)) != len(labels):
            raise ValueError(f"Joint labels must be unique, got {labels}")
        result = copy.copy(self)
        for joint in joints:
            if not joint.label:
                raise ValueError("A joint added to a part needs a label")
            result.joints[joint.label] = copy.deepcopy(joint)
        return result

    find_intersection_points = Mixin2D.find_intersection_points

    # ---- Properties ----

    @property
    def _dim(self) -> int | None:
        """Dimension of Solids"""
        return 3

    # ---- Class Methods ----

    @classmethod
    def extrude(
        cls, obj: Shape, direction: VectorLike
    ) -> Edge | Face | Shell | Solid | Compound:
        """Unused - only here because Mixin1D is a subclass of Shape"""
        raise gap("extrude", "extruding a face into a solid")

    @staticmethod
    def _make_3d_result(bodies: Any) -> Solid | Part:
        """Wrap the bodies of a 3D operation's result as topology, not as the
        source subclass: a Solid for one, a Part for several. ``bodies`` is a
        list of bodies or a kernel value holding them."""
        if not isinstance(bodies, (list, tuple)):
            bodies = kernel.bodies(bodies, "a 3D result")
        values = [lump for body in bodies for lump in kernel.result_values(body)]
        if len(values) == 1:
            return Solid(values[0])
        return cast("Part", Shape.make_composite([Solid(v) for v in values], 3))

    def _blend(
        self,
        operation: str,
        edge_list: Iterable[Edge],
        size: float,
        records: list | None = None,
        size2: float | None = None,
        face: Face | None = None,
    ) -> list[Body]:
        """The bodies of self with ``edge_list`` filleted or chamfered by the
        kernel, each edge on the body it belongs to; the record of what it did
        is appended to ``records`` if given

        A chamfer with ``size2`` is ``size`` back along ``face`` (or the first
        face of each edge) and ``size2`` along the other face."""
        edges = list(edge_list)
        own = kernel.bodies(self.wrapped, operation)
        by_body: dict[int, list] = {}
        carried: dict[Any, Any] | None = None
        for edge in edges:
            view = edge.wrapped
            if isinstance(view, kernel.EdgeView) and not any(
                view.body is body for body in own
            ):
                # an edge of an earlier shape that an operation carried into
                # this one unchanged is this shape's edge, as upstream
                if carried is None:
                    carried = {
                        kernel.identity_key(mine): mine
                        for body in own
                        for mine in body.edges()
                    }
                view = carried.get(kernel.identity_key(view), view)
            if not isinstance(view, kernel.EdgeView) or not any(
                view.body is body for body in own
            ):
                raise ValueError(f"Some edges given to {operation} are not part of this shape")
            if len(set(view.faces())) < 2 or _is_smooth(view):
                # a seam, where a face meets itself, and an edge where two
                # faces meet tangentially have no crease to blend
                continue
            by_body.setdefault(id(view.body), []).append(view)
        if edges and not by_body:
            # as upstream: nothing given can be blended, which is an error,
            # not the shape handed back unchanged
            error = KernelError(f"there are no suitable edges for {operation}")
            error.kind = _NO_CREASE
            raise error
        kind = "round" if operation == "fillet" else "chamfer"
        blended = []
        side_by_side: dict = {}
        for body in own:
            if id(body) not in by_body:
                blended.append(body)
                continue
            edges_here = by_body[id(body)]
            if size2 is None:
                edges_here = _tangent_chains(edges_here)
                sides = None
            else:
                sides = []
                for view in edges_here:
                    side = view.faces()[0] if face is None else face.wrapped
                    if side not in view.faces():
                        # a face carried into this shape from an earlier one
                        side = next(
                            (
                                mine
                                for mine in view.faces()
                                if kernel.same(mine, side)
                            ),
                            side,
                        )
                    if side not in view.faces():
                        raise ValueError("Some edges are not part of the face")
                    sides.append(side)
            # full circles between coaxial planes, cylinders and cones are
            # blended by a boolean with a revolved tool first: the kernel's
            # blend is slow on them
            start, rest, rest_sides, steps = body, edges_here, sides, []
            circles = _circle_blends(edges_here, kind, size, size2, sides)
            if circles:
                chosen = {circle.edge for circle in circles}
                others = [v for v in edges_here if v not in chosen]
                other_sides = (
                    None
                    if sides is None
                    else [s for v, s in zip(edges_here, sides) if v not in chosen]
                )
                done = blend_circles(body, circles, others, other_sides)
                if done is not None:
                    start, rest, rest_sides, steps = done
            if not rest:
                result, record = start, None
            else:
                try:
                    result, record = self._blend_kernel(
                        start, rest, kind, size, size2, rest_sides, records is not None
                    )
                except KernelGapError:
                    raise
                except KernelError:
                    if start is body:
                        raise
                    # the kernel could not blend the other edges after the
                    # circles: blend them all together, as it would have
                    start, rest, steps = body, edges_here, []
                    result, record = self._blend_kernel(
                        body, edges_here, kind, size, size2, sides, records is not None
                    )
            blended.append(result)
            if record is not None:
                steps.append(
                    ShapeHistory.from_kernel(
                        record, [start], result, blended=rest
                    ).steps[0]
                )
            if records is not None and steps and (record is not None or not rest):
                side_by_side.update(ShapeHistory(steps)._flattened())
        if records is not None:
            records.append(ShapeHistory([side_by_side], before=[self.wrapped]))
        return blended

    @staticmethod
    def _blend_kernel(
        body: Body,
        edges: list,
        kind: str,
        size: float,
        size2: float | None,
        sides: list | None,
        recorded: bool,
    ) -> tuple[Body, Any]:
        """``body`` with ``edges`` blended by the kernel, and its record of
        what it did if ``recorded`` and the kernel could keep one"""
        if size2 is None:
            function, arguments = sc.blend, (body, edges, size)
            options: dict = {"kind": kind}
            if kind == "chamfer" and _has_closed_corner(edges):
                # where every edge at a corner is chamfered, cut the corner
                # off with a facet (a triangle at three edges), as OCCT does,
                # rather than run the chamfer planes on to a point. Only
                # asked where there is such a corner: it costs the kernel
                # time on every chamfer
                options["chamfer_corner"] = "facet"
            else:
                # where two rounds meet at a sharp edge they do not round
                # and their mitre can't be joined, as at the rim of a
                # D-shaped hole, let the kernel turn them round the edge
                # as OCCT does; a blend whose mitre builds is unchanged
                options["turn"] = "mitre_first"
        else:
            function, arguments = sc.chamfer_sides, (body, edges, sides, size)
            options = {"distance2": size2}
        record = None
        if recorded:
            try:
                result, record = function(*arguments, history=True, **options)
            except KernelGapError:
                raise
            except KernelError:
                # the kernel can fail to record a blend it can build
                record = None
        if record is None:
            result = function(*arguments, **options)
        return result, record

    def _blend_failure(
        self,
        operation: str,
        err: KernelError,
        edge_list: list[Edge],
        size: float,
        size2: float | None = None,
        face: Face | None = None,
    ) -> ValueError:
        """The error for a fillet or chamfer the kernel could not build

        A :class:`BlendGapError` when the failure does not depend on the size
        asked: none of the edges has a crease to blend, or the blend fails at
        much smaller sizes too. Otherwise the ``ValueError`` that suggests a
        smaller size, as upstream's.
        """
        noun = operation
        measure = "radius" if operation == "fillet" else "length"
        if getattr(err, "kind", None) == _NO_CREASE:
            return blend_gap(
                "blend-no-crease",
                f"Failed creating a {noun}: none of the edges given has a crease"
                f" to blend (each is a seam, or an edge where its two faces meet"
                f" tangentially), so a smaller {measure} will not help; give"
                f" edges where two faces meet at an angle",
            )
        # the kernel says when a smaller size would build (remedy "resize"),
        # and a blend it built that is not valid is reported as upstream
        # does; for any other failure, try much smaller sizes to tell whether
        # the size is the cause
        smaller = (
            []
            if getattr(err, "remedy", None) == "resize"
            or getattr(err, "kind", None) == _NOT_VALID
            else self._fails_smaller(operation, edge_list, size, size2, face)
        )
        if not smaller:
            if operation == "fillet":
                return ValueError(
                    f"Failed creating a fillet with radius of {size}, try a"
                    f" smaller value or use max_fillet() to find the largest"
                    f" valid fillet radius"
                )
            return ValueError(
                "Failed creating a chamfer, try a smaller length value(s)"
            )
        asked = f"{size:g}" if size2 is None else f"{size:g} and {size2:g}"
        tried = " and ".join(f"{value:g}" for value in smaller)
        message = (
            f"Failed creating a {noun} with {measure} {asked}: it fails with"
            f" {measure} {tried} too, so a smaller {measure} will not help."
        )
        if operation == "fillet" and self._builds("chamfer", edge_list, size):
            message += f" A chamfer of the same edges with length {size:g} builds."
        if len(edge_list) > 1:
            message += (
                f" The {len(edge_list)} edges are blended together: a {noun} of"
                f" fewer of them at a time, or of other edges, may build."
            )
        detail = " ".join(str(err).split())
        if detail:
            message += f" The kernel reports: {detail[:200]}"
        return blend_gap("blend-any-size", message)

    def _builds(
        self,
        operation: str,
        edge_list: list[Edge],
        size: float,
        size2: float | None = None,
        face: Face | None = None,
    ) -> bool:
        """Does the kernel build a valid fillet or chamfer of ``edge_list``
        of this size?"""
        try:
            bodies = self._blend(operation, edge_list, size, size2=size2, face=face)
            return self._make_3d_result(bodies).is_valid
        except KernelError:
            return False

    def _fails_smaller(
        self,
        operation: str,
        edge_list: list[Edge],
        size: float,
        size2: float | None,
        face: Face | None,
    ) -> list[float]:
        """The smaller sizes a failed fillet or chamfer was tried at, if it
        fails at every one of them; empty if one builds (the size is the
        cause) or the sizes would be too small to try"""
        tried = []
        for fraction in _SMALLER_BLENDS:
            smaller = size * fraction
            if smaller < _SMALLEST_BLEND:
                return []
            other = None if size2 is None else size2 * fraction
            if self._builds(operation, edge_list, smaller, other, face):
                return []
            tried.append(smaller)
        return tried

    # ---- Instance Methods ----

    def center(self, center_of: CenterOf = CenterOf.MASS) -> Vector:
        """Return center of object

        Find center of object

        Args:
            center_of (CenterOf, optional): center option. Defaults to CenterOf.MASS.

        Raises:
            ValueError: Center of GEOMETRY is not supported for this object
            NotImplementedError: Unable to calculate center of mass of this object

        Returns:
            Vector: center
        """
        self._needs_geometry("center")
        if center_of == CenterOf.GEOMETRY:
            raise ValueError("Center of GEOMETRY is not supported for this object")
        if center_of == CenterOf.MASS:
            middle = Vector(*_mass_properties(self.wrapped)["center"])
        else:  # center_of == CenterOf.BOUNDING_BOX:
            middle = self.bounding_box().center()
        return middle

    @strict.checked("chamfer")
    def chamfer(
        self,
        length: float,
        length2: float | None,
        edge_list: Iterable[Edge],
        face: Face | None = None,
    ) -> Solid | Part:
        """Chamfer

        Chamfers the specified edges of this solid.

        Args:
            length (float): length > 0, the length (length) of the chamfer
            length2 (Optional[float]): length2 > 0, optional parameter for asymmetrical
                chamfer. Should be `None` if not required.
            edge_list (Iterable[Edge]): a list of Edge objects, which must belong to
                this solid
            face (Face, optional): identifies the side where length is measured. The edge(s)
                must be part of the face

        Raises:
            ValueError: The chamfer could not be created.
            BlendGapError: The chamfer fails whatever its length, so a smaller
                one will not help (a ``ValueError`` and a ``KernelGapError``).

        Returns:
            Solid | Part:  Chamfered solid or 3D composite
        """
        edge_list = list(edge_list)
        if face:
            if any(edge for edge in edge_list if edge not in face.edges()):
                raise ValueError("Some edges are not part of the face")
        else:
            # which face of an edge gets ``length`` follows the kernel's face
            # order, which is not OCCT's
            warn_chamfer_sides(length, length2, "face")

        asymmetric = length2 is not None and length2 != length
        try:
            records: list[ShapeHistory] = []
            new_shape = self._make_3d_result(
                self._blend(
                    "chamfer",
                    edge_list,
                    length,
                    records,
                    size2=length2 if asymmetric else None,
                    face=face if asymmetric else None,
                )
            )
            if not new_shape.is_valid:
                invalid = KernelError("the chamfered shape is not valid")
                invalid.kind = _NOT_VALID
                raise invalid
        except KernelGapError:
            raise
        except KernelError as err:
            if "corner_edges_not_computed" in str(err):
                # the kernel's blend can't build the corner where chamfers
                # along edges that meet at an angle join; OCCT does
                raise gap(
                    "blend-corner",
                    "a chamfer of edges whose corner the kernel cannot join",
                ) from err
            raise self._blend_failure(
                "chamfer",
                err,
                edge_list,
                length,
                length2 if asymmetric else None,
                face if asymmetric else None,
            ) from err
        self.copy_attributes_to(new_shape, ["wrapped", "_NodeMixin__children"])
        return new_shape._made_by(records[0] if records else None)

    def dprism(
        self,
        basis: Face | None,
        bounds: list[Face | Wire],
        depth: float | None = None,
        taper: float = 0,
        up_to_face: Face | None = None,
        thru_all: bool = True,
        additive: bool = True,
    ) -> Solid:
        """dprism

        Make a prismatic feature (additive or subtractive)

        Args:
            basis (Optional[Face]): face to perform the operation on
            bounds (list[Union[Face,Wire]]): list of profiles
            depth (float, optional): depth of the cut or extrusion. Defaults to None.
            taper (float, optional): in degrees. Defaults to 0.
            up_to_face (Face, optional): a face to extrude until. Defaults to None.
            thru_all (bool, optional): cut thru_all. Defaults to True.
            additive (bool, optional): Defaults to True.

        Returns:
            Solid: prismatic feature
        """
        del basis  # the profiles are extruded along their own normals
        if isinstance(bounds[0], Wire):
            sorted_profiles = sort_wires_by_build_order(bounds)
            faces = [Face(p[0], p[1:]) for p in sorted_profiles]
        else:
            faces = list(bounds)

        reach = 2 * _max_dimension(self, *faces)
        shape: Shape = self
        for face in faces:
            normal = face.normal_at(face.center())
            length = reach if (thru_all or depth is None) else depth
            if up_to_face is not None:
                length = reach
            prism = Solid.extrude_taper(face, normal * length, taper)
            if up_to_face is not None:
                # what lies before the limit, seen from the profile
                pieces = prism.split(up_to_face, keep=Keep.ALL)
                start = face.center()
                kept = [p for p in pieces if p.distance(Vertex(start)) < TOLERANCE]
                if not kept:
                    raise ValueError("the profile does not reach the limit face")
                prism = kept[0]
            shape = shape.fuse(prism) if additive else shape.cut(prism)

        result = self.__class__(shape.wrapped)
        self.copy_attributes_to(result, ["wrapped", "_NodeMixin__children"])
        return result

    @strict.checked("fillet")
    def fillet(self, radius: float, edge_list: Iterable[Edge]) -> Solid | Part:
        """Fillet

        Fillets the specified edges of this solid.

        Args:
            radius (float): float > 0, the radius of the fillet
            edge_list (Iterable[Edge]): a list of Edge objects, which must belong to this solid

        Raises:
            ValueError: The fillet could not be created.
            BlendGapError: The fillet fails whatever its radius, so a smaller
                one will not help (a ``ValueError`` and a ``KernelGapError``).

        Returns:
            Solid | Part: Filleted solid or 3D composite
        """
        edge_list = list(edge_list)
        try:
            records: list[ShapeHistory] = []
            new_shape = self._make_3d_result(
                self._blend("fillet", edge_list, radius, records)
            )
            if not new_shape.is_valid:
                invalid = KernelError("the filleted shape is not valid")
                invalid.kind = _NOT_VALID
                raise invalid
        except KernelGapError:
            raise
        except KernelError as err:
            tight = _tighter_arcs(edge_list, radius)
            if tight and isinstance(err, kernel.KernelRefusalError):
                # A round wider than a convex corner arc it runs along: its
                # contact on the face folds over at the corner. OCCT closes the
                # fold; the kernel refuses the round as too large.
                raise gap(
                    "fillet-tight-arc",
                    f"a fillet of radius {radius} along a corner arc of radius "
                    f"{min(tight):.6g}",
                ) from err
            if "corner_edges_not_computed" in str(err):
                # where the round meets itself or another, the kernel's blend
                # can't build the corner; OCCT does
                raise gap(
                    "blend-corner",
                    f"a fillet of radius {radius} whose corner the kernel cannot join",
                ) from err
            if getattr(err, "kind", None) == "RoundTooSmall" and any(
                _crease_fades(edge.wrapped) for edge in edge_list
            ):
                # the faces at an edge turn by too little somewhere along it
                # for a round of this radius, where the crease fades out into
                # a tangent join; OCCT rounds it, narrowing to nothing. (A
                # crease too shallow all along it is refused by both.)
                fit = getattr(err, "fit", None) or {}
                smallest = fit.get("size")
                raise gap(
                    "fillet-fading-crease",
                    f"a fillet of radius {radius} along an edge whose faces meet"
                    " almost tangentially somewhere along it"
                    + (
                        ""
                        if smallest is None
                        else f" (the smallest round the kernel builds there is "
                        f"{smallest:.6g})"
                    ),
                ) from err
            if isinstance(err, kernel.KernelRefusalError) and _round_fits_smooth_loops(
                self, edge_list, radius
            ):
                raise gap(
                    "fillet-size",
                    f"a fillet of radius {radius} round closed smooth edges, which"
                    " fits the faces but the kernel builds only smaller",
                ) from err
            raise self._blend_failure("fillet", err, edge_list, radius) from err
        self.copy_attributes_to(new_shape, ["wrapped", "_NodeMixin__children"])
        return new_shape._made_by(records[0] if records else None)

    @strict.checked("hollow")
    def hollow(
        self,
        faces: Iterable[Face] | None,
        thickness: float,
        tolerance: float = 0.0001,
        kind: Kind = Kind.ARC,
    ) -> Solid:
        """Hollow

        Return the outer shelled solid of self.

        Args:
            faces (Optional[Iterable[Face]]): faces to be removed,
            which must be part of the solid. Can be an empty list.
            thickness (float): shell thickness - positive shells outwards, negative
                shells inwards.
            tolerance (float, optional): modelling tolerance of the method. Defaults to 0.0001.
            kind (Kind, optional): intersection type. Defaults to Kind.ARC.

        Raises:
            ValueError: Kind.TANGENT not supported
            RuntimeError: the kernel could not build the shell

        Returns:
            Solid: A hollow solid.
        """
        faces = list(faces) if faces else []
        if kind == Kind.TANGENT:
            raise ValueError("Kind.TANGENT not supported")

        return_value = self._wall(faces, thickness, kind, "hollow")
        self.copy_attributes_to(return_value, ["wrapped", "_NodeMixin__children"])
        return return_value

    def _wall(
        self, openings: list[Face], thickness: float, kind: Kind, operation: str
    ) -> Solid:
        """The kernel's shell of self: ``openings`` removed and the rest made a
        wall of ``thickness`` (negative: inward); no openings gives a closed
        solid with a void"""
        own = kernel.bodies(self.wrapped, operation)
        if len(own) != 1:
            raise gap("shell", f"{operation} of several solids at once")
        body = own[0]
        views = []
        for face in openings:
            view = face.wrapped
            if not isinstance(view, kernel.FaceView) or view.body is not body:
                raise ValueError(f"Some faces given to {operation} are not part of this shape")
            views.append(view)
        if kind == Kind.ARC and _has_edges_rounded_by_arcs(body, views, thickness):
            raise gap(
                "offset-arc",
                "a wall whose corners are rounded (Kind.ARC); Kind.INTERSECTION "
                "is supported",
            )
        try:
            result = sc.shell(body, views, thickness)
        except KernelGapError:
            raise
        except KernelError as err:
            raise RuntimeError(
                f"{operation} Error, an alternative kind may resolve this error"
            ) from err
        return Solid(result)

    def _grown(self, distance: float, kind: Kind) -> Solid:
        """self moved ``distance`` along its outward normals (negative:
        shrunk), convex edges rounded (Kind.ARC) or extended until the moved
        faces meet (Kind.INTERSECTION)"""
        own = kernel.bodies(self.wrapped, "offset")
        if len(own) != 1:
            raise gap("shell", "offset of several solids at once")
        try:
            result = sc.offset_solid(own[0], distance, round=kind == Kind.ARC)
        except KernelGapError:
            raise
        except KernelError as err:
            raise RuntimeError(
                "offset Error, an alternative kind may resolve this error"
            ) from err
        return Solid(result)

    def _intersect(
        self,
        other: Shape | Vector | Location | Axis | Plane,
        tolerance: float = 1e-6,
        include_touched: bool = False,
    ) -> ShapeList | None:
        """Single-object intersection for Solid.

        Returns same-dimension overlap or crossing geometry:
        - Solid + Solid → Solid (volume overlap)
        - Solid + Face → Face (portion in/on solid)
        - Solid + Edge → Edge (portion through solid)

        Args:
            other: Shape or geometry object to intersect with
            tolerance: tolerance for intersection detection
            include_touched: if True, include boundary contacts
                (shapes touching the solid's surface without penetrating)
        """
        # Convert geometry objects to shapes, an Axis or a Plane reaching
        # past the whole of this shape
        other = _contacts.bounded(other, self)

        def filter_redundant_touches(items: ShapeList) -> ShapeList:
            """Remove vertices/edges that lie on higher-dimensional results."""
            edges = [r for r in items if isinstance(r, Edge)]
            faces = [r for r in items if isinstance(r, Face)]
            solids = [r for r in items if isinstance(r, Solid)]
            return ShapeList(
                r
                for r in items
                if not (
                    isinstance(r, Vertex)
                    and (
                        any(e.distance_to(r) <= tolerance for e in edges)
                        or any(f.distance_to(r) <= tolerance for f in faces)
                        or any(
                            sf.distance_to(r) <= tolerance
                            for s in solids
                            for sf in s.faces()
                        )
                    )
                )
                and not (
                    isinstance(r, Edge)
                    and any(f.distance_to(r.center()) <= tolerance for f in faces)
                )
            )

        results: ShapeList = ShapeList()

        # Trim infinite edges before OCCT operations
        if isinstance(other, Edge) and other.is_infinite:
            bbox = self.bounding_box(optimal=False)
            other = other.trim_infinite(
                bbox.diagonal + (other.center() - bbox.center()).length
            )

        # Solid + Solid/Face/Shell/Edge/Wire: use Common
        if isinstance(other, (Solid, Face, Shell, Edge, Wire)):
            intersection = self._bool_op_list((self,), (other,), "intersect")
            results.extend(intersection.expand())
        # Solid + Vertex: point containment check
        elif isinstance(other, Vertex):
            if self.is_inside(Vector(other), tolerance):
                results.append(other)

        # Delegate to higher-order shapes (Compound)
        # Don't pass include_touched - outer caller handles touches
        else:
            result = other._intersect(self, tolerance, include_touched=False)
            if result:
                results.extend(result)

        # Add boundary contacts if requested (only Solid has touch method)
        if include_touched and isinstance(self, Solid):
            results.extend(self.touch(other, tolerance))
            results = filter_redundant_touches(ShapeList(dict.fromkeys(results)))

        return results if results else None

    def is_inside(self, point: VectorLike, tolerance: float = 1.0e-6) -> bool:
        """Returns whether or not the point is inside a solid or compound
        object within the specified tolerance.

        Args:
          point: tuple or Vector representing 3D point to be tested
          tolerance: tolerance for inside determination, default=1.0e-6
          point: VectorLike:
          tolerance: float:  (Default value = 1.0e-6)

        Returns:
          bool indicating whether or not point is within solid

        """
        del tolerance  # the kernel classifies within its own tolerance
        where = tuple(Vector(point))
        return any(
            body.classify_point(where) in ("inside", "on")
            for body in kernel.bodies(self.wrapped, "is_inside")
            if body.kind == "solid"
        )

    def max_fillet(
        self,
        edge_list: Iterable[Edge],
        tolerance=0.1,
        max_iterations: int = 10,
    ) -> float:
        """Find Maximum Fillet Size

        Find the largest fillet radius for the given Shape and edges with a
        recursive binary search.

        Example:

              max_fillet_radius = my_shape.max_fillet(shape_edges)
              max_fillet_radius = my_shape.max_fillet(shape_edges, tolerance=0.5, max_iterations=8)


        Args:
            edge_list (Iterable[Edge]): a sequence of Edge objects, which must belong to this solid
            tolerance (float, optional): maximum error from actual value. Defaults to 0.1.
            max_iterations (int, optional): maximum number of recursive iterations. Defaults to 10.

        Raises:
            RuntimeError: failed to find the max value
            ValueError: the provided Shape is invalid

        Returns:
            float: maximum fillet radius
        """

        if not self.is_valid:
            raise ValueError("Invalid Shape")
        edges = list(edge_list)

        def fits(radius: float) -> bool:
            try:
                for body in self._blend("fillet", edges, radius):
                    if not body.check().valid:
                        return False
            except KernelGapError:
                raise
            except KernelError:
                return False
            return True

        # bisection over the same windows as always, so the answer, which is
        # only as close as the tolerance, is the same
        window_min, window_max = 0.0, 2 * self.bounding_box().diagonal
        for _ in range(max_iterations):
            window_mid = (window_min + window_max) / 2
            if not fits(window_mid):
                window_max = window_mid
                continue
            if window_mid - window_min <= tolerance:
                return window_mid
            window_min = window_mid
        raise RuntimeError(
            f"Failed to find the max value within {tolerance} in {max_iterations}"
        )

    @strict.checked("offset_3d")
    def offset_3d(
        self,
        openings: Iterable[Face] | None,
        thickness: float,
        tolerance: float = 0.0001,
        kind: Kind = Kind.ARC,
    ) -> Solid:
        """Shell

        Make an offset solid of self.

        Args:
            openings (Optional[Iterable[Face]]): faces to be removed,
                which must be part of the solid. Can be an empty list.
            thickness (float): offset amount - positive offset outwards, negative inwards
            tolerance (float, optional): modelling tolerance of the method. Defaults to 0.0001.
            kind (Kind, optional): intersection type. Defaults to Kind.ARC.

        Raises:
            ValueError: Kind.TANGENT not supported
            RuntimeError: the kernel could not build the offset

        Returns:
            Solid: A shelled solid.
        """
        openings = list(openings) if openings else []
        if kind == Kind.TANGENT:
            raise ValueError("Kind.TANGENT not supported")

        if not openings:
            offset_solid = self._grown(thickness, kind)
        else:
            offset_solid = self._wall(openings, thickness, kind, "offset")
        self.copy_attributes_to(offset_solid, ["wrapped", "_NodeMixin__children"])
        return offset_solid

    def drawing_view(
        self,
        viewpoint: VectorLike,
        up: VectorLike = (0, 0, 1),
        look_at: VectorLike | None = None,
        focus: float | None = None,
    ) -> DrawingViewOutput:
        """drawing_view

        The line drawing of this shape as seen from a viewpoint: its edges,
        split into visible and hidden by hidden-line removal.

        Each line of the drawing is returned once. Edges that lie on another
        visible edge are dropped, as are hidden edges that lie under a visible
        one, and the remaining edges that lie on the same curve and touch or
        overlap, such as the two copies of the join between unfused parts or
        the pieces of an edge split by hidden-line removal, are merged into
        one. Visible and hidden edges are merged separately.

        Edges that the kernel returns as splines but which are straight,
        circular or elliptical come back as lines, circles and ellipses.

        Args:
            viewpoint (VectorLike): where the view is taken from
            up (VectorLike, optional): direction of the view's y axis.
                Defaults to (0, 0, 1).
            look_at (VectorLike, optional): point the view is centred on.
                Defaults to None (center of shape).
            focus (float, optional): the focal length for a perspective view.
                Defaults to None (orthographic view).

        Returns:
            DrawingViewOutput: visible and hidden edges
        """
        if self.is_empty:
            raise ValueError("Can't project an empty shape")
        return _hidden_lines.drawing_view(self, viewpoint, up, look_at, focus)

    @deprecated("project_to_viewport is deprecated; use drawing_view instead.")
    def project_to_viewport(
        self,
        viewport_origin: VectorLike,
        viewport_up: VectorLike = (0, 0, 1),
        look_at: VectorLike | None = None,
        focus: float | None = None,
    ) -> DrawingViewOutput:
        """project_to_viewport

        .. deprecated::
            Use :meth:`drawing_view` instead.
        """
        return self.drawing_view(viewport_origin, viewport_up, look_at, focus)


class Solid(Mixin3D[Body]):
    """A Solid in build123d represents a three-dimensional solid geometry
    in a topological structure. A solid is a closed and bounded volume, enclosing
    a region in 3D space. It comprises faces, edges, and vertices connected in a
    well-defined manner. Solid modeling operations, such as Boolean
    operations (union, intersection, and difference), are often performed on
    Solid objects to create or modify complex geometries."""

    build123d_type: ClassVar[str] = "Solid"
    order = 3.0
    # ---- Constructor ----

    def __init__(
        self,
        obj: Body | Shell | None = None,
        label: str = "",
        color: Color | None = None,
        material: FinishedMaterial | None = None,
        joints: dict[str, Joint] | None = None,
        parent: Compound | None = None,
    ):
        """Build a solid from an OCCT TopoDS_Shape/TopoDS_Solid

        Args:
            obj (TopoDS_Shape | Shell, optional): OCCT Solid or Shell. A Shell
                must be closed, as a solid is the region it encloses.
            label (str, optional): Defaults to ''.
            color (Color, optional): Defaults to None.
            material (str, optional): tag for external tools. Defaults to ''.
            joints (dict[str, Joint], optional): names joints. Defaults to None.
            parent (Compound, optional): assembly parent. Defaults to None.

        Raises:
            ValueError: the Shell is not closed
        """

        if isinstance(obj, Shell):
            obj = Solid._make_solid(obj)

        super().__init__(
            obj=obj,
            # label="" if label is None else label,
            label=label,
            color=color,
            parent=parent,
        )
        self.material = material
        self.joints = JointDict(self, joints)

    # ---- Properties ----

    @property
    def volume(self) -> float:
        """volume - the volume of this Solid"""
        # For backward compatibility, material does not set density of GProp_GProps
        # hence density == 1, and OCCT mass == volume
        return self.compute_volume()

    def mass(self, mass_unit: Unit = Unit.G, length_unit: Unit = Unit.MM) -> float:
        """mass - the mass of this Solid"""
        return self.compute_mass(mass_unit, length_unit)

    # ---- Instance Methods ----

    def touch(
        self,
        other: Shape,
        tolerance: float = 1e-6,
        found_solids: ShapeList | None = None,
    ) -> ShapeList[Vertex | Edge | Face]:
        """Find where this Solid's boundary contacts another shape.

        Returns geometry where boundaries contact without interior overlap:
        - Solid + Solid → Face + Edge + Vertex (all boundary contacts)
        - Solid + Face/Shell → Face + Edge + Vertex (boundary contacts)
        - Solid + Edge/Wire → Vertex (edge endpoints on solid boundary)
        - Solid + Vertex → Vertex if on boundary
        - Solid + Compound → distributes over compound elements

        Args:
            other: Shape to check boundary contacts with
            tolerance: tolerance for contact detection
            found_solids: pre-found intersection solids to filter against

        Returns:
            ShapeList of boundary contact geometry (empty if no contact)
        """

        # Helper functions for common geometric checks (for readability)
        # Single shape versions for checking against one shapes
        def vertex_on_edge(v: Vertex, e: Edge) -> bool:
            return v.distance_to(e) <= tolerance

        def vertex_on_face(v: Vertex, f: Face) -> bool:
            return v.distance_to(f) <= tolerance

        def edge_on_face(e: Edge, f: Face) -> bool:
            # Can't use distance_to (e.g. normal vector would match), need Common
            return bool(self._bool_op_list((e,), (f,), "intersect"))

        # Multi shape versions for checking against multiple shapes
        def vertex_on_edges(v: Vertex, edges: Iterable[Edge]) -> bool:
            return any(vertex_on_edge(v, e) for e in edges)

        def vertex_on_faces(v: Vertex, faces: Iterable[Face]) -> bool:
            return any(vertex_on_face(v, f) for f in faces)

        def edge_on_faces(e: Edge, faces: Iterable[Face]) -> bool:
            return any(edge_on_face(e, f) for f in faces)

        def face_point_normal(face: Face, u: float, v: float) -> tuple[Vector, Vector]:
            """Get both position and normal at UV coordinates.
            Args
                u (float): the horizontal coordinate in the parameter space of the Face,
                    between 0.0 and 1.0
                v (float): the vertical coordinate in the parameter space of the Face,
                    between 0.0 and 1.0
            Returns:
                tuple[Vector, Vector]: [point on Face, normal at point]
            """
            view = kernel.face_view(face.wrapped)
            (u0, u1), (v0, v1) = view.uv_bounds()
            u_val = u0 + u * (u1 - u0)
            v_val = v0 + v * (v1 - v0)
            return Vector(*view.point_at(u_val, v_val)), Vector(
                *view.normal_at(u_val, v_val)
            )

        def faces_equal(f1: Face, f2: Face, grid_size: int = 4) -> bool:
            """Check if two faces are geometrically equal.

            Face == uses topological equality (same OCC object), but we need
            geometric equality. For performance reasons apply a heuristic
            approach: Compare a grid of UV sample points, checking both position and
            normal direction match within tolerance.
            """
            # Early reject: bounding box check
            bb1 = f1.bounding_box(optimal=False)
            bb2 = f2.bounding_box(optimal=False)
            if not bb1.intersects(bb2, tolerance):
                return False

            # Compare grid_size x grid_size grid of points in UV space
            for i in range(grid_size):
                u = i / (grid_size - 1)
                for j in range(grid_size):
                    v = j / (grid_size - 1)
                    pos1, norm1 = face_point_normal(f1, u, v)
                    pos2, norm2 = face_point_normal(f2, u, v)
                    if (pos1 - pos2).length > tolerance or abs(norm1.dot(norm2)) < 0.99:
                        return False
            return True

        def is_duplicate(shape: Shape, existing: Iterable[Shape]) -> bool:
            if isinstance(shape, Vertex):
                return any(
                    isinstance(v, Vertex) and Vector(shape) == Vector(v)
                    for v in existing
                )
            if isinstance(shape, Edge):
                # either way round: the curves where faces meet have no
                # direction of their own
                return any(
                    isinstance(e, Edge)
                    and (
                        shape.geom_equal(e, tolerance)
                        or _contacts.same_curve(shape.wrapped, e.wrapped, tolerance)
                    )
                    for e in existing
                )
            if isinstance(shape, Face):
                # Heuristic approach
                return any(
                    isinstance(f, Face) and faces_equal(shape, f) for f in existing
                )
            return False

        results: ShapeList = ShapeList()

        if isinstance(other, (Solid, Face, Shell)):
            # Unified handling: iterate over face pairs
            # For Solid+Solid: get intersection solids to filter results that bound them
            intersect_faces = []
            if isinstance(other, Solid):
                if found_solids is None:
                    found_solids = ShapeList(
                        self._intersect(other, tolerance, include_touched=False) or []
                    )
                intersect_faces = [f for s in found_solids for f in s.faces()]

            # Pre-calculate bounding boxes for early rejection
            self_faces = [(f, f.bounding_box(optimal=False)) for f in self.faces()]
            other_faces = [(f, f.bounding_box(optimal=False)) for f in other.faces()]

            # First pass: collect touch/intersect results from face pairs,
            # filtering against intersection solid faces
            raw_results: ShapeList = ShapeList()
            for sf, sf_bb in self_faces:
                for of, of_bb in other_faces:
                    if not sf_bb.intersects(of_bb, tolerance):
                        continue

                    # Process touch first (cheap), then intersect (expensive)
                    # Face touch gives tangent vertices
                    for r in sf.touch(of, tolerance=tolerance):
                        if not is_duplicate(r, raw_results) and not vertex_on_faces(
                            r, intersect_faces
                        ):
                            raw_results.append(r)

                    # Face intersect gives shared faces/edges (touch handled above)
                    for r in sf.intersect(of, tolerance=tolerance) or []:
                        if not is_duplicate(r, raw_results) and not edge_on_faces(
                            r, intersect_faces
                        ):
                            raw_results.append(r)

            # Second pass: filter lower-dimensional results against higher-dimensional
            all_faces = [f for f in raw_results if isinstance(f, Face)]
            all_edges = [e for e in raw_results if isinstance(e, Edge)]

            def is_maximal_touch_result(shape: Shape) -> bool:
                """Return True if shape isn't contained by a higher-dimensional result."""
                if isinstance(shape, Face):
                    return True
                if isinstance(shape, Edge):
                    return not edge_on_faces(shape, all_faces)
                if isinstance(shape, Vertex):
                    return not vertex_on_faces(
                        shape, all_faces
                    ) and not vertex_on_edges(shape, all_edges)
                return False

            for r in raw_results:
                if is_maximal_touch_result(r):
                    results.append(r)

        elif isinstance(other, (Edge, Wire)):
            # Solid + Edge: find where edge endpoints touch solid boundary
            # Pre-calculate bounding boxes (optimal=False for speed, used for filtering)
            self_faces = [(f, f.bounding_box(optimal=False)) for f in self.faces()]


            for ov in other.vertices():
                for sf, _ in self_faces:
                    if vertex_on_face(ov, sf):
                        results.append(ov)
                        break

            # Find the contacts of the edge with each face: where it touches
            # or crosses the surface
            other_bb = other.bounding_box(optimal=False)
            curves = _sheets.curves_of(other.wrapped)
            for sf, sf_bb in self_faces:
                if not sf_bb.intersects(other_bb, tolerance):
                    continue
                for point in _contacts.curves_face_contacts(curves, [sf], tolerance)[1]:
                    new_vertex = Vertex(*point)
                    if not is_duplicate(new_vertex, results):
                        results.append(new_vertex)

        elif isinstance(other, Vertex):
            # Solid + Vertex: check if vertex is on boundary
            for sf in self.faces():
                if vertex_on_face(other, sf):
                    results.append(other)
                    break

        # Delegate to other shapes (Compound iterates, others return empty)
        else:
            results.extend(other.touch(self, tolerance))

        # Remove duplicates using Shape's __hash__ and __eq__
        return ShapeList(dict.fromkeys(results))

    # ---- Class Methods ----

    @classmethod
    def _make_solid(cls, shell: Shell) -> Body:
        """Create a Solid object from the surface shell"""
        if shell and not shell.is_manifold:
            raise ValueError(
                "the shell is not closed, so it does not enclose a solid: "
                "check shell.is_manifold"
            )
        value = kernel.to_free(shell.wrapped)
        if isinstance(value, Body) and value.kind == "solid":
            return value
        raise gap("sew", "a solid from a shell that is not the boundary of one")

    @classmethod
    def _set_sweep_mode(
        cls,
        builder: Any,
        path: Wire | Edge,
        binormal: Vector | Wire | Edge,
    ) -> Any:
        """The kernel's sweep frame for a sweep mode: a fixed direction keeps
        the profile parallel to itself; a guide curve has no kernel form"""
        del path
        if isinstance(binormal, Vector):
            return "translate"
        raise gap("sweep", "a sweep guided by an auxiliary curve (binormal mode)")

    @classmethod
    @strict.checked("extrude")
    def extrude(cls, obj: Face, direction: VectorLike) -> Solid:
        """extrude

        Extrude a Face into a Solid.

        Args:
            direction (VectorLike): direction and magnitude of extrusion

        Raises:
            ValueError: Unsupported class
            RuntimeError: Generated invalid result

        Returns:
            Edge: extruded shape
        """
        direction = Vector(direction)
        if direction.length < TOLERANCE:
            raise ValueError("Can't extrude by a zero length vector")
        if not isinstance(obj, Face):
            raise ValueError(f"Solid.extrude takes a Face, not a {type(obj).__name__}")
        loops = _section_loops(obj)
        _profile_plane(loops, "extrude")
        body = _build(
            "extrude",
            RuntimeError,
            sc.extrude,
            [c for loop in loops for c in loop],
            tuple(direction.normalized()),
            direction.length,
        )
        return _as_solid(body, "extrude")

    @classmethod
    @strict.checked("extrude_linear_with_rotation")
    def extrude_linear_with_rotation(
        cls,
        section: Face | Wire,
        center: VectorLike,
        normal: VectorLike,
        angle: float,
        inner_wires: list[Wire] | None = None,
    ) -> Solid:
        """Extrude with Rotation

        Creates a 'twisted prism' by extruding, while simultaneously rotating around the
        extrusion vector.

        Args:
            section (Union[Face,Wire]): cross section
            center (VectorLike): the center point about which to rotate
            normal (VectorLike): a vector along which to extrude the wires
            angle (float): the angle to rotate through while extruding
            inner_wires (list[Wire], optional): holes - only used if section is of type Wire.
                Defaults to None.

        Returns:
            Solid: extruded object
        """
        center = Vector(center)
        normal = Vector(normal)
        if normal.length < TOLERANCE:
            raise ValueError("Can't extrude by a zero length vector")
        loops = _section_loops(section, inner_wires)
        _refuse_seams(loops, "sweep")
        _origin, plane_normal = _profile_plane(loops, "extrude")
        if abs(abs(plane_normal.dot(normal.normalized())) - 1) > TOLERANCE:
            raise gap(
                "extrude",
                "a twisted extrusion along a direction that is not square to the section",
            )
        # the twist is about the axis through center: the path runs along it
        # from where it meets the section's plane
        start = center + normal.normalized() * (
            (Vector(*loops[0][0].start_point) - center).dot(normal.normalized())
        )
        path = [kernel.Curve.line(tuple(start), tuple(start + normal))]
        body = _build(
            "extrude_linear_with_rotation",
            RuntimeError,
            sc.sweep_controlled,
            [c for loop in loops for c in loop],
            tuple(normal.normalized()),
            path,
            twist=math.radians(angle),
        )
        return _as_solid(body, "extrude_linear_with_rotation")

    @classmethod
    @strict.checked("extrude_taper")
    def extrude_taper(
        cls, profile: Face, direction: VectorLike, taper: float, flip_inner: bool = True
    ) -> Solid:
        """Extrude a cross section with a taper

        Extrude a cross section into a prismatic solid in the provided direction.

        Note that two different algorithms are used. If direction is along the
        profile normal and the sides of the extrusion are planes, cylinders or
        cones, the profile is extruded and a draft angle applied to its sides,
        which keeps them planes and cones. Otherwise, or if the draft cannot be
        built, a loft is created between the profile and the profile with a 2D
        offset set at the appropriate direction.

        Args:
            profile (Face): cross section
            direction (VectorLike): a vector along which to extrude the profile. The
                length of the vector controls the length of the extrusion.
            taper (float): taper angle in degrees. A positive angle narrows the
                extrusion as it moves away from the profile.
            flip_inner (bool, optional): outer and inner geometry have opposite tapers to
                allow for part extraction when injection molding. Defaults to True.

        Raises:
            RuntimeError: the tapered solid could not be built, as when the taper
                collapses the profile over the extrusion distance

        Returns:
            Solid: extruded cross section
        """
        direction = Vector(direction)
        if direction.length < TOLERANCE:
            raise ValueError("Can't extrude by a zero length vector")
        if taper == 0:
            return cls.extrude(profile, direction)
        pull = direction.normalized()
        loops = _section_loops(profile)
        _origin, normal = _profile_plane(loops, "extrude")
        failure = (
            f"Tapered extrusion of {taper} degrees over {direction.length} "
            "could not be built. The taper may collapse the profile - "
            "reduce the taper or the extrusion distance"
        )
        # A hole's walls lean the other way to the outside's with flip_inner,
        # so that the material narrows everywhere
        hole_taper = -taper if flip_inner else taper
        body: Body | None = None
        if abs(pull.dot(normal)) > 1 - TOLERANCE:
            # the kernel drafts the walls of the extrusion, keeping planes
            # and cones
            def tapered(loop: list[kernel.Curve], angle: float) -> Body:
                return _build(
                    "extrude_taper",
                    RuntimeError,
                    sc.extrude,
                    loop,
                    tuple(pull),
                    direction.length,
                    taper=math.radians(angle),
                )

            try:
                outside = tapered(loops[0], taper)
                # a taper that closes the profile ends the kernel's extrusion
                # at the apex or ridge where it does, short of the distance
                reached = max(
                    (Vector(*v.point) - _origin).dot(pull) for v in outside.vertices()
                )
                if reached < direction.length - TOLERANCE:
                    raise RuntimeError(failure)
                holes = [tapered(loop, hole_taper) for loop in loops[1:]]
                body = sc.cut(outside, *holes) if holes else outside
            except (RuntimeError, KernelError):
                # the draft cannot build every taper that a loft can
                body = None
            if body is not None and not body.check().valid:
                body = None
        if body is None:
            # a loft from each loop to its offset at the far end
            offset = direction.length * math.tan(math.radians(taper))

            def lofted(loop: list[kernel.Curve], angle_sign: float) -> Body:
                wire = sc.Wire(loop)
                side = "inside" if angle_sign * offset > 0 else "outside"
                far = wire.offset_2d(
                    abs(offset), side=side, corner="intersection", normal=tuple(normal)
                )
                if len(far) != 1:
                    raise RuntimeError(failure)
                near_curves, far_curves = list(wire.curves), list(far[0].curves)
                # an offset that closes the loop up comes back turned round
                center = np.asarray(tuple(_origin), dtype=float)
                axis = np.asarray(tuple(normal), dtype=float)
                if (
                    _winding(near_curves, center, axis)
                    * _winding(far_curves, center, axis)
                    <= 0
                ):
                    raise RuntimeError(failure)
                if len(far_curves) == len(near_curves):
                    for near_curve, far_curve in zip(near_curves, far_curves):
                        # a side the offset turned round has closed up
                        a, b = near_curve.interval
                        c, d = far_curve.interval
                        if (
                            Vector(*near_curve.tangent_at((a + b) / 2)).dot(
                                Vector(*far_curve.tangent_at((c + d) / 2))
                            )
                            <= 0
                        ):
                            raise RuntimeError(failure)
                shift = kernel.as_matrix(
                    [
                        [1, 0, 0, direction.X],
                        [0, 1, 0, direction.Y],
                        [0, 0, 1, direction.Z],
                    ]
                )
                sections = [near_curves, [kernel.moved(c, shift) for c in far_curves]]
                if len(far_curves) != len(near_curves):
                    # sides the offset merged or added: matched by angle
                    sections = _compatible_sections(sections)
                return sc.loft(sections, ruled=True)

            try:
                outside = lofted(loops[0], 1.0)
                holes = [
                    lofted(loop, 1.0 if not flip_inner else -1.0) for loop in loops[1:]
                ]
                body = sc.cut(outside, *holes) if holes else outside
            except KernelGapError:
                raise
            except KernelError as err:
                raise RuntimeError(failure) from err
        if body is None or not body.check().valid:
            raise RuntimeError(failure)
        return _as_solid(body, "extrude_taper")

    @classmethod
    @strict.checked("extrude_until")
    def extrude_until(
        cls,
        profile: Face,
        target: Compound | Solid,
        direction: VectorLike,
        until: Until = Until.NEXT,
        taper: float = 0.0,
    ) -> Solid | Compound:
        """extrude_until

        Extrude `profile` in the provided `direction` until it encounters a
        bounding surface on the `target`. The termination surface is chosen
        according to the `until` option:

        * ``Until.NEXT`` — Extrude forward until the first intersecting surface.
        * ``Until.LAST`` — Extrude forward through all intersections, stopping at
          the farthest surface.
        * ``Until.PREVIOUS`` — Reverse the extrusion direction and stop at the
          first intersecting surface behind the profile.
        * ``Until.FIRST`` — Reverse the direction and stop at the farthest
          surface behind the profile.

        When ``Until.PREVIOUS`` or ``Until.FIRST`` are used, the extrusion
        direction is automatically inverted before execution.

        The surface reached is the nearest surface of the target along the
        direction from every point of the profile: the faces of the target,
        with the steps between the ones that look back at the profile closed
        by walls swept along the direction from their silhouette. So a profile
        that spans several heights of the target, the silhouette of a sphere
        with a box beside it for instance, stops at the nearest surface
        everywhere, and a profile inside the material stops where the
        extrusion leaves it. A sketch drawn on a face of the target extrudes
        into the material to the next surface within.

        With a ``taper`` the sides of the extrusion lean as they do for
        :meth:`Solid.extrude_taper`, and it is the tapered extrusion that is
        stopped by the target: one that widens stops at what its wider sides
        run into.

        Note:
            The bounding surface on the target must be large enough to
            completely cover the extruded profile at the contact region.
            Partial overlaps may yield open or invalid solids.

        Args:
            profile (Face): The face to extrude.
            target (Union[Compound, Solid]): The object that limits the extrusion.
            direction (VectorLike): Extrusion direction.
            until (Until, optional): Surface selection mode controlling which
                intersection to stop at. Defaults to ``Until.NEXT``.
            taper (float, optional): taper angle in degrees. A positive angle
                narrows the extrusion as it moves away from the profile.
                Defaults to 0.0.

        Raises:
            ValueError: If the provided profile does not intersect the target,
                or the target only touches the extrusion and no surface of it
                cuts the extrusion.
            RuntimeError: The tapered extrusion could not be built, as when the
                taper collapses the profile before it reaches the target.

        Returns:
            Solid | Compound: The extruded and limited solid. A profile that
            straddles a step in the target, part on a face and part inside the
            material, stops each part at its own surface, and the parts come
            back as a Compound when they do not join.
        """
        direction = Vector(direction)
        if until in [Until.PREVIOUS, Until.FIRST]:
            direction *= -1
            until = Until.NEXT if until == Until.PREVIOUS else Until.LAST

        # Extrude the profile far enough to pass right through the target
        reach = _max_dimension(profile, target)
        if taper == 0:
            extrusion = Solid.extrude(profile, direction * reach)
        else:
            try:
                extrusion = Solid.extrude_taper(profile, direction * reach, taper)
            except RuntimeError:
                # The taper closes the profile before it is through the target.
                # A narrowing extrusion stays inside the straight one, so it
                # need go no deeper than the straight one does
                straight = cls.extrude_until(profile, target, direction, until)
                ahead = Plane(profile.center(), z_dir=direction)
                depth = 1.05 * ahead.to_local_coords(straight.bounding_box()).max.Z
                extrusion = Solid.extrude_taper(
                    profile, direction.normalized() * depth, taper
                )
        # The extrusion's own base face is the one followed
        along = Axis(profile.center(), direction)
        base = extrusion.faces().sort_by(along)[0]

        if until == Until.NEXT:
            try:
                return cls._extrusion_until_next(
                    extrusion, base, target, direction, reach
                )
            except ValueError as err:
                if taper == 0 or "No intersection" not in str(err):
                    raise
                straight = Solid.extrude(profile, direction * reach)
                if not straight.intersect(target):
                    raise
                raise RuntimeError(
                    "The taper closes the profile before it reaches the target"
                ) from err

        # LAST: seen from the far end of the extrusion, looking back toward the
        # profile, the last surface is the first one reached; what lies beyond
        # it is cut away
        far_face = extrusion.faces().sort_by(along)[-1]
        beyond = cls._extrusion_until_next(
            extrusion, far_face, target, -direction, reach
        )
        solids = extrusion.cut(beyond).solids()
        if len(solids) != 1:  # pragma: no cover
            raise RuntimeError("Extrusion is not a single solid")
        return solids[0]

    @classmethod
    def _extrusion_until_next(
        cls,
        extrusion: Solid,
        profile: Face,
        target: Compound | Solid,
        direction: Vector,
        reach: float,
    ) -> Solid | Compound:
        """The part of ``extrusion``, from its ``profile`` face along
        ``direction``, that lies before the first surface of ``target``

        The extrusion is divided by the target into the parts outside it and
        the parts inside it; the parts that hold the profile are kept. Each
        is bounded, where it meets the target, by surfaces that face along
        the direction from inside it: what a ray from the profile reaches
        first. A part also bounded by a surface of the target that faces
        back toward the profile reaches round the target and past it, which
        only walls swept along the direction from the target's silhouette
        would cut off; that is refused.
        """
        del reach
        body = extrusion.wrapped
        base = profile.wrapped
        if not isinstance(base, sc.Face) or base.body is not body:
            raise ValueError("the profile must be a face of the extrusion")
        targets = [
            b
            for b in kernel.bodies(target.wrapped, "extrude until")
            if b.kind == "solid"
        ]
        if not targets:
            raise ValueError("No target object provided")
        tool = targets[0] if len(targets) == 1 else sc.fuse(*targets)
        ahead = direction.normalized()

        pieces: list[Body] = []
        holders: list[Body] = []
        for operation in ("cut", "intersect"):
            try:
                answer = _build(
                    "extrude until",
                    ValueError,
                    sc.boolean,
                    operation,
                    body,
                    [tool],
                    history=True,
                )
            except ValueError as err:
                if _kernel_fault(err.__cause__):
                    raise gap(
                        "extrude-until",
                        "an extrusion stopped by a target, where the kernel's "
                        f"boolean of the two failed: {err.__cause__}",
                    ) from err.__cause__
                raise
            if answer is None or answer[0] is None:
                continue
            result, record = answer
            for lump, faces, _edges in kernel.lumps_with_indices(result):
                pieces.append(lump)
                origins = [record.face_origins[old] for old in faces]
                if not any((0, "face", base.index) in found for found in origins):
                    continue
                for face, found in zip(lump.faces(), origins):
                    if any(operand == 1 for operand, _, _ in found) and not (
                        _faces_along(face, ahead)
                    ):
                        raise gap(
                            "extrude-until",
                            "an extrusion stopped by a target that it reaches "
                            "round, past a surface facing back at the profile",
                        )
                holders.append(lump)

        if len(pieces) <= 1:
            if extrusion.distance(target) > TOLERANCE:
                raise ValueError("No intersection: extrusion does not contact target")
            raise ValueError(
                "the surface reached does not cut the extrusion - the profile "
                "lies in it, or only touches it"
            )
        if not holders:
            raise ValueError(
                "the surface reached does not cut the extrusion - the profile "
                "lies in it, or only touches it"
            )
        if len(holders) == 1:
            return Solid(holders[0])
        # The profile straddles a step in the target, part on a face and part
        # inside the material beyond the face's end: each part stopped at its
        # own surface
        return Solid(holders[0]).fuse(*[Solid(h) for h in holders[1:]])

    @staticmethod
    def _became(pieces: Iterable[Shape], faces: list[Any]) -> list[Any]:
        """What ``faces`` became in the split(s) that made ``pieces``: the
        sub-faces a split cut a face into, or the face itself when left whole"""
        records = {id(p._history): p._history for p in pieces if p._history is not None}
        became: list[Any] = []
        for face in faces:
            modified = [
                sub for record in records.values() for sub in record.modified(face)
            ]
            became.extend(modified if modified else [face])
        return became

    @classmethod
    def from_bounding_box(cls, bbox: BoundBox | OrientedBoundBox) -> Solid:
        """A box of the same dimensions and location"""
        if isinstance(bbox, BoundBox):
            return Solid.make_box(*bbox.size).locate(Location(bbox.min))
        moved_plane: Plane = Plane(Location(-bbox.size / 2)).moved(bbox.location)
        return Solid.make_box(bbox.size.X, bbox.size.Y, bbox.size.Z, plane=moved_plane)

    @classmethod
    def make_box(
        cls, length: float, width: float, height: float, plane: Plane = Plane.XY
    ) -> Solid:
        """make box

        Make a box at the origin of plane extending in positive direction of each axis.

        Args:
            length (float):
            width (float):
            height (float):
            plane (Plane, optional): base plane. Defaults to Plane.XY.

        Returns:
            Solid: Box
        """
        return cls(
            sc.make_box(length, width, height, placement=_matrix_of(plane.location))
        )

    @classmethod
    def make_cone(
        cls,
        base_radius: float,
        top_radius: float,
        height: float,
        plane: Plane = Plane.XY,
        angle: float = 360,
    ) -> Solid:
        """make cone

        Make a cone with given radii and height

        Args:
            base_radius (float):
            top_radius (float):
            height (float):
            plane (Plane): base plane. Defaults to Plane.XY.
            angle (float, optional): arc size. Defaults to 360.

        Returns:
            Solid: Full or partial cone
        """
        if base_radius == 0 and top_radius > 0:
            # the kernel makes a cone from a positive base radius only: make it
            # apex up and turn it over about X, so the apex sits on the base
            body = kernel.moved(
                sc.make_cone(top_radius, 0.0, height),
                _matrix_of(Location((0, 0, height), (1, 0, 0), 180)),
            )
        else:
            body = sc.make_cone(base_radius, top_radius, height)
        size = max(base_radius, top_radius, abs(height))
        return cls(_placed_part(_sector_of(body, angle, size), plane))

    @classmethod
    def make_cylinder(
        cls,
        radius: float,
        height: float,
        plane: Plane = Plane.XY,
        angle: float = 360,
    ) -> Solid:
        """make cylinder

        Make a cylinder with a given radius and height with the base center on plane origin.

        Args:
            radius (float):
            height (float):
            plane (Plane): base plane. Defaults to Plane.XY.
            angle (float, optional): arc size. Defaults to 360.

        Returns:
            Solid: Full or partial cylinder
        """
        if angle == 360:
            return cls(
                sc.make_cylinder(radius, height, placement=_matrix_of(plane.location))
            )
        body = sc.make_cylinder(radius, height)
        return cls(_placed_part(_sector_of(body, angle, max(radius, height)), plane))

    @classmethod
    @strict.checked("loft")
    def loft(cls, objs: Iterable[Vertex | Wire], ruled: bool = False) -> Solid:
        """loft

        Makes a loft from a list of wires and vertices. Vertices can appear only at the
        beginning or end of the list, but cannot appear consecutively within the list
        nor between wires.

        Args:
            objs (list[Vertex, Wire]): wire perimeters or vertices
            ruled (bool, optional): stepped or smooth. Defaults to False (smooth).

        Raises:
            ValueError: Too few wires

        Returns:
            Solid: Lofted object
        """
        return _as_solid(_loft(objs, True, ruled), "loft")

    @classmethod
    @deprecated("Solid.make_loft is deprecated; use Solid.loft instead.")
    def make_loft(cls, objs: Iterable[Vertex | Wire], ruled: bool = False) -> Solid:
        """make loft

        .. deprecated::
            Use :meth:`loft` instead.
        """
        return cls.loft(objs, ruled)

    @classmethod
    def make_sphere(
        cls,
        radius: float,
        plane: Plane = Plane.XY,
        angle1: float = -90,
        angle2: float = 90,
        angle3: float = 360,
    ) -> Solid:
        """Sphere

        Make a full or partial sphere - with a given radius center on the origin or plane.

        Args:
            radius (float):
            plane (Plane): base plane. Defaults to Plane.XY.
            angle1 (float, optional): Defaults to -90.
            angle2 (float, optional): Defaults to 90.
            angle3 (float, optional): Defaults to 360.

        Returns:
            Solid: sphere
        """
        if (angle1, angle2, angle3) == (-90, 90, 360):
            return cls(sc.make_sphere(radius, placement=_matrix_of(plane.location)))
        body = _latitude_band(sc.make_sphere(radius), radius, angle1, angle2)
        return cls(_placed_part(_sector_of(body, angle3, radius), plane))

    @classmethod
    def make_torus(
        cls,
        major_radius: float,
        minor_radius: float,
        plane: Plane = Plane.XY,
        start_angle: float = 0,
        end_angle: float = 360,
        major_angle: float = 360,
    ) -> Solid:
        """make torus

        Make a torus with a given radii and angles

        Args:
            major_radius (float):
            minor_radius (float):
            plane (Plane): base plane. Defaults to Plane.XY.
            start_angle (float, optional): start major arc. Defaults to 0.
            end_angle (float, optional): end major arc. Defaults to 360.

        Returns:
            Solid: Full or partial torus
        """
        if (start_angle, end_angle) != (0, 360):
            raise gap("partial-primitive", "a torus with part of its tube")
        if major_angle == 360:
            return cls(
                sc.make_torus(
                    major_radius, minor_radius, placement=_matrix_of(plane.location)
                )
            )
        body = sc.make_torus(major_radius, minor_radius)
        size = major_radius + minor_radius
        return cls(_placed_part(_sector_of(body, major_angle, size), plane))

    @classmethod
    def make_wedge(
        cls,
        delta_x: float,
        delta_y: float,
        delta_z: float,
        min_x: float,
        min_z: float,
        max_x: float,
        max_z: float,
        plane: Plane = Plane.XY,
    ) -> Solid:
        """Make a wedge

        Args:
            delta_x (float):
            delta_y (float):
            delta_z (float):
            min_x (float):
            min_z (float):
            max_x (float):
            max_z (float):
            plane (Plane): base plane. Defaults to Plane.XY.

        Returns:
            Solid: wedge
        """
        return cls(
            sc.make_wedge(
                delta_x,
                delta_y,
                delta_z,
                (min_x, max_x),
                (min_z, max_z),
                placement=_matrix_of(plane.location),
            )
        )

    @classmethod
    @strict.checked("revolve")
    def revolve(
        cls,
        section: Face | Wire,
        angle: float,
        axis: Axis,
        inner_wires: list[Wire] | None = None,
    ) -> Solid:
        """Revolve

        Revolve a cross section about the given Axis by the given angle.

        Args:
            section (Union[Face,Wire]): cross section
            angle (float): the angle to revolve through
            axis (Axis): rotation Axis
            inner_wires (list[Wire], optional): holes - only used if section is of type Wire.
                Defaults to [].

        Returns:
            Solid: the revolved cross section
        """
        loops = _section_loops(section, inner_wires)
        _profile_plane(loops, "revolve")
        # as the kernel of reference does, a turn of more than 360 degrees is
        # its remainder, a whole number of turns one turn
        sign = 1.0 if angle >= 0 else -1.0
        size = abs(angle)
        if size > 360:
            size = size % 360 or 360.0
        if size < TOLERANCE:
            raise ValueError("Can't revolve through no angle")
        direction = axis.direction * sign
        body = _build(
            "revolve",
            ValueError,
            sc.revolve,
            [c for loop in loops for c in loop],
            tuple(axis.position),
            tuple(direction),
            math.radians(min(size, 360.0)),
        )
        solid = _as_solid(body, "revolve")
        _refuse_near_axis(solid, loops, axis)
        return solid

    @classmethod
    @strict.checked("sweep")
    def sweep(
        cls,
        section: Face | Wire,
        path: Wire | Edge,
        inner_wires: list[Wire] | None = None,
        make_solid: bool = True,
        is_frenet: bool = False,
        mode: Vector | Wire | Edge | None = None,
        transition: Transition = Transition.TRANSFORMED,
    ) -> Solid:
        """Sweep

        Sweep the given cross section into a prismatic solid along the provided path

        The is_frenet parameter controls how the profile orientation changes as it
        follows along the sweep path. If is_frenet is False, the orientation of the
        profile is kept consistent from point to point. The resulting shape has the
        minimum possible twisting. Unintuitively, when a profile is swept along a
        helix, this results in the orientation of the profile slowly creeping
        (rotating) as it follows the helix. Setting is_frenet to True prevents this.

        If is_frenet is True the orientation of the profile is based on the local
        curvature and tangency vectors of the path. This keeps the orientation of the
        profile consistent when sweeping along a helix (because the curvature vector of
        a straight helix always points to its axis). However, when path is not a helix,
        the resulting shape can have strange looking twists sometimes. For more
        information, see Frenet Serret formulas
        http://en.wikipedia.org/wiki/Frenet%E2%80%93Serret_formulas.

        Args:
            section (Union[Face, Wire]): cross section to sweep
            path (Union[Wire, Edge]): sweep path
            inner_wires (list[Wire]): holes - only used if section is a wire
            make_solid (bool, optional): return Solid or Shell. Defaults to True.
            is_frenet (bool, optional): Frenet mode. Defaults to False.
            mode (Union[Vector, Wire, Edge, None], optional): additional sweep
                mode parameters. Defaults to None.
            transition (Transition, optional): handling of profile orientation at C1 path
                discontinuities. Defaults to Transition.TRANSFORMED.

        Raises:
            ValueError: the section has a degenerate edge, as the boundary of a
                sphere or cone face has

        Returns:
            Solid: the swept cross section
        """
        loops = _section_loops(section, inner_wires)
        return _sweep(loops, path, make_solid, is_frenet, mode, transition)

    @classmethod
    @strict.checked("sweep_multi")
    def sweep_multi(
        cls,
        profiles: Iterable[Wire | Face],
        path: Wire | Edge,
        make_solid: bool = True,
        is_frenet: bool = False,
        binormal: Vector | Wire | Edge | None = None,
    ) -> Solid:
        """Multi section sweep

        Sweep through a sequence of profiles following a path.

        The is_frenet parameter controls how the profile orientation changes as it
        follows along the sweep path. If is_frenet is False, the orientation of the
        profile is kept consistent from point to point. The resulting shape has the
        minimum possible twisting. Unintuitively, when a profile is swept along a
        helix, this results in the orientation of the profile slowly creeping
        (rotating) as it follows the helix. Setting is_frenet to True prevents this.

        If is_frenet is True the orientation of the profile is based on the local
        curvature and tangency vectors of the path. This keeps the orientation of the
        profile consistent when sweeping along a helix (because the curvature vector of
        a straight helix always points to its axis). However, when path is not a helix,
        the resulting shape can have strange looking twists sometimes. For more
        information, see Frenet Serret formulas
        http://en.wikipedia.org/wiki/Frenet%E2%80%93Serret_formulas.

        Args:
            profiles (Iterable[Union[Wire, Face]]): list of profiles
            path (Union[Wire, Edge]): The wire to sweep the face resulting from the wires over
            make_solid (bool, optional): Solid or Shell. Defaults to True.
            is_frenet (bool, optional): Select frenet mode. Defaults to False.
            binormal (Union[Vector, Wire, Edge, None], optional): additional sweep mode parameters.
                Defaults to None.

        Returns:
            Solid: swept object
        """
        profiles = list(profiles)
        for profile in profiles:
            _refuse_seams(_section_loops(profile), "sweep")
        if len(profiles) == 1:
            profile = profiles[0]
            return cls.sweep(
                profile if isinstance(profile, Face) else profile,
                path,
                make_solid=make_solid,
                is_frenet=is_frenet,
                mode=binormal,
            )
        raise gap("sweep", "a sweep through several sections")

    @classmethod
    @strict.checked("thicken")
    def thicken(
        cls,
        surface: Face | Shell,
        depth: float,
        normal_override: VectorLike | None = None,
    ) -> Solid:
        """Thicken Face or Shell

        Create a solid from a potentially non planar face or shell by thickening along
        the normals.

        .. image:: /reference/assets/api/thickenFace.png

        Non-planar faces are thickened both towards and away from the center of the sphere.

        Args:
            surface (Face | Shell): object to thicken
            depth (float): Amount to thicken face(s), can be positive or negative.
            normal_override (Vector, optional): Face only. The normal_override vector can be
                used to indicate which way is 'up', potentially flipping the face normal
                direction such that many faces with different normals all go in the same
                direction (direction need only be +/- 90 degrees from the face normal).
                Defaults to None.

        Raises:
            RuntimeError: Opencascade internal failures

        Returns:
            Solid: The resulting Solid object
        """
        # Check to see if the normal needs to be flipped
        adjusted_depth = depth
        if isinstance(surface, Face) and normal_override is not None:
            surface_center = surface.center()
            surface_normal = surface.normal_at(surface_center).normalized()
            if surface_normal.dot(Vector(normal_override).normalized()) < 0:
                adjusted_depth = -depth
        sheets = kernel.bodies(surface.wrapped, "thicken")
        if len(sheets) != 1:
            raise gap("thicken", "thickening several separate sheets at once")
        if sheets[0].kind != "sheet":
            raise ValueError("thicken takes a face or an open shell")
        body = _build(
            "Error applying thicken to given surface",
            RuntimeError,
            sc.thicken,
            sheets[0],
            adjusted_depth,
        )
        return _as_solid(body, "thicken")

    @strict.checked("draft")
    def draft(self, faces: Iterable[Face], neutral_plane: Plane, angle: float) -> Solid:
        """Apply a draft angle to the given faces of the solid.

        Args:
            faces: Faces to which the draft should be applied.
            neutral_plane: Plane defining the neutral direction and position.
            angle: Draft angle in degrees.

        Returns:
            Solid with the specified draft angles applied.

        Raises:
            RuntimeError: If draft application fails on any face or during build.
        """
        faces = list(faces)
        valid_geom_types = {GeomType.PLANE, GeomType.CYLINDER, GeomType.CONE}
        for face in faces:
            if face.geom_type not in valid_geom_types:
                raise ValueError(
                    f"Face {face} has unsupported geometry type {face.geom_type.name}. "
                    "Only PLANAR, CYLINDRICAL, and CONICAL faces are supported."
                )
        own = kernel.bodies(self.wrapped, "draft")
        if len(own) != 1:
            raise gap("shell", "draft of several solids at once")
        body = own[0]
        views = []
        for face in faces:
            view = face.wrapped
            if not isinstance(view, kernel.FaceView) or view.body is not body:
                raise DraftAngleError(
                    "Draft could not be added to a face: it is not a face of this solid.",
                    face=face,
                )
            views.append(view)
        pull = neutral_plane.z_dir
        for face in faces:
            if (
                face.geom_type == GeomType.PLANE
                and abs(face.normal_at().dot(pull)) > 1 - 1e-9
            ):
                # a face square to the pull has no side to tilt
                raise DraftAngleError(
                    "Draft could not be added to a face: it faces along the pull "
                    "direction.",
                    face=face,
                )
        try:
            drafted = sc.draft(
                body,
                views,
                tuple(neutral_plane.origin),
                tuple(pull),
                tuple(pull),
                math.radians(angle),
            )
        except KernelGapError:
            # a draft OCCT builds and the kernel does not support yet (a
            # face whose drafted offset leaves a gap it cannot bridge)
            raise
        except KernelError as err:
            # upstream reports every face that cannot be drafted this way
            raise DraftAngleError(
                "Draft build failed on the given solid.", face=None
            ) from err
        result = _as_solid(drafted, "draft")
        self.copy_attributes_to(result, ["wrapped", "_NodeMixin__children"])
        return result


class DraftAngleError(RuntimeError):
    """Solid.draft custom exception"""

    def __init__(self, message, face=None, problematic_shape=None):
        super().__init__(message)
        self.face = face
        self.problematic_shape = problematic_shape


Shape.register_shape_constructor("Solid", Solid)


def _circle_blends(
    edges: list, kind: str, size: float, size2: float | None, sides: list | None
) -> list[CircleBlend]:
    """The edges to chamfer that are full circles between coaxial planes,
    cylinders and cones, each with the revolved tool that chamfers it, leaving
    out any whose faces another edge to blend also has: where blends meet, the
    kernel builds them together"""
    if kind != "chamfer" or not _coaxial_blend.wanted():
        return []
    candidates = [
        view
        for view in edges
        if view.is_closed
        and view.curve_type(kernel.GEOM_TYPE_TOLERANCE).kind == "circle"
    ]
    found: dict = {}
    while candidates:
        others = set(edges) - set(candidates)
        taken = {face for view in others for face in view.faces()}
        apart = [v for v in candidates if not any(f in taken for f in v.faces())]
        for view in apart:
            if view not in found:
                side = None if sides is None else sides[edges.index(view)]
                found[view] = circle_blend(view, size, size2, side)
        if len(apart) == len(candidates) and all(found[v] for v in apart):
            break
        candidates = [v for v in apart if found[v] is not None]
    return [found[view] for view in candidates]


def _has_closed_corner(edges: list) -> bool:
    """Whether some vertex of these edges has three or more edges, all of
    them among these"""
    chosen = {edge.index for edge in edges}
    for edge in edges:
        for vertex in edge.vertices():
            around = {e.index for e in vertex.edges()}
            if len(around) >= 3 and around <= chosen:
                return True
    return False


def _placed_part(body: Body, plane: Plane) -> Body:
    """A primitive made at the origin, placed on ``plane``"""
    return kernel.moved(body, _matrix_of(plane.location))


def _sector_of(body: Body, angle: float, size: float) -> Body:
    """The part of a body about the Z axis between the +X direction and
    ``angle`` degrees anticlockwise from it, as a primitive's arc size is

    ``size`` is a length that encloses the body about the origin.
    """
    if angle >= 360:
        return body
    if angle <= 0:
        raise ValueError(f"angle must be positive, not {angle}")
    # a prism over the sector, its outline well outside the body: chords of
    # at most 45 degrees at twice the size stay outside a circle of the size
    steps = max(1, math.ceil(angle / 45))
    reach = 2.0 * size
    low, high = -2.0 * size, 2.0 * size
    points = [(0.0, 0.0, low)] + [
        (
            reach * math.cos(math.radians(angle * i / steps)),
            reach * math.sin(math.radians(angle * i / steps)),
            low,
        )
        for i in range(steps + 1)
    ]
    outline = [
        sc.Curve.line(points[i], points[(i + 1) % len(points)])
        for i in range(len(points))
    ]
    prism = sc.extrude(outline, (0.0, 0.0, 1.0), high - low)
    found = sc.intersect(body, prism)
    if found is None:
        raise ValueError("the sector holds nothing of the shape")
    return found


def _latitude_band(body: Body, radius: float, low: float, high: float) -> Body:
    """The part of a sphere centred on the origin between two latitudes, in
    degrees from the XY plane, cut off flat as a sphere's angle1 and angle2 do"""
    if not -90 <= low < high <= 90:
        raise ValueError("the latitudes must satisfy -90 <= angle1 < angle2 <= 90")
    size = 2.0 * radius
    result: Body | None = body
    for latitude, keep_above in ((low, True), (high, False)):
        if abs(latitude) >= 90 or result is None:
            continue
        level = radius * math.sin(math.radians(latitude))
        # the half space on the side cut away
        bottom = level - size if keep_above else level
        away = sc.make_box(
            2 * size,
            2 * size,
            size,
            placement=[
                [1, 0, 0, -size],
                [0, 1, 0, -size],
                [0, 0, 1, bottom],
                [0, 0, 0, 1],
            ],
        )
        result = sc.cut(result, away)
    if result is None:
        raise ValueError("the latitudes hold nothing of the shape")
    return result


def _has_edges_rounded_by_arcs(
    body: Body, openings: list[kernel.FaceView], thickness: float
) -> bool:
    """Would a wall of ``thickness`` round any edge of ``body`` (Kind.ARC)

    An outward wall rounds the sharp convex edges, an inward one the sharp
    concave edges; the edges of an opening are left alone. An edge is told
    convex or concave by the side of it the material is on, a point just off
    the edge across from the two faces' normals.
    """
    opened = set(openings)
    for edge in body.edges():
        faces = edge.faces()
        if len(faces) != 2 or any(f in opened for f in faces):
            continue
        start, end = edge.interval
        # the kernel can fail to find the nearest point on a face for one
        # point of an edge (where a corner blend meets a round); another
        # point along the edge tells the same
        for fraction in (0.5, 0.4, 0.6, 0.25, 0.75):
            middle = edge.point_at(start + (end - start) * fraction)
            try:
                normals = []
                for face in faces:
                    _point, (u, v), _distance = face.closest_point(middle)
                    normals.append(face.normal_at(u, v))
            except KernelGapError:
                raise
            except KernelError:
                continue
            break
        else:
            raise gap(
                "offset-arc",
                "a wall whose corners may need rounding (Kind.ARC) where the "
                "kernel cannot tell an edge convex or concave",
            )
        across = [a - b for a, b in zip(*normals)]
        size = sum(c * c for c in across) ** 0.5
        if size < 1e-3:  # tangent faces: a smooth edge
            continue
        step = max(1e-3, 50 * body.tolerance()) / size
        probe = tuple(m + step * c for m, c in zip(middle, across))
        concave = body.classify_point(probe) == "inside"
        if concave == (thickness < 0):
            return True
    return False


# ---- profiles and paths for the kernel's solid builders ----


def _free_curves(value: Any) -> list[kernel.Curve]:
    """The free curves of an edge or wire value, in order along it"""
    if isinstance(value, kernel.WIRES):
        edges = kernel.wire_edges(value)
    elif isinstance(value, (sc.Edge, kernel.Curve)):
        edges = [value]
    else:
        raise ValueError(f"{kernel.kind_of(value)} is not an edge or a wire")
    return [e.to_curve() if isinstance(e, sc.Edge) else e for e in edges]


def _face_loops(value: Any) -> list[list[kernel.Curve]]:
    """The loops of a face value, outer loop first, as free curves"""
    view = kernel.face_view(value)
    return [_chained([edge.to_curve() for edge in loop]) for loop in view.loops()]


def _refuse_seams(loops: list[list[kernel.Curve]], operation: str) -> None:
    """Refuse a profile bounded by a seam: a curve the loop runs along and
    back, as the boundary of a sphere or cone face does

    Raises:
        ValueError: a loop has a seam
    """
    for loop in loops:
        ends = []
        for curve in loop:
            low, high = curve.interval
            ends.append(
                (
                    Vector(*curve.start_point),
                    Vector(*curve.end_point),
                    Vector(*curve.point_at((low + high) / 2)),
                )
            )
        for i, (start, end, middle) in enumerate(ends):
            for other_start, other_end, other_middle in ends[i + 1 :]:
                if (
                    (start - other_end).length < TOLERANCE
                    and (end - other_start).length < TOLERANCE
                    and (middle - other_middle).length < TOLERANCE
                ):
                    raise ValueError(
                        f"A {operation} profile can't be bounded by a seam or a "
                        "degenerate edge, as the boundary of a sphere or cone "
                        "face is"
                    )


def _chained(curves: list[kernel.Curve]) -> list[kernel.Curve]:
    """A loop's curves each turned to run on from the one before, as the
    loop of a reversed face lists its edges in its own order but the edges
    keep their direction"""
    if len(curves) < 2:
        return curves

    def near(a: Any, b: Any) -> bool:
        return (Vector(*a) - Vector(*b)).length < TOLERANCE

    first, second = curves[0], curves[1]
    joined = near(first.end_point, second.start_point) or near(
        first.end_point, second.end_point
    )
    chain = [first if joined else first.reversed()]
    for curve in curves[1:]:
        chain.append(
            curve if near(chain[-1].end_point, curve.start_point) else curve.reversed()
        )
    return chain


def _section_loops(
    section: Face | Wire, inner_wires: Iterable[Wire] | None = None
) -> list[list[kernel.Curve]]:
    """The loops of a cross section: a face's, or a wire and its holes"""
    if section.is_empty:
        raise ValueError("Can't make a solid from an empty section")
    if isinstance(section, Face):
        return _face_loops(section.wrapped)
    loops = [_free_curves(section.wrapped)]
    loops += [_free_curves(w.wrapped) for w in inner_wires or []]
    return loops


def _profile_plane(
    loops: list[list[kernel.Curve]], operation: str
) -> tuple[Vector, Vector]:
    """The plane of a profile's loops as (origin, normal)

    Raises:
        KernelGapError: the loops are not planar, which the kernel's builders
            need
    """
    found = sc.plane_of([c for loop in loops for c in loop])
    if found is None:
        raise gap(operation, f"{operation} of a section that is not planar")
    return Vector(*found[0]), Vector(*found[1])


def _build(operation: str, error: type[Exception], function: Any, *args, **kwargs):
    """Run a kernel builder, turning its refusal into ``error`` as upstream
    raises it, with the kernel's error as the cause"""
    try:
        return function(*args, **kwargs)
    except KernelGapError:
        raise
    except KernelError as err:
        raise error(f"{operation} failed: {err}") from err


def _as_solid(body: Body, operation: str) -> Solid:
    """A builder's result, which is one solid"""
    values = kernel.result_values(body)
    if len(values) != 1:
        raise RuntimeError(f"{operation} made {len(values)} solids, not one")
    return Solid(values[0])


# How near the axis, as a share of the profile's size, a point of a revolved
# profile has to be for the solid to be checked: well past where the
# kernel's edges fail, so that the check alone decides
_NEAR_AXIS = 1e-2


def _refuse_near_axis(
    solid: Solid, loops: list[list[kernel.Curve]], axis: Axis
) -> None:
    """Refuse a revolved solid that the kernel's check fails when a point of
    its profile lies off the axis but very near it.

    The point turns into circles, and a line through it into a sliver of
    cylinder, far smaller than the profile; below the kernel's edge
    tolerance they leave a solid whose edges and trims its check rejects,
    though its volume is right. OCCT keeps such a solid valid. The check is
    cheap and is made only when such a point is there.

    Raises:
        KernelGapError: the solid is not valid
    """
    points = [
        Vector(*p)
        for loop in loops
        for curve in loop
        for p in (curve.start_point, curve.end_point)
    ]
    if not points:
        return
    origin, direction = axis.position, axis.direction.normalized()
    size = max(1.0, max((p - points[0]).length for p in points) * 2)
    near = [
        d
        for d in ((p - origin).cross(direction).length for p in points)
        if 0 < d < _NEAR_AXIS * size
    ]
    if not near or solid.is_valid:
        return
    raise gap(
        "revolve-near-axis",
        f"revolving a profile point {min(near):.3g} from the axis (its circles "
        "are too small for the kernel's edges: put the point on the axis or "
        "further from it)",
    )


def _path_curves(path: Wire | Edge) -> list[kernel.Curve]:
    """A sweep path's curves, end to end in order"""
    if path.is_empty:
        raise ValueError("Can't sweep along an empty path")
    curves = _free_curves(path.wrapped)
    if len(curves) > 1:
        # the binding's wire puts them end to end, each running on from the last
        curves = list(_build("sweep", ValueError, sc.Wire, curves).curves)
    return curves


def _path_corners(curves: list[kernel.Curve], tolerance: float = 1e-6) -> int:
    """How many of the joins of a path's curves are corners, where the
    tangent turns"""
    corners = 0
    joins = list(zip(curves, curves[1:]))
    if len(curves) > 1 and _close(curves[-1].end_point, curves[0].start_point):
        joins.append((curves[-1], curves[0]))
    for before, after in joins:
        t_out = Vector(*before.tangent_at(before.interval[1])).normalized()
        t_in = Vector(*after.tangent_at(after.interval[0])).normalized()
        if (t_out - t_in).length > max(tolerance, 1e-5):
            corners += 1
    return corners


def _close(a: Any, b: Any, tolerance: float = 1e-6) -> bool:
    return (Vector(*a) - Vector(*b)).length <= tolerance


def _round_about_path(
    loops: list[list[kernel.Curve]], curves: list[kernel.Curve]
) -> bool:
    """Is every loop of a section a circle centred on the path's start, square
    to the path there: a section that looks the same however it is turned
    about the path"""
    start = curves[0].start_point
    tangent = Vector(*curves[0].derivative_at(curves[0].interval[0])).normalized()
    for loop in loops:
        for curve in loop:
            found = kernel.curve_type(curve)
            if found.kind != "circle" or found.origin is None or found.axis is None:
                return False
            if not _close(found.origin, start, 1e-6 * max(1.0, found.radius or 0.0)):
                return False
            if Vector(*found.axis).normalized().cross(tangent).length > 1e-6:
                return False
    return True


def _frenet_axis(curves: list[kernel.Curve]) -> Vector | None:
    """The direction every principal normal of a path is square to, if there
    is one: along a planar curve or a helix the Frenet frame is the frame kept
    upright about that direction"""
    normals: list[Vector] = []
    tangents: list[Vector] = []
    for curve in curves:
        start, end = curve.interval
        for i in range(17):
            t = start + (end - start) * i / 16
            tangent = Vector(*curve.derivative_at(t))
            bend = Vector(*curve.curvature_at(t))
            tangents.append(tangent.normalized())
            if bend.length > 1e-9:
                normals.append(bend.normalized())
    if not normals:
        return None  # straight: no frame to keep
    axis: Vector | None = None
    for i, first in enumerate(normals):
        for second in normals[i + 1 :]:
            cross = first.cross(second)
            if cross.length > 1e-3:
                axis = cross.normalized()
                break
        if axis is not None:
            break
    if axis is None:
        # every normal along one line: a planar curve, the axis square to
        # both the normal and the tangents
        for tangent in tangents:
            cross = normals[0].cross(tangent)
            if cross.length > 1e-3:
                axis = cross.normalized()
                break
    if axis is None:
        return None
    # within what the kernel's helices, stored as splines, keep to
    if all(abs(n.dot(axis)) < 1e-4 for n in normals):
        return axis
    return None


def _faces_along(face: sc.Face, direction: Vector, samples: int = 5) -> bool:
    """Does a face of a solid face along ``direction``, or square to it,
    everywhere: its outward normal never points back against it"""
    (u0, u1), (v0, v1) = face.uv_bounds()
    for i in range(samples):
        for j in range(samples):
            u = u0 + (u1 - u0) * (i + 0.5) / samples
            v = v0 + (v1 - v0) * (j + 0.5) / samples
            # a point of the face itself, as the parameter rectangle reaches
            # outside a trimmed face
            _point, (fu, fv), _distance = face.closest_point(face.point_at(u, v))
            normal = Vector(*face.normal_at(fu, fv))
            if normal.dot(direction) < -1e-6:
                return False
    return True


def _max_dimension(*shapes: Shape) -> float:
    """The diagonal of the box around some shapes"""
    bounds = _bounds(Group(s.wrapped for s in shapes if not s.is_empty), True)
    if bounds is None:
        return 0.0
    return float(sum((h - l) ** 2 for l, h in zip(*bounds)) ** 0.5)


def _loft(objs: Iterable[Vertex | Wire], filled: bool, ruled: bool = False) -> Body:
    """The kernel's loft through wires, starting or ending at a vertex

    Vertices can appear only at the beginning or end of the list, but cannot
    appear consecutively within the list nor between wires.

    Args:
        objs (Iterable[Vertex | Wire]): section perimeters, optionally starting or
            ending with a vertex
        filled (bool): make a solid rather than a sheet
        ruled (bool, optional): stepped or smooth. Defaults to False (smooth).

    Raises:
        ValueError: Too few wires, or vertices out of place
        KernelGapError: a vertex at both ends, or an open loft to a vertex

    Returns:
        Body: the lofted body
    """
    objs = list(objs)  # To determine its length
    if len(objs) < 2:
        raise ValueError("More than one wire is required")
    is_vertex = [isinstance(obj, Vertex) for obj in objs]
    vertex_count = sum(is_vertex)

    if vertex_count > 2:
        raise ValueError("Only two vertices are allowed")
    if vertex_count == 1 and not (is_vertex[0] or is_vertex[-1]):
        raise ValueError(
            "The vertex must be either at the beginning or end of the list"
        )
    if vertex_count == 2:
        if len(objs) == 2:
            raise ValueError(
                "You can't have only 2 vertices to loft; try adding some wires"
            )
        if not (is_vertex[0] and is_vertex[-1]):
            raise ValueError(
                "The vertices must be at the beginning and end of the list"
            )
        if not filled:
            raise gap("loft", "an open loft between two vertices")
        sections = [_free_curves(obj.wrapped) for obj in objs[1:-1]]
        ends = (tuple(Vector(objs[0])), tuple(Vector(objs[-1])))
        return _skinned_divided_loft(sections, filled, ruled, ends)

    if not vertex_count:
        sections = [_free_curves(obj.wrapped) for obj in objs]
        if len({len(s) for s in sections}) > 1:
            if len(sections) == 2:
                return _divided_loft(sections, filled)
            return _skinned_divided_loft(sections, filled, ruled)
        given = sections
        sections = _compatible_sections(sections)
        try:
            body = _build(
                "loft", ValueError, sc.loft, sections, ruled=ruled, cap=filled
            )
        except ValueError as failed:
            # the kernel's skin gave up: each wall skinned on its own
            try:
                return _skinned_divided_loft(given, filled, ruled)
            except (KernelGapError, ValueError):
                raise failed
        count = len(sections[0])
        if count > 1 and len(body.faces()) != count + (2 if filled else 0):
            # the kernel's skin paired the sections' corners its own way,
            # splitting a wall at a corner it moved, which twists the loft:
            # each wall skinned on its own pairs them as given
            try:
                return _skinned_divided_loft(given, filled, ruled)
            except (KernelGapError, ValueError):
                return body
        return body

    if not filled:
        raise gap("loft", "an open loft to a vertex")
    if is_vertex[0]:
        objs = objs[::-1]
    apex = tuple(Vector(objs[-1]))
    sections = [_free_curves(obj.wrapped) for obj in objs[:-1]]
    if len({len(s) for s in sections}) > 1 or (ruled and len(sections) > 1):
        return _skinned_divided_loft(sections, filled, ruled, (None, apex))
    given = sections
    if len(sections) > 1:
        sections = _compatible_sections(sections)
    if len(sections) == 1:
        return _build("loft", ValueError, sc.loft_to_point, sections[0], apex)
    # the rows placed along the loft by the distances between their centres
    centres = [
        np.mean([p for c in s for p in _curve_samples(c, 16)], axis=0) for s in sections
    ]
    centres.append(np.asarray(apex, dtype=float))
    steps = [float(np.linalg.norm(b - a)) for a, b in zip(centres, centres[1:])]
    total = sum(steps)
    if total <= 0:
        raise ValueError(
            "the sections and the vertex of a loft can't all be at one place"
        )
    params = [sum(steps[:i]) / total for i in range(len(centres))]
    try:
        return _build(
            "loft",
            ValueError,
            sc.loft_to_point,
            sections[0],
            apex,
            stations=sections[1:],
            params=params,
        )
    except ValueError as failed:
        # the kernel's skin to a point can fail to close: each wall skinned
        # on its own
        try:
            return _skinned_divided_loft(given, filled, ruled, (None, apex))
        except (KernelGapError, ValueError):
            raise failed


def _miter_sweep(
    loops: list[list[kernel.Curve]], curves: list[kernel.Curve]
) -> Body | None:
    """Sweep a polygon along an open polyline, cutting each join on its bisector."""
    if len(loops) != 1 or _close(curves[-1].end_point, curves[0].start_point):
        return None
    if any(kernel.curve_type(c).kind != "line" for c in loops[0] + curves):
        return None
    directions = [
        (Vector(*c.end_point) - Vector(*c.start_point)).normalized() for c in curves
    ]
    origin, normal = _profile_plane(loops, "sweep")
    start = Vector(*curves[0].start_point)
    if (
        abs(normal.dot(start - origin)) > 1e-6
        or normal.cross(directions[0]).length > 1e-6
    ):
        return None

    # Project each vertex along the current leg onto the miter plane.
    # Its projection perpendicular to the next leg is then the original
    # section rotated through the turn. No matching of loft seams is needed.
    points = [Vector(*c.start_point) for c in sc.Wire(loops[0]).curves]
    bodies = []
    for i, direction in enumerate(directions):
        end = Vector(*curves[i].end_point)
        bisector = direction
        if i + 1 < len(curves):
            bisector = direction + directions[i + 1]
        denominator = direction.dot(bisector)
        if denominator < 1e-9:
            return None
        lengths = [(end - p).dot(bisector) / denominator for p in points]
        if min(lengths) <= 1e-6:
            return None  # adjacent miters overlap or cross an end cap
        following = [p + direction * d for p, d in zip(points, lengths)]
        sections = [
            [sc.Curve.line(tuple(a), tuple(b)) for a, b in zip(row, row[1:] + row[:1])]
            for row in (points, following)
        ]
        bodies.append(_build("sweep", ValueError, sc.loft, sections, ruled=True))
        points = following
    return _build("sweep", ValueError, sc.fuse, bodies[0], *bodies[1:])


def _sweep(
    loops: list[list[kernel.Curve]],
    path: Wire | Edge,
    make_solid: bool,
    is_frenet: bool,
    mode: Vector | Wire | Edge | None,
    transition: Transition,
) -> Solid | Shell:
    """The kernel's sweep of a profile's loops along a path"""
    _refuse_seams(loops, "sweep")
    curves = _path_curves(path)
    if _path_corners(curves):
        if transition == Transition.RIGHT and make_solid and mode is None and not is_frenet:
            mitered = _miter_sweep(loops, curves)
            if mitered is not None:
                return _as_solid(mitered, "sweep")
        raise gap(
            "sweep",
            f"a sweep along a path with corners (Transition.{transition.name})",
        )
    frame: Any = "follow"
    if mode is not None:
        frame = Solid._set_sweep_mode(None, path, mode)
        # a fixed frame along a direction sweeps sections square to it
        _origin, normal = _profile_plane(loops, "sweep")
        if (
            isinstance(mode, Vector)
            and abs(abs(normal.dot(mode.normalized())) - 1) > 1e-6
        ):
            raise gap(
                "sweep",
                "a sweep in a fixed frame whose direction is not square to the section",
            )
    elif is_frenet:
        axis = _frenet_axis(curves)
        if axis is not None:
            frame = tuple(axis)
        elif _round_about_path(loops, curves):
            # every frame that turns with the path, the Frenet one too, sweeps
            # these circles into the same solid
            pass
        elif any(
            Vector(*c.curvature_at(sum(c.interval) / 2)).length > 1e-9 for c in curves
        ):
            raise gap(
                "sweep", "a sweep in Frenet mode along a path that is not a helix"
            )
    if frame == "follow" or isinstance(frame, tuple):
        loops, curves = _section_at_path_start(loops, curves, frame)
    profile = [c for loop in loops for c in loop]
    screw = _helix_motion(curves, frame) if is_frenet and make_solid else None
    if screw is not None:
        # along a helix the Frenet frame turns with the helix: the sweep is a
        # screw motion, which the kernel builds exactly
        body = _build("sweep", ValueError, sc.screw_sweep, profile, *screw)
    else:
        body = None
        if frame == "follow" and make_solid:
            body = _sweep_piece_by_piece(loops, curves)
        if body is None:
            try:
                body = sc.sweep(profile, curves, frame=frame, cap=make_solid)
            except KernelGapError:
                raise
            except KernelError as err:
                folded = _sweep_fold(profile, curves) if make_solid else None
                if folded is not None and isinstance(err, KernelRefusalError):
                    # OCCT builds the folded wall without checking it; the
                    # kernel checks its body and refuses it
                    reach, bend = folded
                    raise gap(
                        "sweep-fold",
                        "a sweep whose wall folds through itself (its section"
                        f" reaches {reach:.3g} from the path, beyond the radius"
                        f" {bend:.3g} of the path's tightest bend; a smaller"
                        " section or a gentler bend sweeps)",
                    ) from err
                raise ValueError(f"sweep failed: {err}") from err
    if make_solid:
        return _as_solid(body, "sweep")
    return Shell(body)


def _sweep_fold(
    profile: list[kernel.Curve], curves: list[kernel.Curve]
) -> tuple[float, float] | None:
    """(reach, bend) where a section swept along ``curves`` reaches further
    from the path than the radius of its tightest bend, so that the swept wall
    on the inside of the bend runs backwards and folds through itself; None
    where it does not"""
    start = np.asarray(curves[0].start_point, dtype=float)
    reach = max(
        float(np.linalg.norm(p - start))
        for c in profile
        for p in _curve_samples(c, 64) + [np.asarray(c.end_point, dtype=float)]
    )
    curvature = 0.0
    for curve in curves:
        low, high = curve.interval
        for i in range(257):
            k = np.linalg.norm(curve.curvature_at(low + (high - low) * i / 256))
            curvature = max(curvature, float(k))
    if curvature <= 0 or reach * curvature <= 1:
        return None
    return reach, 1 / curvature


def _sweep_piece_by_piece(
    loops: list[list[kernel.Curve]], curves: list[kernel.Curve]
) -> Body | None:
    """A capped sweep along an open path of several curves, one of them not
    a line or a circle, made a curve at a time and fused, so that each path
    curve sweeps its own walls, as upstream's sweep does; None where the path
    is not of that kind or a piece cannot be made.

    The kernel sweeps such a path as one curve joined from its pieces, which
    gives one wall across an arc and the spline beside it. Each piece is
    swept from the far cap of the one before, which is where the section
    the kernel carries along the whole path would be.
    """
    if len(curves) < 2 or _close(curves[-1].end_point, curves[0].start_point):
        return None
    if all(kernel.curve_type(c).kind in ("line", "circle") for c in curves):
        return None  # the kernel sweeps lines and arcs piece by piece itself
    edge_count = sum(len(loop) for loop in loops)
    section = loops
    bodies = []
    try:
        for curve in curves:
            piece = sc.sweep(
                [c for loop in section for c in loop], [curve], frame="follow"
            )
            bodies.append(piece)
            end = Vector(*curve.end_point)
            caps = []
            for face in piece.faces():
                face_loops = _face_loops(face)
                if sum(len(loop) for loop in face_loops) != edge_count:
                    continue
                if sc.plane_of([c for loop in face_loops for c in loop]) is None:
                    continue
                found = _loop_frame(face_loops[0])
                if found is not None:
                    caps.append(((Vector(*found[0]) - end).length, face_loops))
            if len(caps) < 2:
                return None
            section = min(caps, key=lambda cap: cap[0])[1]
        whole = sc.fuse(bodies[0], *bodies[1:])
    except KernelError:
        return None
    if len(kernel.lumps(whole)) != 1:
        return None
    return whole


def _helix_motion(
    curves: list[kernel.Curve], frame: Any
) -> tuple[tuple, tuple, float, float] | None:
    """The screw motion (origin, axis, pitch, turns) that carries a point
    along the path, if the path is a helix about ``frame``'s direction"""
    if not isinstance(frame, tuple):
        return None
    axis = np.asarray(frame, dtype=float)
    axis /= np.linalg.norm(axis)
    x_dir = np.cross(axis, (1.0, 0.0, 0.0))
    if np.linalg.norm(x_dir) < 0.1:
        x_dir = np.cross(axis, (0.0, 1.0, 0.0))
    x_dir /= np.linalg.norm(x_dir)
    y_dir = np.cross(axis, x_dir)
    points = np.array(
        [p for c in curves for p in _curve_samples(c, 512)]
        + [np.asarray(curves[-1].end_point, dtype=float)]
    )
    u, v, height = points @ x_dir, points @ y_dir, points @ axis
    # the circle the path winds round, fitted to its plan
    fit = np.linalg.lstsq(np.c_[u, v, np.ones_like(u)], -(u**2 + v**2), rcond=None)
    d, e, f = fit[0]
    cu, cv = -d / 2, -e / 2
    squared = cu**2 + cv**2 - f
    if squared <= 0:
        return None
    radius = math.sqrt(squared)
    tolerance = 1e-6 * max(1.0, radius)
    if np.abs(np.hypot(u - cu, v - cv) - radius).max() > tolerance:
        return None
    angle = np.unwrap(np.arctan2(v - cv, u - cu))
    turns = (angle[-1] - angle[0]) / (2 * math.pi)
    rise, base = np.polyfit(angle, height, 1)
    if abs(turns) < 1e-6 or abs(rise) * 2 * math.pi < tolerance:
        return None  # a planar arc, not a helix
    if np.abs(height - (base + rise * angle)).max() > tolerance:
        return None
    pitch = rise * 2 * math.pi
    if turns < 0:
        # the kernel turns about its axis one way: wind the other way about
        # the reversed axis, rising by the same pitch along it
        axis, turns = -axis, -turns
    origin = cu * x_dir + cv * y_dir
    return tuple(origin), tuple(axis), float(pitch), float(turns)


def _path_cut_at_section(
    center: Vector, plane: tuple[Vector, Vector] | None, curves: list[kernel.Curve]
) -> tuple[list[kernel.Curve], list[kernel.Curve]]:
    """A path cut in two where a section centred at ``center`` sits on it:
    where the path crosses the section's ``plane`` (origin, normal) nearest
    the centre, else the path's point nearest the centre. The part before
    is empty when the section sits at the path's start."""
    places = []
    if plane is not None:
        origin, normal = plane
        x_dir = normal.cross(Vector(1, 0, 0))
        if x_dir.length < 0.1:
            x_dir = normal.cross(Vector(0, 1, 0))
        x_dir = x_dir.normalized()
        y_dir = normal.cross(x_dir)
        for i, curve in enumerate(curves):
            _, points, _ = curve.plane_intersections(
                tuple(origin), tuple(x_dir), tuple(y_dir)
            )
            for u, v in points:
                point = origin + x_dir * u + y_dir * v
                _, t, _ = curve.closest_point(tuple(point))
                places.append(((point - center).length, i, t))
    if not places:
        for i, curve in enumerate(curves):
            _, t, distance = curve.closest_point(tuple(center))
            places.append((distance, i, t))
    _, index, t = min(places)
    curve = curves[index]
    high = curve.interval[1]
    at = curve.point_at(t)
    if _close(at, curve.end_point):
        index, t = index + 1, None
        if index == len(curves):
            index, t = len(curves) - 1, high
    elif _close(at, curve.start_point):
        t = None
    if t is None:
        head, tail = [], [curves[index]]
    elif t >= high:
        head, tail = [curves[index]], []
    else:
        first, second = curve.split_at(t)
        head, tail = [first], [second]
    return curves[:index] + head, tail + curves[index + 1 :]


def _open_section_at_path_start(
    profile: list[kernel.Curve], curves: list[kernel.Curve]
) -> tuple[list[kernel.Curve], list[kernel.Curve]]:
    """An open section (edges, not a face) and the path the kernel sweeps it
    along from the path's start, for a section placed part way along the path.

    As for a face (see ``_section_at_path_start``) upstream sweeps the whole
    path through where the section sits. Along an open path the section is
    carried back to the start by the motion that sweeping takes a small
    triangle through along the path's first part run backwards.
    """
    found = sc.plane_of(profile)
    points = np.array([p for c in profile for p in _curve_samples(c, 32)])
    points = np.vstack([points, np.asarray(profile[-1].end_point, dtype=float)])
    center = Vector(*points.mean(axis=0))
    plane = (Vector(*found[0]), Vector(*found[1])) if found is not None else None
    before, after = _path_cut_at_section(center, plane, curves)
    if not before:
        return profile, curves
    if _close(curves[-1].end_point, curves[0].start_point):
        return profile, after + before
    back = [c.reversed() for c in reversed(before)]
    at = np.asarray(back[0].start_point, dtype=float)
    tangent = np.asarray(back[0].derivative_at(back[0].interval[0]), dtype=float)
    tangent /= np.linalg.norm(tangent)
    side = np.cross(tangent, (1.0, 0.0, 0.0))
    if np.linalg.norm(side) < 0.1:
        side = np.cross(tangent, (0.0, 1.0, 0.0))
    side /= np.linalg.norm(side)
    up = np.cross(tangent, side)
    size = 1e-2 * sum(c.length() for c in curves)
    # sides of size, 2 size and sqrt(5) size tell the corners apart
    corners = [at, at + size * side, at + 2 * size * up]
    triangle = [
        kernel.Curve.line(tuple(a), tuple(b))
        for a, b in zip(corners, corners[1:] + corners[:1])
    ]
    carried = _build("sweep", ValueError, sc.sweep, triangle, back, frame="follow")
    far = [
        np.asarray(v.point, dtype=float)
        for v in carried.vertices()
        if min(np.linalg.norm(np.asarray(v.point) - c) for c in corners) > size / 2
    ]
    if len(far) != 3:
        raise gap("sweep", "a sweep of a section placed part way along the path")
    # the corner with the two shortest sides, then the one nearer it
    first, *rest = sorted(far, key=lambda p: sum(np.linalg.norm(p - q) for q in far))
    second, third = sorted(rest, key=lambda p: np.linalg.norm(p - first))

    def frame_of(a, b, c):
        x = (b - a) / np.linalg.norm(b - a)
        y = c - a - x * np.dot(c - a, x)
        y /= np.linalg.norm(y)
        rows = np.identity(4)
        rows[:3, 0], rows[:3, 1], rows[:3, 2], rows[:3, 3] = x, y, np.cross(x, y), a
        return rows

    motion = frame_of(first, second, third) @ np.linalg.inv(frame_of(*corners))
    matrix = kernel.as_matrix(motion)
    return [kernel.moved(c, matrix) for c in profile], curves


def _section_at_path_start(
    loops: list[list[kernel.Curve]], curves: list[kernel.Curve], frame: Any
) -> tuple[list[list[kernel.Curve]], list[kernel.Curve]]:
    """A section and path the kernel sweeps from the path's start, for a
    section placed part way along the path.

    The kernel carries the section in the frame it has at the path's start.
    Upstream instead finds where the section lies on the path (where the
    path crosses its plane, else the nearest point) and sweeps the whole path
    through it. A closed path is started there; along an open path the
    section is first carried back to the start, by sweeping it along the
    path's first part run backwards and taking the far cap.
    """
    origin, normal = _profile_plane(loops, "sweep")
    found = _loop_frame(loops[0])
    center = Vector(*found[0]) if found is not None else origin
    before, after = _path_cut_at_section(center, (origin, normal), curves)
    if not before:
        return loops, curves
    closed = _close(curves[-1].end_point, curves[0].start_point)
    if closed:
        return loops, after + before
    back = [c.reversed() for c in reversed(before)]
    profile = [c for loop in loops for c in loop]
    carried = _build("sweep", ValueError, sc.sweep, profile, back, frame=frame)
    caps = []
    edge_count = sum(len(loop) for loop in loops)
    for face in carried.faces():
        face_loops = _face_loops(face)
        if sum(len(loop) for loop in face_loops) != edge_count:
            continue
        if sc.plane_of([c for loop in face_loops for c in loop]) is None:
            continue
        found = _loop_frame(face_loops[0])
        if found is None:
            continue
        caps.append(((Vector(*found[0]) - center).length, face_loops))
    if len(caps) < 2:
        raise gap("sweep", "a sweep of a section placed part way along the path")
    return max(caps, key=lambda cap: cap[0])[1], curves


# ---- making loft sections compatible ----
#
# The kernel lofts section i's curve j to section i+1's curve j, from start to
# start. Upstream's kernel first makes the sections compatible: each runs the
# same way round, starts where the one before starts, and, when they have
# different numbers of edges, is divided at the angles about its centre where
# the others have vertices (the polar method). This does the same.


def _loop_frame(loop: list[kernel.Curve]) -> tuple[np.ndarray, np.ndarray] | None:
    """The centre and unit normal of a closed planar loop

    The centre is the loop's centre of mass as a wire, its length spread
    evenly along it, which is the centre OpenCASCADE divides loft sections
    about.
    """
    found = sc.plane_of(loop)
    if found is None:
        return None
    total = np.zeros(3)
    length = 0.0
    for curve in loop:
        start, end = curve.interval
        points = [
            np.asarray(curve.point_at(start + (end - start) * i / 64), dtype=float)
            for i in range(65)
        ]
        for a, b in zip(points, points[1:]):
            step = float(np.linalg.norm(b - a))
            total += step * (a + b) / 2
            length += step
    if length <= 0:
        return None
    return total / length, np.asarray(found[1], dtype=float)


def _curve_samples(curve: kernel.Curve, count: int) -> list[np.ndarray]:
    start, end = curve.interval
    return [
        np.asarray(curve.point_at(start + (end - start) * i / count), dtype=float)
        for i in range(count)
    ]


def _winding(loop: list[kernel.Curve], center: np.ndarray, normal: np.ndarray) -> float:
    """Twice the signed area a loop encloses about ``normal``"""
    points = [p - center for c in loop for p in _curve_samples(c, 32)]
    total = np.zeros(3)
    for a, b in zip(points, points[1:] + points[:1]):
        total += np.cross(a, b)
    return float(total.dot(normal))


def _reversed_loop(loop: list[kernel.Curve]) -> list[kernel.Curve]:
    return [c.reversed() for c in reversed(loop)]


def _polar_angle(
    point: Any, center: np.ndarray, x_dir: np.ndarray, y_dir: np.ndarray
) -> float:
    offset = np.asarray(point, dtype=float) - center
    return math.atan2(float(offset.dot(y_dir)), float(offset.dot(x_dir)))


def _split_at_angles(
    loop: list[kernel.Curve],
    angles: list[float],
    center: np.ndarray,
    x_dir: np.ndarray,
    y_dir: np.ndarray,
) -> list[kernel.Curve] | None:
    """A loop divided where it crosses the rays from its centre at
    ``angles``, starting at the first of them, or None when it isn't
    star-shaped about the centre (a ray crossing it more than once)"""
    two_pi = 2.0 * math.pi
    pieces: list[tuple[float, kernel.Curve]] = []
    swept = 0.0
    for curve in loop:
        start, end = curve.interval
        count = 64
        params = [start + (end - start) * i / count for i in range(count + 1)]
        thetas = [_polar_angle(curve.point_at(t), center, x_dir, y_dir) for t in params]
        # unwrap, and check the angle only grows (a star-shaped loop)
        unwrapped = [thetas[0]]
        for theta in thetas[1:]:
            step = (theta - unwrapped[-1] + math.pi) % two_pi - math.pi
            if step < -1e-9:
                return None
            unwrapped.append(unwrapped[-1] + step)
        cuts = []
        for target in angles:
            # the turns of target inside this curve's open span
            k = math.ceil((unwrapped[0] - target) / two_pi)
            value = target + k * two_pi
            while value < unwrapped[-1]:
                if value > unwrapped[0] + 1e-9:
                    i = max(j for j in range(count + 1) if unwrapped[j] <= value)
                    i = min(i, count - 1)
                    low, high = params[i], params[i + 1]
                    base = unwrapped[i]
                    for _ in range(60):
                        middle = (low + high) / 2
                        theta = _polar_angle(
                            curve.point_at(middle), center, x_dir, y_dir
                        )
                        theta = base + ((theta - base + math.pi) % two_pi - math.pi)
                        if theta < value:
                            low = middle
                        else:
                            high = middle
                    cuts.append((low + high) / 2)
                value += two_pi
        rest = curve
        for t in sorted(cuts):
            if t - rest.interval[0] < 1e-9 * max(1.0, abs(end - start)) or (
                rest.interval[1] - t < 1e-9 * max(1.0, abs(end - start))
            ):
                continue
            head, rest = rest.split_at(t)
            pieces.append((swept, head))
        pieces.append((swept, rest))
        swept += unwrapped[-1] - unwrapped[0]
    if abs(swept - two_pi) > 1e-3:
        return None  # it does not go round its centre once
    # start at the piece beginning at the first angle
    first = angles[0]
    starts = [
        abs(
            (
                (_polar_angle(c.start_point, center, x_dir, y_dir) - first + math.pi)
                % two_pi
            )
            - math.pi
        )
        for _, c in pieces
    ]
    begin = int(np.argmin(starts))
    curves = [c for _, c in pieces]
    return curves[begin:] + curves[:begin]


def _divided_loft(sections: list[list[kernel.Curve]], filled: bool) -> Body:
    """A loft between two sections with different numbers of edges

    As OpenCASCADE does, the sections are divided at the angles of each
    other's vertices about their centres, and each wall is ruled between
    the pieces that face each other, a line by its length and a circular
    piece by its angle. The
    kernel's skin can't be given the divided sections whole: it pairs their
    corners itself and joins the pieces of a smooth run back up, which
    twists the loft. So each wall is lofted on its own and the walls are
    sewn to the caps.
    """
    divided = _compatible_sections(sections)
    # a piece of a circle keeps the circle's knots, and the kernel splits a
    # wall at each of them: make each piece an arc of its own
    loops = [[_own_arc(curve) for curve in loop] for loop in divided]
    divided = [list(loop) for loop in loops]
    for i, (first, second) in enumerate(zip(*divided)):
        kinds = [c.curve_type(kernel.GEOM_TYPE_TOLERANCE).kind for c in (first, second)]
        if kinds == ["circle", "line"]:
            loops[1][i] = _following(second, first)
        elif kinds == ["line", "circle"]:
            loops[0][i] = _following(first, second)
        elif "circle" in kinds:
            loops[0][i], loops[1][i] = _angular(first), _angular(second)
    walls = [
        _build("loft", ValueError, sc.loft, [[a], [b]], ruled=True, cap=False)
        for a, b in zip(*loops)
    ]
    caps = [_build("loft", ValueError, sc.planar_face, loop) for loop in loops]
    pieces = walls + caps if filled else walls
    body, unsewn = _sewn(pieces, 1e-6)
    if unsewn or (filled and body.kind != "solid"):
        raise ValueError("loft failed: the walls of the loft did not join up")
    return body


def _skinned_divided_loft(
    sections: list[list[kernel.Curve]],
    filled: bool,
    ruled: bool,
    apexes: tuple[Any, Any] = (None, None),
) -> Body:
    """A loft through more than two sections with different numbers of
    edges, through sections with different numbers of edges to a vertex,
    or between two vertices

    As OpenCASCADE does, every section is divided at the angles of all the
    sections' vertices about their centres, so the sections have pieces
    that face each other. The kernel's skin can't be given them (see
    :func:`_divided_loft`), so each wall is skinned here through its pieces:
    the pieces of a wall put on one cubic spline space (a line by its
    length, a circular piece by its angle, any other curve by its own
    parameter), and their poles interpolated across the sections on
    parameters shared by every wall (the chord lengths between the rows of
    poles, averaged over all of them). Neighbouring walls so meet on one
    curve through the sections' shared vertices, and the walls are sewn to
    the caps. Smooth walls are cubic across the sections (quadratic through
    three); ruled walls are straight between each section and the next. A
    vertex at the start or the end (``apexes``) is a row of poles all at it.
    Sections that are each one closed curve are divided in two, facing.
    """
    divided = _compatible_sections(sections, halves=True)
    if len({len(d) for d in divided}) != 1:
        raise gap(
            "loft-matching",
            "a loft through sections with different numbers of edges "
            "that are not planar",
        )
    start, end = (None if a is None else np.asarray(a, dtype=float) for a in apexes)
    size = _sections_size(divided, [a for a in (start, end) if a is not None])
    tolerance = 1e-8 * size

    if len(divided[0]) == 1:
        # one closed curve each: two walls, so that no wall meets itself
        divided = [
            list(loop[0].split_at(sum(loop[0].interval) / 2)) for loop in divided
        ]
    count = len(divided[0])
    # the vertices every wall shares with the one before, one per section
    corners = [
        [np.asarray(loop[k].start_point, dtype=float) for k in range(count)]
        for loop in divided
    ]
    # each wall's pieces as the poles of one cubic spline space
    walls_u: list[tuple[list[float], list[np.ndarray]]] = []
    for k in range(count):
        pieces = [loop[k] for loop in divided]
        ends = [(row[k], row[(k + 1) % count]) for row in corners]
        walls_u.append(_common_spline_space(pieces, ends, tolerance))

    def across(u_poles: list[np.ndarray]) -> list[np.ndarray]:
        """the rows of poles of one wall, with a row at each vertex"""
        count = len(u_poles[0])
        first = [] if start is None else [np.repeat(start[None, :], count, axis=0)]
        last = [] if end is None else [np.repeat(end[None, :], count, axis=0)]
        return first + u_poles + last

    # the parameters of the rows across the loft, shared by every wall: the
    # chord lengths between the rows of poles, averaged over every pole, as
    # OpenCASCADE's skin takes them
    steps = np.concatenate(
        [
            np.linalg.norm(
                np.diff(np.stack(across(_cubic_poles(u_poles))), axis=0), axis=2
            )
            for _knots, u_poles in walls_u
        ],
        axis=1,
    )
    totals = steps.sum(axis=0)
    if np.any(steps.mean(axis=1) <= 1e-9 * size) or np.any(totals <= 0):
        raise ValueError("loft failed: two of its sections are at one place")
    params = np.concatenate([[0.0], (np.cumsum(steps, axis=0) / totals).mean(axis=1)])
    params[-1] = 1.0
    rows = len(params)

    faces = []
    if ruled:
        v_knots = [0.0, 0.0, 1.0, 1.0]
        for u_knots, u_poles in walls_u:
            grid = across(u_poles)
            for s in range(rows - 1):
                poles = np.stack([grid[s], grid[s + 1]], axis=1)
                faces.append(_wall_face(poles, u_knots, v_knots))
    else:
        degree = min(3, rows - 1)
        inner = [
            float(np.mean(params[j : j + degree])) for j in range(1, rows - degree)
        ]
        v_knots = [0.0] * (degree + 1) + inner + [1.0] * (degree + 1)
        basis = np.array(
            [_bspline_basis(v_knots, degree, float(t)) for t in params]
        )
        for u_knots, u_poles in walls_u:
            rows_of = np.stack(across(u_poles), axis=0)  # rows, poles, 3
            poles = np.stack(
                [
                    np.linalg.solve(basis, rows_of[:, i])
                    for i in range(rows_of.shape[1])
                ],
                axis=0,
            )
            faces.append(_wall_face(poles, u_knots, v_knots))
    sheets = [face for face, _first, _last in faces]
    if filled:
        caps = []
        if start is None:
            caps.append([f[1] for f in faces[:: rows - 1 if ruled else 1]])
        if end is None:
            caps.append(
                [f[2] for f in faces[rows - 2 :: rows - 1]]
                if ruled
                else [f[2] for f in faces]
            )
        for loop in caps:
            sheets.append(_build("loft", ValueError, sc.planar_face, loop))
    body, unsewn = _sewn(sheets, 1e-6 * size)
    if unsewn or (filled and body.kind != "solid"):
        raise ValueError("loft failed: the walls of the loft did not join up")
    if filled and (body.volume() <= 0 or not body.check("basic").valid):
        # the kernel orients a sewn solid, and checks it, by rays it fires
        # through it, which can miss a long thin wall they graze; and long
        # walls to a point can need a wider tolerance than the body's
        raise gap(
            "loft-matching",
            "a loft through sections with different numbers of edges that "
            "the kernel can't orient or check",
        )
    return body


def _sewn(sheets: list[Body], tolerance: float) -> tuple[Body, list[int]]:
    """Sheets sewn together: ``(body, record indices of open edges)``

    The kernel gives a planar face a fixed tolerance and a ruled one a
    tolerance by its size; a body sewn from both keeps each face's own,
    finer than the body's, which its check refuses. Remade from its record,
    every face takes the body's."""
    body, _closed, unsewn = _build("loft", ValueError, sc.sew, sheets, tolerance)
    if len({sheet.tolerance() for sheet in sheets}) > 1:
        body = _build("loft", ValueError, sc.Body.from_record_json, body.to_record_json())
    return body, unsewn


def _cubic_poles(rows: list[np.ndarray]) -> list[np.ndarray]:
    """Rows of the poles of straight pieces (two each) as those of the
    same lines as cubics; any others as they are"""
    if len(rows[0]) != 2:
        return rows
    return [a + np.outer(np.arange(4) / 3, b - a) for a, b in rows]


def _sections_size(
    sections: list[list[kernel.Curve]], apexes: list[np.ndarray]
) -> float:
    """The diagonal of the box around a loft's sections and vertices"""
    points = [p for loop in sections for c in loop for p in _curve_samples(c, 8)]
    points.extend(apexes)
    cloud = np.asarray(points)
    return float(np.linalg.norm(cloud.max(axis=0) - cloud.min(axis=0))) or 1.0


def _wall_face(
    poles: np.ndarray, u_knots: list[float], v_knots: list[float]
) -> tuple[Body, kernel.Curve, kernel.Curve]:
    """A wall of a skinned loft from its poles (indexed along the sections'
    pieces, then across the sections), and its curves at the first and last
    row, as the face's own edges have them"""
    # pylint: disable-next=import-outside-toplevel
    from ._surface_fit import spline_face

    def row(control: np.ndarray) -> kernel.Curve:
        return sc.Curve.bspline(
            [(float(p[0]), float(p[1]), float(p[2])) for p in control],
            [float(k) for k in u_knots],
        )

    def point(control: np.ndarray) -> bool:
        return bool(np.all(control == control[0]))

    if point(poles[:, 0]) and point(poles[:, -1]):
        # between two vertices: the face is made from the rows across the
        # sections, which are curves
        turned = np.transpose(poles, (1, 0, 2))
        face = _build("loft", ValueError, spline_face, turned, v_knots, u_knots)
    else:
        face = _build("loft", ValueError, spline_face, poles, u_knots, v_knots)
    return face, row(poles[:, 0]), row(poles[:, -1])


def _piece_points(curve: kernel.Curve, fractions: np.ndarray) -> np.ndarray:
    """Points of a loft section's piece at fractions of it: a line by its
    length, a circular piece by its angle (as OpenCASCADE's circles run),
    any other curve by its own parameter"""
    found = curve.curve_type(kernel.GEOM_TYPE_TOLERANCE)
    start = np.asarray(curve.start_point, dtype=float)
    end = np.asarray(curve.end_point, dtype=float)
    if found.kind == "line":
        return start + np.outer(fractions, end - start)
    if found.kind == "circle":
        centre = np.asarray(found.origin, dtype=float)
        axis = np.asarray(found.axis, dtype=float)
        offset = start - centre
        across = np.cross(axis, offset)
        low, high = curve.interval
        turned = np.unwrap(
            [
                math.atan2(float((p - centre) @ across), float((p - centre) @ offset))
                for p in (
                    np.asarray(curve.point_at(low + (high - low) * i / 16), dtype=float)
                    for i in range(17)
                )
            ]
        )
        sweep = float(turned[-1] - turned[0])
        angles = fractions * sweep
        return (
            centre
            + np.outer(np.cos(angles), offset)
            + np.outer(np.sin(angles), across)
        )
    low, high = curve.interval
    return np.array(
        [curve.point_at(low + (high - low) * float(f)) for f in fractions], dtype=float
    )


def _own_cubic_knots(curve: kernel.Curve) -> tuple[list[tuple[float, int]], bool]:
    """The inner knots of a loft section's piece, over [0, 1], with their
    multiplicities in a cubic spline space (a knot of a spline is where it
    may bend more sharply), and whether a cubic spline on them holds the
    piece exactly: a line, or a polynomial spline of degree 3 or less"""
    found = curve.curve_type(kernel.GEOM_TYPE_TOLERANCE)
    if found.kind == "line":
        return [], True
    if found.kind == "circle":
        return [], False  # taken by its angle, as smooth as it is
    record = json.loads(curve.to_record_json())["curve"]
    controls = record.get("points") or record.get("homogeneous")
    low, high = curve.interval
    if record.get("kind") not in ("spline", "rational_spline") or high - low <= 0:
        return [], False
    knots = [float(k) for k in record["knots"]]
    degree = len(knots) - len(controls) - 1
    inner: dict[float, int] = {}
    for k in knots:
        if low + 1e-12 < k < high - 1e-12:
            key = (k - low) / (high - low)
            inner[key] = inner.get(key, 0) + 1
    # a knot of multiplicity m is continuous to order degree - m
    found_knots = [
        (k, min(3, max(1, 3 - (degree - m)))) for k, m in sorted(inner.items())
    ]
    return found_knots, record["kind"] == "spline" and 1 <= degree <= 3


# the most knots a wall's pieces are put on together; beyond it they are
# fitted on knots spread as theirs are
_MOST_SHARED_KNOTS = 2000


def _common_spline_space(
    pieces: list[kernel.Curve],
    ends: list[tuple[np.ndarray, np.ndarray]],
    tolerance: float,
) -> tuple[list[float], list[np.ndarray]]:
    """The pieces of one wall of a loft, one per section, as cubic splines
    on one knot vector over [0, 1], each starting and ending exactly at its
    given ends: ``(knots, poles of each)``

    A piece a cubic spline on the knots holds exactly is fitted exactly;
    any other is approximated on more and more even spans until it is
    within ``tolerance`` (or, on the most spans, ten times it).

    Raises:
        KernelGapError: a piece that can't be fitted closely enough
    """
    if all(
        p.curve_type(kernel.GEOM_TYPE_TOLERANCE).kind == "line" for p in pieces
    ):
        # straight pieces: a wall ruled straight along them
        return [0.0, 0.0, 1.0, 1.0], [np.vstack([a, b]) for a, b in ends]
    own = [_own_cubic_knots(p) for p in pieces]
    fixed: dict[float, int] = {}
    for k, m in sorted(km for own_knots, _ in own for km in own_knots):
        last = next(reversed(fixed), None) if fixed else None
        if last is not None and k - last < 1e-6:
            fixed[last] = max(fixed[last], m)
        else:
            fixed[k] = m
    exact = all(is_exact for _knots, is_exact in own)
    if len(fixed) > _MOST_SHARED_KNOTS:
        # pieces whose knots fall apart (splines through different points),
        # beyond what one wall carries well: on knots spread as theirs are,
        # twice as many as the most of one piece
        every = sorted(k for own_knots, _ in own for k, _m in own_knots)
        most = max(len(own_knots) for own_knots, _ in own)
        spread = np.quantile(every, (np.arange(2 * most) + 0.5) / (2 * most))
        sharp = {k: m for k, m in fixed.items() if m > 1}
        fixed = {float(k): 1 for k in spread}
        fixed.update(sharp)
        exact = False
    spans = 0 if exact else 8
    while spans <= 512:
        inner = dict(fixed)
        for j in range(1, spans):
            k = j / spans
            if all(abs(f - k) > 1e-9 for f in fixed):
                inner[k] = 1
        knots: list[float] = [0.0] * 4
        for k in sorted(inner):
            knots += [k] * min(3, inner[k])
        knots += [1.0] * 4
        poles_count = len(knots) - 4
        samples = max(8 * poles_count, 64)
        # evenly, and at every knot and three times between each two, so
        # that every span is sampled however short
        spots = np.unique(knots)
        fractions = np.unique(
            np.concatenate(
                [np.linspace(0.0, 1.0, samples + 1), spots]
                + [spots[:-1] + q * np.diff(spots) for q in (0.25, 0.5, 0.75)]
            )
        )
        checks = (fractions[:-1] + fractions[1:]) / 2
        basis = BSpline.design_matrix(fractions, knots, 3).tocsc()
        check_basis = BSpline.design_matrix(checks, knots, 3).tocsc()
        # the ends pinned to the shared vertices, the rest by least squares,
        # every piece on one factored normal matrix (or, where knots come
        # too close for it, on the samples themselves)
        middle_basis = basis[:, 1:-1]
        first = basis[:, [0]].toarray()
        last = basis[:, [-1]].toarray()
        points_of = [_piece_points(piece, fractions) for piece in pieces]
        rhs = np.hstack(
            [
                points - first * start - last * end
                for points, (start, end) in zip(points_of, ends)
            ]
        )
        try:
            middles = splu((middle_basis.T @ middle_basis).tocsc()).solve(
                np.asarray(middle_basis.T @ rhs)
            )
        except RuntimeError:
            middles = np.linalg.lstsq(middle_basis.toarray(), rhs, rcond=None)[0]
        fitted = []
        worst = 0.0
        for i, (piece, (start, end)) in enumerate(zip(pieces, ends)):
            poles = np.vstack([start, middles[:, 3 * i : 3 * i + 3], end])
            fitted.append(poles)
            worst = max(
                worst,
                float(np.linalg.norm(basis @ poles - points_of[i], axis=1).max()),
                float(
                    np.linalg.norm(
                        check_basis @ poles - _piece_points(piece, checks), axis=1
                    ).max()
                ),
            )
        if worst <= tolerance:
            return knots, fitted
        if spans == 512 and worst <= 10 * tolerance:
            return knots, fitted  # as close as these spans come
        spans = max(8, spans * 2)
    raise gap(
        "loft-matching",
        "a loft through sections with different numbers of edges whose pieces "
        "can't be fitted closely",
    )


def _own_arc(curve: kernel.Curve) -> kernel.Curve:
    """A circular piece of a curve as an arc through the same three points,
    with no knots of the whole circle in it; any other curve as it is"""
    found = curve.curve_type(kernel.GEOM_TYPE_TOLERANCE)
    if found.kind != "circle":
        return curve
    if curve.is_closed():
        return curve
    low, high = curve.interval
    middle = curve.point_at((low + high) / 2)
    # arc_through inserts a knot above a quarter turn, splitting one ruled
    # wall into two. A rational quadratic needs only one span below pi.
    center = np.asarray(found.origin)
    start = np.asarray(curve.start_point) - center
    end = np.asarray(curve.end_point) - center
    if start.dot(end) < 0 and (np.asarray(middle) - center).dot(start + end) > 0:
        weight = float(np.linalg.norm(start + end) / (2 * np.linalg.norm(start)))
        # Near a half turn the tangent intersection is too far away.
        if weight > 0.1:
            control = center + (start + end) / (2 * weight**2)
            return sc.Curve.bezier(
                [curve.start_point, tuple(control), curve.end_point], [1, weight, 1]
            )
    return sc.Curve.arc_through(curve.start_point, middle, curve.end_point)


def _arc_turning(arc: kernel.Curve, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Parameters spread evenly over a circular arc, and the fraction of its
    angle the arc has turned through at each"""
    found = arc.curve_type(kernel.GEOM_TYPE_TOLERANCE)
    centre = np.asarray(found.origin, dtype=float)
    axis = np.asarray(found.axis, dtype=float)
    low, high = arc.interval
    params = np.linspace(low, high, count + 1)
    start = np.asarray(arc.point_at(low), dtype=float) - centre
    across = np.cross(axis, start)
    angles = np.unwrap(
        [
            math.atan2(float(offset @ across), float(offset @ start))
            for offset in (np.asarray(arc.point_at(t), dtype=float) - centre for t in params)
        ]
    )
    return params, (angles - angles[0]) / (angles[-1] - angles[0])


def _following(line: kernel.Curve, arc: kernel.Curve) -> kernel.Curve:
    """A line as a straight spline on the arc's parameters, at each of them
    as far along the line as the arc has turned: a wall ruled between them
    pairs points as OpenCASCADE's does, by the length of the line and the
    angle of the arc"""
    params, turned = _arc_turning(arc, 256)
    low, high = arc.interval
    spans, degree = 16, 3
    inner = list(np.linspace(low, high, spans + 1)[1:-1])
    knots = [low] * (degree + 1) + inner + [high] * (degree + 1)
    basis = np.array([_bspline_basis(knots, degree, t) for t in params])
    fractions = np.linalg.lstsq(basis, turned, rcond=None)[0]
    fractions[0], fractions[-1] = 0.0, 1.0
    start = np.asarray(line.start_point, dtype=float)
    chord = np.asarray(line.end_point, dtype=float) - start
    poles = [tuple(float(v) for v in start + chord * f) for f in fractions]
    return sc.Curve.bspline(poles, [float(k) for k in knots])


def _bspline_basis(knots: list[float], degree: int, t: float) -> list[float]:
    """The values at ``t`` of the B-spline basis functions on ``knots``"""
    count = len(knots) - degree - 1
    # the span holding t; the last span holds the end
    span = degree
    while span < count - 1 and t >= knots[span + 1]:
        span += 1
    values = [0.0] * (degree + 1)
    values[0] = 1.0
    left = [0.0] * (degree + 1)
    right = [0.0] * (degree + 1)
    for j in range(1, degree + 1):
        left[j] = t - knots[span + 1 - j]
        right[j] = knots[span + j] - t
        saved = 0.0
        for r in range(j):
            term = values[r] / (right[r + 1] + left[j - r])
            values[r] = saved + right[r + 1] * term
            saved = left[j - r] * term
        values[j] = saved
    row = [0.0] * count
    for r in range(degree + 1):
        row[span - degree + r] = values[r]
    return row


def _angular(curve: kernel.Curve) -> kernel.Curve:
    """A circular arc as a spline whose parameter runs with its angle, as
    OpenCASCADE's circles do; any other curve as it is"""
    found = curve.curve_type(kernel.GEOM_TYPE_TOLERANCE)
    if found.kind != "circle":
        return curve
    centre = np.asarray(found.origin, dtype=float)
    axis = np.asarray(found.axis, dtype=float)
    low, high = curve.interval
    samples = [
        np.asarray(curve.point_at(low + (high - low) * i / 64), dtype=float)
        for i in range(65)
    ]
    start = samples[0] - centre
    across = np.cross(axis, start)
    angles = np.unwrap(
        [math.atan2(float((p - centre) @ across), float((p - centre) @ start)) for p in samples]
    )
    sweep = float(angles[-1] - angles[0])
    count = max(16, int(abs(sweep) / (math.pi / 64)) + 1)
    points = []
    for i in range(count + 1):
        turn = sweep * i / count
        point = centre + start * math.cos(turn) + across * math.sin(turn)
        points.append(tuple(float(v) for v in point))
    points[0] = tuple(curve.start_point)
    points[-1] = tuple(curve.end_point)
    return sc.Curve.interpolate(points, 3)[0]


def _chained(loop: list[kernel.Curve]) -> list[kernel.Curve]:
    """A closed loop's curves each turned to start where the one before
    ends, as a wire's edges may not be; the loop as it is when they don't
    meet end to end"""
    if len(loop) < 2:
        return loop
    ends = [
        (np.asarray(c.start_point, dtype=float), np.asarray(c.end_point, dtype=float))
        for c in loop
    ]
    size = max(float(np.linalg.norm(a - b)) for a, b in ends) or 1.0
    close = 1e-6 * size

    def meets(p: np.ndarray, q: np.ndarray) -> bool:
        return float(np.linalg.norm(p - q)) <= close

    # the first the way round that reaches the second
    first_start, first_end = ends[0]
    second = ends[1]
    flips = [not (meets(first_end, second[0]) or meets(first_end, second[1]))]
    reach = first_start if flips[0] else first_end
    for a, b in ends[1:]:
        if meets(reach, a):
            flips.append(False)
            reach = b
        elif meets(reach, b):
            flips.append(True)
            reach = a
        else:
            return loop
    if not flips[0] and not any(flips):
        return loop
    start = ends[0][1] if flips[0] else ends[0][0]
    if not meets(reach, start):
        return loop
    return [c.reversed() if f else c for c, f in zip(loop, flips)]


def _compatible_sections(
    sections: list[list[kernel.Curve]], halves: bool = False
) -> list[list[kernel.Curve]]:
    """Loft sections made to run the same way round and start together,
    with the same number of curves where that is possible

    With ``halves``, sections that are each one closed curve are divided in
    two, at the angle of the first one's start and opposite it, rather than
    at the starts of all of them."""
    sections = [_chained(s) for s in sections]
    frames = [_loop_frame(s) for s in sections]
    if any(f is None for f in frames):
        return sections  # not planar: left as given
    centers = [f[0] for f in frames]  # type: ignore[index]
    normals = [f[1] for f in frames]  # type: ignore[index]
    # every normal along the loft, as the first leads to the second
    lead = centers[1] - centers[0] if len(centers) > 1 else normals[0]
    if np.linalg.norm(lead) > 1e-9 and normals[0].dot(lead) < 0:
        normals[0] = -normals[0]
    for i in range(1, len(normals)):
        if normals[i].dot(normals[i - 1]) < 0:
            normals[i] = -normals[i]
    # each the same way round its normal
    sections = [
        s if _winding(s, c, n) >= 0 else _reversed_loop(s)
        for s, c, n in zip(sections, centers, normals)
    ]
    # the frame of each, the x direction carried from one to the next
    x_dirs = []
    first = np.asarray(sections[0][0].start_point, dtype=float) - centers[0]
    x_dir = first - first.dot(normals[0]) * normals[0]
    if np.linalg.norm(x_dir) < 1e-12:
        return sections
    for n in normals:
        x_dir = x_dir - x_dir.dot(n) * n
        x_dir = x_dir / np.linalg.norm(x_dir)
        x_dirs.append(x_dir)
    y_dirs = [np.cross(n, x) for n, x in zip(normals, x_dirs)]

    counts = {len(s) for s in sections}
    if len(counts) == 1 and counts != {1}:
        # the same number of curves: each starts at the vertex that best
        # matches the vertices of the one before
        aligned = [sections[0]]
        for i in range(1, len(sections)):
            before = aligned[-1]
            frame_before = (centers[i - 1], x_dirs[i - 1], y_dirs[i - 1])
            frame_here = (centers[i], x_dirs[i], y_dirs[i])

            def local(curves, frame):
                c, x, y = frame
                pts = np.array(
                    [
                        [
                            (np.asarray(k.start_point) - c).dot(x),
                            (np.asarray(k.start_point) - c).dot(y),
                        ]
                        for k in curves
                    ]
                )
                scale = np.sqrt((pts**2).sum(axis=1).mean()) or 1.0
                return pts / scale

            reference = local(before, frame_before)
            here = local(sections[i], frame_here)
            shifts = [
                float(((np.roll(here, -s, axis=0) - reference) ** 2).sum())
                for s in range(len(here))
            ]
            s = int(np.argmin(shifts))
            aligned.append(sections[i][s:] + sections[i][:s])
        return aligned

    # different numbers of curves, or closed single curves: the polar method
    angles: list[float] = []
    for s, c, x, y in zip(sections, centers, x_dirs, y_dirs):
        for curve in s:
            angle = _polar_angle(curve.start_point, c, x, y)
            if all(
                abs(((angle - a + math.pi) % (2 * math.pi)) - math.pi) > 1e-6
                for a in angles
            ):
                angles.append(angle)
    origin_angle = angles[0]
    if halves and counts == {1}:
        angles = [origin_angle, origin_angle + math.pi]
    angles.sort(key=lambda a: (a - origin_angle) % (2 * math.pi))
    divided = []
    for s, c, x, y in zip(sections, centers, x_dirs, y_dirs):
        found = _split_at_angles(s, angles, c, x, y)
        if found is not None and halves and counts == {1} and len(found) == 3:
            # cut at its own start as well: the pieces either side joined
            def off_angles(point: Any) -> bool:
                theta = _polar_angle(point, c, x, y)
                return all(
                    abs(((theta - a + math.pi) % (2 * math.pi)) - math.pi) > 1e-6
                    for a in angles
                )

            j = next(i for i in range(2) if off_angles(found[i].end_point))
            found[j : j + 2] = [found[j].joined(found[j + 1])]
        if found is None and counts == {1}:
            # one closed curve each: the kernel's skin starts each at its
            # point nearest the start of the one before
            return sections
        if found is None:
            raise gap(
                "loft",
                "a loft between sections with different numbers of edges, "
                "not all star-shaped about their centres",
            )
        divided.append(found)
    if len({len(d) for d in divided}) != 1:
        if counts == {1}:
            return sections
        raise gap("loft", "a loft between sections that could not be matched")
    return divided
