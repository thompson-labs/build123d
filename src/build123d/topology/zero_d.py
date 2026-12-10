"""
build123d topology

name: zero_d.py
by:   Gumyr
date: January 07, 2025

desc:

This module provides the foundational implementation for zero-dimensional geometry in the build123d
CAD system, focusing on the `Vertex` class and its related operations. A `Vertex` represents a
single point in 3D space, serving as the cornerstone for more complex geometric structures such as
edges, wires, and faces. It is directly integrated with the OpenCascade kernel, enabling precise
modeling and manipulation of 3D objects.

Key Features:
- **Vertex Class**:
  - Supports multiple constructors, including Cartesian coordinates, iterable inputs, and
    OpenCascade `TopoDS_Vertex` objects.
  - Offers robust arithmetic operations such as addition and subtraction with other vertices,
    vectors, or tuples.
  - Provides utility methods for transforming vertices, converting to tuples, and iterating over
    coordinate components.

- **Intersection Utilities**:
  - Includes `topo_explore_common_vertex`, a utility to identify shared vertices between edges,
    facilitating advanced topological queries.

- **Integration with Shape Hierarchy**:
  - Extends the `Shape` base class, inheriting essential features such as transformation matrices
    and bounding box computations.

This module plays a critical role in defining precise geometric points and their interactions,
serving as the building block for complex 3D models in the build123d library.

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

import itertools

from typing import Any, ClassVar, overload, TYPE_CHECKING

from collections.abc import Iterable

from build123d.geometry import (
    Matrix,
    Vector,
    VectorLike,
    Location,
    Axis,
    Plane,
    TOLERANCE,
)
from build123d.build_enums import Convexity, Keep, Select, Unit
from . import _kernel as kernel
from ._kernel import Point, gap
from .shape_core import Shape, ShapeList

if TYPE_CHECKING:  # pragma: no cover
    from .one_d import Edge, Wire  # pylint: disable=R0801
    from .two_d import Face, Shell  # pylint: disable=R0801


class Vertex(Shape):
    """A Vertex in build123d represents a zero-dimensional point in the topological
    data structure. It marks the endpoints of edges within a 3D model, defining precise
    locations in space. Vertices play a crucial role in defining the geometry of objects
    and the connectivity between edges, facilitating accurate representation and
    manipulation of 3D shapes. They hold coordinate information and are essential
    for constructing complex structures like wires, faces, and solids."""

    build123d_type: ClassVar[str] = "Vertex"
    order = 0.0
    # ---- Constructor ----

    @overload
    def __init__(self):  # pragma: no cover
        """The empty Vertex; Vertex(0, 0, 0) is the origin"""

    @overload
    def __init__(self, ocp_vx: Point | kernel.VertexView):  # pragma: no cover
        """Vertex from a kernel point or vertex view"""

    @overload
    def __init__(self, X: float, Y: float, Z: float):  # pragma: no cover
        """Vertex from three float values"""

    @overload
    def __init__(self, v: Iterable[float]):
        """Vertex from Vector or other iterators"""

    def __init__(self, *args, **kwargs):
        if not args and not kwargs:
            super().__init__(None)  # the empty Vertex
            return
        ocp_vx = kwargs.pop("ocp_vx", None)
        v = kwargs.pop("v", None)
        x = kwargs.pop("X", 0)
        y = kwargs.pop("Y", 0)
        z = kwargs.pop("Z", 0)

        # Handle unexpected kwargs
        if kwargs:
            raise ValueError(f"Unexpected argument(s): {', '.join(kwargs.keys())}")

        if args:
            if isinstance(args[0], (Point, kernel.VertexView)) or type(
                args[0]
            ).__module__.startswith("OCP"):
                ocp_vx = args[0]
            elif isinstance(args[0], Iterable):
                v = args[0]
            else:
                x, y, z = args[:3] + (0,) * (3 - len(args))

        if v is not None:
            x, y, z = itertools.islice(itertools.chain(v, [0, 0, 0]), 3)

        ocp_vx = Point(x, y, z) if ocp_vx is None else ocp_vx
        super().__init__(ocp_vx)

    # ---- Properties ----

    @property
    def _dim(self) -> int:
        return 0

    @property
    def volume(self) -> float:
        """volume - the volume of this Vertex, which is always zero"""
        return 0.0

    def mass(self, mass_unit: Unit = Unit.G, length_unit: Unit = Unit.MM) -> float:
        """mass - the mass of this Vertex, which is always zero"""
        del mass_unit, length_unit
        return 0.0

    @property
    def convexity(self) -> Convexity:
        """How the shape this vertex was selected from sits around it.

        Selected through a face, as ``face.vertices()`` or
        ``face.edges()[0].vertices()`` does, the vertex is a corner of that
        face: ``CONVEX`` at the corner of a plate, ``CONCAVE`` at the corner of
        a slot or the step in an L, ``SMOOTH`` where two edges meet in line.
        The corner is read in the face's own parameters, so a corner on a
        curved face classifies the same way as one on a flat face.

        Selected straight off a sketch or another shape made of faces alone,
        the vertex is a corner of the one face that holds it, and classifies
        as above; a vertex shared by two such faces has two corners, and has
        to be selected through the face meant.

        Selected straight off a solid or shell, the vertex is classified by the
        edges meeting there: ``CONVEX`` where every crease is convex, as at the
        corner of a box, ``CONCAVE`` where every crease is concave, as at the
        bottom corner of a pocket, and ``SADDLE`` where both kinds meet, as at
        the inner corner of a step. Smooth edges do not count. See
        :class:`~build_enums.Convexity`.

        Raises:
            ValueError: the vertex has no ``topo_parent``, or its face or edges
                cannot be classified - a seam vertex has no single corner in
                its face's parameters, for instance
        """
        for step in reversed(self.topo_path):
            if not step.is_empty and step.shape_type == "Face":
                return self._corner_convexity(step.wrapped)
        parent = self.topo_parent
        if parent is None or parent.is_empty:
            raise ValueError(
                "this vertex was not selected from a shape, so there is nothing "
                "to classify it against - take it from a face or solid"
            )
        if not (parent.solids() or parent.shells()):
            holding = [
                face
                for face in parent.faces()
                if any(
                    kernel.same(vertex, self.wrapped)
                    for vertex in kernel.entities(face.wrapped, "Vertex")
                )
            ]
            if len(holding) > 1:
                raise ValueError(
                    f"this vertex is a corner of {len(holding)} faces of the "
                    f"{type(parent).__name__} it was selected from, and classifies "
                    "differently in each - select it through the face meant"
                )
            if not holding:
                raise ValueError("this vertex is not part of its topo_parent")
            return self._corner_convexity(holding[0].wrapped)
        if not isinstance(self.wrapped, kernel.VertexView):
            raise ValueError("this vertex is not part of its topo_parent")
        kinds: set[Convexity] = set()
        for value in self.wrapped.edges():
            edge = Shape.cast(value)
            edge.topo_parent = parent
            kinds.add(edge.convexity)
        turning = kinds - {Convexity.SMOOTH}
        if not turning:
            return Convexity.SMOOTH
        if len(turning) == 1:
            return turning.pop()
        return Convexity.SADDLE

    def _corner_convexity(self, face: Any) -> Convexity:
        """Which way a face's boundary turns at this corner of it.

        The two edges leaving the vertex bound a wedge of less than half a
        turn, and their bisector points into it. Material there and the corner
        is convex; material on the other side and it is concave.
        """
        # pylint: disable=import-outside-toplevel
        import numpy as np

        from . import _sheets

        view = kernel.face_view(face)
        here = np.asarray(self._point, dtype=float)
        directions = []
        sources = []
        seams = 0
        for oriented in _sheets.oriented_loops(view):
            loop = [edge for edge, _curve in oriented]
            for edge, curve in oriented:
                low, high = curve.interval
                ends = [
                    (parameter, sign)
                    for parameter, sign in ((low, 1.0), (high, -1.0))
                    if np.linalg.norm(np.asarray(curve.point_at(parameter)) - here)
                    <= TOLERANCE
                ]
                if loop.count(edge) > 1:
                    # a seam, met once per side: the boundary carries on
                    # across it unless the seam itself ends the boundary here
                    seams += len(ends)
                    continue
                for parameter, sign in ends:
                    tangent = np.asarray(curve.derivative_at(parameter), dtype=float)
                    length = float(np.linalg.norm(tangent))
                    if length > 0:
                        directions.append(sign * tangent / length)
                        sources.append(edge)
        if seams and len(directions) == 2 and sources[0] == sources[1]:
            # a closed edge round the seam: the vertex has no single corner
            directions.append(np.zeros(3))
        if len(directions) != 2:
            raise ValueError(
                f"{len(directions)} edge end(s) meet this vertex on the face, "
                "expected 2 - a corner is where exactly two of them do"
            )
        bisector = directions[0] + directions[1]
        span = float(np.linalg.norm(bisector))
        if span < TOLERANCE:
            return Convexity.SMOOTH  # the boundary runs straight through
        low_corner, high_corner = view.bounding_box()
        size = float(np.linalg.norm(np.subtract(high_corner, low_corner)))
        probe = here + bisector / span * (1e-4 * size)
        on_surface, _parameters, _distance = view.closest_point(tuple(probe))
        inside = view.project_point(tuple(on_surface), TOLERANCE) is not None
        return Convexity.CONVEX if inside else Convexity.CONCAVE

    @property
    def _point(self) -> tuple[float, float, float]:
        """The point, including the current Location"""
        self._needs_geometry("position")
        return self.wrapped.point

    @property
    def X(self) -> float:
        """The X coordinate of this Vertex, including its current Location."""
        return self._point[0]

    @property
    def Y(self) -> float:
        """The Y coordinate of this Vertex, including its current Location."""
        return self._point[1]

    @property
    def Z(self) -> float:
        """The Z coordinate of this Vertex, including its current Location."""
        return self._point[2]

    # ---- Class Methods ----

    @classmethod
    def extrude(cls, obj: Shape, direction: VectorLike) -> Vertex:
        """extrude - invalid operation for Vertex"""
        raise NotImplementedError("Vertices can't be created by extrusion")

    def _intersect(
        self,
        other: Shape | Vector | Location | Axis | Plane,
        tolerance: float = 1e-6,
        include_touched: bool = False,
    ) -> ShapeList | None:
        """Single-object intersection for Vertex.

        For a vertex (0D), intersection means the vertex lies on/in the other shape.

        Args:
            other: Shape or geometry object to intersect with
            tolerance: tolerance for intersection detection
            include_touched: if True, include boundary contacts
                (only relevant when Solids are involved)
        """
        # Convert geometry objects to Vertex
        if isinstance(other, Vector):
            other = Vertex(other)
        elif isinstance(other, Location):
            other = Vertex(other.position)
        elif isinstance(other, Axis):
            # Check if vertex lies on the axis
            return ShapeList([self]) if other.intersect(self.center()) else None
        elif isinstance(other, Plane):
            # Check if vertex lies on the plane
            return (
                ShapeList([self]) if other.contains(self.center(), tolerance) else None
            )

        if isinstance(other, Vertex):
            # Vertex + Vertex: check distance
            return ShapeList([self]) if self.distance_to(other) <= tolerance else None

        # Delegate to higher-dimensional shape (including Compound)
        return other._intersect(self, tolerance, include_touched)

    # ---- Instance Methods ----

    def __add__(  # type: ignore
        self, other: Vertex | Vector | tuple[float, float, float]
    ) -> Vertex:
        """Add

        Add to a Vertex with a Vertex, Vector or Tuple

        Args:
            other: Value to add

        Raises:
            TypeError: other not in [Tuple,Vector,Vertex]

        Returns:
            Result

        Example:
            part.faces(">z").vertices("<y and <x").val() + (0, 0, 15)

            which creates a new Vertex 15 above one extracted from a part. One can add or
            subtract a `Vertex` , `Vector` or `tuple` of float values to a Vertex.
        """
        if isinstance(other, Vertex):
            new_vertex = Vertex(self.X + other.X, self.Y + other.Y, self.Z + other.Z)
        elif isinstance(other, (Vector, tuple)):
            new_other = Vector(other)
            new_vertex = Vertex(
                self.X + new_other.X, self.Y + new_other.Y, self.Z + new_other.Z
            )
        else:
            raise TypeError(
                "Vertex addition only supports Vertex,Vector or tuple(float,float,float) as input"
            )
        return new_vertex

    def __and__(self, *args, **kwargs):
        """intersect operator +"""
        raise NotImplementedError("Vertices can't be intersected")

    def __iter__(self):
        """Initialize to beginning"""
        return iter((self.X, self.Y, self.Z))

    def __repr__(self) -> str:
        """To String

        Convert Vertex to String for display

        Returns:
            Vertex as String
        """
        if self.is_empty:
            return "Vertex()"
        return f"Vertex({self.X}, {self.Y}, {self.Z})"

    def __sub__(self, other: Vertex | Vector | tuple) -> Vertex:  # type: ignore
        """Subtract

        Subtract a Vertex with a Vertex, Vector or Tuple from self

        Args:
            other: Value to add

        Raises:
            TypeError: other not in [Tuple,Vector,Vertex]

        Returns:
            Result

        Example:
            part.faces(">z").vertices("<y and <x").val() - Vector(10, 0, 0)
        """
        if isinstance(other, Vertex):
            new_vertex = Vertex(self.X - other.X, self.Y - other.Y, self.Z - other.Z)
        elif isinstance(other, (Vector, tuple)):
            new_other = Vector(other)
            new_vertex = Vertex(
                self.X - new_other.X, self.Y - new_other.Y, self.Z - new_other.Z
            )
        else:
            raise TypeError(
                "Vertex subtraction only supports Vertex,Vector or tuple(float,float,float)"
            )
        return new_vertex

    def center(self) -> Vector:
        """The center of a vertex is itself!"""
        self._needs_geometry("center")
        return Vector(self)

    def split(
        self,
        tool: Plane | Face | Shell | Iterable[Plane | Face | Shell],
        keep: Keep = Keep.TOP,
    ):
        """split - not implemented"""
        raise NotImplementedError("Vertices cannot be split.")

    def transform_shape(self, t_matrix: Matrix) -> Vertex:
        """Apply affine transform without changing type

        Transforms a copy of this Vertex by the provided 3D affine transformation matrix.
        Note that not all transformation are supported - primarily designed for translation
        and rotation.  See :transform_geometry: for more comprehensive transformations.

        Args:
            t_matrix (Matrix): affine transformation matrix

        Returns:
            Vertex: copy of transformed shape with all objects keeping their type
        """
        return Vertex(*t_matrix.multiply(Vector(self)))

    def vertex(self) -> Vertex:
        """Return the Vertex"""
        return self

    def vertices(self, select: Select = Select.ALL) -> ShapeList[Vertex]:
        """vertices - all the vertices in this Shape"""
        found = ShapeList() if self.is_empty else ShapeList((self,))
        return self._select(found, select)  # Vertex is an iterable


def topo_explore_common_vertex(edge1: Edge | Any, edge2: Edge | Any) -> Vertex:
    """Given two edges, find the common vertex; the empty Vertex if there is none"""
    value1 = edge1.wrapped if isinstance(edge1, Shape) else edge1
    value2 = edge2.wrapped if isinstance(edge2, Shape) else edge2
    for vertex1 in kernel.entities(value1, "Vertex"):
        for vertex2 in kernel.entities(value2, "Vertex"):
            if kernel.same(vertex1, vertex2):
                return Vertex(vertex1)  # Common vertex found
    return Vertex()  # No common vertex found


Shape.register_shape_constructor("Vertex", Vertex)
Shape.register_geometry_constructor(Vector, Vertex)
Shape.register_geometry_constructor(
    Location, lambda location: Vertex(location.position)
)
