"""
build123d topology

name: shape_core.py
by:   Gumyr
date: January 07, 2025

desc:

This module defines the foundational classes and methods for the build123d CAD library, enabling
detailed geometric operations and 3D modeling capabilities. It provides a hierarchy of classes
representing various geometric entities like vertices, edges, wires, faces, shells, solids, and
compounds. These classes are designed to work seamlessly with the OpenCascade Python bindings,
leveraging its robust CAD kernel.

Key Features:
- **Shape Base Class:** Implements core functionalities such as transformations (rotation,
  translation, scaling), geometric queries, and boolean operations (cut, fuse, intersect).
- **Custom Utilities:** Includes helper classes like `ShapeList` for advanced filtering, sorting,
  and grouping of shapes, and `GroupBy` for organizing shapes by specific criteria.
- **Type Safety:** Extensive use of Python typing features ensures clarity and correctness in type
  handling.
- **Advanced Geometry:** Supports operations like finding intersections, computing bounding boxes,
  projecting faces, and generating triangulated meshes.

The module is designed for extensibility, enabling developers to build complex 3D assemblies and
perform detailed CAD operations programmatically while maintaining a clean and structured API.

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
from enum import Enum
import itertools
import json
import warnings
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping
from functools import reduce
from math import inf
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Generic,
    Literal,
    NoReturn,
    Protocol,
    SupportsIndex,
    Union,
)
from typing import cast as tcast
from typing import overload

import numpy as np
from scipy.optimize import minimize_scalar
from anytree import NodeMixin, RenderTree
from IPython.lib.pretty import RepresentationPrinter, pretty
from typing_extensions import Self, TypeVar, deprecated

from bd_materials import FinishedMaterial, resolve as resolve_material

from build123d.build_constants import UNITS_PER_KILOGRAM, UNITS_PER_METER
from build123d import strict
from build123d.build_enums import (
    CenterOf,
    Convexity,
    GeomType,
    Keep,
    Select,
    SortBy,
    Unit,
)
from build123d.geometry import (
    DEG2RAD,
    TOLERANCE,
    Axis,
    BoundBox,
    Color,
    ColorLike,
    Location,
    Matrix,
    OrientedBoundBox,
    Plane,
    TopologyHooks,
    Vector,
    VectorLike,
    apply_location_like,
    logger,
    set_topology_hooks,
)
from build123d.pack_utils import _pack2d

from . import _kernel as kernel
from . import _sheets
from ._kernel import Body, Chain, Group, KernelGapError, Point, gap, sc
from .history import (
    ShapeHistory,
    merged_faces,
    recorded_boolean,
    recorded_operation,
    sewn_record,
    traced_rebuild,
)

if TYPE_CHECKING:  # pragma: no cover
    from build123d.build_part import BuildPart  # pylint: disable=R0801
    from build123d.build_sheet import BuildSheet

    from .composite import Compound  # pylint: disable=R0801
    from .one_d import Edge, Wire  # pylint: disable=R0801
    from .three_d import Solid  # pylint: disable=R0801
    from .two_d import Face, Shell  # pylint: disable=R0801
    from .zero_d import Vertex  # pylint: disable=R0801

Shapes = Literal["Vertex", "Edge", "Wire", "Face", "Shell", "Solid", "Compound"]
TrimmingTool = Union[Plane, "Shell", "Face"]
TOPODS = TypeVar("TOPODS", default=Any)
CompositeFactory = Callable[[Iterable["Shape"]], "Shape"]
ShapeConstructor = Callable[[Any], "Shape"]
GeometryConstructor = Callable[[Any], "Shape"]


class Shape(NodeMixin, Generic[TOPODS]):
    """Shape

    Base class for all CAD objects such as Edge, Face, Solid, etc.

    Args:
        obj (TopoDS_Shape, optional): OCCT object. Defaults to None.
        label (str, optional): Defaults to ''.
        color (ColorLike, optional): Defaults to None.
        parent (Compound, optional): assembly parent. Defaults to None.

    Attributes:
        wrapped (TopoDS_Shape): the OCP object
        label (str): user assigned label
        color (Color): object color
        joints (dict[str:Joint]): dictionary of joints bound to this object (Solid only)
        children (Shape): list of assembly children of this object (Compound only)
        topo_path (tuple[Shape, ...]): the shapes this one was extracted through,
            outermost first
        topo_parent (Shape): the outermost of those, where it came from
        topo_owner (Shape): the innermost of those, what it was taken out of

    """

    build123d_type: ClassVar[str] = "Shape"
    composite_factories: ClassVar[dict[int | None, CompositeFactory]] = {}
    shape_constructors: ClassVar[dict[str, ShapeConstructor]] = {}
    geometry_constructors: ClassVar[dict[type, GeometryConstructor]] = {}

    # The class names of the shape types, from the most to the least
    # composite: what Shape.cast builds for each kind of kernel value
    shape_LUT = {
        "Vertex": "Vertex",
        "Edge": "Edge",
        "Wire": "Wire",
        "Face": "Face",
        "Shell": "Shell",
        "Solid": "Solid",
        "Compound": "Compound",
    }

    inverse_shape_LUT = {v: k for k, v in shape_LUT.items()}

    _color: Color | None
    _material: FinishedMaterial | None

    class _DisplayNode(NodeMixin):
        """Used to create anytree structures from TopoDS_Shapes"""

        def __init__(
            self,
            label: str = "",
            address: int | None = None,
            position: Vector | Location | None = None,
            parent: Shape._DisplayNode | None = None,
        ):
            self.label = label
            self.address = address
            self.position = position
            self.parent = parent
            self.children: list[Shape] = []

    _ordered_shapes = [
        "Compound",
        "Solid",
        "Shell",
        "Face",
        "Wire",
        "Edge",
        "Vertex",
    ]
    # ---- Constructor ----

    def __init__(
        self,
        obj: Any = None,
        label: str = "",
        color: ColorLike | None = None,
        parent: Compound | None = None,
    ):
        # A shape made from nothing is the zero of its class. It holds the
        # empty compound, so wrapped is always a kernel value
        self._wrapped: TOPODS = tcast(
            TOPODS, _checked_value(obj) if obj is not None else kernel.empty()
        )
        self.for_construction = False
        self.label = label
        self.color = color
        self._material = None

        # parent must be set following children as post install accesses children
        self.parent = parent

        # Extracted objects like Vertices and Edges may need to know where they
        # came from, and through what
        self.topo_path: tuple[Shape, ...] = ()
        # What the operation that made this shape did to its inputs' sub-shapes,
        # when the kernel reports it. Not reported by this kernel yet: always
        # None, and Select.LAST/NEW raise KernelGapError
        self._history: Any = None
        self._history_at: Any = None

    # ---- Properties ----

    @property
    def topo_parent(self) -> Shape | None:
        """The shape this one was ultimately taken out of.

        The outermost step of ``topo_path``: selecting an edge from a face of a
        shell reports the shell, not the face. Use ``topo_owner`` for the face.
        """
        return self.topo_path[0] if self.topo_path else None

    @topo_parent.setter
    def topo_parent(self, value: Shape | None) -> None:
        """Record a single step of provenance, discarding any longer path."""
        self.topo_path = () if value is None else (value,)

    @property
    def topo_owner(self) -> Shape | None:
        """The shape this one was taken directly out of.

        The innermost step of ``topo_path``. An edge picked off a face knows
        that face, which is what says which side of the edge the face is on -
        something the edge alone cannot tell.
        """
        return self.topo_path[-1] if self.topo_path else None

    def _extracted_from(self, source: Shape) -> None:
        """Note that this shape was taken out of another, and how."""
        self.topo_path = source.topo_path + (source,)

    @property
    def wrapped(self):
        """The kernel value this shape holds (see ``topology._kernel``)"""
        return self._wrapped

    @wrapped.setter
    def wrapped(self, shape: TOPODS | None):
        # Setting None makes the shape empty, as it did before shapes always
        # held a kernel value
        self._wrapped = tcast(
            TOPODS, _checked_value(shape) if shape is not None else kernel.empty()
        )
        # a new value is where it is: no placement recorded for an old one
        self.__dict__.pop("_curve_placement", None)

    @property
    def is_empty(self) -> bool:
        """True for the zero of a shape class: a shape with nothing in it

        The zero is what an operation returns when it leaves nothing, as when a
        shape is cut away entirely. It is falsy, has no sub-shapes, and adding
        it to another shape leaves that shape unchanged.
        """
        return kernel.is_empty(self._wrapped)

    def __bool__(self):
        return not self.is_empty

    @classmethod
    def _zero_class(cls) -> type[Shape]:
        """The class whose zero stands for nothing of this class

        Objects such as Box are built from their dimensions, not from a shape,
        so nothing of a Box is a Part: the first shape class in the class's
        ancestry that can be made from nothing.
        """
        for base in cls.__mro__:
            if base.__name__ in Shape.inverse_shape_LUT or base.__name__ in (
                "Part",
                "Sketch",
                "Curve",
            ):
                return tcast(type[Shape], base)
        return Shape  # pragma: no cover - every class descends from one above

    @staticmethod
    def _zero_of(*shapes: Shape) -> Shape:
        """The zero of the class an operation on these shapes would return

        The composite classes outrank the single ones, as they do for the
        result of a boolean: nothing of a Part and a Solid is a Part.
        """
        classes = [shape._zero_class() for shape in shapes]
        return max(classes, key=lambda c: getattr(c, "order", 0.0))()

    def _needs_geometry(self, asked_for: str) -> None:
        """Raise the one error for asking an empty shape for something it has not got

        Amounts of an empty shape are zero, but a place or a direction - a
        centre, a normal, a tangent - has no answer.
        """
        if self.is_empty:
            raise ValueError(f"An empty {type(self).__name__} has no {asked_for}")

    @property
    @abstractmethod
    def _dim(self) -> int | None:
        """Dimension of the object"""

    @property
    def area(self) -> float:
        """area -the surface area of all faces in this Shape"""
        if self.is_empty:
            return 0.0
        return _area(self.wrapped)

    @property
    def color(self) -> None | Color:
        """Get the shape's color.  If it's None, get the color of the nearest
        ancestor, assign it to this Shape and return this value."""
        # Find the correct color for this node
        if self._color is None:
            # Find parent color
            current_node: Compound | Shape | None = self
            while current_node is not None:
                parent_color = current_node._color
                if parent_color is not None:
                    break
                current_node = current_node.parent
            node_color = parent_color
        else:
            node_color = self._color
        self._color = node_color  # Set the node's color for next time
        return node_color

    @color.setter
    def color(self, value: ColorLike | None) -> None:
        """Set the shape's color"""
        self._color = Color(value) if value is not None else None

    @property
    def material(self) -> None | FinishedMaterial:
        """Get the shape's material.  If it's None, get the material of the nearest
        ancestor, assign it to this Shape and return this value."""
        # Find the correct material for this node
        node_material = None
        if self._material is None:
            # Find parent material
            current_node: Compound | Shape | None = self
            while current_node is not None:
                if current_node._material is not None:
                    node_material = current_node._material
                    break
                current_node = current_node.parent
        else:
            node_material = self._material
        self._material = node_material  # Set the node's material for next time
        return node_material

    @material.setter
    def material(self, value: FinishedMaterial | str | None) -> None:
        """Set the shape's material"""
        if value is None:
            self._material = None
        elif isinstance(value, FinishedMaterial):
            self._material = value
        elif isinstance(value, str):
            self._material = resolve_material(value)
        else:
            raise TypeError(
                f"Non supported type {type(value).__name__}, "
                "need FinishedMaterial, str or None"
            )

        if self._material is not None and self._material.pbr is not None:
            color = self._material.pbr.interpolate_color()
            if color:
                self.color = color

    def _made_by(self, history: Any) -> Self:
        """Note the record of how this shape was made, for ``Select.LAST``/``NEW``."""
        self._history = history
        # the value the record speaks of: a relocated copy sharing the record
        # maps its sub-shapes back to this one's
        self._history_at = self.wrapped
        return self

    def _history_here(self) -> Any:
        """The record, brought to where the shape is now.

        A relocated shape shares the record of the shape it was placed from,
        which names the sub-shapes where that shape was. Selection maps its
        queries back there; an operation that extends the record needs a copy
        of the record chained forward to here instead.
        """
        if self._history is None or self.wrapped is None:
            return self._history
        recorded_at = self._history_at
        if recorded_at is None or recorded_at is self.wrapped:
            return self._history
        moved = ShapeHistory(
            before=self._history.before, brought=self._history.brought
        ).merge(self._history)
        for was, now in zip(_held_bodies(recorded_at), _held_bodies(self.wrapped)):
            moved.add_same(was, now)
        return moved

    def _recorded_keys(self, shapes: Iterable[Shape]) -> list[Any]:
        """The sub-shapes as the record names them: where they were when this
        shape's record was made, if it has been relocated since"""
        values = [s.wrapped for s in shapes]
        recorded_at = self._history_at
        if recorded_at is None or recorded_at is self.wrapped or not values:
            return values
        kind = kernel.kind_of(values[0])
        here = kernel.entities(self.wrapped, kind)
        there = kernel.entities(recorded_at, kind)
        if len(here) != len(there):
            return values
        back = {kernel.same_key(now): was for now, was in zip(here, there)}
        return [back.get(kernel.same_key(v), v) for v in values]

    @property
    def convexity(self) -> Convexity:
        """How the shape this was selected from sits around it.

        Defined for a ``Vertex``, ``Edge`` or ``Face`` relative to the shape
        it was taken out of - see :class:`~build_enums.Convexity`. Other
        shapes are the region itself rather than an element of one, so the
        question does not apply to them.

        Raises:
            ValueError: the shape has no convexity
        """
        raise ValueError(
            f"a {type(self).__name__} has no convexity - only a Vertex, Edge or "
            "Face selected from a larger shape does"
        )

    @property
    def geom_type(self) -> GeomType:
        """Gets the underlying geometry type.

        Returns:
            GeomType: The geometry type of the shape

        """
        if self.is_empty:
            raise ValueError("Cannot determine geometry type of an empty shape")

        shape = kernel.kind_of(self.wrapped)
        if shape == "Edge":
            return GeomType[kernel.CURVE_TYPES[kernel.curve_type(self.wrapped).kind]]
        if shape == "Face":
            return GeomType[
                kernel.SURFACE_TYPES[kernel.surface_type(self.wrapped).kind]
            ]
        return GeomType.OTHER

    @property
    def is_manifold(self) -> bool:
        """is_manifold

        Check if each edge in the given Shape has exactly two faces associated with it
        (skipping degenerate edges) and those faces are consistently oriented. If so,
        the shape is manifold.

        This tests how the faces are connected. It does not detect faces that
        overlap or cross each other in space; use is_valid for that.

        Returns:
            bool: is the shape manifold or water tight
        """
        # Extract one or more (if a Compound) shape from self
        if self.is_empty:
            return False
        for value in kernel.top_level(self.wrapped):
            if not _is_manifold(value):
                return False
        return True

    @property
    @deprecated("is_null is deprecated; use is_empty instead.")
    def is_null(self) -> bool:
        """A shape always references a kernel object, so this is True only for
        an empty shape.

        .. deprecated::
            Use :attr:`is_empty` instead.
        """
        return self.is_empty

    @property
    def is_valid(self) -> bool:
        """Returns True if no defect is detected on the shape S or any of its
        subshapes. See the OCCT docs on BRepCheck_Analyzer::IsValid for a full
        description of what is checked.
        """
        if self.is_empty:
            return True
        return all(_is_valid(value) for value in kernel.top_level(self.wrapped))

    @property
    def global_location(self) -> Location:
        """
        The location of this Shape relative to the global coordinate system.

        This property computes the composite transformation by traversing the
        hierarchy from the root of the assembly to this node, combining the
        location of each ancestor. It reflects the absolute position and
        orientation of the shape in world space, even when the shape is deeply
        nested within an assembly.

        Note:
            This is only meaningful when the Shape is part of an assembly tree
            where parent-child relationships define relative placements.
        """
        return reduce(lambda loc, n: loc * n.location, self.path, Location())

    @property
    def location(self) -> Location:
        """Get this Shape's Location"""
        self._needs_geometry("location")
        if _is_free_curve(self.wrapped):
            placement = self.__dict__.get("_curve_placement")
            return Location() if placement is None else Location._from_matrix(placement)
        return _location_of(self.wrapped)

    @location.setter
    def location(self, value: Location):
        """Set Shape's Location to value"""
        if not self.is_empty:
            self._place_in_place(_matrix_of(value), relative=False)

    def _placed_value(self, matrix: kernel.Matrix4, relative: bool) -> tuple[Any, Any]:
        """The kernel value of self moved by ``matrix`` (``relative``) or put
        at it, with the placement to record for it

        A free curve or wire has no placement in the kernel: moving it moves
        its geometry. Upstream, an edge or wire keeps the location it was
        moved to, and ``offset_2d`` takes the plane it was drawn on from it,
        so the shape records that placement itself (``_curve_placement``),
        and putting it somewhere else moves it from there. The placement is
        None for any other value, whose location is the kernel's.
        """
        value = self.wrapped
        if _is_free_curve(value):
            current = self.__dict__.get("_curve_placement")
        else:
            current = kernel.placement_of(value)
        if relative:
            placed = kernel.moved(value, matrix)
            placement = kernel.compose(current, matrix)
        elif _is_free_curve(value):
            placed = kernel.moved(value, kernel.compose(kernel.inverse(current), matrix))
            placement = matrix
        else:
            placed = kernel.located(value, matrix)
            placement = matrix
        return placed, (placement if _is_free_curve(placed) else None)

    def _place_in_place(self, matrix: kernel.Matrix4, relative: bool) -> None:
        """Move self by ``matrix`` (``relative``) or put it there"""
        placed, placement = self._placed_value(matrix, relative)
        self._wrapped = tcast(TOPODS, placed)
        self.__dict__["_curve_placement"] = placement

    def _placed_copy(self, matrix: kernel.Matrix4, relative: bool) -> Self:
        """A copy of self moved by ``matrix`` (``relative``) or put there"""
        placed, placement = self._placed_value(matrix, relative)
        result = self._placed(tcast(TOPODS, placed))
        result.__dict__["_curve_placement"] = placement
        return result

    @property
    def matrix_of_inertia(self) -> list[list[float]]:
        """
        Compute the inertia matrix (moment of inertia tensor) of the shape.

        The inertia matrix represents how the mass of the shape is distributed
        with respect to its reference frame. It is a 3×3 symmetric tensor that
        describes the resistance of the shape to rotational motion around
        different axes.

        Returns:
            list[list[float]]: A 3×3 nested list representing the inertia matrix.
            The elements of the matrix are given as:

            | Ixx  Ixy  Ixz |
            | Ixy  Iyy  Iyz |
            | Ixz  Iyz  Izz |

            where:
            - Ixx, Iyy, Izz are the moments of inertia about the X, Y, and Z axes.
            - Ixy, Ixz, Iyz are the products of inertia.

        Example:
            >>> obj = MyShape()
            >>> obj.matrix_of_inertia
            [[1000.0, 50.0, 0.0],
            [50.0, 1200.0, 0.0],
            [0.0, 0.0, 300.0]]

        Notes:
            - The inertia matrix is computed relative to the shape's center of mass.
            - It is commonly used in structural analysis, mechanical simulations,
              and physics-based motion calculations.
        """
        if self.is_empty:
            return [[0.0, 0.0, 0.0] for _ in range(3)]
        tensor = _mass_properties(self.wrapped)["tensor"]
        if tensor is None:
            raise gap("inertia", "the inertia of a face or an edge")
        return [list(row) for row in tensor]

    @property
    def orientation(self) -> Vector:
        """Get the orientation component of this Shape's Location"""
        self._needs_geometry("orientation")
        return self.location.orientation

    @orientation.setter
    def orientation(self, rotations: VectorLike):
        """Set the orientation component of this Shape's Location to rotations"""
        loc = self.location
        if loc is not None:
            loc.orientation = Vector(rotations)
            self.location = loc

    @property
    def position(self) -> Vector:
        """Get the position component of this Shape's Location"""
        self._needs_geometry("position")
        return self.location.position

    @position.setter
    def position(self, value: VectorLike):
        """Set the position component of this Shape's Location to value"""
        loc = self.location
        if loc is not None:
            loc.position = Vector(value)
            self.location = loc

    @property
    def principal_properties(self) -> list[tuple[Vector, float]]:
        """
        Compute the principal moments of inertia and their corresponding axes.

        Returns:
            list[tuple[Vector, float]]: A list of tuples, where each tuple contains:
            - A `Vector` representing the axis of inertia.
            - A `float` representing the moment of inertia for that axis.

        Example:
            >>> obj = MyShape()
            >>> obj.principal_properties
            [(Vector(1, 0, 0), 1200.0),
            (Vector(0, 1, 0), 1000.0),
            (Vector(0, 0, 1), 300.0)]
        """
        self._needs_geometry("principal axes")
        tensor = np.array(self.matrix_of_inertia)
        moments, axes = np.linalg.eigh(tensor)
        # list the axes in the order of the coordinate axes each lies closest
        # to, so a shape aligned with X, Y and Z reports its moments in that order
        order: list[int] = []
        for coordinate in range(3):
            remaining = [i for i in range(3) if i not in order]
            order.append(max(remaining, key=lambda i: abs(axes[coordinate, i])))
        return [(Vector(*axes[:, i]), float(moments[i])) for i in order]

    @property
    def shape_type(self) -> Shapes:
        """Return the shape type string for this class"""
        if self.is_empty:
            # An empty shape holds no kernel object of its own type to ask
            for base in type(self).__mro__:
                if base.__name__ in Shape.inverse_shape_LUT:
                    return tcast(Shapes, base.__name__)
        return tcast(Shapes, kernel.kind_of(self.wrapped))

    @property
    def static_moments(self) -> tuple[float, float, float]:
        """
        Compute the static moments (first moments of mass) of the shape.

        The static moments represent the weighted sum of the coordinates
        with respect to the mass distribution, providing insight into the
        center of mass and mass distribution of the shape.

        Returns:
            tuple[float, float, float]: The static moments (Mx, My, Mz),
            where:
            - Mx is the first moment of mass about the YZ plane.
            - My is the first moment of mass about the XZ plane.
            - Mz is the first moment of mass about the XY plane.

        Example:
            >>> obj = MyShape()
            >>> obj.static_moments
            (150.0, 200.0, 50.0)

        """
        if self.is_empty:
            return (0.0, 0.0, 0.0)
        properties = _mass_properties(self.wrapped)
        mass = properties["volume"]
        return tuple(mass * c for c in properties["center"])

    # ---- Class Methods ----

    @classmethod
    def register_shape_constructor(
        cls, shape_type: str, constructor: ShapeConstructor
    ) -> None:
        """Register a wrapper class for a shape type ("Edge", "Solid", ...)
        without importing it here.

        Each topology module registers the classes it defines as it is imported,
        so that :meth:`cast` can build any shape without shape_core needing to
        import classes that in turn import it.
        """
        cls.shape_constructors[shape_type] = constructor

    @classmethod
    def register_geometry_constructor(
        cls, geometry_type: type, constructor: GeometryConstructor
    ) -> None:
        """Register how a geometry class becomes a Shape, without importing it.

        Registered by whichever topology module defines the target class, since
        the lower modules cannot import the higher ones.
        """
        cls.geometry_constructors[geometry_type] = constructor

    @classmethod
    def as_shape(cls, obj: Shape | Vector | Location | Axis | Plane) -> Shape:
        """Return the Shape equivalent of a geometry object.

        Vector and Location become a Vertex, Axis an Edge and Plane a Face.
        A Shape is returned unchanged. Subclasses are honoured, so Pos and
        Rotation convert like the Location they derive from.

        The return type is what makes this usable in place of an isinstance
        chain: the chain narrowed the operand to a Shape for type checkers, and
        this has to do the same.
        """
        for geometry_type in type(obj).__mro__:
            constructor = cls.geometry_constructors.get(geometry_type)
            if constructor is not None:
                return constructor(obj)
        return tcast("Shape", obj)

    @classmethod
    def cast(cls, obj: Any) -> Shape:
        """Returns the right type of wrapper, given a kernel value

        The empty compound has no type of its own, so a class asked to cast
        one returns the zero of that class.
        """
        if cls is not Shape and kernel.is_empty(obj):
            return cls._zero_class()()
        try:
            constructor = cls.shape_constructors[kernel.kind_of(obj)]
        except KeyError as exc:
            raise ValueError(f"Unable to cast {type(obj).__name__}") from exc
        return constructor(obj)

    @classmethod
    @abstractmethod
    def extrude(
        cls, obj: Shape, direction: VectorLike
    ) -> Edge | Face | Shell | Solid | Compound:
        """extrude

        Extrude a Shape in the provided direction.
        * Vertices generate Edges
        * Edges generate Faces
        * Wires generate Shells
        * Faces generate Solids
        * Shells generate Compounds

        Args:
            direction (VectorLike): direction and magnitude of extrusion

        Raises:
            ValueError: Unsupported class
            RuntimeError: Generated invalid result

        Returns:
            Edge | Face | Shell | Solid | Compound: extruded shape
        """

    # ---- Static Methods ----

    @staticmethod
    def _build_tree(
        shape: Any,
        tree: list[_DisplayNode],
        parent: _DisplayNode | None = None,
        limit: str = "Vertex",
        show_center: bool = True,
    ) -> list[_DisplayNode]:
        """Create an anytree copy of the structure of a kernel value"""

        obj_type = kernel.kind_of(shape)
        loc: Vector | Location
        if show_center:
            loc = Shape.cast(shape).bounding_box().center()
        else:
            loc = _location_of(shape)
        tree.append(Shape._DisplayNode(obj_type, id(shape), loc, parent))
        parent_node = tree[-1]
        for child in _children_of(shape):
            if Shape._ordered_shapes.index(
                kernel.kind_of(child)
            ) <= Shape._ordered_shapes.index(limit):
                Shape._build_tree(child, tree, parent_node, limit)
        return tree

    @staticmethod
    def _show_tree(root_node, show_center: bool) -> str:
        """Display an assembly or TopoDS_Shape anytree structure"""

        # Calculate the size of the tree labels
        size_tuples = [(node.height, len(node.label)) for node in root_node.descendants]
        size_tuples.append((root_node.height, len(root_node.label)))
        # pylint: disable=cell-var-from-loop
        size_tuples_per_level = [
            list(filter(lambda ll: ll[0] == l, size_tuples))
            for l in range(root_node.height + 1)
        ]
        max_sizes_per_level = [
            max(4, max(l[1] for l in level)) for level in size_tuples_per_level
        ]
        level_sizes_per_level = [
            l + i * 4 for i, l in enumerate(reversed(max_sizes_per_level))
        ]
        tree_label_width = max(level_sizes_per_level) + 1

        # Build the tree line by line
        result = ""
        for pre, _fill, node in RenderTree(root_node):
            treestr = f"{pre}{node.label}".ljust(tree_label_width)
            if hasattr(root_node, "address"):
                address = node.address
                name = ""
                loc = (
                    f"Center{node.position:.6g}"
                    if show_center
                    else f"Position{node.position:.6g}"
                )
            else:
                address = id(node)
                name = node.__class__.__name__.ljust(9)
                loc = (
                    f"Center{node.center():.6g}" if show_center else repr(node.location)
                )
            result += f"{treestr}{name}at {address:#x}, {loc}\n"
        return result

    @staticmethod
    def combined_center(
        objects: Iterable[Shape], center_of: CenterOf = CenterOf.MASS
    ) -> Vector:
        """combined center

        Calculates the center of a multiple objects.

        Args:
            objects (Iterable[Shape]): list of objects
            center_of (CenterOf, optional): centering option. Defaults to CenterOf.MASS.

        Raises:
            ValueError: CenterOf.GEOMETRY not implemented

        Returns:
            Vector: center of multiple objects
        """
        objects = list(objects)
        if center_of == CenterOf.MASS:
            total_mass = sum(o.compute_volume() for o in objects)
            weighted_centers = [
                o.center(CenterOf.MASS).multiply(o.compute_volume()) for o in objects
            ]

            sum_wc = weighted_centers[0]
            for weighted_center in weighted_centers[1:]:
                sum_wc = sum_wc.add(weighted_center)
            middle = Vector(sum_wc.multiply(1.0 / total_mass))
        elif center_of == CenterOf.BOUNDING_BOX:
            total_mass = len(list(objects))

            weighted_centers = []
            for obj in objects:
                weighted_centers.append(obj.bounding_box().center())

            sum_wc = weighted_centers[0]
            for weighted_center in weighted_centers[1:]:
                sum_wc = sum_wc.add(weighted_center)

            middle = Vector(sum_wc.multiply(1.0 / total_mass))
        else:
            raise ValueError("CenterOf.GEOMETRY not implemented")

        return middle

    @overload
    @staticmethod
    def get_shape_list(
        shape: Shape, entity_type: Literal["Vertex"]
    ) -> ShapeList[Vertex]: ...

    @overload
    @staticmethod
    def get_shape_list(
        shape: Shape, entity_type: Literal["Edge"]
    ) -> ShapeList[Edge]: ...

    @overload
    @staticmethod
    def get_shape_list(
        shape: Shape, entity_type: Literal["Wire"]
    ) -> ShapeList[Wire]: ...

    @overload
    @staticmethod
    def get_shape_list(
        shape: Shape, entity_type: Literal["Face"]
    ) -> ShapeList[Face]: ...

    @overload
    @staticmethod
    def get_shape_list(
        shape: Shape, entity_type: Literal["Shell"]
    ) -> ShapeList[Shell]: ...

    @overload
    @staticmethod
    def get_shape_list(
        shape: Shape, entity_type: Literal["Solid"]
    ) -> ShapeList[Solid]: ...

    @overload
    @staticmethod
    def get_shape_list(
        shape: Shape, entity_type: Literal["Compound"]
    ) -> ShapeList[Compound]: ...

    @staticmethod
    def get_shape_list(
        shape: Shape,
        entity_type: Literal[
            "Vertex", "Edge", "Wire", "Face", "Shell", "Solid", "Compound"
        ],
    ) -> ShapeList:
        """Helper to extract entities of a specific type from a shape."""
        if not shape:
            return ShapeList()
        shape_list = ShapeList(
            [shape.__class__.cast(i) for i in shape.entities(entity_type)]
        )
        for item in shape_list:
            item._extracted_from(shape)  # pylint: disable=protected-access
        return shape_list

    @overload
    @staticmethod
    def get_single_shape(shape: Shape, entity_type: Literal["Vertex"]) -> Vertex: ...

    @overload
    @staticmethod
    def get_single_shape(shape: Shape, entity_type: Literal["Edge"]) -> Edge: ...

    @overload
    @staticmethod
    def get_single_shape(shape: Shape, entity_type: Literal["Wire"]) -> Wire: ...

    @overload
    @staticmethod
    def get_single_shape(shape: Shape, entity_type: Literal["Face"]) -> Face: ...

    @overload
    @staticmethod
    def get_single_shape(shape: Shape, entity_type: Literal["Shell"]) -> Shell: ...

    @overload
    @staticmethod
    def get_single_shape(shape: Shape, entity_type: Literal["Solid"]) -> Solid: ...

    @overload
    @staticmethod
    def get_single_shape(
        shape: Shape, entity_type: Literal["Compound"]
    ) -> Compound: ...

    @staticmethod
    def get_single_shape(
        shape: Shape,
        entity_type: Literal[
            "Vertex", "Edge", "Wire", "Face", "Shell", "Solid", "Compound"
        ],
    ) -> Shape:
        """Return the single entity of the requested type.

        Raises:
            ValueError: if the number of matching entities is not exactly one.
        """
        shape_list = Shape.get_shape_list(shape, entity_type)
        entity_count = len(shape_list)
        if entity_count != 1:
            raise ValueError(
                f"Expected exactly one {entity_type.lower()}, found {entity_count}"
            )
        return shape_list[0]

    # ---- Instance Methods ----

    @classmethod
    def register_composite_factory(
        cls, dimension: int | None, factory: CompositeFactory
    ) -> None:
        """Register a composite constructor without importing it here."""

        cls.composite_factories[dimension] = factory

    @classmethod
    def make_composite(
        cls, shapes: Iterable[Shape], dimension: int | None = None
    ) -> Shape:
        """Build the registered composite for a dimension."""

        shape_list = ShapeList(shapes)
        if dimension is None and shape_list:
            dimensions = {shape._dim for shape in shape_list}
            dimension = dimensions.pop() if len(dimensions) == 1 else None
        factory = cls.composite_factories.get(dimension) or cls.composite_factories.get(
            None
        )
        if factory is None:
            raise RuntimeError("Composite factory is not registered")
        composite = factory(shape_list)
        # pieces of one operation share its record; wrapping them keeps it
        records = {id(s._history): s._history for s in shape_list if s._history}
        if len(records) == 1:
            composite._made_by(next(iter(records.values())))
        return composite

    @staticmethod
    def _operands(other: None | Shape | Iterable[Shape]) -> list[Shape]:
        """Flatten a boolean operand into its top-level shapes.

        A single Shape, an iterable of them, or None all reduce to a list;
        None entries within an iterable are dropped.
        """
        if other is None:
            return []
        return [
            shape
            for o in ([other] if isinstance(other, Shape) else other)
            if o is not None
            for shape in o.get_top_level_shapes()
        ]

    @overload
    def __add__(self, other: None) -> Self: ...
    @overload
    def __add__(self, other: Shape | Iterable[Shape]) -> Self | Compound: ...
    def __add__(self, other):
        """fuse shape to self operator +"""
        summands = Shape._operands(other)
        # If there is nothing to add return the original object
        if not summands:
            return self

        # Check that all dimensions are the same; an empty shape with no
        # dimension of its own, Compound(), adds nothing to anything
        addend_dim = summands[0]._dim if self.is_empty else self._dim
        if addend_dim is None:
            raise ValueError("Dimensions of objects to add to are inconsistent")

        if not all(summand._dim == addend_dim for summand in summands):
            raise ValueError("Only shapes with the same dimension can be added")

        if self.is_empty:  # an empty object
            if len(summands) == 1:
                sum_shape = summands[0]
            else:
                sum_shape = summands[0].fuse(*summands[1:])
        else:
            sum_shape = self.fuse(*summands)

        return sum_shape

    def __and__(self, other: Shape | Iterable[Shape]) -> Self | Compound:
        """intersect shape with self operator &"""
        others = other if isinstance(other, (list, tuple)) else [other]
        # the shapes that decide the class of an empty result, as for a cut
        shapes = [o for o in others if isinstance(o, Shape) and o.is_empty]
        shapes += Shape._operands([o for o in others if isinstance(o, Shape)])

        # Nothing has nothing in common with anything
        if self.is_empty or any(o.is_empty for o in shapes):
            return Shape._zero_of(self, *shapes)
        found = self.intersect(*others)
        if not found:
            return Shape._zero_of(self, *shapes)
        new_shape = found[0] if len(found) == 1 else Shape.make_composite(found)

        if SkipClean.clean:
            new_shape = new_shape.clean()
        self.copy_attributes_to(new_shape, ["wrapped", "_NodeMixin__children"])

        return new_shape

    def __copy__(self) -> Self:
        """Return shallow copy or reference of self

        Create an copy of this Shape that shares the underlying TopoDS_TShape.

        Used when there is a need for many objects with the same CAD structure but at
        different Locations, etc. - for examples fasteners in a larger assembly. By
        sharing the TopoDS_TShape, the memory size of such assemblies can be greatly reduced.

        Changes to the CAD structure of the base object will be reflected in all instances.

        The copy keeps the original's location and attributes, stands outside
        any assembly, and copies an assembly's children the same way.
        """
        if self.is_empty:
            return self._placed(tcast(TOPODS, kernel.empty()))
        # kernel values never change, so the copy holds the same one
        return self._placed(tcast(TOPODS, self.wrapped))

    def __deepcopy__(self, memo) -> Self:
        """A deep copy: the geometry copied in the kernel, the attributes deep
        copied, and the joints bound to the copy and connected within it

        As with ``copy.copy``, the copy stands outside any assembly, and the
        copy of an assembly is an assembly whose compound is rebuilt from its
        copied children, so the two share geometry. The copy shares nothing
        with the original, and keeps what the original's children shared
        with each other: the halves of a split hold one cut face between
        them, and so do their copies, so the copy counts the same vertices,
        edges and faces as the original. The record of how the shape was
        made names the original's kernel sub-shapes and is left behind.
        """
        # Kernel values never change, so a deep copy only needs values that
        # are not the original's: the same geometry under a new identity. A
        # view of a body is taken out of it, as the copy shares nothing.

        def kernel_copy(node: Shape) -> Any:
            if node.children:  # rebuilt from the copied children
                return kernel.Group((), kernel.placement_of(node.wrapped))
            return _distinct_copy(node.wrapped)

        return self._copied(kernel_copy, memo, deep=True, keep_history=False)

    def _placed(self, wrapped: TOPODS) -> Self:
        """A copy of self around an already placed kernel shape

        The copy is the same class with the same attributes: label, colour,
        material, provenance and whatever a subclass adds, all by reference
        as a deep copy would carry them, and its own joints bound to it. It
        holds ``wrapped`` rather than a copy of the geometry, so a shape can be
        relocated without the kernel copying it, and it shares the record of
        how the shape was made, which selection maps to the new place.

        The copy stands outside any assembly: it has no parent, as a new shape
        made from a member of an assembly is not itself a member. Children are
        copied the same way and attached, so the copy of an assembly is an
        assembly whose children share the originals' geometry. A joint
        connected to another joint of the assembly is connected to that
        joint's copy.
        """
        return self._copied(lambda node: wrapped if node is self else node.wrapped)

    def _transformed(self, transform: Callable[[Any], Any]) -> Self:
        """A copy of self with its geometry transformed in the kernel

        The children of an assembly are placed relative to it, so each is
        transformed where the assembly puts it; the copy's children then carry
        their own positions and its compound, rebuilt from them, sits at the
        origin. The record of how the shape was made is left behind, as the
        transformed sub-shapes are new.
        """

        def kernel_copy(node: Shape) -> Any:
            if node.children:  # rebuilt from the transformed children
                return kernel.empty()
            # where the assembly, self, places the node
            within = None
            ancestor = node
            while ancestor is not self:
                ancestor = tcast(Shape, ancestor.parent)
                within = kernel.compose(within, kernel.placement_of(ancestor.wrapped))
            placed = (
                node.wrapped if within is None else kernel.moved(node.wrapped, within)
            )
            return transform(placed)

        return self._copied(kernel_copy, keep_history=False)

    def _copied(
        self,
        kernel_copy: Callable[[Shape], Any],
        copies: dict[int, Any] | None = None,
        *,
        deep: bool = False,
        keep_history: bool = True,
    ) -> Self:
        """A copy of self, its children and its joints around new kernel shapes

        The one copy routine behind relocation, transformation and deep
        copying. Every node of self is copied: the same class, the attributes
        shared or deep copied, the kernel shape given by ``kernel_copy``, the
        children copied the same way and attached. A node with children is a
        Compound whose kernel shape is rebuilt from its children as they are
        attached, so of what ``kernel_copy`` returns for it only the Location
        is used. The copy stands outside any assembly.

        Every node is in ``copies`` before any joint is copied, so a joint
        connected to another node's joint is connected to that node's copy.

        Args:
            kernel_copy (Callable[[Shape], Any]): the copy's kernel value for
                each node of self
            copies (dict[int, Any], optional): the copies made so far by id of
                the original, as ``copy.deepcopy`` keeps its memo; grown here
            deep (bool, optional): deep copy the attributes rather than share
                them. Defaults to False.
            keep_history (bool, optional): share the record of how the shape
                was made; dropped when the copy's sub-shapes are new ones the
                record does not describe. Defaults to True.
        """
        if copies is None:
            copies = {}
        result = self._copied_node(kernel_copy, copies, deep, keep_history)
        for original, placed in self._placed_pairs(result):
            if "joints" in original.__dict__:  # only the classes that can have joints
                placed.joints = copy.deepcopy(original.joints, copies)
                JointDict._adopt(placed)
        # A joint copies its connection by reference. One connected to a joint
        # of another copied node is connected to that joint's copy instead.
        for _, placed in self._placed_pairs(result):
            for joint in getattr(placed, "joints", {}).values():
                if joint.connected_to is not None:
                    joint.connected_to = copies.get(
                        id(joint.connected_to), joint.connected_to
                    )
        return result

    def _copied_node(
        self,
        kernel_copy: Callable[[Shape], Any],
        copies: dict[int, Any],
        deep: bool,
        keep_history: bool,
    ) -> Self:
        """The node of ``_copied`` for self and, below it, its children's"""
        # pylint reads result.children as an attribute of self set outside
        # __init__, which it is not
        # pylint: disable=attribute-defined-outside-init
        # pylint: disable=access-member-before-definition
        cls = self.__class__
        result = cls.__new__(cls)
        copies[id(self)] = result
        for key, value in self.__dict__.items():
            if key in ("_wrapped", "_NodeMixin__parent", "_NodeMixin__children"):
                continue
            if key == "joints":
                value = {}  # bound to the copy once every node exists
            elif key in ("_history", "_history_at"):
                value = value if keep_history else None
            elif deep and key != "topo_path":
                # provenance points at shapes outside the copy, so it is
                # carried by reference rather than duplicated with it
                value = copy.deepcopy(value, copies)
            result.__dict__[key] = value
        result._wrapped = tcast(TOPODS, kernel_copy(self))
        if self.children:
            result.children = [
                child._copied_node(kernel_copy, copies, deep, keep_history)
                for child in self.children
            ]
        return result

    def _placed_pairs(self, placed: Shape) -> Iterator[tuple[Shape, Shape]]:
        """Each node of self with its node in ``placed``, a copy of self"""
        yield self, placed
        for original, child in zip(self.children, placed.children):
            yield from original._placed_pairs(child)

    def __getstate__(self) -> dict[str, Any]:
        """The state to pickle: without the history record, the parent, and
        the compound an assembly rebuilds from its children"""
        # The record refers to the kernel shapes of the operation that made
        # self. Unpickling rebuilds self from new kernel shapes, so the record
        # would describe nothing in the restored shape and it is left behind.
        state = self.__dict__.copy()
        state["_history"] = None
        state["_history_at"] = None
        state["_wrapped"] = _picklable(self._wrapped)
        # A shape pickled on its own stands outside its assembly, as a copy
        # does; the children of a pickled assembly are reattached on loading
        state.pop("_NodeMixin__parent", None)
        if self.children:
            # the compound is rebuilt from the children on loading, so their
            # geometry is written once rather than again inside the compound
            state["_wrapped"] = kernel.Group((), kernel.placement_of(self.wrapped))
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore the pickled state, reattaching the children of an assembly"""
        self.__dict__.update(state)
        children = state.get("_NodeMixin__children")
        if children:
            for child in children:
                child.__dict__["_NodeMixin__parent"] = self
            self._rebuild_from_children()

    def _rebuild_from_children(self) -> None:
        """Rebuild the kernel shape from the children; only a Compound has any"""

    def __eq__(self, other) -> bool:
        """Check if two shapes are the same.

        This method checks if the current shape is the same as the other shape.
        Two shapes are considered the same if they share the same TShape with
        the same Locations. Orientations may differ.

        Args:
            other (Shape): The shape to compare with.

        Returns:
            bool: True if the shapes are the same, False otherwise.
        """
        if isinstance(other, Shape):
            if self.is_empty or other.is_empty:
                # Empty shapes of one class are all the same nothing
                return self.is_empty and other.is_empty and type(self) is type(other)
            return self.is_same(other)
        return NotImplemented

    def __hash__(self) -> int:
        """Return hash code"""
        if self.is_empty:
            return hash(type(self))
        return hash(kernel.identity_key(self.wrapped))

    @overload
    def __rmul__(self, other: Plane | Location) -> Self: ...
    @overload
    def __rmul__(self, other: Iterable[Plane | Location]) -> list[Self]: ...
    def __rmul__(self, other: Plane | Location | Iterable[Plane | Location]):
        """right multiply for positioning operator *"""
        return apply_location_like(self, other)

    @overload
    def __sub__(self, other: None) -> Self: ...
    @overload
    def __sub__(self, other: Shape | Iterable[Shape]) -> Self | Compound: ...
    def __sub__(self, other):
        """cut shape from self operator -"""

        subtrahends = Shape._operands(other)
        # If there is nothing to subtract return the original object
        if not subtrahends:
            return self
        if self.is_empty:  # nothing less anything is still nothing
            return Shape._zero_of(self, *subtrahends)

        # Check that all dimensions are the same
        minuend_dim = self._dim
        if minuend_dim is None or any(s._dim is None for s in subtrahends):
            raise ValueError("Dimensions of objects to subtract from are inconsistent")

        # Check that the operation is valid
        subtrahend_dims = [s._dim for s in subtrahends if s._dim is not None]
        if any(d < minuend_dim for d in subtrahend_dims):
            raise ValueError(
                f"Only shapes with equal or greater dimension can be subtracted: "
                f"not {type(self).__name__} ({minuend_dim}D) and "
                f"{type(other).__name__} ({min(subtrahend_dims)}D)"
            )

        # Do the actual cut operation
        difference = self.cut(*subtrahends)

        return difference

    def compute_volume(self) -> float:
        """Calculates the volume of an object.

        Returns:
            float: the volume of the shape

        """
        if not self or kernel.kind_of(self.wrapped) == "Vertex":
            return 0.0
        return _mass_properties(self.wrapped)["volume"]

    def compute_mass(
        self, mass_unit: Unit = Unit.G, length_unit: Unit = Unit.MM
    ) -> float:
        """Calculates the 'mass' of an object.

        Returns:
            float: the mass of the shape based on the material density

        """
        if not self:
            return 0.0

        # Use the `volume` property, not compute_volume(): it returns 0 for
        # Vertex/Edge/Wire/Face and, for a manifold Shell, the enclosed volume
        # (so a closed shell masses the same as the solid it bounds).
        volume = self.volume
        if volume == 0:
            return 0.0

        density_kg_m3 = None
        if isinstance(self.material, FinishedMaterial):
            density_kg_m3 = self.material.material.density  # kg/m^3

        if density_kg_m3 is None:
            raise ValueError("Shape's density is missing")

        if density_kg_m3 == 0:
            warnings.warn("Shape's density is 0")
            return 0.0

        # convert density (kg/m^3) into the active mass_unit / length_unit^3
        density = (
            density_kg_m3
            * UNITS_PER_KILOGRAM[mass_unit]
            / UNITS_PER_METER[length_unit] ** 3
        )

        return volume * density

    def bounding_box(
        self, tolerance: float | None = None, optimal: bool = True
    ) -> BoundBox:
        """Create a bounding box for this Shape.

        Args:
            tolerance (float, optional): Defaults to None.

        Returns:
            BoundBox: A box sized to contain this Shape
        """
        return BoundBox(self, tolerance=tolerance, optimal=optimal)

    # Actually creating the abstract method causes the subclass to pass center_of
    # even when not required - possibly this could be improved.
    # @abstractmethod
    # def center(self, center_of: CenterOf) -> Vector:
    #     """Compute the center with a specific type of calculation."""

    @strict.checked("clean")
    def clean(self) -> Self:
        """clean

        Remove internal edges

        Returns:
            Shape: Original object with extraneous internal edges removed
        """
        if self.is_empty:
            return self
        # The kernel's booleans and blends merge faces on one surface as they
        # go; what other builders leave (an extrusion of collinear edges) is
        # merged here
        records: list[ShapeHistory] = []
        value = _cleaned(self.wrapped, records)
        if value is self.wrapped:
            return self
        record = self._history_here()
        self.wrapped = value
        for unified in records:
            record = unified if record is None else record.merge(unified)
        self._made_by(record)
        return self

    def closest_points(self, other: Shape | VectorLike) -> tuple[Vector, Vector]:
        """Points on two shapes where the distance between them is minimal"""
        return self.distance_to_with_closest_points(other)[1:3]

    def compound(self) -> Compound:
        """Return the Compound"""
        return Shape.get_single_shape(self, "Compound")

    def compounds(self) -> ShapeList[Compound]:
        """compounds - all the compounds in this Shape"""
        return ShapeList()

    def copy_attributes_to(
        self, target: Shape, exceptions: Iterable[str] | None = None
    ):
        """Copy common object attributes to target

        Note that preset attributes of target will not be overridden.

        Args:
            target (Shape): object to gain attributes
            exceptions (Iterable[str], optional): attributes not to copy

        Raises:
            ValueError: invalid attribute
        """
        # Find common attributes and eliminate exceptions
        attrs1 = set(self.__dict__.keys())
        attrs2 = set(target.__dict__.keys())
        common_attrs = attrs1 & attrs2
        common_attrs.discard("_history")  # says how self was made, not target
        common_attrs.discard("_history_at")
        common_attrs.discard("_NodeMixin__parent")  # membership, not an attribute
        if exceptions is not None:
            common_attrs -= set(exceptions)

        for attr in common_attrs:
            # Copy the attribute only if the target's attribute not set
            if attr == "joints":
                if not getattr(target, attr):
                    # bound where they are in the world: target, a boolean result
                    # or a rewrapped shape, may sit in a different frame
                    target.joints = JointDict(target, copy.deepcopy(self.joints))
                else:
                    JointDict._adopt(target)
            elif not getattr(target, attr):
                setattr(target, attr, getattr(self, attr))

    def cut(self, *to_cut: Shape) -> Self | Compound:
        """Remove the positional arguments from this Shape.

        Args:
          *to_cut: Shape:

        Returns:
            Self | Compound: Resulting object may be of a different class than self
        """

        return self._bool_op((self,), to_cut, "cut")

    def distance(self, other: Shape) -> float:
        """Minimal distance between two shapes

        Args:
          other: Shape:

        Returns:

        """
        if self.is_empty or not other:
            raise ValueError("Cannot calculate distance to or from an empty shape")
        return _distance(self.wrapped, other.wrapped)[0]

    def distance_to(self, other: Shape | VectorLike) -> float:
        """Minimal distance between two shapes"""
        return self.distance_to_with_closest_points(other)[0]

    def distance_to_with_closest_points(
        self, other: Shape | VectorLike
    ) -> tuple[float, Vector, Vector]:
        """Minimal distance between two shapes and the points on each shape"""
        if self.is_empty or (isinstance(other, Shape) and not other):
            raise ValueError("Cannot calculate distance to or from an empty shape")

        if isinstance(other, Shape):
            other_value = other.wrapped
        else:
            other_value = Point(*Vector(other))
        distance, here, there = _distance(self.wrapped, other_value)
        return distance, Vector(*here), Vector(*there)

    def distances(self, *others: Shape) -> Iterator[float]:
        """Minimal distances to between self and other shapes

        Args:
          *others: Shape:

        Returns:

        """
        if self.is_empty:
            raise ValueError("Cannot calculate distance to or from an empty shape")

        for other_shape in others:
            if not other_shape:
                raise ValueError("Cannot calculate distance to or from an empty shape")
            yield _distance(self.wrapped, other_shape.wrapped)[0]

    def edge(self) -> Edge:
        """Return the Edge"""
        return Shape.get_single_shape(self, "Edge")

    def edges(self, select: Select = Select.ALL) -> ShapeList[Edge]:
        """edges - all the edges in this Shape - subclasses may override

        Args:
            select (Select, optional): all edges, or those the operation that
                made this shape brought in or created (``LAST``) or created
                outright (``NEW``). Defaults to Select.ALL.
        """
        # the kernel has no degenerate edges (a sphere's poles are vertices)
        return self._select(Shape.get_shape_list(self, "Edge"), select)

    def _select(self, shapes: ShapeList[T], select: Select) -> ShapeList[T]:
        """Narrow a list of this shape's sub-shapes by what the last operation did."""
        if select == Select.ALL:
            return shapes
        if select not in (Select.LAST, Select.NEW):
            raise ValueError(
                f"Invalid input, must be one of {[s.name for s in Select]}"
            )
        if self._history is None:
            raise ValueError(
                f"Select.{select.name} needs a record of how this shape was made, "
                "and this one has none - it is the result of no recorded operation"
            )
        record = self._history
        keys = self._recorded_keys(shapes)
        if select == Select.LAST:
            return ShapeList(s for s, key in zip(shapes, keys) if record.is_last(key))
        return ShapeList(s for s, key in zip(shapes, keys) if record.is_new(key))

    def entities(self, topo_type: Shapes) -> list[Any]:
        """Return all of the kernel sub-shapes of the given type"""
        if self.is_empty:
            return []
        return kernel.entities(self.wrapped, topo_type)

    def face(self) -> Face:
        """Return the Face"""
        return Shape.get_single_shape(self, "Face")

    def faces(self, select: Select = Select.ALL) -> ShapeList[Face]:
        """faces - all the faces in this Shape, or those selected by ``select``"""
        return self._select(Shape.get_shape_list(self, "Face"), select)

    def faces_intersected_by_axis(
        self,
        axis: Axis,
        tol: float = 1e-4,
    ) -> ShapeList[Face]:
        """Line Intersection

        Computes the intersections between the provided axis and the faces of this Shape

        Args:
            axis (Axis): Axis on which the intersection line rests
            tol (float, optional): Intersection tolerance. Defaults to 1e-4.

        Returns:
            list[Face]: A list of intersected faces sorted by distance from axis.position
        """
        if self.is_empty:
            return ShapeList()
        raise gap("ray-intersection", "the faces an axis passes through")

    def fix(self) -> Self:
        """fix - try to fix shape if not valid"""
        if self.is_empty:
            return self
        if not self.is_valid:
            raise gap("heal", "fixing an invalid shape")
        return self

    def fuse(
        self, *to_fuse: Shape, glue: bool = False, tol: float | None = None
    ) -> Self | Compound:
        """fuse

        Fuse a sequence of shapes into a single shape.

        Args:
            to_fuse (sequence Shape): shapes to fuse
            glue (bool, optional): performance improvement for some shapes. Defaults to False.
            tol (float, optional): tolerance. Defaults to None.

        Returns:
            Self | Compound: Resulting object may be of a different class than self

        """

        # glue is a speed hint, which the kernel's union does not need; a
        # fuzzy tolerance has no counterpart in the kernel and is ignored
        del glue, tol
        return self._bool_op((self,), to_fuse, "fuse")

    # def _entities_from(
    #     self, child_type: Shapes, parent_type: Shapes
    # ) -> Dict[Shape, list[Shape]]:
    #     """This function is very slow on M1 macs and is currently unused"""
    #     if self.is_empty:
    #         return {}

    #     res = IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher()

    #     TopExp.MapShapesAndAncestors_s(
    #         self.wrapped,
    #         Shape.inverse_shape_LUT[child_type],
    #         Shape.inverse_shape_LUT[parent_type],
    #         res,
    #     )

    #     out: Dict[Shape, list[Shape]] = {}
    #     for i in range(1, res.Extent() + 1):
    #         out[self.__class__.cast(res.FindKey(i))] = [
    #             self.__class__.cast(el) for el in res.FindFromIndex(i)
    #         ]

    #     return out

    def get_top_level_shapes(self) -> ShapeList[Shape]:
        """
        Retrieve the first level of child shapes from the shape.

        This method collects all the non-compound shapes directly contained in the
        current shape. If the wrapped shape is a `TopoDS_Compound`, it traverses
        its immediate children and collects all shapes that are not further nested
        compounds. Nested compounds are traversed to gather their non-compound elements
        without returning the nested compound itself.

        Returns:
            ShapeList[Shape]: A list of all first-level non-compound child shapes.

        Example:
            If the current shape is a compound containing both simple shapes
            (e.g., edges, vertices) and other compounds, the method returns a list
            of only the simple shapes directly contained at the top level.
        """
        if self.is_empty:
            return ShapeList()
        return ShapeList(self.__class__.cast(s) for s in kernel.top_level(self.wrapped))

    def intersect(
        self,
        *to_intersect: Shape | Vector | Location | Axis | Plane,
        tolerance: float = 1e-6,
        include_touched: bool = False,
    ) -> ShapeList:
        """Find where bodies/interiors meet (overlap or crossing geometry).

        This is the main entry point for intersection operations. Handles
        geometry conversion and delegates to subclass _intersect() implementations.

        Semantics:
            - Multiple arguments use AND (chaining): c.intersect(s1, s2) = c ∩ s1 ∩ s2
            - Compound arguments use OR (distribution): c.intersect(Compound([s1, s2]))
              = (c ∩ s1) ∪ (c ∩ s2)

        Args:
            to_intersect: Shape(s) or geometry objects to intersect with
            tolerance: tolerance for intersection detection
            include_touched: if True, include boundary contacts without interior
                overlap (only relevant when Solids are involved)

        Returns:
            ShapeList of intersection results, empty if there is no intersection
        """

        if not to_intersect or self.is_empty:
            return ShapeList()
        if any(isinstance(obj, Shape) and obj.is_empty for obj in to_intersect):
            return ShapeList()

        # Validate input types
        for obj in to_intersect:
            if not isinstance(obj, (Shape, Vector, Location, Axis, Plane)):
                raise ValueError(f"Unsupported type for intersect: {type(obj)}")

        # Chained iteration for AND semantics: c.intersect(s1, s2) = c ∩ s1 ∩ s2
        # Geometry objects (Vector, Location, Axis, Plane) are converted in _intersect
        common_set = ShapeList([self])
        for other in to_intersect:
            next_set: ShapeList = ShapeList()
            for obj in common_set:
                result = obj._intersect(other, tolerance, include_touched)
                if result:
                    next_set.extend(result.expand())
            if not next_set:
                return ShapeList()  # AND semantics: if any step fails, nothing
            common_set = ShapeList(dict.fromkeys(next_set))  # deduplicate, keep order
        return common_set

    # pylint: disable=unused-argument
    def _intersect(
        self,
        other: Shape | Vector | Location | Axis | Plane,
        tolerance: float = 1e-6,
        include_touched: bool = False,
    ) -> ShapeList | None:
        """Single-object intersection implementation.

        Base implementation returns None. Subclasses (Vertex, Mixin1D, Mixin2D,
        Mixin3D, Compound) override this to provide actual intersection logic.

        Args:
            other: Shape or geometry object to intersect with
            tolerance: tolerance for intersection detection
            include_touched: if True, include boundary contacts

        Returns:
            ShapeList of intersection shapes, or None if no intersection
        """
        return None

    def touch(self, other: Shape, tolerance: float = 1e-6) -> ShapeList:
        """Find boundary contacts between this shape and another.

        Base implementation returns empty ShapeList. Subclasses (Mixin2D, Mixin3D,
        Compound) override this to provide actual touch detection.

        Args:
            other: Shape to find contacts with
            tolerance: tolerance for contact detection

        Returns:
            ShapeList of contact shapes (empty for base implementation)
        """
        return ShapeList()

    # pylint: enable=unused-argument

    def is_equal(self, other: Shape) -> bool:
        """Returns True if two shapes are equal, i.e. if they share the same
        TShape with the same Locations and Orientations. Also see
        :py:meth:`is_same`.

        Args:
          other: Shape:

        Returns:

        """
        if self.is_empty or not other:
            return False
        # a kernel value has no orientation flag of its own, so equal is same
        return kernel.same(self.wrapped, other.wrapped)

    def is_same(self, other: Shape) -> bool:
        """Returns True if other and this shape are same, i.e. if they share the
        same TShape with the same Locations. Orientations may differ. Also see
        :py:meth:`is_equal`

        Args:
          other: Shape:

        Returns:

        """
        if self.is_empty or not other:
            return False
        return kernel.same(self.wrapped, other.wrapped)

    def locate(self, loc: Location) -> Self:
        """Apply a location in absolute sense to self

        Args:
          loc: Location:

        Returns:

        """
        if not self.is_empty:  # nothing is nothing wherever it is put
            self._place_in_place(_matrix_of(loc), relative=False)
        return self

    def located(self, loc: Location) -> Self:
        """located

        Apply a location in absolute sense to a copy of self

        The copy shares the original's geometry, as ``moved`` does, so it keeps
        its place in the topology it was taken from.

        Args:
            loc (Location): new absolute location

        Returns:
            Shape: copy of Shape at location
        """
        if self.is_empty:  # nothing is nothing wherever it is put
            return self._placed(tcast(TOPODS, kernel.empty()))
        return self._placed_copy(_matrix_of(loc), relative=False)

    def mesh(self, tolerance: float, angular_tolerance: float = 0.1):
        """Generate triangulation if none exists.

        Args:
          tolerance: float:
          angular_tolerance: float:  (Default value = 0.1)

        Returns:

        """
        if self.is_empty:
            raise ValueError("Cannot mesh an empty shape")
        # meshes are made on demand by tessellate; nothing is stored on a shape
        del tolerance, angular_tolerance

    def mirror(self, mirror_plane: Plane | None = None) -> Self:
        """
        Applies a mirror transform to this Shape. Does not duplicate objects
        about the plane.

        Args:
          mirror_plane (Plane): The plane to mirror about. Defaults to Plane.XY
        Returns:
          The mirrored shape
        """
        if not mirror_plane:
            mirror_plane = Plane.XY

        if self.is_empty:
            return self
        normal = np.asarray(tuple(mirror_plane.z_dir.normalized()), dtype=float)
        origin = np.asarray(tuple(mirror_plane.origin), dtype=float)
        reflection = np.eye(4)
        reflection[:3, :3] -= 2.0 * np.outer(normal, normal)
        reflection[:3, 3] = 2.0 * np.dot(origin, normal) * normal
        return self._apply_transform(reflection.tolist())

    def move(self, loc: Location) -> Self:
        """Apply a location in relative sense (i.e. update current location) to self

        Args:
          loc: Location:

        Returns:

        """
        if not self.is_empty:  # nothing is nothing wherever it is put
            self._place_in_place(_matrix_of(loc), relative=True)
        return self

    def moved(self, loc: Location | Plane) -> Self:
        """moved

        Apply a location in relative sense (i.e. update current location) to a copy of self

        Args:
            loc (Location | Plane): new location relative to current location

        Returns:
            Shape: copy of Shape moved to relative location
        """
        if isinstance(loc, Plane):
            loc = loc.location
        if self.is_empty:  # nothing is nothing wherever it is put
            return self._placed(tcast(TOPODS, kernel.empty()))
        return self._placed_copy(_matrix_of(loc), relative=True)

    def oriented_bounding_box(self) -> OrientedBoundBox:
        """Create an oriented bounding box for this Shape.

        Returns:
            OrientedBoundBox: A box oriented and sized to contain this Shape
        """
        if self.is_empty:
            raise gap("oriented-bounding-box", "the oriented bounding box of nothing")
        return OrientedBoundBox(self)

    def project_faces(
        self,
        faces: list[Face] | Compound,
        path: Wire | Edge,
        start: float = 0,
    ) -> ShapeList[Face]:
        """Project a row of planar faces onto this shape along a path

        The faces, drawn on ``Plane.XY``, are laid out along ``path``, a curve
        on this shape, by their x positions: the leftmost point of the set
        lands ``start`` of the way along the path and each face's centre as far
        beyond that as it is to the right of the leftmost point. Each face is
        stood above the surface at its own point, x along the path's tangent and
        z along the surface normal there, and projected onto the shape along
        that normal with :meth:`~topology.Face.project_to_shape`; the nearest
        surface met is kept. A line of text follows the path this way.

        A closed path is followed round: a face that would land past its end
        lands that far on from its start, so a row of faces can begin anywhere
        on the path.

        This is the tool for a target with several faces: a face that straddles
        the boundary between two faces of the target, a glyph running round a
        filleted corner, comes back as a Shell with a piece on each. For a
        single surface :meth:`~topology.Face.wrap_faces` is the better choice:
        it writes the faces into the surface's parameter space, which keeps
        their lengths on a developable surface and handles seams, where a
        projection foreshortens on a slope.

        Where the path lies on the shape the surface normal is taken from the
        shape's faces there. Where it does not, the normal is found by a ray
        from the path toward the shape's centre, so the centre must then lie
        behind the surface along the path.

        Limits: a face placed at a sharp corner of the target projects poorly.

        .. image:: /reference/assets/api/projectText.png

        Args:
            faces (Union[list[Face], Compound]): planar faces on ``Plane.XY``
            path (Wire | Edge): a curve on this shape to lay the faces along
            start (float, optional): how far along the path, from 0 to 1, the
                leftmost point of the faces lands. Defaults to 0.

        Returns:
            ShapeList[Face]: the faces on the surface, a Shell where a face
            spans more than one face of the target
        """
        path_length = path.length
        # The derived classes of Shape implement center
        shape_center = self.center()  # pylint: disable=no-member

        if (
            not isinstance(faces, (list, tuple))
            and not faces.is_empty
            and isinstance(faces.wrapped, Group)
        ):
            faces = faces.faces()

        first_face_min_x = faces[0].bounding_box().min.X
        target_faces = self.faces()

        logger.debug("projecting %d face(s)", len(faces))

        # Position each face normal to the surface along the path and project to the surface
        projected_faces = []
        for face in faces:
            bbox = face.bounding_box()
            face_center_x = (bbox.min.X + bbox.max.X) / 2
            relative_position_on_wire = (
                start + (face_center_x - first_face_min_x) / path_length
            )
            if path.is_closed:
                # past the end of a closed path is on round from its start
                relative_position_on_wire %= 1.0
            path_position = path.position_at(relative_position_on_wire)
            path_tangent = path.tangent_at(relative_position_on_wire)
            # Where the path lies on the shape the surface there says which
            # way is out: the faces the point is on, two of them along an edge
            # they share. Off the shape, a ray toward its centre finds the
            # surface beneath the path
            surface_point = path_position
            surface_normal = sum(
                (
                    target_face.normal_at(path_position)
                    for target_face in target_faces
                    if target_face.distance_to(path_position) < TOLERANCE
                ),
                Vector(),
            )
            if surface_normal.length < TOLERANCE:
                projection_axis = Axis(path_position, shape_center - path_position)
                surface_point, surface_normal = self.find_intersection_points(
                    projection_axis
                )[0]
            surface_normal = surface_normal.normalized()
            # Stand the face clear of the surface before projecting it back. A
            # face that touches the target leaves it to rounding whether the
            # surface beneath it is in front of the face or behind, and so
            # whether that surface or one further on is the first one met.
            clearance = 0.5 * max(bbox.size.X, bbox.size.Y)
            surface_normal_plane = Plane(
                origin=surface_point + surface_normal * clearance,
                x_dir=path_tangent,
                z_dir=surface_normal,
            )
            projection_face: Face = surface_normal_plane.from_local_coords(
                face.moved(Location((-face_center_x, 0, 0)))
            )

            logger.debug("projecting face at %0.2f", relative_position_on_wire)
            projected_faces.append(
                projection_face.project_to_shape(self, surface_normal * -1)[0]
            )

        logger.debug("finished projecting '%d' faces", len(faces))

        return ShapeList(projected_faces)

    def radius_of_gyration(self, axis: Axis) -> float:
        """
        Compute the radius of gyration of the shape about a given axis.

        The radius of gyration represents the distance from the axis at which the entire
        mass of the shape could be concentrated without changing its moment of inertia.
        It provides insight into how mass is distributed relative to the axis and is
        useful in structural analysis, rotational dynamics, and mechanical simulations.

        Args:
            axis (Axis): The axis about which the radius of gyration is computed.
                        The axis should be defined in the same coordinate system
                        as the shape.

        Returns:
            float: The radius of gyration in the same units as the shape's dimensions.

        Example:
            >>> obj = MyShape()
            >>> axis = Axis((0, 0, 0), (0, 0, 1))
            >>> obj.radius_of_gyration(axis)
            5.47

        Notes:
            - The radius of gyration is computed based on the shape’s mass properties.
            - It is useful for evaluating structural stability and rotational behavior.
        """
        self._needs_geometry("radius of gyration")
        properties = _mass_properties(self.wrapped)
        mass = properties["volume"]
        direction = np.asarray(tuple(axis.direction.normalized()), dtype=float)
        center = np.asarray(properties["center"], dtype=float)
        offset = center - np.asarray(tuple(axis.position), dtype=float)
        offset -= np.dot(offset, direction) * direction
        moment = float(direction @ np.asarray(properties["tensor"]) @ direction)
        moment += mass * float(np.dot(offset, offset))
        return (moment / mass) ** 0.5

    def rotate(self, axis: Axis, angle: float, transform: bool = False) -> Self:
        """rotate a copy

        Rotates a shape around an axis.

        Args:
            axis (Axis): rotation Axis
            angle (float): angle to rotate, in degrees
            transform (bool): regenerate the shape instead of just changing its location.
                Defaults to False.

        Returns:
            a copy of the shape, rotated
        """
        if self.is_empty:  # For backwards compatibility
            return self

        rotation = Location._from_matrix(
            _rotation_matrix(axis.position, axis.direction, angle * DEG2RAD)
        )
        if transform:
            return self._apply_transform(_matrix_of(rotation))
        return self.moved(rotation)

    def scale(
        self,
        factor: float | tuple[float, float, float],
        about: VectorLike | None = None,
    ) -> Self:
        """Scale this shape about a point.

        Non-uniform scaling may change the underlying geometry type to splines.
        When ``about`` isn't provided, the shape is scaled about its location.

        Args:
            factor (float | tuple[float, float, float]): uniform scale factor or
                three scale factors for the X, Y and Z directions.
            about (VectorLike, optional): point to scale about. Defaults to the
                shape's location position.

        Returns:
            Shape: a copy of the scaled shape.
        """

        if self.is_empty:  # nothing, at any scale
            return self
        current_location = self.location
        about_point = current_location.position if about is None else Vector(about)

        if isinstance(factor, (int, float)):
            factor = float(factor)
            scaling = np.eye(4) * factor
            scaling[3, 3] = 1.0
            scaling[:3, 3] = np.asarray(tuple(about_point)) * (1.0 - factor)
            return self._apply_transform(scaling.tolist())
        if (
            isinstance(factor, tuple)
            and len(factor) == 3
            and all(isinstance(scale, (int, float)) for scale in factor)
        ):
            scale_vector = Vector(factor)
            scale_matrix = Matrix(
                [
                    [
                        scale_vector.X,
                        0.0,
                        0.0,
                        about_point.X * (1 - scale_vector.X),
                    ],
                    [
                        0.0,
                        scale_vector.Y,
                        0.0,
                        about_point.Y * (1 - scale_vector.Y),
                    ],
                    [
                        0.0,
                        0.0,
                        scale_vector.Z,
                        about_point.Z * (1 - scale_vector.Z),
                    ],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            )
            return self.transform_geometry(scale_matrix)
        raise ValueError("factor must be a float or a three tuple of float")

    def shell(self) -> Shell:
        """Return the Shell"""
        return Shape.get_single_shape(self, "Shell")

    def shells(self, select: Select = Select.ALL) -> ShapeList[Shell]:
        """shells - all the shells in this Shape, or those selected by ``select``"""
        return self._select(Shape.get_shape_list(self, "Shell"), select)

    def show_topology(
        self,
        limit_class: Literal[
            "Compound", "Edge", "Face", "Shell", "Solid", "Vertex", "Wire"
        ] = "Vertex",
        show_center: bool | None = None,
    ) -> str:
        """Display internal topology

        Display the internal structure of a Compound 'assembly' or Shape. Example:

        .. code::

            >>> c1.show_topology()

            c1 is the root         Compound at 0x7f4a4cafafa0, Location(...))
            ├──                    Solid    at 0x7f4a4cafafd0, Location(...))
            ├── c2 is 1st compound Compound at 0x7f4a4cafaee0, Location(...))
            │   ├──                Solid    at 0x7f4a4cafad00, Location(...))
            │   └──                Solid    at 0x7f4a11a52790, Location(...))
            └── c3 is 2nd          Compound at 0x7f4a4cafad60, Location(...))
                ├──                Solid    at 0x7f4a11a52700, Location(...))
                └──                Solid    at 0x7f4a11a58550, Location(...))

        Args:
            limit_class: type of displayed leaf node. Defaults to 'Vertex'.
            show_center (bool, optional): If None, shows the Location of Compound 'assemblies'
                and the bounding box center of Shapes. True or False forces the display.
                Defaults to None.

        Returns:
            str: tree representation of internal structure
        """
        if not self.is_empty and isinstance(self.wrapped, Group) and self.children:
            show_center = False if show_center is None else show_center
            result = Shape._show_tree(self, show_center)
        else:
            tree = Shape._build_tree(self.wrapped, tree=[], limit=limit_class)
            show_center = True if show_center is None else show_center
            result = Shape._show_tree(tree[0], show_center)
        return result

    def solid(self) -> Solid:
        """Return the Solid"""
        return Shape.get_single_shape(self, "Solid")

    def solids(self, select: Select = Select.ALL) -> ShapeList[Solid]:
        """solids - all the solids in this Shape, or those selected by ``select``"""
        return self._select(Shape.get_shape_list(self, "Solid"), select)

    @overload
    def split(
        self, tool: Plane | Face | Shell, keep: Literal[Keep.TOP, Keep.BOTTOM]
    ) -> Self | list[Self]:
        """split and keep inside or outside"""

    @overload
    def split(
        self,
        tool: Plane | Face | Shell | Iterable[Plane | Face | Shell],
        keep: Literal[Keep.ALL],
    ) -> list[Self]:
        """split and return the unordered pieces"""

    @overload
    def split(self, tool: Plane | Face | Shell, keep: Literal[Keep.BOTH]) -> tuple[
        Self | list[Self],
        Self | list[Self],
    ]:
        """split and keep inside and outside"""

    @overload
    def split(
        self, tool: Plane | Face | Shell, keep: Literal[Keep.INSIDE, Keep.OUTSIDE]
    ) -> NoReturn:
        """invalid split"""

    @overload
    def split(
        self,
        tool: Iterable[Plane | Face | Shell],
        keep: Literal[Keep.TOP, Keep.BOTTOM, Keep.BOTH, Keep.INSIDE, Keep.OUTSIDE],
    ) -> NoReturn:
        """several tools leave no side to keep"""

    @overload
    def split(self, tool: Plane | Face | Shell) -> Self | list[Self]:
        """split and keep inside (default)"""

    @strict.checked("split", empty_ok=True)
    def split(
        self,
        tool: Plane | Face | Shell | Iterable[Plane | Face | Shell],
        keep: Keep = Keep.TOP,
    ):
        """split

        Split this shape by the provided plane, face or shell, or by several of
        them at once.

        A single tool has two sides, so the pieces can be kept by side. Several
        tools are all applied in one operation and each is intersected with the
        others, so faces that cross one another seal a region between them even
        though no one of them divides the shape on its own (sewing the same faces
        into one shell does not do this, as a shell is never intersected with
        itself). The pieces then have no top or bottom, so several tools require
        ``keep=Keep.ALL``.

        Args:
            tool (Plane | Face | Shell | Iterable of): surface(s) to segment shape
            keep (Keep, optional): which object(s) to save. Defaults to Keep.TOP.

        Raises:
            ValueError: no tool, an empty tool, an invalid keep, or several tools
                with a keep other than Keep.ALL

        Returns:
            Self | list[Self],
            tuple[Self | list[Self]]: The result of the split operation.

            - **Keep.TOP**: Returns the top as a `Self` or `list[Self]`, or the
              empty shape if no top is found.
            - **Keep.BOTTOM**: Returns the bottom as a `Self` or `list[Self]`, or
              the empty shape if no bottom is found.
            - **Keep.BOTH**: Returns a tuple `(inside, outside)` where each element is
              either a `Self` or `list[Self]`, or the empty shape if no corresponding part is found.
            - **Keep.ALL**: Returns every piece as a `list[Self]`, in no particular order.
        """
        tools = [tool] if isinstance(tool, (Plane, Shape)) else list(tool)
        if not tools:
            raise ValueError("Can't split without a tool")
        if any(isinstance(t, Shape) and t.is_empty for t in tools):
            raise ValueError("Can't split with an empty tool")
        if self.is_empty:  # nothing to split; nothing on either side
            nothing = self._zero_class()()
            if keep == Keep.ALL:
                return ShapeList()
            return (nothing, nothing) if keep == Keep.BOTH else nothing

        if keep in [Keep.INSIDE, Keep.OUTSIDE]:
            raise ValueError(f"{keep} is invalid")
        if len(tools) > 1 and keep != Keep.ALL:
            raise ValueError(
                "Several tools leave the pieces with no top or bottom; use keep=Keep.ALL"
            )

        if len(tools) > 1:
            raise gap("split", "splitting by several tools")
        if not isinstance(tools[0], Plane):
            if self._dim != 3:
                raise gap("split", f"splitting a {type(self).__name__} by a surface")
            return self._split_by_sheet(tools[0], keep)
        if self._dim == 1:
            # edges and wires are cut where they cross the plane
            return self._split_by_plane(tools[0], keep)  # type: ignore[attr-defined]
        if self._dim not in (2, 3):
            raise gap("split", f"splitting a {type(self).__name__}")
        plane = tools[0]
        # half spaces big enough to hold the shape wherever the plane is
        bounds = self.bounding_box()
        size = 2.0 * (bounds.diagonal + (bounds.center() - plane.origin).length) + 1.0
        to_plane = plane.location
        values = kernel.bodies(self.wrapped, "split")
        top_tool = sc.make_box(
            size,
            size,
            size,
            placement=kernel.compose(
                _translation(-size / 2, -size / 2, 0.0), _matrix_of(to_plane)
            ),
        )
        bottom_tool = sc.make_box(
            size,
            size,
            size,
            placement=kernel.compose(
                _translation(-size / 2, -size / 2, -size), _matrix_of(to_plane)
            ),
        )

        # the record of what the split did to this shape's faces and edges
        steps: dict = {}

        def side(tool: Body, other: Body) -> list[Body]:
            found = []
            for value in values:
                try:
                    pieces, record = _kernel_call(
                        recorded_operation, "intersect", value, [tool], True
                    )
                except KernelGapError:
                    if self._dim != 2:
                        raise
                    # a sheet with edges lying in the plane meets the half
                    # space in those edges too, which the kernel can't give;
                    # removing the other half space leaves the same faces
                    pieces, record = _kernel_call(
                        recorded_operation, "subtract", value, [other], True
                    )
                except kernel.KernelError as err:
                    # the same error, for callers that catch it, in words
                    err.args = (_kernel_failure(err),)
                    raise
                found.extend(pieces)
                steps.update(record._flattened())
            return found

        tops = side(top_tool, bottom_tool) if keep != Keep.BOTTOM else []
        bottoms = side(bottom_tool, top_tool) if keep != Keep.TOP else []
        history = ShapeHistory([steps], before=[self.wrapped])
        split_side = getattr(self, "_split_side", None)
        if split_side is not None:  # a shell's pieces are sewn back into shells
            tops, bottoms = split_side(tops), split_side(bottoms)
            history = None
        elif self._dim == 2 and keep in (Keep.BOTH, Keep.ALL) and tops and bottoms:
            # the faces either side share the edges they were cut apart along
            joined = _faces_joined(tops + bottoms)
            if joined is not None:
                views, sewn = joined
                history.merge(sewn_record(tops + bottoms, sewn))
                tops, bottoms = views[: len(tops)], views[len(tops) :]
        if keep == Keep.ALL:
            return ShapeList(self._pieces(tops + bottoms, history))
        top = self._one_or_list(self._pieces(tops, history))
        bottom = self._one_or_list(self._pieces(bottoms, history))
        if keep == Keep.BOTH:
            return (top, bottom)
        if keep == Keep.TOP:
            return top
        if keep == Keep.BOTTOM:
            return bottom
        # Keep.ALL returned earlier and INSIDE/OUTSIDE were rejected above, so
        # this is unreachable until a Keep value is added
        raise ValueError(f"Unsupported Keep value {keep}")  # pragma: no cover

    def _split_by_sheet(self, tool: Shape, keep: Keep):
        """Split solids by a face or shell, the top being the side its (first)
        face's normal points to"""
        sheets = kernel.bodies(tool.wrapped, "split")
        if len(sheets) != 1:
            raise gap("split", "splitting by several separate faces")
        sheet = sheets[0]
        normal_face = sheet.faces()[0]
        steps: dict = {}
        tops: list[Body] = []
        bottoms: list[Body] = []
        for body in kernel.bodies(self.wrapped, "split"):
            sides = sc.split_by_sheet(body, sheet, 0, history=True)
            if sides is None:
                raise gap("split", "splitting by a surface that does not cut through")
            (behind, behind_record), (front, front_record) = sides
            whole = _mass_properties(body)
            if all(
                abs(_mass_properties(side)["volume"] - whole["volume"])
                <= 1e-9 * max(1.0, whole["volume"])
                for side in (behind, front)
            ):
                # missed: the whole body is on one side
                center = whole["center"]
                point, (u, v), _distance = normal_face.closest_point(center)
                ahead = np.dot(np.subtract(center, point), normal_face.normal_at(u, v))
                (tops if ahead > 0 else bottoms).append(body)
                continue
            for side, record, found in (
                (behind, behind_record, bottoms),
                (front, front_record, tops),
            ):
                lumps = kernel.lumps_with_indices(side)
                found.extend(lump for lump, _faces, _edges in lumps)
                steps.update(
                    ShapeHistory.from_kernel(
                        record, [body, sheet], side, lumps
                    )._flattened()
                )
        history = ShapeHistory([steps], before=[self.wrapped])
        if keep == Keep.ALL:
            return ShapeList(self._pieces(tops + bottoms, history))
        top = self._one_or_list(self._pieces(tops, history))
        bottom = self._one_or_list(self._pieces(bottoms, history))
        if keep == Keep.BOTH:
            return (top, bottom)
        return top if keep == Keep.TOP else bottom

    def _pieces(self, parts: Iterable[Any], history: Any) -> list[Shape]:
        """Kernel shapes an operation on this shape made, as shapes of this
        class that carry its attributes and the operation's history"""
        pieces = [self.__class__.cast(part)._made_by(history) for part in parts]
        for piece in pieces:
            self.copy_attributes_to(piece, ["wrapped", "_NodeMixin__children"])
        return pieces

    def _one_or_list(self, pieces: list[Shape]) -> Shape | list[Shape]:
        """A result of pieces: the empty shape of this class for none, the one
        piece, or a list of them"""
        if not pieces:
            return self._zero_class()()
        return pieces[0] if len(pieces) == 1 else pieces

    def tessellate(
        self, tolerance: float, angular_tolerance: float = 0.1
    ) -> tuple[list[Vector], list[tuple[int, int, int]]]:
        """General triangulated approximation

        Args:
            tolerance: the largest distance from a triangle to the surface it
                stands for, as a fraction of the size (largest extent) of each
                solid or face, as OpenCASCADE's relative deflection and the
                exporters take it
            angular_tolerance: the largest angle, in radians, between
                neighbouring triangles of a curved face. Defaults to 0.1.

        Returns:
            tuple[list[Vector], list[tuple[int, int, int]]]: the vertices and
            the triangles, as indices into the vertices
        """
        if self.is_empty:
            raise ValueError("Cannot tessellate an empty shape")
        # deferred: the mesh helpers import the topology package
        # pylint: disable=import-outside-toplevel
        from build123d._meshing import relative_tolerance

        vertices: list[Vector] = []
        triangles: list[tuple[int, int, int]] = []
        for value in kernel.bodies(self.wrapped, "tessellate"):
            mesh = _kernel_call(
                sc.tessellate,
                value,
                relative_tolerance(value, tolerance),
                angular_tolerance,
            )
            offset = len(vertices)
            vertices += [Vector(*p) for p in mesh.positions]
            triangles += [
                (a + offset, b + offset, c + offset) for a, b, c in mesh.triangles
            ]
        return vertices, triangles

    def tessellate_with_uvs(
        self,
        tolerance: float,
        angular_tolerance: float = 0.1,
        atlas_packing: bool = True,
        atlas_gutter: float = 0.0,
    ) -> tuple[
        list[Vector],
        list[tuple[int, int, int]],
        list[Vector],
        list[tuple[float, float]],
    ]:
        """Triangulated approximation with per-vertex normals and UV coordinates.

        Extracts UV coordinates from the kernel's surface parameterization for
        each face, normalizes them to [0, 1], and optionally packs all faces
        into a single UV atlas so textures can span the entire model.

        The UV mapping approach is ported from CascadeStudio's ShapeToMesh:
        arc-lengths of isoparametric curves are used to determine each face's
        physical aspect ratio, and a shelf-based bin packing algorithm arranges
        all faces into a single [0, 1] texture atlas.

        Args:
            tolerance: linear deflection for tessellation.
            angular_tolerance: angular deflection for tessellation. Default 0.1.
            atlas_packing: if True (default), pack per-face UVs into a single
                texture atlas.  If False, each face's UVs are independently
                normalized to [0, 1].
            atlas_gutter: fraction of the atlas (in normalized [0, 1] units) to
                reserve as an empty margin around every packed face. A non-zero
                value prevents neighbouring islands from bleeding into one
                another when the atlas is sampled with interpolation (useful for
                texture baking). Only used when ``atlas_packing`` is True.
                Defaults to 0.0.

        Returns:
            A 4-tuple of (vertices, triangles, normals, uvs) where:
            - vertices: list of Vector positions
            - triangles: list of (i0, i1, i2) index triples
            - normals: list of Vector per-vertex normals
            - uvs: list of (u, v) texture coordinates per vertex
        """
        if self.is_empty:
            raise ValueError("Cannot tessellate an empty shape")
        # deferred: the mesh helpers import the topology package
        # pylint: disable=import-outside-toplevel
        from build123d._meshing import mesh_bodies, relative_tolerance

        all_vertices: list[Vector] = []
        all_triangles: list[tuple[int, int, int]] = []
        all_normals: list[Vector] = []
        all_uvs: list[tuple[float, float]] = []

        # Per-face UV data for atlas packing
        face_uv_ranges: list[dict] = []
        offset = 0

        for body in kernel.bodies(self.wrapped, "tessellate"):
            mesh = mesh_bodies(
                [body],
                relative_tolerance(body, tolerance),
                angular_tolerance,
                uvs=True,
            )[0]
            faces = {face.index: face for face in body.faces()}
            for face_index, first, count in mesh.face_ranges():
                face = faces[face_index]
                is_reversed = not face.is_forward
                stop = first + count
                all_vertices.extend(Vector(*p) for p in mesh.positions[first:stop])
                assert mesh.normals is not None
                all_normals.extend(Vector(*n) for n in mesh.normals[first:stop])

                if mesh.uvs is not None:
                    uv_raw = mesh.uvs[first:stop]
                    uv_min = uv_raw.min(axis=0)
                    uv_max = uv_raw.max(axis=0)
                    uv_range = uv_max - uv_min
                    uv_range[uv_range < TOLERANCE] = 1.0

                    # Arc-lengths of the isoparametric curves through the
                    # middle of the face give its physical aspect ratio
                    arc_w, arc_h = _iso_lengths(face, uv_min, uv_max)
                    if arc_w < TOLERANCE:
                        arc_w = 1.0
                    if arc_h < TOLERANCE:
                        arc_h = 1.0

                    # Normalize UVs to [0, 1] per face
                    uv_norm = (uv_raw - uv_min) / uv_range
                    if is_reversed:
                        uv_norm[:, 0] = 1.0 - uv_norm[:, 0]
                    face_uv_ranges.append(
                        {"start": len(all_uvs), "count": count, "w": arc_w, "h": arc_h}
                    )
                    all_uvs.extend((float(u), float(v)) for u, v in uv_norm)
                else:
                    face_uv_ranges.append(
                        {"start": len(all_uvs), "count": count, "w": 1.0, "h": 1.0}
                    )
                    all_uvs.extend((0.0, 0.0) for _ in range(count))

                # Triangles, anticlockwise seen from outside
                in_face = mesh.triangles[mesh.triangle_faces == face_index]
                all_triangles.extend(
                    (int(a) - first + offset, int(b) - first + offset, int(c) - first + offset)
                    for a, b, c in in_face
                )
                offset += count

        # Atlas packing: scale per-face UVs to world-space proportions and pack
        # them into a single [0, 1] texture atlas.
        if atlas_packing and face_uv_ranges:
            # Each face occupies a rectangle sized by its physical arc-lengths so
            # islands keep their real-world aspect ratios in the atlas.
            positions = _pack2d(
                face_uv_ranges,
                width_fn=lambda r: tcast(dict, r)["w"],
                length_fn=lambda r: tcast(dict, r)["h"],
            )

            # Normalize the overall packed extent into [0, 1].
            pack_w = max(x + r["w"] for (x, _), r in zip(positions, face_uv_ranges))
            pack_h = max(y + r["h"] for (_, y), r in zip(positions, face_uv_ranges))
            scale = max(pack_w, pack_h)
            if scale < TOLERANCE:
                scale = 1.0
            inv_scale = 1.0 / scale

            for (px, py), info in zip(positions, face_uv_ranges):
                start = info["start"]
                count = info["count"]
                # Island origin and size in normalized atlas space, inset on
                # every side by the requested gutter (clamped so it never
                # exceeds half the island).
                bw = info["w"] * inv_scale
                bh = info["h"] * inv_scale
                gutter_u = min(atlas_gutter, bw * 0.5)
                gutter_v = min(atlas_gutter, bh * 0.5)
                bx = px * inv_scale + gutter_u
                by = py * inv_scale + gutter_v
                bw -= 2.0 * gutter_u
                bh -= 2.0 * gutter_v
                for j in range(start, start + count):
                    u, v = all_uvs[j]
                    all_uvs[j] = (u * bw + bx, v * bh + by)

        return all_vertices, all_triangles, all_normals, all_uvs

    def to_splines(
        self, degree: int = 3, tolerance: float = 1e-3, nurbs: bool = False
    ) -> Self:
        """to_splines

        A shape-processing utility that forces all geometry in a shape to be converted into
        BSplines. It's useful when working with tools or export formats that require uniform
        geometry, or for downstream processing that only understands BSpline representations.

        Args:
            degree (int, optional): Maximum degree. Defaults to 3.
            tolerance (float, optional): Approximation tolerance. Defaults to 1e-3.
            nurbs (bool, optional): Use rational splines. Defaults to False.

        Returns:
            Self: Approximated shape
        """
        if self.is_empty:
            raise ValueError("Cannot approximate an empty shape")
        raise gap("to-splines", "converting geometry to splines")

    def transform_geometry(self, t_matrix: Matrix) -> Self:
        """Apply affine transform

        WARNING: transform_geometry will sometimes convert lines and circles to
        splines, but it also has the ability to handle skew and stretching
        transformations.

        If your transformation is only translation and rotation, it is safer to
        use :py:meth:`transform_shape`, which doesn't change the underlying type
        of the geometry, but cannot handle skew transformations.

        Args:
            t_matrix (Matrix): affine transformation matrix

        Returns:
            Shape: a copy of the object, but with geometry transformed
        """
        if self.is_empty:
            return self
        matrix = kernel.as_matrix(t_matrix._matrix)
        return self._transformed(lambda value: kernel.transformed(value, matrix))

    def transform_shape(self, t_matrix: Matrix) -> Self:
        """Apply affine transform without changing type

        Transforms a copy of this Shape by the provided 3D affine transformation matrix.
        Note that not all transformation are supported - primarily designed for translation
        and rotation.  See :transform_geometry: for more comprehensive transformations.

        Args:
            t_matrix (Matrix): affine transformation matrix

        Returns:
            Shape: copy of transformed shape with all objects keeping their type
        """
        if self.is_empty:
            return self
        matrix = kernel.as_matrix(t_matrix._matrix)
        return self._transformed(lambda value: kernel.transformed(value, matrix))

    def transformed(
        self, rotate: VectorLike = (0, 0, 0), offset: VectorLike = (0, 0, 0)
    ) -> Self:
        """Transform Shape

        Rotate and translate the Shape by the three angles (in degrees) and offset.

        Args:
            rotate (VectorLike, optional): 3-tuple of angles to rotate, in degrees.
                Defaults to (0, 0, 0).
            offset (VectorLike, optional): 3-tuple to offset. Defaults to (0, 0, 0).

        Returns:
            Shape: transformed object

        """
        # Convert to a Vector of radians
        rotate_vector = Vector(rotate).multiply(DEG2RAD)
        t_rx = _rotation_matrix((0, 0, 0), (1, 0, 0), rotate_vector.X)
        t_ry = _rotation_matrix((0, 0, 0), (0, 1, 0), rotate_vector.Y)
        t_rz = _rotation_matrix((0, 0, 0), (0, 0, 1), rotate_vector.Z)
        t_o = np.asarray(_translation(*Vector(offset)))
        return self._apply_transform((t_o @ t_rx @ t_ry @ t_rz).tolist())

    def translate(self, vector: VectorLike, transform: bool = False) -> Self:
        """Translates this shape through a transformation.

        Args:
            vector (VectorLike): relative movement vector
            transform (bool): regenerate the shape instead of just changing its location
                Defaults to False.

        Returns:
            object with a relative move applied
        """
        if self.is_empty:  # For backwards compatibility
            return self

        translation = _translation(*Vector(vector))
        if transform:
            return self._apply_transform(translation)
        return self.moved(Location._from_matrix(translation))

    def wire(self) -> Wire:
        """Return the Wire"""
        return Shape.get_single_shape(self, "Wire")

    def wires(self, select: Select = Select.ALL) -> ShapeList[Wire]:
        """wires - all the wires in this Shape, or those selected by ``select``"""
        return self._select(Shape.get_shape_list(self, "Wire"), select)

    def _apply_transform(self, transformation: kernel.Matrix4) -> Self:
        """Private Apply Transform

        Apply the provided transformation matrix to a copy of Shape

        Args:
            transformation (list[list[float]]): 4x4 affine transformation

        Returns:
            Shape: copy of transformed Shape
        """
        if self.is_empty:
            return self
        shape_copy = self._transformed(
            lambda value: kernel.transformed(value, transformation)
        )
        trsf = Matrix(transformation)
        for _, placed in self._placed_pairs(shape_copy):
            for joint in getattr(placed, "joints", {}).values():
                joint._transform(trsf)
        return shape_copy

    @strict.boolean
    def _bool_op(
        self,
        args: Iterable[Shape],
        tools: Iterable[Shape],
        operation: str,
    ) -> Self | Compound:
        """Generic boolean operation

        Args:
          args: Iterable[Shape]: the shapes operated on
          tools: Iterable[Shape]: the shapes they are fused with, cut by or
            intersected with
          operation: "fuse", "cut" or "intersect"

        Returns:
            Shape or Compound result
        """
        args = list(args)
        tools = list(tools)
        sources = [self] + args
        if operation != "cut":
            sources += tools
        order_dict = {
            type(s): type(s).order for s in sources if hasattr(type(s), "order")
        }
        highest_order = sorted(order_dict.items(), key=lambda item: item[1])[-1]
        base = args[0] if isinstance(args, (list, tuple)) else args

        arg = [o.wrapped for o in args if not o.is_empty]
        tool = [o.wrapped for o in tools if not o.is_empty]

        if operation == "cut" and not arg:  # nothing less anything is still nothing
            return Shape._zero_of(self, *Shape._operands(args), *Shape._operands(tools))
        if operation == "intersect" and (not tool or not arg):
            return Shape._zero_of(self, *Shape._operands(args), *Shape._operands(tools))

        # The arguments were there before and the tools are brought in. An
        # empty record means every input sub-shape came through untouched,
        # which is what the shortcuts here produce
        history = ShapeHistory(before=arg, brought=tool)
        values: list[Any]
        if operation in ("cut", "fuse") and not tool:
            values = arg
        elif operation == "fuse" and not arg:
            values = tool
        else:
            records: list[ShapeHistory] = []
            values = _boolean(arg, tool, operation, records)
            if not records and all(kernel.dimension(v) == 1 for v in arg + tool):
                records.append(ShapeHistory.of_curves(arg + tool, values))
            for record in records:
                history.merge(record)
            if SkipClean.clean:
                values = _tidied_sheets(values, history)

        if not values and highest_order[1] != 4:
            # nothing is left: an empty composite of the operands' dimension
            # (Line - Line is an empty Curve), as an empty result is upstream
            result = Shape.make_composite(ShapeList(), highest_order[1])
            base.copy_attributes_to(result, ["wrapped", "_NodeMixin__children"])
            return result._made_by(history)
        if not values:
            return Shape._zero_of(self, *Shape._operands(args), *Shape._operands(tools))
        if len(values) > 1 and highest_order[1] != 4:
            results = ShapeList(highest_order[0].cast(v) for v in values)
            for result in results:
                base.copy_attributes_to(result, ["wrapped", "_NodeMixin__children"])
                result._made_by(history)
            result = Shape.make_composite(results, highest_order[1])
            base.copy_attributes_to(result, ["wrapped", "_NodeMixin__children"])
            return result._made_by(history)
        value = values[0] if len(values) == 1 else kernel.Group(values)
        result = highest_order[0].cast(value)
        base.copy_attributes_to(result, ["wrapped", "_NodeMixin__children"])
        return result._made_by(history)

    def _bool_op_list(
        self,
        args: Iterable[Shape],
        tools: Iterable[Shape],
        operation: str,
    ) -> ShapeList:
        """Generic boolean operation that always returns ShapeList.

        Wrapper around _bool_op that guarantees ShapeList return type,
        wrapping single results and returning empty ShapeList for null results.

        Args:
          args: Iterable[Shape]:
          tools: Iterable[Shape]:
          operation: Union[BRepAlgoAPI_BooleanOperation, BRepAlgoAPI_Splitter]:

        Returns:
            ShapeList (possibly empty)

        """
        result = self._bool_op(args, tools, operation)
        if result.is_empty:
            return ShapeList()
        if isinstance(result.wrapped, Group):
            pieces = result.get_top_level_shapes()
            for piece in pieces:
                piece._made_by(result._history)  # the same operation made them all
            return pieces
        return ShapeList([result])

    def _ocp_section(
        self: Shape, other: Vertex | Edge | Wire | Face
    ) -> tuple[ShapeList[Vertex], ShapeList[Edge]]:
        """_ocp_section

        Create a BRepAlgoAPI_Section object

        The algorithm is to build a Section operation between arguments and tools.
        The result of Section operation consists of vertices and edges. The result
        of Section operation contains:
        - new vertices that are subjects of V/V, E/E, E/F, F/F interferences
        - vertices that are subjects of V/E, V/F interferences
        - new edges that are subjects of F/F interferences
        - edges that are Common Blocks


        Args:
            other (Union[Vertex, Edge, Wire, Face]): shape to section with

        Returns:
            tuple[ShapeList[Vertex], ShapeList[Edge]]: section results
        """
        if self.is_empty or not other:
            return (ShapeList(), ShapeList())
        raise gap("section", "the section of two shapes")

    def _repr_html_(self):
        """Jupyter 3D representation support"""

        # deferred so that importing build123d does not pull in jupyter_tools;
        # this goes away when jupyter_tools is removed
        # pylint: disable=import-outside-toplevel
        from build123d.jupyter_tools import shape_to_html, has_vtk

        if has_vtk:
            return shape_to_html(self)._repr_html_()
        return repr(self)

    def vertex(self) -> Vertex:
        """Return the Vertex"""
        return Shape.get_single_shape(self, "Vertex")

    def vertices(self, select: Select = Select.ALL) -> ShapeList[Vertex]:
        """vertices - all the vertices in this Shape, or those selected by ``select``"""
        return self._select(Shape.get_shape_list(self, "Vertex"), select)


class Comparable(ABC):
    """Abstract base class that requires comparison methods"""

    # ---- Instance Methods ----

    @abstractmethod
    def __eq__(self, other: Any) -> bool: ...

    @abstractmethod
    def __lt__(self, other: Any) -> bool: ...


class SupportsLessThan(Protocol):
    """ShapeList comparison criteria"""

    def __lt__(self, other: Any) -> bool: ...


# This TypeVar allows IDEs to see the type of objects within the ShapeList
T = TypeVar("T", bound=Union[Shape, Vector])
# K = TypeVar("K", bound=Comparable)
K = TypeVar("K", bound=SupportsLessThan)


class GroupBy(Generic[T, K]):
    """Result of a ShapeList.group_by operation. Groups can be accessed by index or key"""

    # ---- Constructor ----

    def __init__(
        self,
        key_f: Callable[[T], K],
        shapelist: Iterable[T],
        *,
        reverse: bool = False,
    ):
        # can't be a dict because K may not be hashable
        self.key_to_group_index: list[tuple[K, int]] = []
        self.groups: list[ShapeList[T]] = []
        self.key_f = key_f

        def order(shape: T):
            # enums are not orderable; group them in definition order
            key = key_f(shape)
            return key.value if isinstance(key, Enum) else key

        for i, (key, shapegroup) in enumerate(
            itertools.groupby(sorted(shapelist, key=order, reverse=reverse), key=key_f)
        ):
            self.groups.append(ShapeList(shapegroup))
            self.key_to_group_index.append((key, i))

    # ---- Properties ----

    @property
    def first(self) -> ShapeList[T]:
        """First group. Raises IndexError if there are no groups."""
        return self[0]

    @property
    def last(self) -> ShapeList[T]:
        """Last group. Raises IndexError if there are no groups."""
        return self[-1]

    # ---- Instance Methods ----

    def __getitem__(self, key: int):
        return self.groups[key]

    def __iter__(self):
        return iter(self.groups)

    def __len__(self):
        return len(self.groups)

    def __repr__(self):
        return repr(ShapeList(self))

    def __str__(self):
        return pretty(self)

    def group(self, key: K):
        """Select group by key"""
        for k, i in self.key_to_group_index:
            if key == k:
                return self.groups[i]
        raise KeyError(key)

    def group_for(self, shape: T):
        """Select group by shape"""
        return self.group(self.key_f(shape))

    def _repr_pretty_(
        self, printer: RepresentationPrinter, cycle: bool = False
    ) -> None:
        """
        Render a formatted representation of the object for pretty-printing in
        interactive environments.

        Args:
            printer (PrettyPrinter): The pretty printer instance handling the output.
            cycle (bool): Indicates if a reference cycle is detected to
                prevent infinite recursion.
        """
        if cycle:
            printer.text("(...)")
        else:
            with printer.group(1, "[", "]"):
                for idx, item in enumerate(self):
                    if idx:
                        printer.text(",")
                        printer.breakable()
                    printer.pretty(item)


def find_same_topods(query: Any, candidates: Iterable[Any]) -> Any | None:
    """Find the candidate that is ``query``: the same kernel shape at the same
    place (kernel values have no shared geometry at another place to match)

    Args:
        query: the kernel value to look for
        candidates (Iterable): the container's sub-shapes

    Returns:
        the matching candidate, or None if there isn't one
    """
    for candidate in candidates:
        if kernel.same(candidate, query):
            return candidate
    return None


def relocation_between(source: Any, target: Any) -> Location:
    """The Location that carries ``source``'s placement onto ``target``'s."""
    relative = kernel.compose(
        kernel.inverse(kernel.placement_of(source)), kernel.placement_of(target)
    )
    return Location() if relative is None else Location._from_matrix(relative)


def topo_distance_to(
    other: Shape | Iterable[Shape],
) -> Callable[[Shape], int | float]:
    """Return a key function that yields topological distance to ``other``.

    The returned callable is intended for use with :meth:`ShapeList.sort_by`
    and :meth:`ShapeList.group_by`. Distances are measured on the full topology
    of the shared ``topo_parent`` of the reference shape(s), not only within
    the ``ShapeList`` being sorted or grouped.

    The first-pass implementation supports homogeneous collections of:
    ``Vertex``, ``Edge``, ``Wire``, ``Face``, ``Shell``, and ``Solid``.

    Adjacency is defined by shared lower-order topology:
    - ``Face`` via shared ``Edge``
    - ``Edge``/``Wire`` via shared ``Vertex``
    - ``Shell``/``Solid`` via shared ``Face``
    - ``Vertex`` via shared ``Edge``

    Reference shapes have distance ``0``. Directly connected shapes have
    distance ``1``. Each additional intervening peer increases the distance
    by ``1``. Unreachable shapes return ``inf``.

    Args:
        other: reference shape or shapes

    Raises:
        ValueError: empty reference set, mixed shape types, unsupported
            shape type, missing ``topo_parent``, or multiple parents

    Returns:
        Callable[[Shape], int | float]: key function for sorting/grouping
    """
    sources = ShapeList([other]) if isinstance(other, Shape) else ShapeList(other)

    if not sources:
        raise ValueError("Cannot measure topological distance to an empty object")
    if not all(isinstance(shape, Shape) for shape in sources):
        raise ValueError("Topological distance requires Shape objects")

    # pylint: disable=no-member
    peer_type = sources[0].shape_type

    if any(shape.shape_type != peer_type for shape in sources):
        raise ValueError("Topological distance requires shapes of the same type")

    plural_lut = {
        "Vertex": "vertices",
        "Edge": "edges",
        "Wire": "wires",
        "Face": "faces",
        "Shell": "shells",
        "Solid": "solids",
    }
    connector_lut = {
        "Edge": "Vertex",
        "Wire": "Vertex",
        "Face": "Edge",
        "Shell": "Face",
        "Solid": "Face",
    }

    if peer_type not in plural_lut:
        raise ValueError(f"Topological distance is not supported for {peer_type}")

    parents = [shape.topo_parent for shape in sources]
    if any(parent is None for parent in parents):
        raise ValueError("Topological distance requires shapes with a topo_parent")
    valid_parents = tcast(list[Shape], parents)
    parent = valid_parents[0]
    if any(not parent.is_same(candidate) for candidate in valid_parents[1:]):
        raise ValueError("Topological distance requires a shared topo_parent")

    peers = tcast(ShapeList[Shape], getattr(parent, plural_lut[peer_type])())
    peer_lookup = {
        kernel.same_key(peer.wrapped): peer for peer in peers if not peer.is_empty
    }

    def peer_of(shape: Shape) -> Shape | None:
        """The peer that ``shape`` is, here or in a moved copy of the parent"""
        if shape.is_empty:
            return None
        found = peer_lookup.get(kernel.same_key(shape.wrapped))
        if found is None and isinstance(shape.wrapped, kernel.VIEWS):
            # the same sub-shape of a body that is a moved copy of the parent's
            value = shape.wrapped
            for key, peer in peer_lookup.items():
                if (
                    type(key) is type(value)
                    and key.index == value.index
                    and key.body.shares_kernel_body(value.body)
                ):
                    return peer
        return found

    neighbors_of: dict[Shape, set[Shape]] = {peer: set() for peer in peers}
    if peer_type == "Vertex":
        for edge in kernel.entities(parent.wrapped, "Edge"):
            ends = [
                peer_lookup.get(kernel.same_key(v))
                for v in kernel.entities(edge, "Vertex")
            ]
            ends = [end for end in ends if end is not None]
            for end in ends:
                neighbors_of[end].update(n for n in ends if n != end)
    else:
        connector_to_peers: dict[Any, list[Shape]] = {}
        for peer in peers:
            if peer.is_empty:
                continue
            for connector in kernel.entities(peer.wrapped, connector_lut[peer_type]):
                connector_to_peers.setdefault(kernel.same_key(connector), []).append(
                    peer
                )
        for connected in connector_to_peers.values():
            for peer in connected:
                neighbors_of[peer].update(n for n in connected if n != peer)

    distances: dict[Shape, int] = {}
    frontier: deque[Shape] = deque()
    for source in sources:
        source_peer = peer_of(source)
        if source_peer is not None and source_peer not in distances:
            distances[source_peer] = 0
            frontier.append(source_peer)

    while frontier:
        current = frontier.popleft()
        neighbors = neighbors_of[current]

        for neighbor in neighbors:
            if neighbor in distances:
                continue
            distances[neighbor] = distances[current] + 1
            frontier.append(neighbor)

    def key_f(obj: Shape) -> int | float:
        if not isinstance(obj, Shape):
            raise ValueError("Topological distance requires Shape objects")
        if obj.shape_type != peer_type:
            raise ValueError("Topological distance requires shapes of the same type")
        if obj.topo_parent is None:
            raise ValueError("Topological distance requires shapes with a topo_parent")
        if not parent.is_same(obj.topo_parent):
            raise ValueError("Topological distance requires a shared topo_parent")

        peer = peer_of(obj)
        return inf if peer is None else distances.get(peer, inf)

    return key_f


# The class whose property stands in for a SortBy member when the list being
# sorted is empty and so has no element to take the class from
_SORT_BY_FALLBACK_CLASS = {
    SortBy.LENGTH: "Edge",
    SortBy.RADIUS: "Edge",
    SortBy.AREA: "Face",
    SortBy.VOLUME: "Solid",
}


def _warn_sort_by_deprecated(key: SortBy, shapes: list, method: str) -> None:
    """Warn that a SortBy member is deprecated, naming the replacement for the
    class of shape in ``shapes``: the property of the same name, or for DISTANCE
    the method or key that measures from the origin. The warning is attributed
    to the caller of the caller: the user's line, when called from ``_sort_by``
    or ``_group_by``"""
    if key is SortBy.DISTANCE:
        exact = (
            "or the key lambda s: s.center().length to keep the order by each "
            "centre's distance from the origin"
        )
        if method == "sort_by":
            advice = f"use sort_by_distance((0, 0, 0)) instead, {exact}"
        else:
            advice = f"use the key Vertex(0, 0, 0).distance_to instead, {exact}"
    else:
        cls = type(shapes[0]).__name__ if shapes else _SORT_BY_FALLBACK_CLASS[key]
        advice = f"use {cls}.{key.name.lower()} instead"
    warnings.warn(
        f"SortBy.{key.name} is deprecated; {advice}.",
        DeprecationWarning,
        stacklevel=4,
    )


class ShapeList(list[T]):
    """Subclass of list with custom filter and sort methods appropriate to CAD"""

    build123d_type: ClassVar[str] = "ShapeList"

    # ---- Properties ----

    @property
    def first(self) -> T:
        """First element in the ShapeList"""
        return self[0]

    @property
    def last(self) -> T:
        """Last element in the ShapeList"""
        return self[-1]

    # ---- Instance Methods ----

    def __add__(self, other: Shape | Iterable[Shape]) -> ShapeList[T]:  # type: ignore
        """Return a new ShapeList that includes other"""
        if isinstance(other, (Vector, Shape)):
            return ShapeList(tcast(list[T], list(self) + [other]))
        if isinstance(other, Iterable) and all(
            isinstance(o, (Shape, Vector)) for o in other
        ):
            return ShapeList(list(self) + list(other))
        raise TypeError(f"Cannot add object of type {type(other)} to ShapeList")

    def __iadd__(self, other: Shape | Iterable[Shape]) -> Self:  # type: ignore
        """In-place addition to this ShapeList"""
        if isinstance(other, (Vector, Shape)):
            self.append(tcast(T, other))
        elif isinstance(other, Iterable) and all(
            isinstance(o, (Shape, Vector)) for o in other
        ):
            self.extend(other)
        else:
            raise TypeError(f"Cannot add object of type {type(other)} to ShapeList")
        return self

    def __and__(self, other: ShapeList) -> ShapeList[T]:
        """Intersect two ShapeLists operator &"""
        other_set = set(other)
        return ShapeList(dict.fromkeys(s for s in self if s in other_set))

    def __eq__(self, other: object) -> bool:
        """ShapeLists equality operator =="""
        return (
            set(self) == set(other)
            if isinstance(other, ShapeList)
            else NotImplemented  # type: ignore
        )

    @overload
    def __getitem__(self, key: SupportsIndex) -> T: ...

    @overload
    def __getitem__(self, key: slice) -> ShapeList[T]: ...

    def __getitem__(self, key: SupportsIndex | slice) -> T | ShapeList[T]:
        """Return slices of ShapeList as ShapeList"""
        if isinstance(key, slice):
            return ShapeList(list(self).__getitem__(key))
        return list(self).__getitem__(key)

    def __gt__(self, sort_by: Axis | SortBy = Axis.Z) -> ShapeList[T]:  # type: ignore
        """Sort operator >"""
        return self._sort_by(sort_by, reverse=False)

    def __lshift__(self, group_by: Axis | SortBy = Axis.Z) -> ShapeList[T]:
        """Group and select smallest group operator <<"""
        return self._group_by(group_by)[0]

    def __lt__(self, sort_by: Axis | SortBy = Axis.Z) -> ShapeList[T]:  # type: ignore
        """Reverse sort operator <"""
        return self._sort_by(sort_by, reverse=True)

    # Normally implementing __eq__ is enough, but ShapeList subclasses list,
    # which already implements __ne__, so we need to override it, too
    def __ne__(self, other: ShapeList) -> bool:  # type: ignore
        """ShapeLists inequality operator !="""
        return (
            set(self) != set(other) if isinstance(other, ShapeList) else NotImplemented
        )

    def __or__(self, filter_by: Axis | GeomType = Axis.Z) -> ShapeList[T]:
        """Filter by axis or geomtype operator |"""
        return self.filter_by(filter_by)

    def __rshift__(self, group_by: Axis | SortBy = Axis.Z) -> ShapeList[T]:
        """Group and select largest group operator >>"""
        return self._group_by(group_by)[-1]

    def __sub__(self, other: ShapeList) -> ShapeList[T]:
        """Differences between two ShapeLists operator -"""
        other_set = set(other)
        return ShapeList(dict.fromkeys(s for s in self if s not in other_set))

    def expand(self) -> ShapeList:
        """Expand by dissolving compounds, wires, and shells, filtering nulls.

        Returns:
            ShapeList with compounds dissolved to children, wires to edges,
            shells to faces, and nulls filtered out
        """
        expanded: ShapeList = ShapeList()
        for shape in self:
            if isinstance(shape, Vector):
                expanded.append(shape)
            elif hasattr(shape, "wrapped"):
                kind = None if shape.is_empty else kernel.kind_of(shape.wrapped)
                if kind == "Compound":
                    # Recursively expand nested compounds
                    expanded.extend(ShapeList(list(shape)).expand())
                elif kind == "Shell":
                    expanded.extend(shape.faces())
                elif kind == "Wire":
                    expanded.extend(shape.edges())
                elif not shape.is_empty:
                    expanded.append(shape)
        return expanded

    def center(self) -> Vector:
        """The average of the center of objects within the ShapeList"""
        if not self:
            return Vector(0, 0, 0)

        total_center = sum((o.center() for o in self), Vector(0, 0, 0))
        return total_center / len(self)

    def compound(self) -> Compound:
        """Return the Compound"""
        compounds = self.compounds()
        compound_count = len(compounds)
        if compound_count != 1:
            raise ValueError(f"Expected exactly one compound, found {compound_count}")
        return compounds[0]

    def compounds(self) -> ShapeList[Compound]:
        """compounds - all the compounds in this ShapeList"""
        return ShapeList([c for shape in self for c in shape.compounds()])  # type: ignore

    def edge(self) -> Edge:
        """Return the Edge"""
        edges = self.edges()
        edge_count = len(edges)
        if edge_count != 1:
            raise ValueError(f"Expected exactly one edge, found {edge_count}")
        return edges[0]

    def edges(self) -> ShapeList[Edge]:
        """edges - all the edges in this ShapeList"""
        return ShapeList([e for shape in self for e in shape.edges()])  # type: ignore

    def face(self) -> Face:
        """Return the Face"""
        faces = self.faces()
        face_count = len(faces)
        if face_count != 1:
            raise ValueError(f"Expected exactly one face, found {face_count}")
        return faces[0]

    def faces(self) -> ShapeList[Face]:
        """faces - all the faces in this ShapeList"""
        return ShapeList([f for shape in self for f in shape.faces()])  # type: ignore

    def filter_by(
        self,
        filter_by: Callable[[T], bool] | Axis | Plane | GeomType | Convexity | property,
        reverse: bool = False,
        tolerance: float = 1e-5,
    ) -> ShapeList[T]:
        """filter by

        Either:
        - filter objects of type planar Face, Face with an axis of rotation (cylinder,
        cone, sphere, torus or surface of revolution) or linear Edge by their normal,
        axis of rotation or tangent (respectively) and sort the results by the given
        axis, or
        - filter the objects by the provided type. Note that not all types apply to all
        objects.

        Args:
            filter_by (Callable[[T], bool] | Axis | Plane | GeomType | Convexity):
                function, axis, plane, geom type or convexity to filter and possibly
                sort by. Filtering by a plane returns faces/edges parallel to that
                plane. Filtering by a convexity classifies each object relative to
                the shape it was selected from.
            reverse (bool, optional): invert the geom type filter. Defaults to False.
            tolerance (float, optional): maximum deviation from axis. Defaults to 1e-5.

        Raises:
            ValueError: Invalid filter_by type

        Returns:
            ShapeList: filtered list of objects
        """

        # could be moved out maybe?
        def axis_parallel_predicate(axis: Axis, tolerance: float):
            def pred(shape: Shape):
                if shape.is_empty:
                    return False
                kind = kernel.kind_of(shape.wrapped)
                if kind == "Face" and _is_planar_face(shape.wrapped):
                    shape_axis = Axis(
                        shape.center(), _planar_face_normal(shape.wrapped)
                    )
                elif getattr(shape, "axis_of_rotation", None) is not None:
                    shape_axis = getattr(shape, "axis_of_rotation")
                elif kind == "Edge" and shape.geom_type == GeomType.LINE:
                    start_pos, start_dir = _edge_start(shape.wrapped)
                    shape_axis = Axis(start_pos, start_dir)
                else:
                    return False
                return axis.is_parallel(shape_axis, tolerance)

            return pred

        def plane_parallel_predicate(plane: Plane, tolerance: float):
            plane_axis = Axis(plane.origin, plane.z_dir)

            def pred(shape: Shape):
                if shape.is_empty:
                    return False
                kind = kernel.kind_of(shape.wrapped)
                if kind == "Face" and _is_planar_face(shape.wrapped):
                    shape_axis = Axis(
                        shape.center(), _planar_face_normal(shape.wrapped)
                    )
                    return plane_axis.is_parallel(shape_axis, tolerance)
                if kind == "Wire":
                    return all(pred(e) for e in shape.edges())
                if kind == "Edge":
                    return _edge_is_planar(shape.wrapped, plane.z_dir, tolerance)
                return False

            return pred

        # convert input to callable predicate
        if callable(filter_by):
            predicate = filter_by
        elif isinstance(filter_by, property):

            def predicate(obj):
                return filter_by.__get__(obj)  # pylint: disable=unnecessary-dunder-call

        elif isinstance(filter_by, Axis):
            predicate = axis_parallel_predicate(filter_by, tolerance=tolerance)
        elif isinstance(filter_by, Plane):
            predicate = plane_parallel_predicate(filter_by, tolerance=tolerance)
        elif isinstance(filter_by, GeomType):

            def predicate(obj):
                return obj.geom_type == filter_by

        elif isinstance(filter_by, Convexity):

            def predicate(obj):
                return obj.convexity == filter_by

        else:
            raise ValueError(f"Unsupported filter_by predicate: {filter_by}")

        # final predicate is negated if `reverse=True`
        if reverse:

            def actual_predicate(shape):
                return not predicate(shape)

        else:
            actual_predicate = predicate

        return ShapeList(filter(actual_predicate, self))

    def filter_by_position(
        self,
        axis: Axis,
        minimum: float,
        maximum: float,
        inclusive: tuple[bool, bool] = (True, True),
    ) -> ShapeList[T]:
        """filter by position

        Filter and sort objects by the position of their centers along given axis.
        min and max values can be inclusive or exclusive depending on the inclusive tuple.

        Args:
            axis (Axis): axis to sort by
            minimum (float): minimum value
            maximum (float): maximum value
            inclusive (tuple[bool, bool], optional): include min,max values.
                Defaults to (True, True).

        Returns:
            ShapeList: filtered object list
        """
        if inclusive == (True, True):
            objects = filter(
                lambda o: minimum
                <= Plane(axis).to_local_coords(o).center().Z
                <= maximum,
                self,
            )
        elif inclusive == (True, False):
            objects = filter(
                lambda o: minimum
                <= Plane(axis).to_local_coords(o).center().Z
                < maximum,
                self,
            )
        elif inclusive == (False, True):
            objects = filter(
                lambda o: minimum
                < Plane(axis).to_local_coords(o).center().Z
                <= maximum,
                self,
            )
        else:  # inclusive == (False, False):
            objects = filter(
                lambda o: minimum < Plane(axis).to_local_coords(o).center().Z < maximum,
                self,
            )

        return ShapeList(objects).sort_by(axis)

    def filter_by_value(
        self,
        measure: property | Callable[[T], Any],
        value: Any,
        tolerance: float = TOLERANCE,
        reverse: bool = False,
    ) -> ShapeList[T]:
        """filter by value

        Keep the objects whose measure is within ``tolerance`` of ``value``, such as
        the edges of a given length or the faces of a given radius. When the measure
        and ``value`` are both real numbers, an object is kept if
        ``abs(measure - value) <= tolerance``; otherwise, as for a ``GeomType`` or a
        ``Convexity``, if the measure equals ``value``. An object whose measure is
        ``None``, like the radius of a planar face, never matches, so
        ``reverse=True`` keeps it.

        Args:
            measure (property | Callable[[T], Any]): a property of the shape class,
                such as ``Edge.length`` or ``Face.radius``, or a function of one object.
            value (Any): the value to select
            tolerance (float, optional): maximum absolute difference between a numeric
                measure and value. Defaults to TOLERANCE.
            reverse (bool, optional): keep the objects that don't match instead.
                Defaults to False.

        Raises:
            ValueError: Unsupported measure

        Returns:
            ShapeList: filtered list of objects
        """
        if not isinstance(measure, property) and not callable(measure):
            raise ValueError(f"Unsupported filter_by_value measure: {measure}")

        def matches(obj: T) -> bool:
            measured = (
                measure.__get__(obj)  # pylint: disable=unnecessary-dunder-call
                if isinstance(measure, property)
                else measure(obj)
            )
            if measured is None:
                return False
            if isinstance(measured, (int, float)) and isinstance(value, (int, float)):
                return abs(measured - value) <= tolerance
            return measured == value

        return ShapeList(obj for obj in self if matches(obj) != reverse)

    def group_by(
        self,
        group_by: Callable[[T], K] | Axis | Edge | Wire | SortBy | property = Axis.Z,
        reverse: bool = False,
        tol_digits: int = 6,
    ) -> GroupBy[T, K]:
        """group by

        Group objects by provided criteria and then sort the groups according to the criteria.
        Note that not all group_by criteria apply to all objects. Grouping by
        ``Convexity`` classifies each object relative to the shape it was selected
        from, with the groups in the enum's definition order.

        Args:
            group_by (Callable | Axis | Edge | Wire | SortBy | property, optional):
                group and sort criteria, or the ``Convexity`` enum itself.
                ``SortBy`` is deprecated; pass the property instead.
                Defaults to Axis.Z.
            reverse (bool, optional): flip order of sort. Defaults to False.
            tol_digits (int, optional): Tolerance for building the group keys by
                round(key, tol_digits)

        Returns:
            GroupBy[T, K]: sorted groups of ShapeLists
        """
        return self._group_by(group_by, reverse, tol_digits)

    def _group_by(
        self,
        group_by: Callable[[T], K] | Axis | Edge | Wire | SortBy | property = Axis.Z,
        reverse: bool = False,
        tol_digits: int = 6,
    ) -> GroupBy[T, K]:
        """group_by, called directly by the public method and the operators so
        a deprecation warning raised here points at the user's line either way"""

        if isinstance(group_by, type):
            # the enum itself, checked first because a class is also callable
            if group_by is not Convexity:
                raise ValueError(f"Unsupported group_by function: {group_by}")

            def key_f(obj):
                return obj.convexity

        elif isinstance(group_by, Axis):
            assert group_by.location is not None
            axis_as_location = group_by.location.inverse()

            def key_f(obj):
                return round(
                    (axis_as_location * Location(obj.center())).position.Z,
                    tol_digits,
                )

        elif not group_by:
            raise ValueError("Cannot group by an empty object")

        elif hasattr(group_by, "wrapped") and isinstance(
            group_by.wrapped, (kernel.EdgeView, kernel.Curve) + kernel.WIRES
        ):

            def key_f(obj):
                pnt1, _pnt2 = group_by.closest_points(obj.center())
                return round(group_by.param_at_point(pnt1), tol_digits)

        elif isinstance(group_by, SortBy):
            _warn_sort_by_deprecated(group_by, self, "group_by")
            if group_by == SortBy.LENGTH:

                def key_f(obj):
                    return round(obj.length, tol_digits)

            elif group_by == SortBy.RADIUS:

                def key_f(obj):
                    return round(obj.radius, tol_digits)

            elif group_by == SortBy.DISTANCE:

                def key_f(obj):
                    return round(obj.center().length, tol_digits)

            elif group_by == SortBy.AREA:

                def key_f(obj):
                    return round(obj.area, tol_digits)

            elif group_by == SortBy.VOLUME:

                def key_f(obj):
                    return round(obj.volume, tol_digits)

        elif callable(group_by):

            def key_f(obj):
                val = group_by(obj)
                try:
                    return round(val, tol_digits)
                except TypeError:
                    return val

        elif isinstance(group_by, property):

            def key_f(obj):
                val = group_by.__get__(obj)  # pylint: disable=unnecessary-dunder-call
                try:
                    return round(val, tol_digits)
                except TypeError:
                    return val

        else:
            raise ValueError(f"Unsupported group_by function: {group_by}")

        # pylint: disable=possibly-used-before-assignment
        return GroupBy(key_f, self, reverse=reverse)

    def shell(self) -> Shell:
        """Return the Shell"""
        shells = self.shells()
        shell_count = len(shells)
        if shell_count != 1:
            raise ValueError(f"Expected exactly one shell, found {shell_count}")
        return shells[0]

    def shells(self) -> ShapeList[Shell]:
        """shells - all the shells in this ShapeList"""
        return ShapeList([s for shape in self for s in shape.shells()])  # type: ignore

    def solid(self) -> Solid:
        """Return the Solid"""
        solids = self.solids()
        solid_count = len(solids)
        if solid_count != 1:
            raise ValueError(f"Expected exactly one solid, found {solid_count}")
        return solids[0]

    def solids(self) -> ShapeList[Solid]:
        """solids - all the solids in this ShapeList"""
        return ShapeList([s for shape in self for s in shape.solids()])  # type: ignore

    def sort_by(
        self,
        sort_by: Callable[[T], K] | Axis | Edge | Wire | SortBy | property = Axis.Z,
        reverse: bool = False,
    ) -> ShapeList[T]:
        """sort by

        Sort objects by provided criteria. Note that not all sort_by criteria apply to all
        objects.

        Args:
            sort_by (Callable | Axis | Edge | Wire | SortBy | property, optional):
                sort criteria. ``SortBy`` is deprecated; pass the property
                instead. Defaults to Axis.Z.
            reverse (bool, optional): flip order of sort. Defaults to False.

        Raises:
            ValueError: Cannot sort by an empty axis
            ValueError: Cannot sort by an empty object
            ValueError: Invalid sort_by criteria provided

        Returns:
            ShapeList: sorted list of objects
        """
        return self._sort_by(sort_by, reverse)

    def _sort_by(
        self,
        sort_by: Callable[[T], K] | Axis | Edge | Wire | SortBy | property,
        reverse: bool,
    ) -> ShapeList[T]:
        """sort_by, called directly by the public method and the operators so
        a deprecation warning raised here points at the user's line either way"""

        if callable(sort_by):
            # If a callable is provided, use it directly as the key
            objects = sorted(self, key=sort_by, reverse=reverse)

        elif isinstance(sort_by, property):
            objects = sorted(self, key=sort_by.__get__, reverse=reverse)

        elif isinstance(sort_by, Axis):
            assert sort_by.location is not None
            axis_as_location = sort_by.location.inverse()
            objects = sorted(
                self,
                key=lambda o: tcast(
                    Location, (axis_as_location * Location(o.center()))
                ).position.Z,
                reverse=reverse,
            )
        elif not sort_by:
            raise ValueError("Cannot sort by an empty object")
        elif hasattr(sort_by, "wrapped") and isinstance(
            sort_by.wrapped, (kernel.EdgeView, kernel.Curve) + kernel.WIRES
        ):

            def u_of_closest_center(obj) -> float:
                """u-value of closest point between object center and sort_by"""
                assert not isinstance(sort_by, SortBy)
                pnt1, _pnt2 = sort_by.closest_points(obj.center())
                return sort_by.param_at_point(pnt1)

            # pylint: disable=unnecessary-lambda
            objects = sorted(
                self, key=lambda o: u_of_closest_center(o), reverse=reverse
            )

        elif isinstance(sort_by, SortBy):
            _warn_sort_by_deprecated(sort_by, self, "sort_by")
            if sort_by == SortBy.LENGTH:
                objects = sorted(
                    self,
                    key=lambda obj: obj.length,
                    reverse=reverse,
                )
            elif sort_by == SortBy.RADIUS:
                with_radius = [obj for obj in self if hasattr(obj, "radius")]
                objects = sorted(
                    with_radius,
                    key=lambda obj: obj.radius,  # type: ignore
                    reverse=reverse,
                )
            elif sort_by == SortBy.DISTANCE:
                objects = sorted(
                    self,
                    key=lambda obj: obj.center().length,
                    reverse=reverse,
                )
            elif sort_by == SortBy.AREA:
                with_area = [obj for obj in self if hasattr(obj, "area")]
                objects = sorted(
                    with_area,
                    key=lambda obj: obj.area,  # type: ignore
                    reverse=reverse,
                )
            elif sort_by == SortBy.VOLUME:
                with_volume = [obj for obj in self if hasattr(obj, "volume")]
                objects = sorted(
                    with_volume,
                    key=lambda obj: obj.volume,  # type: ignore
                    reverse=reverse,
                )
        else:
            raise ValueError("Invalid sort_by criteria provided")

        return ShapeList(objects)  # pylint: disable=possibly-used-before-assignment

    def sort_by_distance(
        self, other: Shape | VectorLike, reverse: bool = False
    ) -> ShapeList[T]:
        """Sort by distance

        Sort by minimal distance between objects and other

        Args:
            other (Union[Shape,VectorLike]): reference object
            reverse (bool, optional): flip order of sort. Defaults to False.

        Returns:
            ShapeList: Sorted shapes
        """
        distances = sorted(
            [(obj.distance_to(other), obj) for obj in self],  # type: ignore
            key=lambda obj: obj[0],
            reverse=reverse,
        )
        return ShapeList([obj[1] for obj in distances])

    def vertex(self) -> Vertex:
        """Return the Vertex"""
        vertices = self.vertices()
        vertex_count = len(vertices)
        if vertex_count != 1:
            raise ValueError(f"Expected exactly one vertex, found {vertex_count}")
        return vertices[0]

    def vertices(self) -> ShapeList[Vertex]:
        """vertices - all the vertices in this ShapeList"""
        return ShapeList([v for shape in self for v in shape.vertices()])  # type: ignore

    def wire(self) -> Wire:
        """Return the Wire"""
        wires = self.wires()
        wire_count = len(wires)
        if wire_count != 1:
            raise ValueError(f"Expected exactly one wire, found {wire_count}")
        return wires[0]

    def wires(self) -> ShapeList[Wire]:
        """wires - all the wires in this ShapeList"""
        return ShapeList([w for shape in self for w in shape.wires()])  # type: ignore


class Joint(ABC):
    """Joint

    Abstract Base Joint class - used to join two components together

    A joint made without a part is free: it has a location of its own and no
    parent until it is bound to a part, by assigning it into the part's
    ``joints`` under its label or by adding it to the part with ``+``. A free
    joint can be placed with ``*`` like a shape: ``Pos(0, 0, 5) * joint`` is a
    moved copy and ``GridLocations(...) * joint`` is one copy per location,
    labelled ``label0``, ``label1``, ...

    Args:
        label (str, optional): user assigned label. A free joint takes the key
            it is assigned to. Defaults to None.
        parent (BuildPart | BuildSheet | Solid | Compound, optional): object the joint is
            bound to. Defaults to None, a free joint.

    Attributes:
        label (str): user assigned label
        parent (Shape | None): object joint is bound to, None for a free joint
        connected_to (Joint): joint that is connect to this joint

    """

    relative_axis: Axis
    relative_location: Location

    # ---- Constructor ----

    def __init__(
        self,
        label: str | None = None,
        parent: BuildPart | BuildSheet | Solid | Compound | None = None,
    ):
        self.label = "" if label is None else label
        self.parent = parent
        self.connected_to: Joint | None = None

    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        """Copy the joint's own state only. ``parent`` and ``connected_to`` refer
        to shapes outside the joint and are carried by reference; whoever copies
        a shape rebinds ``parent`` to the copy."""
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        for key, value in self.__dict__.items():
            if key in ("parent", "connected_to"):
                setattr(result, key, value)
            else:
                setattr(result, key, copy.deepcopy(value, memo))
        return result

    @staticmethod
    def _frame_of(owner: BuildPart | BuildSheet | Solid | Compound | None) -> Location:
        """The frame a joint on ``owner`` is stored relative to: a shape's location,
        or the identity for a builder, which constructs in its own frame and places
        its joints with the part on exit, for a free joint, and for an empty shape,
        which has no location of its own"""
        if isinstance(owner, Shape) and not owner.is_empty:
            return owner.location
        return Location()

    def _move(self, location: Location) -> None:
        """Move the joint by ``location`` within its frame. Joints with a reference
        direction or plane rotate it along with the axis."""
        if hasattr(self, "relative_location"):
            self.relative_location = location * self.relative_location
        elif hasattr(self, "relative_axis"):
            self.relative_axis = self.relative_axis.located(location)
        else:  # pragma: no cover - all current concrete joints use one representation
            raise TypeError(f"Unsupported joint type {type(self).__name__}")

    @staticmethod
    def _rotated_direction(direction: Vector, location: Location) -> Vector:
        """``direction`` turned by the rotation of ``location``"""
        return (location * Location(direction)).position - location.position

    def _reparent(
        self, parent: BuildPart | BuildSheet | Solid | Compound | None
    ) -> None:
        """Bind this joint to a new parent, or free it with None, without changing
        its location."""
        self._move(Joint._frame_of(parent).inverse() * Joint._frame_of(self.parent))
        self.parent = parent

    @staticmethod
    def _transformed_location(location: Location, transformation: Matrix) -> Location:
        """``location`` under a kernel transformation. The origin is transformed as
        a point and the X and Z directions as directions, with Y recomputed to keep
        the frame right-handed, as ``Location.mirror`` does for a reflection."""
        plane = Plane(location)
        return Location(
            Plane(
                origin=_transformed_point(transformation, plane.origin),
                x_dir=_transformed_direction(transformation, plane.x_dir),
                z_dir=_transformed_direction(transformation, plane.z_dir),
            )
        )

    @staticmethod
    def _transformed_direction(
        direction: Vector, transformation: Matrix, frame: Location
    ) -> Vector:
        """A direction given in ``frame`` under a kernel transformation applied in
        world coordinates, returned in ``frame`` again"""
        world = (frame * Location(direction)).position - frame.position
        transformed = _transformed_direction(transformation, world)
        inverse = frame.inverse()
        return (inverse * Location(transformed)).position - inverse.position

    def _transform(self, transformation: Matrix) -> None:
        """Apply the kernel transformation its part's geometry was given to the
        joint, in world coordinates; the part's frame is unchanged by it"""
        frame = Joint._frame_of(self.parent)
        if hasattr(self, "relative_location"):
            world = frame * self.relative_location
            self.relative_location = frame.inverse() * Joint._transformed_location(
                world, transformation
            )
        elif hasattr(self, "relative_axis"):
            world_axis = self.relative_axis.located(frame)
            self.relative_axis = Axis(
                _transformed_point(transformation, world_axis.position),
                _transformed_direction(transformation, world_axis.direction),
            ).located(frame.inverse())
        else:  # pragma: no cover - all current concrete joints use one representation
            raise TypeError(f"Unsupported joint type {type(self).__name__}")

    def _reference_size(self) -> float:
        """A size to draw the symbol at: the diagonal of the parent's bounding box,
        or of the part under construction for a builder, or a nominal 10 for a
        free joint"""
        shape = self.parent if isinstance(self.parent, Shape) else None
        if shape is None:
            shape = getattr(self.parent, "_obj", None)
        if isinstance(shape, Shape) and not shape.is_empty:
            return shape.bounding_box(optimal=False).diagonal
        return 10.0

    # ---- Properties ----

    @property
    def location(self) -> Location:
        """Location of joint"""
        frame = Joint._frame_of(self.parent)
        if hasattr(self, "relative_location"):
            return frame * self.relative_location
        return frame * self.relative_axis.location

    @property
    @abstractmethod
    def symbol(self) -> Compound:
        """A CAD object positioned in global space to illustrate the joint"""

    # ---- Instance Methods ----

    @abstractmethod
    def attach(self, *args, **kwargs):
        """All derived classes must provide an attach method"""

    @deprecated("Joint.connect_to is deprecated; use attach instead.")
    def connect_to(self, *args, **kwargs):
        """Attach another joint's part to this one

        .. deprecated::
            Use :meth:`attach`, which reads the way it behaves: this joint's
            part stays where it is and the other joint's part is moved.
        """
        return self.attach(*args, **kwargs)

    @abstractmethod
    def relative_to(self, *args, **kwargs) -> Location:
        """Return relative location to another joint"""

    def moved(self, loc: Location | Plane) -> Self:
        """A copy of this free joint moved by ``loc``

        Raises:
            ValueError: the joint is bound to a part
        """
        if self.parent is not None:
            raise ValueError(
                f"Joint '{self.label}' is bound to a part and cannot be moved; "
                "make a free joint at its location instead"
            )
        result = copy.deepcopy(self)
        result._move(loc if isinstance(loc, Location) else Location(loc))
        return result

    @overload
    def __rmul__(self, other: Location | Plane) -> Self: ...
    @overload
    def __rmul__(self, other: Iterable[Location | Plane]) -> list[Self]: ...
    def __rmul__(self, other):
        """Place a free joint with ``*``: a moved copy for a Location or Plane, or
        one per item of an iterable of them, labelled label0, label1, ..."""
        placed = apply_location_like(self, other)
        if isinstance(placed, list) and len(placed) > 1 and self.label:
            for index, joint in enumerate(placed):
                joint.label = f"{self.label}{index}"
        return placed

    def _attach(self, other: Joint, **kwargs):  # pragma: no cover
        """Attach other to this joint by repositioning other's part"""

        if not isinstance(other, Joint):
            raise TypeError(f"other must of type Joint not {type(other)}")
        if self.parent is None or other.parent is None:
            raise ValueError(
                "A free joint cannot be connected; bind it to a part first"
            )
        relative_location = self.relative_to(other, **kwargs)
        other.parent.locate(
            tcast(Location, Joint._frame_of(self.parent) * relative_location)
        )
        self.connected_to = other


class JointDict(dict[str, Joint]):
    """The joints bound to a part or builder, by label

    Assigning a joint attaches it: the joint takes the key as its label and is
    bound to the owner where it is, so ``part.joints["x"] = joint`` binds a free
    joint to the part, or moves a joint across from another part, without
    changing its location in the world. Deleting a joint frees it where it is,
    as does assigning another joint under its label. ``update`` and ``|=`` take
    a mapping of label to joint, or an iterable of joints each under its own
    label, as ``locations * joint`` produces: ``part.joints |= locations * joint``.

    Args:
        owner (BuildPart | BuildSheet | Solid | Compound): the part or builder the joints are on
        joints (Mapping[str, Joint] | Iterable[Joint], optional): joints to
            attach. Defaults to None.
    """

    def __init__(
        self,
        owner: BuildPart | BuildSheet | Solid | Compound,
        joints: Mapping[str, Joint] | Iterable[Joint] | None = None,
    ):
        super().__init__()
        self.owner = owner
        if joints:
            self.update(joints)

    @classmethod
    def _adopt(cls, owner: Solid | Compound) -> None:
        """Rebind the joints ``owner`` holds to it: a copy has taken the place of
        their previous parent, so they are rebound without being moved"""
        joints = owner.joints
        if not isinstance(joints, JointDict):
            joints = cls._restore(owner, joints)
            setattr(owner, "joints", joints)
        joints.owner = owner
        for joint in joints.values():
            joint.parent = owner

    @staticmethod
    def _restore(owner: Any, joints: Mapping[str, Joint]) -> JointDict:
        """A JointDict holding ``joints`` as they are, without attaching them"""
        result = JointDict(owner)
        for label, joint in joints.items():
            dict.__setitem__(result, label, joint)
        return result

    def __reduce__(self):
        return (JointDict._restore, (self.owner, dict(self)))

    def __deepcopy__(self, memo: dict[int, Any]) -> JointDict:
        result = JointDict(self.owner)
        memo[id(self)] = result
        for label, joint in self.items():
            dict.__setitem__(result, label, copy.deepcopy(joint, memo))
        return result

    def __setitem__(self, label: str, joint: Joint) -> None:
        if not isinstance(joint, Joint):
            raise TypeError(f"joints hold Joint objects, not {type(joint).__name__}")
        joint.label = label
        if joint.parent is not self.owner:
            # a joint moving across from another part leaves that part's joints
            previous = getattr(joint.parent, "joints", None)
            if isinstance(previous, JointDict):
                for old_label, old_joint in list(previous.items()):
                    if old_joint is joint:
                        dict.__delitem__(previous, old_label)
            joint._reparent(self.owner)
        displaced = dict.get(self, label)
        if displaced is not None and displaced is not joint:
            displaced._reparent(None)
        super().__setitem__(label, joint)

    def __delitem__(self, label: str) -> None:
        joint = self[label]
        super().__delitem__(label)
        joint._reparent(None)

    def __ior__(self, other):  # type: ignore[override, misc]
        self.update(other)
        return self

    def update(self, other=(), /, **kwargs) -> None:  # type: ignore[override]
        """Attach joints from a mapping of label to joint, an iterable of
        (label, joint) pairs, or an iterable of labelled joints

        Raises:
            ValueError: a joint in an iterable has no label, or two share one
        """
        items = list(other.items()) if isinstance(other, Mapping) else list(other)
        if items and all(isinstance(item, Joint) for item in items):
            joints = [tcast(Joint, item) for item in items]
            labels = [joint.label for joint in joints]
            if not all(labels):
                raise ValueError("A joint added to a part needs a label")
            if len(set(labels)) != len(labels):
                raise ValueError(f"Joint labels must be unique, got {labels}")
            items = list(zip(labels, joints))
        for label, joint in dict(items, **kwargs).items():
            self[label] = joint

    def setdefault(  # type: ignore[override]
        self, label: str, default: Joint | None = None
    ) -> Joint:
        if label not in self:
            if default is None:
                raise TypeError("a Joint is required")
            self[label] = default
        return self[label]

    def pop(self, label: str, *default: Joint) -> Joint:  # type: ignore[override]
        if label in self:
            joint = self[label]
            del self[label]
            return joint
        if default:
            return default[0]
        raise KeyError(label)

    def popitem(self) -> tuple[str, Joint]:
        label, joint = super().popitem()
        joint._reparent(None)
        return label, joint

    def clear(self) -> None:
        for joint in self.values():
            joint._reparent(None)
        super().clear()


class SkipClean:
    """Skip clean context for use in operator driven code where clean=False wouldn't work"""

    clean = True
    # ---- Instance Methods ----

    def __enter__(self):
        SkipClean.clean = False

    def __exit__(self, exception_type, exception_value, traceback):
        SkipClean.clean = True


def _faces_of(result: Shape | Iterable[Shape] | None) -> ShapeList[Face]:
    """The faces in what an operation returned, whatever form it took: one
    shape, several, a compound of them, or nothing

    A face is returned as it is, record and all, rather than re-wrapped from
    the kernel.
    """
    if result is None:
        return ShapeList()
    faces: ShapeList[Face] = ShapeList()
    for shape in [result] if isinstance(result, Shape) else result:
        if not shape.is_empty and kernel.kind_of(shape.wrapped) == "Face":
            faces.append(tcast("Face", shape))
        else:
            faces.extend(shape.faces())
    return faces


# ---- kernel helpers ----


def _checked_value(obj: Any) -> Any:
    """``obj`` if it is a kernel value a shape can hold

    Raises:
        KernelGapError: an OpenCASCADE shape, made by a function not moved to
            this kernel yet
        TypeError: anything else
    """
    if isinstance(obj, kernel.Body):
        return kernel.empty() if obj.kind == "empty" else obj
    if isinstance(obj, (Group, Chain, sc.Wire, Point, kernel.Curve) + kernel.VIEWS):
        return obj
    if type(obj).__module__.startswith("OCP"):
        raise gap(
            "occt-shape",
            f"an OpenCASCADE {type(obj).__name__} (made by a function not yet "
            "moved to this kernel)",
        )
    raise TypeError(f"A shape cannot hold a {type(obj).__name__}")


def _matrix_of(location: Location) -> kernel.Matrix4:
    """The 4x4 matrix of a Location"""
    return location._matrix.tolist()  # pylint: disable=protected-access


def _is_free_curve(value: Any) -> bool:
    """A free curve or wire: a value with no placement of its own in the kernel"""
    if isinstance(value, (kernel.Curve, kernel.sc.Wire)):
        return True
    return isinstance(value, kernel.Chain) and not any(
        isinstance(e, kernel.sc.Edge) for e in value
    )


def _location_of(value: Any) -> Location:
    """The Location a kernel value is placed at"""
    placement = kernel.placement_of(value)
    return Location() if placement is None else Location._from_matrix(placement)


def _translation(x: float, y: float, z: float) -> kernel.Matrix4:
    """The 4x4 matrix of a translation"""
    return [
        [1.0, 0.0, 0.0, float(x)],
        [0.0, 1.0, 0.0, float(y)],
        [0.0, 0.0, 1.0, float(z)],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _rotation_matrix(
    origin: VectorLike, direction: VectorLike, angle: float
) -> np.ndarray:
    """The 4x4 matrix of a rotation by ``angle`` radians about an axis"""
    # pylint: disable=import-outside-toplevel
    from build123d.geometry import _Trsf

    return _Trsf.from_axis_rotation(
        tuple(Vector(origin)), tuple(Vector(direction).normalized()), angle
    ).affine()


def _transformed_point(transformation: Matrix, point: VectorLike) -> Vector:
    """A point under a transformation"""
    return Vector(*kernel.transform_point(transformation._matrix, tuple(Vector(point))))


def _transformed_direction(transformation: Matrix, direction: VectorLike) -> Vector:
    """A unit direction under a transformation (its linear part)"""
    turned = kernel.transform_direction(
        transformation._matrix, tuple(Vector(direction))
    )
    return Vector(*turned).normalized()


def _iso_lengths(
    face: Any, uv_min: Any, uv_max: Any, samples: int = 32
) -> tuple[float, float]:
    """The lengths of a face's isoparametric curves through the middle of its
    parameter range: along u, then along v"""
    (u_min, v_min), (u_max, v_max) = uv_min, uv_max
    u_mid, v_mid = (u_min + u_max) * 0.5, (v_min + v_max) * 0.5

    def length(points: list) -> float:
        array = np.asarray(points)
        return float(np.linalg.norm(np.diff(array, axis=0), axis=1).sum())

    steps = np.linspace(0.0, 1.0, samples + 1)
    along_u = [face.point_at(u_min + t * (u_max - u_min), v_mid) for t in steps]
    along_v = [face.point_at(u_mid, v_min + t * (v_max - v_min)) for t in steps]
    return length(along_u), length(along_v)


def _kernel_call(function: Callable, *args: Any) -> Any:
    """Call the kernel"""
    return function(*args)


def _children_of(value: Any) -> list:
    """The values one level down, as a kernel's iterator gives them"""
    if isinstance(value, Group):
        return list(value.placed_items())
    kind = kernel.kind_of(value)
    if kind == "Solid":
        return kernel.entities(value, "Shell")
    if kind == "Shell":
        return kernel.entities(value, "Face")
    if kind == "Face":
        return kernel.entities(value, "Wire")
    if kind == "Wire":
        return kernel.wire_edges(value)
    if kind == "Edge":
        return kernel.entities(value, "Vertex")
    return []


def _distinct_copy(value: Any) -> Any:
    """A value with the same geometry that is not the same shape as ``value``"""
    if isinstance(value, Group):
        return Group((_distinct_copy(v) for v in value.items), value.placement)
    if isinstance(value, Chain):
        return Chain(_distinct_copy(e) for e in value)
    if isinstance(value, sc.Wire):
        return kernel.free_wire([c.moved(kernel.IDENTITY) for c in value.curves])
    if isinstance(value, Point):
        return Point(*value.base, value.placement)
    if isinstance(value, kernel.ShellView) and value.body.kind == "solid":
        # the shell of a solid stands alone only as a solid would, so the
        # copy is the same shell of a copy of the solid
        return _shell_of(value.body.moved(kernel.IDENTITY), value.index)
    if isinstance(value, kernel.VIEWS):
        value = kernel.to_free(value)
    if isinstance(value, (kernel.Body, kernel.Curve)):
        return value.moved(kernel.IDENTITY)
    return _distinct_copy(value)


def _shell_of(body: Any, index: int) -> Any:
    """The shell view of ``body`` with this index"""
    for shell in body.shells():
        if shell.index == index:
            return shell
    raise ValueError(f"the body has no shell {index}")


def _picklable(value: Any) -> Any:
    """A value that pickles: views are taken out of their bodies"""
    if isinstance(value, Group):
        return Group((_picklable(v) for v in value.items), value.placement)
    if isinstance(value, Chain):
        return Chain(_picklable(e) for e in value)
    if isinstance(value, sc.Wire):
        # pickles as itself (persistence registers it): a chain of its curves
        # would no longer share the vertices where the curves meet
        return value
    if isinstance(value, kernel.ShellView) and value.body.kind == "solid":
        # the shell of a solid pickles as the shell of its solid: taken out
        # of the solid it would be the solid itself
        return value
    if isinstance(value, kernel.VIEWS):
        return kernel.to_free(value)
    return value


def _area(value: Any) -> float:
    """The surface area of a value's faces"""
    if isinstance(value, Group):
        return sum(_area(v) for v in kernel.top_level(value))
    kind = kernel.kind_of(value)
    if isinstance(value, kernel.Body):
        return value.area()
    if kind == "Face":
        return kernel.face_view(value).area()
    if kind == "Shell":
        return sum(f.area() for f in kernel.entities(value, "Face"))
    return 0.0


def _gauss_points(count: int = 24) -> tuple[np.ndarray, np.ndarray]:
    return np.polynomial.legendre.leggauss(count)


def _integration_pieces(
    edge: Any, start: float, end: float, least: int = 8
) -> list[tuple[float, float]]:
    """The parameter ranges an edge's curve is integrated over: its knot
    spans, where the curve is smooth, each cut into equal parts so that
    there are at least ``least`` in all"""
    try:
        record = json.loads(kernel.to_free(edge).to_record_json())
        knots = record.get("curve", {}).get("knots") or []
    except (kernel.KernelError, ValueError, TypeError, AttributeError):
        knots = []
    inside = sorted({float(k) for k in knots if start < k < end})
    breaks = [start, *inside, end]
    spans = list(zip(breaks, breaks[1:]))
    cuts = max(1, -(-least // len(spans)))
    return [
        (low + (high - low) * i / cuts, low + (high - low) * (i + 1) / cuts)
        for low, high in spans
        for i in range(cuts)
    ]


def _edge_properties(edge: Any) -> tuple[float, np.ndarray]:
    """Length and centre of an edge's curve, integrated along its parameter
    span by span between its knots, where Gauss quadrature converges"""
    start, end = edge.interval
    nodes, weights = _gauss_points()
    length = 0.0
    moment = np.zeros(3)
    for low, high in _integration_pieces(edge, start, end):
        step = high - low
        for node, weight in zip(nodes, weights):
            t = low + (node + 1.0) * step / 2.0
            speed = float(np.linalg.norm(edge.derivative_at(t)))
            w = weight * speed * step / 2.0
            length += w
            moment += w * np.asarray(edge.point_at(t))
    return length, moment / length if length > 0 else np.asarray(edge.point_at(start))


def _mass_properties(value: Any) -> dict[str, Any]:
    """The kernel's mass properties of a value, by its dimension

    ``volume`` is the measure of the value's dimension (volume of solids, area
    of faces, length of edges), ``center`` its centroid and ``tensor`` (for
    solids only) its inertia tensor about the centroid.
    """
    if isinstance(value, Group):
        parts = [
            _mass_properties(v)
            for v in kernel.top_level(value)
            if kernel.kind_of(v) == "Solid"
        ]
        return _combined(parts)
    kind = kernel.kind_of(value)
    if kind == "Solid":
        return value.mass_properties()
    if kind in ("Face", "Shell"):
        faces = [value] if kind == "Face" else kernel.entities(value, "Face")
        parts = []
        for face in faces:
            view = kernel.face_view(face)
            parts.append(
                {"volume": view.area(), "center": view.center(), "tensor": None}
            )
        return _combined(parts)
    if kind in ("Edge", "Wire"):
        edges = [value] if kind == "Edge" else kernel.wire_edges(value)
        parts = []
        for edge in edges:
            length, center = _edge_properties(edge)
            parts.append({"volume": length, "center": center, "tensor": None})
        return _combined(parts)
    point = value.point if isinstance(value, (Point, kernel.VertexView)) else (0, 0, 0)
    return {"volume": 0.0, "center": point, "tensor": [[0.0] * 3 for _ in range(3)]}


def _combined(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """Mass properties of several parts together"""
    if len(parts) == 1:
        return parts[0]
    total = sum(p["volume"] for p in parts)
    if total == 0:
        return {
            "volume": 0.0,
            "center": (0.0, 0.0, 0.0),
            "tensor": [[0.0] * 3 for _ in range(3)],
        }
    center = sum(np.asarray(p["center"]) * p["volume"] for p in parts) / total
    if any(p["tensor"] is None for p in parts):
        tensor = None
    else:
        # parallel axis theorem: each part's tensor moved to the common centre
        tensor = np.zeros((3, 3))
        for p in parts:
            offset = np.asarray(p["center"]) - center
            tensor += np.asarray(p["tensor"]) + p["volume"] * (
                np.dot(offset, offset) * np.eye(3) - np.outer(offset, offset)
            )
        tensor = tensor.tolist()
    return {"volume": total, "center": tuple(center.tolist()), "tensor": tensor}


def _is_valid(value: Any) -> bool:
    """Does the kernel find no defect in a value"""
    if isinstance(value, kernel.Body):
        return bool(value.check().valid)
    if isinstance(value, kernel.VIEWS):
        return bool(value.body.check().valid)
    return True


def _is_manifold(value: Any) -> bool:
    """Is each edge of a value shared by exactly two of its faces"""
    kind = kernel.kind_of(value)
    if kind == "Vertex":
        return True
    if kind in ("Edge", "Wire"):
        return False
    faces = kernel.entities(value, "Face")
    views = [kernel.face_view(f) for f in faces]
    own = set(views)
    edges = kernel.entities(value, "Edge")
    if not edges:
        return False
    # how many times each edge bounds the faces: twice for a seam of one face
    uses: dict[Any, int] = {}
    for view in own:
        for loop in view.loops():
            for edge in loop:
                uses[edge] = uses.get(edge, 0) + 1
    return all(uses.get(edge, 0) == 2 for edge in edges)


def _is_planar_face(value: Any) -> bool:
    """Is a face's surface a plane"""
    return kernel.surface_type(value).kind == "plane"


def _solid_face_x_dir(view: Any, normal: Vector) -> Vector:
    """The x direction of ``Plane(face)`` for a planar face of a solid

    The kernel chooses the frames of the planes of a solid's faces for
    itself, so they are no guide to the direction a sketch on the face
    should run. OpenCASCADE's frames come from how the face was made: a
    cap of an extrusion has the x direction of the sketch, a side the
    direction of the line of the sketch that made it. Each straight edge
    of the face's outer loop runs along one of those, so x is the one of
    them that runs most along the body's own X axis (then Y, then Z),
    pointing along the axis it runs most along; a face with no straight edge takes the first of
    those axes that lies along the face, laid flat onto it. The sides of a
    box differ: OpenCASCADE runs them along Z.
    """
    placement = (
        np.eye(3)
        if view.body.placement is None
        else np.array(view.body.placement, dtype=float)[:3, :3]
    )
    axes = [Vector(*placement[:, column]).normalized() for column in range(3)]

    def leaning(direction: Vector) -> tuple[float, ...]:
        return tuple(round(abs(direction.dot(axis)), 9) for axis in axes)

    best: Vector | None = None
    loops = view.loops()
    for edge in loops[0] if loops else ():
        if kernel.curve_type(edge).kind != "line":
            continue
        low, high = edge.interval
        direction = Vector(*edge.point_at(high)) - Vector(*edge.point_at(low))
        if direction.length <= 1e-9:
            continue
        direction = direction.normalized()
        if best is None or leaning(direction) > leaning(best):
            best = direction
    if best is not None:
        along = max((best.dot(axis) for axis in axes), key=abs)
        return best if along > 0 else -best
    for axis in axes:
        flat = axis - normal * axis.dot(normal)
        if flat.length > 1e-6:
            return flat.normalized()
    raise ValueError("the face has no normal")


def _planar_face_normal(value: Any) -> Vector:
    """The outward normal of a planar face"""
    view = kernel.face_view(value)
    (u_min, _), (v_min, _) = view.uv_bounds()
    return Vector(*view.normal_at(u_min, v_min)).normalized()


def _edge_start(value: Any) -> tuple[Vector, Vector]:
    """Point and unit tangent at the start of an edge's curve"""
    start = value.interval[0]
    return Vector(*value.point_at(start)), Vector(*value.tangent_at(start)).normalized()


def _edge_is_planar(value: Any, normal: VectorLike, tolerance: float) -> bool:
    """Does an edge lie in a plane with this normal"""
    direction = np.asarray(tuple(Vector(normal).normalized()))
    found = kernel.curve_type(value)
    if found.kind == "line":
        return abs(float(np.dot(found.direction, direction))) <= tolerance
    if found.kind in ("circle", "ellipse"):
        return float(np.linalg.norm(np.cross(found.axis, direction))) <= tolerance
    start, end = value.interval
    heights = [
        float(np.dot(value.point_at(start + (end - start) * i / 16), direction))
        for i in range(17)
    ]
    return max(heights) - min(heights) <= tolerance


def _point_of(value: Any) -> tuple[float, float, float] | None:
    """The coordinates of a vertex value, or None for anything else"""
    if isinstance(value, (Point, kernel.VertexView)):
        return tuple(value.point)
    return None


def _distance(first: Any, second: Any) -> tuple[float, tuple, tuple]:
    """Minimal distance between two values, with the nearest points on each"""
    firsts = kernel.top_level(first)
    seconds = kernel.top_level(second)
    best: tuple[float, tuple, tuple] | None = None
    for a in firsts:
        for b in seconds:
            found = _distance_one(a, b)
            if best is None or found[0] < best[0]:
                best = found
    if best is None:
        raise ValueError("Cannot calculate distance to or from an empty shape")
    return best


def _distance_one(first: Any, second: Any) -> tuple[float, tuple, tuple]:
    first_point = _point_of(first)
    second_point = _point_of(second)
    if first_point is not None and second_point is not None:
        gap_ = float(np.linalg.norm(np.subtract(first_point, second_point)))
        return gap_, first_point, second_point
    if second_point is not None:
        found = _closest_point(first, second_point)
        return found[1], found[0], second_point
    if first_point is not None:
        found = _closest_point(second, first_point)
        return found[1], first_point, found[0]
    if kernel.dimension(first) == 1 or kernel.dimension(second) == 1:
        return _curve_distance(first, second)
    first_body = _as_body(first)
    second_body = _as_body(second)
    distance, here, there = first_body.distance_to(second_body)
    return distance, tuple(here), tuple(there)


def _curve_distance(first: Any, second: Any) -> tuple[float, tuple, tuple]:
    """The distance between values one of which is an edge or wire, found by
    sampling the curve and refining by projecting back and forth"""
    from . import _evaluate  # pylint: disable=import-outside-toplevel

    swap = kernel.dimension(first) != 1
    curve, other = (second, first) if swap else (first, second)
    candidates = []
    brackets = []
    for edge, _ in _evaluate.segments(curve):
        start, end = edge.interval
        params = np.linspace(start, end, 33)
        for index, t in enumerate(params):
            here = tuple(edge.point_at(float(t)))
            there, distance = _closest_point(other, here)
            candidates.append((distance, here, there))
            brackets.append(
                (edge, float(params[max(index - 1, 0)]), float(params[min(index + 1, 32)]))
            )
    order = sorted(range(len(candidates)), key=lambda i: candidates[i][0])
    best = candidates[order[0]]
    refined = []
    for i in order[:4]:
        # Minimising along the curve converges where projecting back and
        # forth crawls, as it does between nearly tangent curves
        edge, low, high = brackets[i]

        def separation(t: float, edge: Any = edge) -> float:
            return _closest_point(other, tuple(edge.point_at(t)))[1]

        found = minimize_scalar(
            separation, bounds=(low, high), method="bounded", options={"xatol": 1e-13}
        )
        here = tuple(edge.point_at(float(found.x)))
        there, distance = _closest_point(other, here)
        refined.append((distance, here, there))
        refined.append(candidates[i])
    for distance, here, there in refined:
        for _ in range(30):
            here, _d = _closest_point(curve, there)
            there, new_distance = _closest_point(other, here)
            if new_distance >= distance - 1e-12:
                distance = min(distance, new_distance)
                break
            distance = new_distance
        if distance < best[0]:
            best = (distance, tuple(here), tuple(there))
    distance, here, there = best
    return (distance, there, here) if swap else (distance, here, there)


def _as_body(value: Any) -> kernel.Body:
    if isinstance(value, kernel.Body):
        return value
    kind = kernel.kind_of(value)
    if kind in ("Face", "Shell"):
        return kernel.to_free(value)
    raise gap("distance", f"the distance from a {kind.lower()} to another shape")


def _closest_point(value: Any, point: tuple) -> tuple[tuple, float]:
    """The point of a value nearest ``point``, and its distance"""
    if isinstance(value, kernel.Body):
        found, distance = value.closest_point(point)
        return tuple(found), distance
    if isinstance(value, kernel.FaceView):
        # The face trimmed to its loops, searched whole: a local search from
        # the middle of a closed surface can stop at its far side
        try:
            found, distance = sc.face_closest_point(value.body, value.index, point)
            return tuple(found), distance
        except kernel.KernelError:
            pass
        # a face view's own closest point is its surface's, trim or no trim;
        # the face as a sheet of its own keeps to its boundary
        try:
            sheet = value.to_sheet()
        except KernelGapError:
            # the only face of a closed body (a sphere) has no boundary to
            # keep to: its surface's closest point is the face's
            found, _uv, distance = value.closest_point(point)
            return tuple(found), distance
        found, distance = sheet.closest_point(point)
        return tuple(found), distance
    if isinstance(value, (kernel.EdgeView, kernel.Curve)):
        found, _t, distance = value.closest_point(point)
        return tuple(found), distance
    if isinstance(value, kernel.WIRES):
        return min(
            (_closest_point(e, point) for e in kernel.wire_edges(value)),
            key=lambda f: f[1],
        )
    if isinstance(value, kernel.ShellView):
        return min(
            (_closest_point(f, point) for f in value.faces()), key=lambda f: f[1]
        )
    raise gap("distance", f"the distance to a {kernel.kind_of(value).lower()}")


def _boolean(
    args: list[Any], tools: list[Any], operation: str, records: list | None = None
) -> list[Any]:
    """The kernel's boolean of argument and tool values, as the values of its
    result: one body per solid, none for an empty result

    The record of what it did to the operands' sub-shapes, when the kernel
    keeps one, is appended to ``records`` if given.

    Raises:
        ValueError: the kernel could not do it, with the kernel's error as
            the cause
    """
    try:
        return _kernel_boolean(args, tools, operation, records)
    except KernelGapError:
        raise
    except kernel.KernelError as err:
        if _kernel_fault(err) or _invalid_result_of_valid(err, args + tools):
            raise gap(
                "boolean",
                f"the {operation} of these shapes, which the kernel failed on: "
                f"{_kernel_failure(err)}",
            ) from err
        raise ValueError(
            f"The {operation} of these shapes failed: {_kernel_failure(err)}"
        ) from err


#: Kernel failures inside its own algorithms, where OCCT gives a result: a
#: point classification that found no nearest point on a surface, a bare
#: status code from deep in the boolean
_FAULT_KINDS = frozenset({"NotOneFoot", "Status"})


def _invalid_result_of_valid(err: Exception, values: list[Any]) -> bool:
    """Did the kernel make a body that fails its own validity check out of
    operands that pass it: the boolean's fault, not its input's"""
    if getattr(err, "kind", None) != "NotSolidBecause":
        return False
    try:
        return all(_is_valid(value) for value in values)
    except kernel.KernelError:
        return False


def _kernel_fault(err: Exception) -> bool:
    """Did the kernel fail inside its own algorithm, rather than refuse its
    input: a defect it reports as its own, or a failure of one of its
    internal steps"""
    return getattr(err, "error_class", None) == "defect" or (
        getattr(err, "kind", None) in _FAULT_KINDS
    )


_REMEDIES = {
    "resize": "change the size",
    "change_input": "change the input",
    "unsupported": "not supported by the kernel",
    "more_fuel": "the kernel ran out of steps",
    "report": "a kernel defect, worth reporting with the input",
}


def _kernel_failure(err: Exception) -> str:
    """A kernel error in words: its message, the kernel's name for the
    failure, the kernel routine that failed and what to do about it"""
    kind = getattr(err, "kind", None)
    if kind is None:
        return str(err)
    where = [f"failure {kind}"]
    routine = getattr(err, "routine", None)
    if routine:
        code = getattr(err, "code", None)
        where.append(f"in {routine}" + ("" if code is None else f" (code {code})"))
    remedy = getattr(err, "remedy", None)
    if remedy is None:
        where.append("no remedy named")
    else:
        advice = _REMEDIES.get(remedy, remedy)
        change = getattr(err, "change", None)
        fit = getattr(err, "fit", None)
        if change:
            advice += f" ({change})"
        if fit:
            bound = str(fit.get("bound", "")).replace("_", " ")
            advice += f" ({fit.get('measure')} {bound} {fit.get('size'):g})"
        where.append(f"remedy: {advice}")
    return f"{err} [{'; '.join(where)}]"


def _cleaned(value: Any, records: list) -> Any:
    """A value with the faces of its solids that lie on one surface merged,
    or the value itself when nothing merges; the records of the merges are
    appended to ``records``"""
    if isinstance(value, Body):
        found = merged_faces(value)
        if found is not None:
            records.append(found[1])
            value = found[0]
        # a planar face's edges on one line or circle are made one, as
        # OCCT's UnifySameDomain joins them
        return _sheets.tidied_sheet(value)
    if isinstance(value, Group) and value.placement is None:
        items = [_cleaned(item, records) for item in value.items]
        if all(a is b for a, b in zip(items, value.items)):
            return value
        return Group(items)
    return value


def _tidied_sheets(values: list[Any], history: ShapeHistory) -> list[Any]:
    """Boolean results as OCCT's UnifySameDomain leaves a boolean: the faces
    on one surface merged (the kernel merges those the boolean made, not
    those its operands brought in unmerged) and each planar face's edges on
    one line or circle made one; what the tidying did is added to
    ``history``"""
    tidied = []
    for value in values:
        if isinstance(value, Body):
            found = merged_faces(value)
            if found is not None:
                history.merge(found[1])
                value = found[0]
        if isinstance(value, Body) and value.kind == "sheet":
            now = _sheets.tidied_sheet(value)
            if now is not value:
                history.merge(traced_rebuild(value, now))
                value = now
        tidied.append(value)
    return tidied


def _faces_joined(pieces: list[Any]) -> tuple[list[Any], Body] | None:
    """One-face sheets cut from the same faces, sewn into one body so that
    pieces meeting along a cut share its edge, as the pieces of a split do
    upstream: the face of the sewn body for each piece, in order, and the
    body; None when a piece is not a one-face sheet or the sewing changes a
    face"""
    if not all(
        isinstance(piece, Body) and piece.kind == "sheet" and len(piece.faces()) == 1
        for piece in pieces
    ):
        return None
    try:
        sewn, _closed, _open = sc.sew(pieces, 1e-6)
    except kernel.KernelError:
        return None
    faces = list(sewn.faces()) if sewn.kind == "sheet" else []
    if len(faces) != len(pieces):
        return None
    views = []
    for piece in pieces:
        face = piece.faces()[0]
        centre, area = np.asarray(face.center()), face.area()
        found = [
            view
            for view in faces
            if abs(view.area() - area) <= 1e-9 * max(1.0, area)
            and np.linalg.norm(np.asarray(view.center()) - centre)
            <= 1e-6 * max(1.0, area)
            and view not in views
        ]
        if not found:
            return None
        # sewing orients the faces alike; a piece turned over is not the same
        point = face.closest_point(tuple(centre))[0]
        normal, now = face.normal_at_point(point), found[0].normal_at_point(point)
        if normal is None or now is None or np.dot(normal, now) < 0.5:
            return None
        views.append(found[0])
    return views, sewn


def _held_bodies(value: Any) -> list[Body]:
    """The bodies in a value, placed, in order; none for other values"""
    if isinstance(value, Group):
        return [b for item in value.placed_items() for b in _held_bodies(item)]
    return [value] if isinstance(value, Body) else []


def _kernel_boolean(
    args: list[Any], tools: list[Any], operation: str, records: list | None = None
) -> list[Any]:
    if all(kernel.dimension(v) == 1 for v in args + tools):
        # edges and wires: split where they meet, on the curves themselves
        from .one_d import _curve_boolean  # pylint: disable=import-outside-toplevel

        return _curve_boolean(args, tools, operation)
    if all(kernel.dimension(v) == 1 for v in args) and all(
        kernel.dimension(v) in (2, 3) for v in tools
    ):
        # edges and wires against faces and solids: split where they enter
        # and leave
        # pylint: disable=import-outside-toplevel
        from .one_d import _curve_solid_boolean

        return _curve_solid_boolean(args, tools, operation)
    if (
        operation == "intersect"
        and all(kernel.dimension(v) in (2, 3) for v in args)
        and all(kernel.dimension(v) == 1 for v in tools)
    ):
        # pylint: disable=import-outside-toplevel
        from .one_d import _curve_solid_boolean

        return _curve_solid_boolean(tools, args, operation)
    arg_bodies = [b for v in args for b in kernel.bodies(v, operation)]
    tool_bodies = [b for v in tools for b in kernel.bodies(v, operation)]
    if records is None:
        found = _kernel_boolean_of(arg_bodies, tool_bodies, operation)
    else:
        found, history = recorded_boolean(arg_bodies, tool_bodies, operation)
        if not found and operation == "intersect" and _solid_and_sheet(
            arg_bodies, tool_bodies
        ):
            # the kernel finds the common part of a solid and a sheet only
            # with the sheet first
            found, history = recorded_boolean(tool_bodies, arg_bodies, operation)
            if not found:
                found = _kernel_boolean_of(arg_bodies, tool_bodies, operation)
        records.append(history)
    # planar faces keep the parameterisation of the face they came from
    placed = _sheets.like_first(found, arg_bodies + tool_bodies)
    if records is not None:
        for was, now in zip(found, placed):
            history.add_same(was, now)
            if isinstance(was, Body) and isinstance(now, Body):
                kernel.carry_renamed(was, now)
    return placed


def _solid_and_sheet(arg_bodies: list[Any], tool_bodies: list[Any]) -> bool:
    """Is one side of a boolean solids and the other sheets"""
    kinds = [{b.kind for b in bodies} for bodies in (arg_bodies, tool_bodies)]
    return {frozenset(k) for k in kinds} == {frozenset({"solid"}), frozenset({"sheet"})}


def _kernel_boolean_of(
    arg_bodies: list[Any], tool_bodies: list[Any], operation: str
) -> list[Any]:
    if operation == "fuse":
        everything = arg_bodies + tool_bodies
        if len(everything) == 1:
            return kernel.result_values(everything[0])
        return kernel.result_values(sc.fuse(everything[0], *everything[1:]))
    if operation == "cut":
        found = []
        for body in arg_bodies:
            found.extend(kernel.result_values(sc.cut(body, *tool_bodies)))
        return found
    if operation == "intersect":
        if not arg_bodies or not tool_bodies:
            return []
        first = arg_bodies[0] if len(arg_bodies) == 1 else sc.fuse(*arg_bodies)
        second = tool_bodies[0] if len(tool_bodies) == 1 else sc.fuse(*tool_bodies)
        found = kernel.result_values(sc.intersect(first, second))
        if not found and first.kind == "solid" and second.kind == "sheet":
            # the kernel finds the common part only with the sheet first
            found = kernel.result_values(sc.intersect(second, first))
        if not found:
            # a sheet on a solid's face in its plane
            found = _sheets.common_on_boundary(first, second)
        return found
    raise ValueError(f"Unknown boolean operation {operation}")


# ---- kernel-neutral forms of the helpers the topology modules share ----


def _topods_area(shape: Any) -> float:
    """The surface area of a value's faces"""
    return _area(shape)


def _topods_entities(shape: Any, topo_type: Shapes) -> list[Any]:
    """The sub-shapes of topo_type in a kernel value"""
    return kernel.entities(shape, topo_type)


def downcast(obj: Any) -> Any:
    """A kernel value as its own type: kernel values always are"""
    return obj


def fix(obj: Any) -> Any:
    """Heal a kernel value: not supported by this kernel yet"""
    raise gap("heal", "fixing an invalid shape")


def get_top_level_topods_shapes(value: Any) -> list[Any]:
    """The values in a compound that are not compounds, however deeply nested"""
    if value is None:
        return []
    return kernel.top_level(value)


def shapetype(obj: Any) -> str:
    """The shape type name of a kernel value ("Solid", "Face", ...)"""
    if obj is None:
        raise ValueError("Null TopoDS_Shape object")
    return kernel.kind_of(obj)


def topods_dim(topods: Any) -> int | None:
    """Return the dimension of a kernel value"""
    return kernel.dimension(topods)


def unwrap_topods_compound(compound: Any, fully: bool = True) -> Any:
    """Strip unnecessary compound wrappers

    Args:
        compound: the compound value to unwrap
        fully (bool, optional): return base value without any compound
            wrappers (otherwise one compound is left). Defaults to True.
    """
    return kernel.unwrap(compound, fully)


def _make_topods_compound_from_shapes(values: Iterable[Any | None]) -> Group:
    """A compound of kernel values"""
    return Group(v for v in values if v is not None)


# ---- the geometry module's hooks into the topology layer ----


def _bounds(value: Any, optimal: bool) -> tuple[np.ndarray, np.ndarray] | None:
    """The axis aligned bounds of a kernel value, or None if it holds nothing"""
    if kernel.is_empty(value):
        return None
    if isinstance(value, Group):
        found = [_bounds(v, optimal) for v in kernel.top_level(value)]
        found = [f for f in found if f is not None]
        if not found:
            return None
        return (
            np.min([f[0] for f in found], axis=0),
            np.max([f[1] for f in found], axis=0),
        )
    if isinstance(value, kernel.Body):
        low, high = value.bounding_box(optimal)
        return np.asarray(low), np.asarray(high)
    if isinstance(value, kernel.FaceView):
        low, high = value.bounding_box()
        return np.asarray(low), np.asarray(high)
    if isinstance(value, (kernel.ShellView,) + kernel.WIRES):
        parts = (
            value.faces()
            if isinstance(value, kernel.ShellView)
            else kernel.wire_edges(value)
        )
        found = [_bounds(p, optimal) for p in parts]
        return (
            np.min([f[0] for f in found], axis=0),
            np.max([f[1] for f in found], axis=0),
        )
    if isinstance(value, (kernel.EdgeView, kernel.Curve)):
        return _curve_bounds(value)
    point = _point_of(value)
    if point is not None:
        return np.asarray(point), np.asarray(point)
    raise ValueError(f"No bounds for {type(value).__name__}")


def _hull_points(value: Any) -> np.ndarray:
    """Points on a kernel value: its vertices, samples along its edges and
    the nodes of its faces' meshes"""
    points: list = []
    for item in kernel.top_level(value):
        if isinstance(item, Body):
            points.extend(sc.tessellate(item).positions)
        elif isinstance(item, (kernel.FaceView, kernel.ShellView)):
            faces = [item] if isinstance(item, kernel.FaceView) else item.faces()
            mesh = sc.tessellate(item.body)
            wanted = {face.index for face in faces}
            for triangle, face in zip(mesh.triangles, mesh.triangle_faces):
                if face in wanted:
                    points.extend(mesh.positions[i] for i in triangle)
        point = _point_of(item)
        if point is not None:
            points.append(point)
    if not kernel.is_empty(value):
        for edge in kernel.entities(value, "Edge"):
            start, end = edge.interval
            points.extend(edge.point_at(float(t)) for t in np.linspace(start, end, 17))
    return np.asarray(points, dtype=float).reshape(-1, 3)


def _min_area_rectangle(points: np.ndarray) -> float:
    """The angle of the smallest rectangle around 2D points, from their
    convex hull's edges"""
    pts = sorted({(round(x, 12), round(y, 12)) for x, y in points})
    if len(pts) < 3:
        if len(pts) == 2:
            (x0, y0), (x1, y1) = pts
            return float(np.arctan2(y1 - y0, x1 - x0))
        return 0.0

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = np.asarray(lower[:-1] + upper[:-1])
    best = (inf, 0.0)
    for i in range(len(hull)):
        d = hull[(i + 1) % len(hull)] - hull[i]
        angle = float(np.arctan2(d[1], d[0]))
        c, s_ = np.cos(angle), np.sin(angle)
        u = hull @ np.array([c, s_])
        v = hull @ np.array([-s_, c])
        area = (u.max() - u.min()) * (v.max() - v.min())
        if area < best[0] - 1e-12:
            best = (area, angle)
    return best[1]


def _frame(z_dir: np.ndarray, x_hint: np.ndarray | None = None) -> np.ndarray:
    """An orthonormal frame (rows x, y, z) with the given z"""
    z_dir = z_dir / np.linalg.norm(z_dir)
    if x_hint is None or np.linalg.norm(np.cross(z_dir, x_hint)) < 1e-9:
        x_hint = np.eye(3)[int(np.argmin(np.abs(z_dir)))]
    x_dir = x_hint - z_dir * (x_hint @ z_dir)
    x_dir /= np.linalg.norm(x_dir)
    return np.array([x_dir, np.cross(z_dir, x_dir), z_dir])


def _oriented_bounds(value: Any):
    """The smallest box found around a kernel value, as (center, x, y, z,
    half sizes) with the axes ordered from the longest extent, or None for
    nothing

    The candidate orientations are the value's principal axes, the normals of
    its planar faces and the directions of its straight edges, each with the
    smallest rectangle around the value seen along it; the box is then
    measured exactly in the best of them.
    """
    if kernel.is_empty(value):
        return None
    points = _hull_points(value)
    if len(points) == 0:
        return None
    centered = points - points.mean(axis=0)
    directions = list(np.linalg.eigh(centered.T @ centered)[1].T)
    if not kernel.is_empty(value):
        for face in kernel.entities(value, "Face"):
            view = kernel.face_view(face)
            if kernel.surface_type(view).kind == "plane":
                (u0, u1), (v0, v1) = view.uv_bounds()
                directions.append(
                    np.asarray(view.normal_at((u0 + u1) / 2, (v0 + v1) / 2))
                )
        for edge in kernel.entities(value, "Edge"):
            start, end = edge.interval
            chord = np.subtract(edge.point_at(end), edge.point_at(start))
            if np.linalg.norm(chord) > 1e-9:
                directions.append(chord)
    unique: list[np.ndarray] = []
    for direction in directions:
        length = np.linalg.norm(direction)
        if length < 1e-12:
            continue
        direction = np.asarray(direction, dtype=float) / length
        if all(abs(direction @ u) < 1 - 1e-9 for u in unique):
            unique.append(direction)
        if len(unique) >= 48:
            break
    diagonal = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
    pad = max(diagonal, 1.0) * 1e-7

    def measure(frame: np.ndarray) -> float:
        local = points @ frame.T
        extents = local.max(axis=0) - local.min(axis=0)
        return float(np.prod(extents + pad))

    best = (inf, np.eye(3))
    for direction in unique:
        frame = _frame(direction)
        local = points @ frame.T
        angle = _min_area_rectangle(local[:, :2])
        x_hint = np.cos(angle) * frame[0] + np.sin(angle) * frame[1]
        frame = _frame(direction, x_hint)
        size = measure(frame)
        if size < best[0] * (1 - 1e-9):
            best = (size, frame)
    frame = best[1]

    # measured exactly in the chosen frame
    to_local = np.eye(4)
    to_local[:3, :3] = frame
    try:
        exact = _bounds(kernel.moved(value, to_local.tolist()), True)
    except KernelGapError:
        exact = None
    if exact is None:
        local = points @ frame.T
        low, high = local.min(axis=0), local.max(axis=0)
    else:
        low, high = exact
    half = (np.asarray(high) - np.asarray(low)) / 2
    center = frame.T @ ((np.asarray(high) + np.asarray(low)) / 2)
    order = np.argsort(-half, kind="stable")
    axes = frame[order]
    if np.linalg.det(axes) < 0:
        axes[2] = -axes[2]
    half = np.maximum(half[order], 0.0)
    return (
        tuple(center.tolist()),
        tuple(axes[0].tolist()),
        tuple(axes[1].tolist()),
        tuple(axes[2].tolist()),
        tuple(half.tolist()),
    )


def _curve_bounds(curve: Any) -> tuple[np.ndarray, np.ndarray]:
    """The bounds of an edge's curve: its ends, and each coordinate's extremes
    found from samples and refined by golden-section search"""
    start, end = curve.interval
    count = 64
    params = np.linspace(start, end, count + 1)
    points = np.asarray([curve.point_at(t) for t in params])
    low = points.min(axis=0)
    high = points.max(axis=0)
    ratio = (5**0.5 - 1) / 2
    for axis in range(3):
        for sign, best in ((1.0, low), (-1.0, high)):
            index = int(np.argmin(sign * points[:, axis]))
            a = params[max(index - 1, 0)]
            b = params[min(index + 1, count)]

            def height(t: float) -> float:
                return sign * curve.point_at(t)[axis]

            c = b - ratio * (b - a)
            d = a + ratio * (b - a)
            for _ in range(60):
                if height(c) < height(d):
                    b = d
                else:
                    a = c
                c = b - ratio * (b - a)
                d = a + ratio * (b - a)
            value = curve.point_at((a + b) / 2)[axis]
            if sign > 0:
                best[axis] = min(best[axis], value)
            else:
                best[axis] = max(best[axis], value)
    return low, high


class _TopologyHooks(TopologyHooks):
    """What the geometry classes ask of shapes, answered by the kernel"""

    def bounding_box(self, shape: Any, optimal: bool):
        value = shape.wrapped if isinstance(shape, Shape) else shape
        found = _bounds(value, optimal)
        if found is None:
            return None
        return tuple(found[0].tolist()), tuple(found[1].tolist()), 0.0

    def oriented_bounding_box(self, shape: Any):
        value = shape.wrapped if isinstance(shape, Shape) else shape
        return _oriented_bounds(value)

    def edge_start(self, edge: Any):
        if kernel.kind_of(edge.wrapped) != "Edge":
            raise ValueError(f"Invalid edge argument: {edge}")
        point, tangent = _edge_start(edge.wrapped)
        return tuple(point), tuple(tangent)

    def planar_face_frame(self, face: Any):
        view = kernel.face_view(face.wrapped)
        found = kernel.surface_type(face.wrapped)
        normal = _planar_face_normal(face.wrapped)
        if view.body.kind == "solid":
            x_dir = _solid_face_x_dir(view, normal)
        elif found.x_axis is not None:
            x_dir = Vector(*found.x_axis)
        else:
            (u_min, u_max), (v_min, v_max) = view.uv_bounds()
            u_mid, v_mid = (u_min + u_max) / 2, (v_min + v_max) / 2
            step = (u_max - u_min) * 1e-3
            x_dir = Vector(*view.point_at(u_mid + step, v_mid)) - Vector(
                *view.point_at(u_mid, v_mid)
            )
        return tuple(face.center()), tuple(x_dir.normalized()), tuple(normal)

    def face_normal(self, face: Any):
        view = kernel.face_view(face)
        _point, (u, v), _distance = view.closest_point((0.0, 0.0, 0.0))
        return tuple(view.normal_at(u, v))

    def transformed_shape(self, shape: Any, matrix: Matrix) -> Any:
        return shape.moved(Location._from_matrix(matrix._matrix))


set_topology_hooks(_TopologyHooks())

