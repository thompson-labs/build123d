"""
build123d topology

name: utils.py
by:   Gumyr
date: January 07, 2025

desc:

This module provides utility functions and helper classes for the build123d CAD library, enabling
advanced geometric operations and facilitating the use of the OpenCascade CAD kernel. It complements
the core library by offering reusable and modular tools for manipulating shapes, performing Boolean
operations, and validating geometry.

Key Features:
- **Geometric Utilities**:
  - `polar`: Converts polar coordinates to Cartesian.
  - `tuplify`: Normalizes inputs into consistent tuples.
  - `find_max_dimension`: Computes the maximum bounding dimension of shapes.

- **Shape Creation**:
  - `_make_loft`: Creates lofted shapes from wires and vertices.
  - `_make_topods_compound_from_shapes`: Constructs compounds from multiple shapes.
  - `_make_topods_face_from_wires`: Generates planar faces with optional holes.

- **Boolean Operations**:
  - `new_edges`: Identifies newly created edges from combined shapes.

- **Enhanced Math**:
  - `isclose_b`: Overrides `math.isclose` with a stricter absolute tolerance.

This module is a critical component of build123d, supporting complex CAD workflows and geometric
transformations while maintaining a clean, extensible API.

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

from math import radians, sin, cos, isclose
from typing import Any, TYPE_CHECKING

from collections.abc import Iterable

import numpy as np

from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections
from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCP.TopAbs import TopAbs_ShapeEnum
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import (
    TopoDS_Face,
    TopoDS_Shape,
    TopoDS_Shell,
    TopoDS_Vertex,
    TopoDS_Edge,
    TopoDS_Wire,
)
from build123d.geometry import TOLERANCE, Vector, VectorLike

from . import _evaluate as _ev
from . import _kernel as kernel
from . import _sheets
from ._occt import (
    downcast,
    _make_topods_compound_from_shapes,
)
from .shape_core import Shape, ShapeList, _bounds, _closest_point

if TYPE_CHECKING:  # pragma: no cover
    from .zero_d import Vertex  # pylint: disable=R0801
    from .one_d import Edge, Wire  # pylint: disable=R0801


def _topods_face_position(face: Any, u: float, v: float) -> Vector:
    """The point of a face value at normalized (u, v), each from 0 to 1 across
    the face's own parameter range."""
    return Vector(*_ev.face_point(face, u, v))


def _topods_face_normal(face: Any, u: float = 0.5, v: float = 0.5) -> Vector:
    """The unit normal of a face value at normalized (u, v), with the face's
    own orientation."""
    return Vector(*_ev.face_normal(face, u, v)).normalized()


def _topods_face_center(face: Any) -> Vector:
    """The centre of mass of a face value's area."""
    return Vector(*kernel.face_view(face).center())


def _topods_point_on_face(
    face: Any, point: VectorLike, tolerance: float = TOLERANCE
) -> bool:
    """Whether a point lies on a face value, its boundary included, within a
    tolerance."""
    return kernel.face_view(face).project_point(tuple(Vector(point)), tolerance) is not None


def _make_topods_shell(faces: Iterable[Any], tolerance: float = TOLERANCE) -> Any:
    """One shell from face values: a single face as a sheet of its own, or
    several sewn together.

    Args:
        faces (Iterable): the face values of the shell
        tolerance (float, optional): largest gap between edges that are sewn
            as one. Defaults to TOLERANCE.

    Raises:
        ValueError: no faces, or faces that do not sew into one shell
    """
    faces = list(faces)
    if not faces:
        raise ValueError("a shell needs at least one face")
    if len(faces) == 1:
        return kernel.to_free(faces[0])
    sewn = _sheets.sew(faces, tolerance)
    if len(sewn.shells()) != 1:
        raise ValueError("the faces do not sew into one connected shell")
    return sewn


def _same_edge_anywhere(first: Any, second: Any) -> bool:
    """Are two edge values the same edge of one kernel body, wherever each
    copy of the body has been moved to"""
    if first == second:
        return True
    return (
        isinstance(first, kernel.EdgeView)
        and isinstance(second, kernel.EdgeView)
        and first.index == second.index
        and first.body.shares_kernel_body(second.body)
    )


def _topods_material_side(face: Any, edge: Any) -> Vector:
    """The direction into a face's material across one of its edges.

    A valid face keeps its material on the left of every loop as it walks
    it, holes included, so the face's normal crossed with the edge's tangent,
    both taken at the edge's middle and the tangent as the face walks the
    edge, points into the material. The edge is found in the face by
    identity, or failing that by where its middle is.

    Raises:
        ValueError: the edge is not an edge of the face
    """
    view = kernel.face_view(face)
    given = kernel.to_free(edge) if not isinstance(edge, kernel.Curve) else edge
    start, end = given.interval
    given_middle = np.asarray(given.point_at((start + end) / 2))
    for loop in _sheets.oriented_loops(view):
        for occurrence, curve in loop:
            low, high = curve.interval
            middle = (low + high) / 2
            point = np.asarray(curve.point_at(middle))
            if (
                not _same_edge_anywhere(occurrence, edge)
                and np.linalg.norm(point - given_middle) > TOLERANCE
            ):
                continue
            tangent = Vector(*curve.derivative_at(middle)).normalized()
            normal = view.normal_at_point(tuple(point))
            if normal is None:
                break
            return Vector(*normal).cross(tangent)
    raise ValueError("the edge is not an edge of the face")


def _extrude_topods_shape(obj: TopoDS_Shape, direction: VectorLike) -> TopoDS_Shape:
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
        TopoDS_Shape: extruded shape
    """
    if kernel.is_value(obj):
        raise kernel.gap("extrude", "extruding a shape")
    direction = Vector(direction)

    if obj is None or not isinstance(
        obj,
        (TopoDS_Vertex, TopoDS_Edge, TopoDS_Wire, TopoDS_Face, TopoDS_Shell),
    ):
        raise ValueError(f"extrude not supported for {type(obj)}")

    prism_builder = BRepPrimAPI_MakePrism(obj, direction.wrapped)
    extrusion = downcast(prism_builder.Shape())
    shape_type = extrusion.ShapeType()
    if shape_type == TopAbs_ShapeEnum.TopAbs_COMPSOLID:
        solids = []
        explorer = TopExp_Explorer(extrusion, TopAbs_ShapeEnum.TopAbs_SOLID)
        while explorer.More():
            solids.append(downcast(explorer.Current()))
            explorer.Next()
        extrusion = _make_topods_compound_from_shapes(solids)
    return extrusion


def _make_loft(
    objs: Iterable[Vertex | Wire],
    filled: bool,
    ruled: bool = False,
) -> TopoDS_Shape:
    """make loft

    Makes a loft from a list of wires and vertices. Vertices can appear only at the
    beginning or end of the list, but cannot appear consecutively within the list
    nor between wires.

    Args:
        objs (Iterable[Vertex | Wire]): section perimeters, optionally starting or
            ending with a vertex
        filled (bool): make a Solid rather than a Shell
        ruled (bool, optional): stepped or smooth. Defaults to False (smooth).

    Raises:
        ValueError: Too few wires

    Returns:
        TopoDS_Shape: Lofted object
    """
    objs = list(objs)  # To determine its length
    if len(objs) < 2:
        raise ValueError("More than one wire is required")
    vertices = [obj for obj in objs if isinstance(obj.wrapped, TopoDS_Vertex)]
    vertex_count = len(vertices)

    if vertex_count > 2:
        raise ValueError("Only two vertices are allowed")

    if vertex_count == 1 and not (
        isinstance(objs[0].wrapped, TopoDS_Vertex)
        or isinstance(objs[-1].wrapped, TopoDS_Vertex)
    ):
        raise ValueError(
            "The vertex must be either at the beginning or end of the list"
        )

    if vertex_count == 2:
        if len(objs) == 2:
            raise ValueError(
                "You can't have only 2 vertices to loft; try adding some wires"
            )
        if not (
            isinstance(objs[0].wrapped, TopoDS_Vertex)
            and isinstance(objs[-1].wrapped, TopoDS_Vertex)
        ):
            raise ValueError(
                "The vertices must be at the beginning and end of the list"
            )

    loft_builder = BRepOffsetAPI_ThruSections(filled, ruled)

    for obj in objs:
        if isinstance(obj.wrapped, TopoDS_Vertex):
            loft_builder.AddVertex(obj.wrapped)
        elif isinstance(obj.wrapped, TopoDS_Wire):
            loft_builder.AddWire(obj.wrapped)

    loft_builder.Build()

    return loft_builder.Shape()


def _make_topods_face_from_wires(
    outer_wire: Any, inner_wires: Iterable[Any] | None = None
) -> Any:
    """_make_topods_face_from_wires

    Makes a planar face from one or more wire values

    Args:
        outer_wire: closed perimeter wire
        inner_wires (Iterable, optional): holes. Defaults to None.

    Raises:
        ValueError: outer wire not closed
        ValueError: wires not planar
        ValueError: inner wire not closed
        ValueError: internal error

    Returns:
        a one-face sheet: planar face potentially with holes
    """
    return _sheets.planar_face(outer_wire, list(inner_wires or []))


def _make_topods_face_on_surface(
    surface_face: Any,
    outer_wire: Any,
    inner_wires: Iterable[Any] | None = None,
) -> Any:
    """A face on the surface of the face value ``surface_face`` bounded by
    wires lying on it.

    Raises:
        ValueError: a wire is not closed
        RuntimeError: the wires do not bound a face on the surface
    """
    return _sheets.face_on_surface(surface_face, outer_wire, list(inner_wires or []))


def delta(shapes_one: Iterable[Shape], shapes_two: Iterable[Shape]) -> list[Shape]:
    """Compare the OCCT objects of each list and return the differences"""
    shapes_one = list(shapes_one)
    shapes_two = list(shapes_two)
    occt_one = {shape.wrapped for shape in shapes_one}
    occt_two = {shape.wrapped for shape in shapes_two}
    occt_delta = list(occt_one - occt_two)

    all_shapes = []
    for shapes in [shapes_one, shapes_two]:
        all_shapes.extend(shapes if isinstance(shapes, list) else [*shapes])
    shape_delta = [shape for shape in all_shapes if shape.wrapped in occt_delta]
    return shape_delta


def find_max_dimension(shapes: Shape | Iterable[Shape]) -> float:
    """Return the maximum dimension of one or more shapes"""
    shapes = shapes if isinstance(shapes, Iterable) else [shapes]
    bounds = _bounds(kernel.Group(s.wrapped for s in shapes if not s.is_empty), True)
    if bounds is None:
        return 0.0
    return float(np.linalg.norm(bounds[1] - bounds[0]))


def isclose_b(x: float, y: float, rel_tol=1e-9, abs_tol=1e-14) -> bool:
    """Determine whether two floating point numbers are close in value.
    Overridden abs_tol default for the math.isclose function.

    Args:
        x (float): First value to compare
        y (float): Second value to compare
        rel_tol (float, optional): Maximum difference for being considered "close",
            relative to the magnitude of the input values. Defaults to 1e-9.
        abs_tol (float, optional): Maximum difference for being considered "close",
            regardless of the magnitude of the input values. Defaults to 1e-14
            (unlike math.isclose which defaults to zero).

    Returns: True if a is close in value to b, and False otherwise.
    """
    return isclose(x, y, rel_tol=rel_tol, abs_tol=abs_tol)


def new_edges(*objects: Shape, combined: Shape) -> ShapeList[Edge]:
    """new_edges

    Given a sequence of shapes and the combination of those shapes, find the newly added edges

    Args:
        objects (Shape): sequence of shapes
        combined (Shape): result of the combination of objects

    Returns:
        ShapeList[Edge]: new edges
    """
    # An edge of the combination is new unless it runs along an edge of
    # one of the objects: test a few points along it against those edges.
    originals = [e.wrapped for obj in objects for e in obj.edges() if not e.is_empty]
    edges = []
    for edge in combined.edges():
        if edge.is_empty:
            continue
        samples = [edge.position_at(t) for t in (0.25, 0.5, 0.75)]
        if not any(
            all(_closest_point(original, tuple(p))[1] <= TOLERANCE for p in samples)
            for original in originals
        ):
            edge.topo_parent = combined
            edges.append(edge)

    return ShapeList(edges)


def polar(length: float, angle: float) -> tuple[float, float]:
    """Convert polar coordinates into cartesian coordinates"""
    return (length * cos(radians(angle)), length * sin(radians(angle)))


def tuplify(obj: Any, dim: int) -> tuple | None:
    """Create a size tuple"""
    if obj is None:
        result = None
    elif isinstance(obj, (tuple, list)):
        result = tuple(obj)
    else:
        result = tuple([obj] * dim)
    return result


def unwrapped_shapetype(obj: Shape) -> str:
    """Return the kind of a Shape's value, looking inside a compound of one kind"""
    if isinstance(obj.wrapped, kernel.Group):
        kinds = {kernel.kind_of(o.wrapped) for o in obj}
        if len(kinds) == 1:
            return kinds.pop()
    return kernel.kind_of(obj.wrapped)
