"""
build123d topology

name: _kernel.py

desc:
    The seam between build123d's topology layer and its kernel, solidcore,
    reached through the ``solidcore_py`` binding. This module says what a
    shape's ``wrapped`` value is, and gives the operations every topology
    module needs on those values: their kind, their sub-shapes, placing them,
    splitting a result into its solids, and the kernel's errors.

    ``Shape.wrapped`` holds one of these kernel values (see port/DESIGN.md):

    ==================  ===================================================
    Shape               wrapped
    ==================  ===================================================
    Solid               ``solidcore_py.Body`` of kind "solid", one lump
    Shell               ``solidcore_py.Shell`` view, or a sheet ``Body``
                        with several faces
    Face                ``solidcore_py.Face`` view, or a sheet ``Body``
                        with one face
    Wire                :class:`Chain` of a body's edge views, or a binding ``Wire``
    Edge                ``solidcore_py.Edge`` view, or a free
                        ``solidcore_py.Curve``
    Vertex              ``solidcore_py.Vertex`` view, or a free
                        :class:`Point`
    Compound            :class:`Group`: kernel values with a placement
    the empty shape     the empty :class:`Group`
    ==================  ===================================================

license:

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

from dataclasses import dataclass
import json
import math
import types
import weakref
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import solidcore_py as sc
from solidcore_py import (  # re-exported for the topology modules
    Body,
    Curve,
    EmptyResultError,
    KernelArgumentError,
    KernelDefectError,
    KernelError,
    KernelGapError,
    KernelRefusalError,
)

__all__ = [
    "BlendGapError",
    "Body",
    "Chain",
    "Curve",
    "EmptyResultError",
    "Group",
    "KernelArgumentError",
    "KernelDefectError",
    "KernelError",
    "KernelGapError",
    "KernelRefusalError",
    "Point",
    "sc",
]

# Recognised surface and curve types are proved within this distance (model
# units). A chamfer on a circular rim is a cone the kernel stores as a spline
# and proves conical at about 3e-5, so the default of the binding, 1e-6, is too
# tight for GeomType; 1e-4 is still far below any feature a model draws.
GEOM_TYPE_TOLERANCE = 1e-4

Matrix4 = list[list[float]]

FaceView = sc.Face
EdgeView = sc.Edge
VertexView = sc.Vertex
ShellView = sc.Shell
VIEWS = (sc.Face, sc.Edge, sc.Vertex, sc.Shell)


def gap(gap_id: str, what: str) -> KernelGapError:
    """The error for a request the kernel (or this port) does not support yet

    Args:
        gap_id: the short name of the missing capability, e.g. ``"curves"``
        what: what was asked for, in words

    Returns:
        KernelGapError: to be raised by the caller
    """
    error = KernelGapError(f"{what} is not supported on this kernel yet [{gap_id}]")
    error.operation = gap_id
    error.kind = "Gap"
    error.detail = what
    error.remedy = "unsupported"
    return error


class BlendGapError(KernelGapError, ValueError):
    """A fillet or chamfer that fails whatever its size

    Raised by ``fillet`` and ``chamfer`` when the blend also fails at much
    smaller sizes, or when none of the edges given has a crease to blend, so
    that a smaller radius or length will not help. It is a ``ValueError``,
    as the failure of a blend that is too large is, and a
    ``KernelGapError``: what the kernel cannot build here does not depend on
    the size asked.
    """


def blend_gap(gap_id: str, message: str, change: str = "edges") -> BlendGapError:
    """The error for a fillet or chamfer that fails whatever its size

    Args:
        gap_id: the short name of the failure, e.g. ``"blend-any-size"``
        message: the whole message, ending with what to try instead
        change: which part of the input to change

    Returns:
        BlendGapError: to be raised by the caller
    """
    error = BlendGapError(f"{message} [{gap_id}]")
    error.operation = gap_id
    error.kind = "Gap"
    error.detail = message
    error.remedy = "change_input"
    error.change = change
    return error


# ---- placements ----

IDENTITY: Matrix4 = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
]


def as_matrix(matrix: Any) -> Matrix4:
    """A 4x4 row-major matrix as nested lists of floats"""
    rows = np.asarray(matrix, dtype=float)
    if rows.shape == (3, 4):
        rows = np.vstack([rows, [0.0, 0.0, 0.0, 1.0]])
    return rows.tolist()


def compose(first: Matrix4 | None, then: Matrix4 | None) -> Matrix4 | None:
    """The placement ``then @ first``: ``first`` applied, then ``then``"""
    if first is None:
        return then
    if then is None:
        return first
    return (np.asarray(then) @ np.asarray(first)).tolist()


def inverse(matrix: Matrix4 | None) -> Matrix4 | None:
    """The inverse placement"""
    if matrix is None:
        return None
    return np.linalg.inv(np.asarray(matrix)).tolist()


def is_identity(matrix: Matrix4 | None, tolerance: float = 1e-12) -> bool:
    """Is a placement the identity (or none)"""
    return matrix is None or bool(
        np.allclose(np.asarray(matrix), IDENTITY, rtol=0.0, atol=tolerance)
    )


def is_rigid(matrix: Matrix4 | None, tolerance: float = 1e-9) -> bool:
    """Is a placement a rotation and translation, with no scale or reflection"""
    if matrix is None:
        return True
    rotation = np.asarray(matrix)[:3, :3]
    return bool(
        np.allclose(rotation @ rotation.T, np.eye(3), atol=tolerance)
        and np.linalg.det(rotation) > 0
    )


def transform_point(matrix: Matrix4 | None, point: Sequence[float]) -> tuple:
    """A point placed by a matrix"""
    if matrix is None:
        return tuple(float(c) for c in point)
    m = np.asarray(matrix)
    return tuple((m[:3, :3] @ np.asarray(point, dtype=float) + m[:3, 3]).tolist())


def transform_direction(matrix: Matrix4 | None, direction: Sequence[float]) -> tuple:
    """A direction turned by a matrix (no translation)"""
    if matrix is None:
        return tuple(float(c) for c in direction)
    m = np.asarray(matrix)
    return tuple((m[:3, :3] @ np.asarray(direction, dtype=float)).tolist())


# ---- kernel values with no kernel object ----


class Point:
    """A free vertex: a point in space, not part of any body

    Like a body, a point keeps a placement: ``base`` is where it was made and
    ``placement`` where it has been moved since, so a moved vertex keeps its
    location as well as its position. ``xyz`` (and ``point``) is the placed
    position.

    Compares and hashes by identity, like the vertices of a body: two
    vertices made at the same place are two vertices.
    """

    __slots__ = ("base", "placement", "xyz", "__weakref__")

    def __init__(self, x: float, y: float, z: float, placement: Matrix4 | None = None):
        self.base = (float(x), float(y), float(z))
        self.placement = None if is_identity(placement) else placement
        self.xyz = (
            self.base
            if self.placement is None
            else tuple(float(c) for c in transform_point(self.placement, self.base))
        )

    @property
    def point(self) -> tuple[float, float, float]:
        """The coordinates"""
        return self.xyz

    def __reduce__(self):
        return (Point, self.base + (self.placement,))

    def moved(self, matrix: Matrix4) -> Point:
        """The point with the placement ``matrix`` applied on top"""
        return Point(*self.base, compose(self.placement, matrix))

    def __repr__(self) -> str:
        return f"<Point {self.xyz}>"


class Chain(tuple):
    """A wire: its edges in order, each an edge view or a free curve

    A wire bounding a face of a body is the chain of that loop's edge views;
    as the views compare by body and index, the same loop read twice gives
    equal chains. A chain of free curves compares by those curves.
    """

    __slots__ = ()

    def __repr__(self) -> str:
        return f"<Chain of {len(self)} edges>"


# A free wire is the binding's own Wire: an ordered chain of free curves
WIRES = (Chain, sc.Wire)


def wire_edges(value: Any) -> list:
    """The edges of a wire value, in order"""
    if isinstance(value, sc.Wire):
        return list(value.curves)
    return list(value)


def free_wire(curves: Sequence[Any], sequence: bool = False) -> Any:
    """A binding Wire of free curves, or a Chain where they don't connect"""
    try:
        return sc.Wire(list(curves), sequence=sequence)
    except KernelError:
        return Chain(curves)


class Group:
    """A compound: an ordered collection of kernel values, with a placement

    The items keep their own placements; the group's placement is applied on
    top of them, so moving a compound is O(1) whatever it holds, as an
    assembly needs. The placed items are made once, on first use, and kept,
    so the sub-shapes read from one group are the same each time.

    Compares and hashes by identity, as two compounds made from the same
    shapes are two compounds.
    """

    __slots__ = ("items", "placement", "_placed", "__weakref__")

    def __init__(self, items: Iterable[Any] = (), placement: Matrix4 | None = None):
        self.items: tuple = tuple(items)
        self.placement = None if is_identity(placement) else placement
        self._placed: tuple | None = None

    def __reduce__(self):
        return (Group, (self.items, self.placement))

    def placed_items(self) -> tuple:
        """The items with the group's placement applied"""
        if self._placed is None:
            if self.placement is None:
                self._placed = self.items
            else:
                self._placed = _moved_items(self.items, self.placement)
        return self._placed

    def moved(self, matrix: Matrix4) -> Group:
        """The same items with the placement ``matrix`` applied on top"""
        return Group(self.items, compose(self.placement, matrix))

    def located(self, matrix: Matrix4 | None) -> Group:
        """The same items with placement ``matrix`` in place of the current one"""
        return Group(self.items, matrix)

    # no __bool__ or __len__: a value is always truthy, as code that tests
    # ``if not shape.wrapped`` for "unset" expects; use is_empty()

    def __repr__(self) -> str:
        return f"<Group of {len(self.items)}>"


def _moved_items(items: tuple, matrix: Matrix4) -> tuple:
    """Items placed by ``matrix``, a view of a body that is also among the
    items, or in a compound among them, staying a view of that body as
    placed, so the two still share it"""
    placed: list[Any] = [
        None if isinstance(i, VIEWS) else moved(i, matrix) for i in items
    ]
    bodies: dict[int, Any] = {}
    for item, done in zip(items, placed):
        if done is not None:
            _placed_bodies(item, done, bodies)
    for index, item in enumerate(items):
        if placed[index] is not None:
            continue
        body = bodies.get(id(item.body))
        if body is None:
            placed[index] = moved(item, matrix)
        else:
            placed[index] = getattr(body, _VIEW_LISTS[type(item)])()[item.index]
    return tuple(placed)


_VIEW_LISTS = {
    sc.Face: "faces",
    sc.Edge: "edges",
    sc.Vertex: "vertices",
    sc.Shell: "shells",
}


def _placed_bodies(old: Any, new: Any, found: dict[int, Any]) -> None:
    """Pair each body of ``old`` with the same body in ``new``, ``old``
    moved, by the identity of the old one"""
    if isinstance(old, Body):
        found[id(old)] = new
    elif isinstance(old, Group) and isinstance(new, Group):
        for item, done in zip(old.placed_items(), new.placed_items()):
            _placed_bodies(item, done, found)


EMPTY = Group()


def empty() -> Group:
    """A new empty compound: the zero of every shape class"""
    return Group()


# ---- what a value is ----


def kind_of(value: Any) -> str:
    """The build123d class name of a kernel value

    One of "Vertex", "Edge", "Wire", "Face", "Shell", "Solid", "Compound".

    Raises:
        ValueError: not a kernel value
    """
    if isinstance(value, Group):
        return "Compound"
    if isinstance(value, Body):
        kind = body_kind(value)
        if kind == "solid":
            return "Solid"
        if kind == "sheet":
            return "Face" if len(value.faces()) == 1 else "Shell"
        if kind == "empty":
            return "Compound"
        raise ValueError(f"Unable to cast a body of kind {kind}")
    if isinstance(value, sc.Face):
        return "Face"
    if isinstance(value, sc.Edge):
        return "Edge"
    if isinstance(value, sc.Vertex):
        return "Vertex"
    if isinstance(value, sc.Shell):
        return "Shell"
    if isinstance(value, WIRES):
        return "Wire"
    if isinstance(value, Curve):
        return "Edge"
    if isinstance(value, Point):
        return "Vertex"
    raise ValueError(f"Unable to cast {type(value).__name__}")


DIMENSION = {
    "Vertex": 0,
    "Edge": 1,
    "Wire": 1,
    "Face": 2,
    "Shell": 2,
    "Solid": 3,
}


def body_kind(body: Body) -> str:
    """A body's kind, as ``body.kind`` gives it ("solid", "sheet", "wire" or
    "empty"), read without applying a pending placement where it can be

    ``kind`` reads the body as placed, and so applies the placement first: it
    copies and moves the whole body, which then waits on the body until it is
    used. A placement changes no kind, and the count of solids is read from
    the body as it was made.
    """
    if not body.is_resolved and body.solid_count() > 0:
        return "solid"
    return body.kind


def is_empty(value: Any) -> bool:
    """Does a value hold nothing"""
    if isinstance(value, Group):
        return not value.items
    if isinstance(value, Body):
        return body_kind(value) == "empty"
    return value is None


def dimension(value: Any) -> int | None:
    """The dimension of a value: None for a compound of mixed dimensions"""
    kind = kind_of(value)
    if kind != "Compound":
        return DIMENSION[kind]
    dims = {dimension(v) for v in top_level(value)}
    return dims.pop() if len(dims) == 1 else None


def top_level(value: Any) -> list:
    """The values in a compound that are not compounds, however deeply nested

    A value that is not a compound is its own top level.
    """
    if not isinstance(value, Group):
        return [] if is_empty(value) else [value]
    found: list = []
    stack = [value]
    while stack:
        current = stack.pop()
        if isinstance(current, Group):
            for item in current.placed_items():
                if isinstance(item, Group):
                    stack.append(item)
                elif not is_empty(item):
                    found.append(item)
        else:
            found.append(current)
    return found


def unwrap(value: Any, fully: bool = True) -> Any:
    """A compound of one value as that value

    Args:
        fully: unwrap down to the value; otherwise keep one group around it
    """
    while isinstance(value, Group) and len(value.items) == 1:
        single = value.placed_items()[0]
        if isinstance(single, Group):
            value = single
            continue
        return single if fully else value
    return value


# ---- placing ----


def placement_of(value: Any) -> Matrix4 | None:
    """Where a value is placed: its location, or None for the identity"""
    if isinstance(value, Body):
        return value.placement
    if isinstance(value, Group):
        return value.placement
    if isinstance(value, VIEWS):
        return value.body.placement
    if isinstance(value, Point):
        return value.placement
    return None


def to_free(value: Any) -> Any:
    """A sub-shape view as a value of its own, not tied to its body

    A face becomes a sheet body, an edge a curve, a vertex a point. A shell
    that is its body's only shell is that body. Other values are returned as
    they are.
    """
    if isinstance(value, sc.Face):
        return value.to_sheet()
    if isinstance(value, sc.Edge):
        return value.to_curve()
    if isinstance(value, sc.Vertex):
        placement = value.body.placement
        if placement is None:
            return Point(*value.point)
        return Point(*transform_point(inverse(placement), value.point), placement)
    if isinstance(value, sc.Shell):
        body = value.body
        if len(body.shells()) == 1:
            return body
        if value.is_closed:
            for lump in lumps(body):
                return_ = _lump_with_shell(lump, value)
                if return_ is not None:
                    return return_
        raise gap("shell-extraction", "taking one shell of a body with several")
    if isinstance(value, Chain):
        return free_wire([to_free(e) if isinstance(e, sc.Edge) else e for e in value])
    return value


def _lump_with_shell(lump: Body, shell: sc.Shell) -> Body | None:
    """The lump of a body that holds a closed shell, matched by its faces' centres"""
    centers = sorted(tuple(round(c, 9) for c in f.center()) for f in shell.faces())
    for candidate in lump.shells():
        found = sorted(
            tuple(round(c, 9) for c in f.center()) for f in candidate.faces()
        )
        if found == centers:
            return lump
    return None


def _moved_ellipse(curve: Any, matrix: Matrix4) -> Any:
    """An ellipse moved by a rigid ``matrix``, rebuilt as an ellipse on the
    same interval; None for any other curve or matrix

    The binding's own move of an ellipse turns it into a NURBS whose knots run
    in degrees while its interval stays in radians, so it no longer starts
    and ends where it did.
    """
    record = json.loads(curve.to_record_json())
    if record.get("curve", {}).get("kind") != "ellipse":
        return None
    m = np.asarray(matrix, dtype=float)
    rotation = m[:3, :3]
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-12):
        return None
    frame = record["curve"]["frame"]
    origin = rotation @ np.asarray(frame["origin"]) + m[:3, 3]
    x_axis = rotation @ np.asarray(frame["x_axis"])
    y_axis = rotation @ np.asarray(frame["y_axis"])
    major, minor = record["curve"]["radii"]
    whole = Curve.ellipse(
        tuple(origin), tuple(x_axis), tuple(y_axis), float(major), float(minor)
    )
    start, end = record["interval"]
    if (start, end) == tuple(whole.interval):
        return whole
    return whole.trimmed(start, end)


def lone_face(value: Any) -> bool:
    """A face view that is the only face of a closed body: it has no sheet of
    its own, so it is placed or transformed with its body"""
    return (
        isinstance(value, sc.Face)
        and value.body.kind == "solid"
        and len(value.body.faces()) == 1
    )


def lone_shell(value: Any) -> bool:
    """A shell view of a sheet with one face: the sheet alone would read as a
    face, so it is placed or transformed with its body and viewed again"""
    return (
        isinstance(value, sc.Shell)
        and value.body.kind == "sheet"
        and len(value.body.faces()) == 1
    )


def moved(value: Any, matrix: Matrix4) -> Any:
    """A value placed by ``matrix`` on top of where it is

    Bodies and compounds keep the placement lazily. A view is taken out of its
    body first. Curves and points are transformed.
    """
    if isinstance(value, (Body, Group)):
        return value.moved(matrix)
    if lone_face(value):
        return moved(value.body, matrix).faces()[0]
    if lone_shell(value):
        return moved(value.body, matrix).shells()[0]
    if isinstance(value, VIEWS):
        return moved(to_free(value), matrix)
    if isinstance(value, Curve):
        return _moved_ellipse(value, matrix) or value.moved(matrix)
    if isinstance(value, Chain):
        if any(isinstance(e, sc.Edge) for e in value):
            return moved(to_free(value), matrix)
        return Chain(moved(e, matrix) for e in value)
    if isinstance(value, sc.Wire):
        return free_wire([moved(c, matrix) for c in value.curves])
    if isinstance(value, Point):
        return value.moved(matrix)
    raise ValueError(f"Unable to move {type(value).__name__}")


def located(value: Any, matrix: Matrix4 | None) -> Any:
    """A value placed at ``matrix`` in place of its current placement"""
    if isinstance(value, Group):
        return value.located(matrix)
    current = placement_of(value)
    if current is None:
        return value if matrix is None else moved(value, matrix)
    relative = compose(inverse(current), matrix if matrix is not None else IDENTITY)
    assert relative is not None
    return moved(value, relative)


def transformed(value: Any, matrix: Matrix4) -> Any:
    """A value with its geometry transformed by any affine ``matrix``

    Unlike :func:`moved`, the transformation goes into the geometry, as a
    scale or a mirror must: the value keeps its placement, and its geometry
    is changed so that it lands where ``matrix`` puts it.
    """
    if lone_face(value):
        return transformed(value.body, matrix).faces()[0]
    if lone_shell(value):
        return transformed(value.body, matrix).shells()[0]
    if isinstance(value, VIEWS):
        value = to_free(value)
    placement = placement_of(value)
    # the transformation as seen from the value's own frame
    local = (
        matrix
        if placement is None
        else compose(compose(placement, matrix), inverse(placement))
    )
    assert local is not None
    if isinstance(value, Group):
        return Group((transformed(v, local) for v in value.items), placement)
    if isinstance(value, Body):
        if placement is None:
            return value.moved(matrix).resolve()
        # back to the body's own frame, transformed there, then placed again
        base = value.moved(compose(matrix, inverse(placement))).resolve()
        return base.moved(placement)
    if isinstance(value, Point):
        return Point(*transform_point(local, value.base), placement)
    return moved(value, matrix)


def same(first: Any, second: Any) -> bool:
    """Are two values the same kernel shape at the same place: the same
    value, or a face, edge, vertex, shell or solid an operation carried
    through unchanged and the one it came from (see :func:`carry_identity`)"""
    if first is second:
        return True
    if isinstance(first, _IDENTIFIED) and isinstance(second, _IDENTIFIED):
        return identity_key(first) == identity_key(second)
    return False


def same_key(value: Any) -> Any:
    """A hashable key naming a value within its own body: equal for the same
    view read twice, different for the views of two bodies. The records of
    operations (``history.py``) speak of sub-shapes by this key; equality of
    shapes uses :func:`identity_key`, which also follows identity carried
    through operations."""
    if isinstance(value, (Chain,) + VIEWS):
        return value
    return id(value)


# ---- identity carried through operations ----
#
# OpenCASCADE shares a sub-shape an operation leaves alone between the input
# and the result (the same TShape), so a face, edge or vertex collected before
# a fillet or a boolean still compares equal to, hashes like and `is_same` as
# its counterpart in the result. Here a view is a (body, index) pair, and a
# result is a new body: the identity of a view is (the body's token, kind,
# index), unless the operation that made the body recorded the sub-shape as
# kept, in which case it is the identity of the sub-shape it was kept from.
# Identity is assigned once, when the result is made, and never changes, so
# hashes stay valid. Tokens are small objects rather than the bodies
# themselves, so an identity does not keep the bodies it came from alive.


class _Identity:
    """The identity of one body: its token, and what its sub-shapes were
    carried through from"""

    __slots__ = ("token", "carried", "__weakref__")

    def __init__(self) -> None:
        self.token = object()
        self.carried: dict[tuple[int, int], Any] = {}


# by id(body); an entry goes when its body does (a weak reference's callback
# runs before the id can be reused)
_IDENTITIES: dict[int, tuple[_Identity, Any]] = {}

_VIEW_KIND = {sc.Face: 0, sc.Edge: 1, sc.Vertex: 2, sc.Shell: 3}
_BODY_KIND = 4
_IDENTIFIED = (Chain, Body) + VIEWS


def _forget_identity(key: int) -> Any:
    return lambda _ref: _IDENTITIES.pop(key, None)


def _identity(body: Body, create: bool = True) -> _Identity | None:
    found = _IDENTITIES.get(id(body))
    if found is not None:
        return found[0]
    if not create:
        return None
    identity = _Identity()
    _IDENTITIES[id(body)] = (identity, weakref.ref(body, _forget_identity(id(body))))
    return identity


def identity_key(value: Any) -> Any:
    """A hashable key that is equal for :func:`same` values: what
    ``Shape.__hash__`` hashes"""
    kind = _VIEW_KIND.get(type(value))
    if kind is not None:
        identity = _identity(value.body)
        assert identity is not None
        return identity.carried.get((kind, value.index)) or (
            identity.token,
            kind,
            value.index,
        )
    if isinstance(value, Body):
        identity = _identity(value)
        assert identity is not None
        return identity.carried.get((_BODY_KIND, 0)) or identity.token
    if isinstance(value, Chain):
        return tuple(identity_key(e) if type(e) in _VIEW_KIND else e for e in value)
    return id(value)


def carry_identity(pairs: Iterable[tuple[Any, Any]]) -> None:
    """Give each result sub-shape the identity of the input sub-shape an
    operation kept it from, as OpenCASCADE shares a kept sub-shape between an
    operation's input and its result.

    ``pairs`` are (result, source) faces, edges, shells or solid bodies, the
    result ones of bodies the operation just made. A vertex has no record in
    the kernel: an end of a kept edge is the vertex at the same place at that
    end of the edge it was kept from. A body whose identity has been asked for
    already keeps it (its hash must not change); a sub-shape claimed by two
    sources, and a source claimed by two sub-shapes, carry nothing.
    """
    fresh: dict[int, _Identity | None] = {}
    # (owner id, kind, index) -> (owner identity, the source keys claimed)
    claims: dict[tuple[int, int, int], tuple[_Identity, set]] = {}

    def claim(owner: Any, kind: int, index: int, key: Any) -> None:
        if id(owner) not in fresh:
            seen = _identity(owner, create=False) is not None
            fresh[id(owner)] = None if seen else _identity(owner)
        identity = fresh[id(owner)]
        if identity is None:
            return
        found = claims.get((id(owner), kind, index))
        if found is None:
            claims[(id(owner), kind, index)] = (identity, {key})
        else:
            found[1].add(key)

    ends_done: set = set()
    for result, source in pairs:
        if result is None or source is None or type(result) is not type(source):
            continue
        if isinstance(result, Body):
            if result is source:
                continue
            claim(result, _BODY_KIND, 0, identity_key(source))
            continue
        kind = _VIEW_KIND.get(type(result))
        if kind is None or result.body is source.body:
            continue
        claim(result.body, kind, result.index, identity_key(source))
        if kind == 1:
            for end, origin in _matching_ends(result, source, ends_done):
                claim(result.body, 2, end.index, identity_key(origin))
    claimed_by: dict[Any, int] = {}
    for _identity_here, keys in claims.values():
        for key in keys:
            claimed_by[key] = claimed_by.get(key, 0) + 1
    for (_owner, kind, index), (identity, keys) in claims.items():
        if len(keys) != 1:
            continue
        (key,) = keys
        if claimed_by[key] == 1:
            identity.carried[(kind, index)] = key


def _matching_ends(result: Any, source: Any, done: set) -> list[tuple[Any, Any]]:
    """The vertices of a kept edge paired with those of the edge it was kept
    from, by where they are; those in ``done`` are left out, and the rest
    added to it"""
    # a closed edge names its one vertex at both ends
    ends = [end for end in dict.fromkeys(result.vertices()) if end not in done]
    if not ends:
        return []
    origins = [(origin, origin.point) for origin in dict.fromkeys(source.vertices())]
    found = []
    for end in ends:
        x, y, z = end.point
        near = [
            origin
            for origin, (a, b, c) in origins
            if (a - x) ** 2 + (b - y) ** 2 + (c - z) ** 2 <= 1e-14
        ]
        if len(near) == 1:
            found.append((end, near[0]))
            done.add(end)
    return found


def carry_renamed(before: Body, after: Body) -> None:
    """Give ``after``, a body that is ``before`` described anew in the same
    place (its sub-shapes number for number), the identity ``before``'s
    sub-shapes were carried through with"""
    if before is after:
        return
    identity = _identity(before, create=False)
    if identity is None or not identity.carried:
        return
    if _identity(after, create=False) is not None:
        return
    if before.counts() != after.counts() or len(before.shells()) != len(after.shells()):
        return
    _identity(after).carried.update(identity.carried)


# ---- sub-shapes ----


def _unique(values: Iterable[Any]) -> list:
    """Values in order, each once"""
    seen: set = set()
    found = []
    for value in values:
        key = same_key(value)
        if key not in seen:
            seen.add(key)
            found.append(value)
    return found


def _free_curves_only(group: Group) -> bool:
    """Does a compound hold only free edges and wires (and compounds of them)"""
    return all(
        (
            _free_curves_only(item)
            if isinstance(item, Group)
            else isinstance(item, (Curve, sc.Wire))
        )
        for item in group.items
    )


def joined_ends(points: list) -> list:
    """The ends of free curves with those at one place taken once

    Free curves share no vertex values, but curves joined end to end, as a
    line drawn in a BuildLine or curves added together, share their vertices
    on OpenCASCADE: each place where curves meet is one vertex.
    """
    found: list = []
    seen: set = set()
    for point in points:
        key = tuple(round(c / 1e-7) for c in point.xyz)
        if key in seen:
            continue
        seen.add(key)
        found.append(point)
    return found


def _face_wires(face: sc.Face) -> list[Chain]:
    return [Chain(loop) for loop in face.loops()]


def _sheet_is_face(body: Body) -> bool:
    return body.kind == "sheet" and len(body.faces()) == 1


def entities(value: Any, kind: str) -> list:
    """The sub-shapes of ``kind`` in a value, each once, in the kernel's order

    Args:
        value: a kernel value
        kind: "Vertex", "Edge", "Wire", "Face", "Shell", "Solid" or "Compound"
    """
    if is_empty(value):
        return []
    if isinstance(value, Group):
        if kind == "Compound":
            found = []
            for item in value.placed_items():
                if isinstance(item, Group):
                    found.extend(entities(item, kind))
            return found + [value]
        found = _unique(
            sub for item in value.placed_items() for sub in entities(item, kind)
        )
        if kind == "Vertex" and _free_curves_only(value):
            found = joined_ends(found)
        return found
    if kind == "Compound":
        return []
    if isinstance(value, Body):
        if kind == "Solid":
            return [value] if body_kind(value) == "solid" else []
        if kind == "Shell":
            if value.kind == "sheet":
                return [] if _sheet_is_face(value) else [value]
            return list(value.shells())
        if kind == "Face":
            if _sheet_is_face(value):
                return [value]
            return list(value.faces())
        if kind == "Wire":
            return [w for f in value.faces() for w in _face_wires(f)]
        if kind == "Edge":
            return list(value.edges())
        if kind == "Vertex":
            return list(value.vertices())
    if isinstance(value, sc.Shell):
        if kind == "Shell":
            return [value]
        if kind == "Face":
            return list(value.faces())
        if kind == "Wire":
            return [w for f in value.faces() for w in _face_wires(f)]
        if kind == "Edge":
            return _unique(e for f in value.faces() for e in f.edges())
        if kind == "Vertex":
            return _unique(v for f in value.faces() for v in f.vertices())
        return []
    if isinstance(value, sc.Face):
        if kind == "Face":
            return [value]
        if kind == "Wire":
            return _face_wires(value)
        if kind == "Edge":
            return list(value.edges())
        if kind == "Vertex":
            return list(value.vertices())
        return []
    if isinstance(value, sc.Edge):
        if kind == "Edge":
            return [value]
        if kind == "Vertex":
            return _unique(value.vertices())
        return []
    if isinstance(value, Chain):
        if kind == "Wire":
            return [value]
        if kind == "Edge":
            return _unique(value)
        if kind == "Vertex":
            return _unique(v for e in value for v in entities(e, "Vertex"))
        return []
    if isinstance(value, sc.Wire):
        if kind == "Wire":
            return [value]
        if kind == "Edge":
            return list(value.curves)
        if kind == "Vertex":
            return [Point(*p) for p in value.vertices()]
        return []
    if isinstance(value, Curve):
        if kind == "Edge":
            return [value]
        if kind == "Vertex":
            start, end = value.start_point, value.end_point
            if np.allclose(start, end, atol=1e-9):
                return [Point(*start)]
            return [Point(*start), Point(*end)]
        return []
    if isinstance(value, (sc.Vertex, Point)):
        return [value] if kind == "Vertex" else []
    raise ValueError(f"Unable to explore {type(value).__name__}")


# ---- bodies for the kernel's operations ----


def bodies(value: Any, operation: str) -> list[Body]:
    """The bodies a value is made of, for an operation that takes bodies

    Raises:
        KernelGapError: the value holds edges, wires or vertices, which the
            kernel's solid operations do not take
    """
    if is_empty(value):
        return []
    if isinstance(value, Group):
        return [b for item in value.placed_items() for b in bodies(item, operation)]
    if isinstance(value, Body):
        return [value]
    if isinstance(value, sc.Shell) and value.body.kind == "solid":
        # the kernel's sheets are open: a closed shell would stand for its solid
        raise gap("closed-sheet", f"{operation} with a closed shell of a solid")
    if isinstance(value, (sc.Face, sc.Shell)):
        return [to_free(value)]
    raise gap("curves", f"{operation} with a {kind_of(value).lower()}")


def lumps(body: Body) -> list[Body]:
    """A body's connected solids, each a body of its own

    A body that is one solid, or a sheet, is returned as it is.
    """
    if body.kind != "solid" or body.solid_count() <= 1:
        return [body]
    return _split_lumps(body)


def _split_lumps(body: Body) -> list[Body]:
    """Split a body of several solids by its record's regions"""
    record = json.loads(body.to_record_json())
    regions = record["regions"]
    shells = record["shells"]
    found = []
    for region in regions[1:]:
        if region["void"]:
            continue
        own_shells = list(region["shells"])
        void_regions = [
            r
            for r in regions[1:]
            if r["void"] and r["shells"] and r["shells"][0] in own_shells[1:]
        ]
        found.append(_record_of_shells(record, shells, own_shells, void_regions))
    return [Body.from_record_json(json.dumps(r), trusted=True) for r in found]


def _record_of_shells(
    record: dict, shells: list, own_shells: list[int], voids: list[dict]
) -> dict:
    """A record holding only the shells ``own_shells`` of ``record``"""
    # Indices are renumbered in the record's canonical order: faces as the
    # shells list them; edges walking each face's loops (backwards in a face
    # whose first use is reversed); vertices walking the edges, then the
    # vertex loops.
    face_map: dict[int, int] = {}
    forward: dict[int, bool] = {}
    edge_map: dict[int, int] = {}
    vertex_map: dict[int, int] = {}
    for s in own_shells:
        shell = shells[s]
        for oriented in shell.get("faces", []):
            if oriented["face"] not in face_map:
                face_map[oriented["face"]] = len(face_map)
                forward[oriented["face"]] = oriented["forward"]
    old_faces = sorted(face_map, key=face_map.get)
    for old in old_faces:
        for loop in record["faces"][old]["loops"]:
            uses = loop.get("edges", [])
            for use in uses if forward[old] else reversed(uses):
                edge_map.setdefault(use["edge"], len(edge_map))
    for s in own_shells:
        for w in shells[s].get("wires", []):
            edge_map.setdefault(w, len(edge_map))
    for old in sorted(edge_map, key=edge_map.get):
        for v in record["edges"][old]["vertices"]:
            vertex_map.setdefault(v, len(vertex_map))
    for old in old_faces:
        for loop in record["faces"][old]["loops"]:
            if "vertex" in loop:
                vertex_map.setdefault(loop["vertex"], len(vertex_map))
    faces = []
    for old in old_faces:
        face = json.loads(json.dumps(record["faces"][old]))
        for loop in face["loops"]:
            for use in loop.get("edges", []):
                use["edge"] = edge_map[use["edge"]]
            if "vertex" in loop:
                loop["vertex"] = vertex_map[loop["vertex"]]
        faces.append(face)
    edges = []
    for old in sorted(edge_map, key=edge_map.get):
        edge = json.loads(json.dumps(record["edges"][old]))
        edge["vertices"] = [vertex_map[v] for v in edge["vertices"]]
        edge["uses"] = [
            {**use, "face": face_map[use["face"]]}
            for use in edge["uses"]
            if use["face"] in face_map
        ]
        edges.append(edge)
    vertices = [
        record["vertices"][old] for old in sorted(vertex_map, key=vertex_map.get)
    ]
    shell_map = {s: i for i, s in enumerate(own_shells)}
    new_shells = []
    for s in own_shells:
        shell = json.loads(json.dumps(shells[s]))
        for oriented in shell.get("faces", []):
            oriented["face"] = face_map[oriented["face"]]
        shell["wires"] = [edge_map[w] for w in shell.get("wires", []) if w in edge_map]
        new_shells.append(shell)
    new_regions = [
        {"shells": [shell_map[own_shells[0]]], "void": False},
        {"shells": [shell_map[s] for s in own_shells], "void": False},
    ] + [{"shells": [shell_map[r["shells"][0]]], "void": True} for r in voids]
    return {
        **record,
        "regions": new_regions,
        "shells": new_shells,
        "faces": faces,
        "edges": edges,
        "vertices": vertices,
    }


def result_values(body: Body | None) -> list[Body]:
    """The bodies of an operation's result: none, or its lumps

    A sheet comes back as its faces, each a one-face sheet: a boolean of
    faces gives faces, as it does upstream, not a shell sewn of them.
    """
    if body is None or body.kind == "empty":
        return []
    if body.kind == "sheet":
        faces = body.faces()
        if len(faces) > 1:
            return [face.to_sheet() for face in faces]
        return [body]
    return lumps(body)


def lumps_with_indices(body: Body) -> list[tuple[Body, list[int], list[int]]]:
    """A body's lumps, as :func:`lumps`, each with the record indices in
    ``body`` of its faces and of its edges, in the lump's own order

    ``lump.faces()[i]`` is ``body.faces()[faces[i]]``, and the same for edges,
    which is what an operation's history (indexed on ``body``) needs to speak
    of the lumps.
    """
    if body.kind != "solid" or body.solid_count() <= 1:
        return [(body, list(range(len(body.faces()))), list(range(len(body.edges()))))]
    record = json.loads(body.to_record_json())
    regions = record["regions"]
    shells = record["shells"]
    found = []
    for region in regions[1:]:
        if region["void"]:
            continue
        own_shells = list(region["shells"])
        voids = [
            r
            for r in regions[1:]
            if r["void"] and r["shells"] and r["shells"][0] in own_shells[1:]
        ]
        # the renumbering of _record_of_shells: faces as the shells list them,
        # edges walking each face's loops (backwards in a reversed face), then
        # the shells' wire edges
        face_order: list[int] = []
        forward: dict[int, bool] = {}
        for s in own_shells:
            for oriented in shells[s].get("faces", []):
                if oriented["face"] not in forward:
                    forward[oriented["face"]] = oriented["forward"]
                    face_order.append(oriented["face"])
        edge_order: list[int] = []
        seen: set[int] = set()
        for old in face_order:
            for loop in record["faces"][old]["loops"]:
                uses = loop.get("edges", [])
                for use in uses if forward[old] else reversed(uses):
                    if use["edge"] not in seen:
                        seen.add(use["edge"])
                        edge_order.append(use["edge"])
        for s in own_shells:
            for w in shells[s].get("wires", []):
                if w not in seen:
                    seen.add(w)
                    edge_order.append(w)
        lump = Body.from_record_json(
            json.dumps(_record_of_shells(record, shells, own_shells, voids)),
            trusted=True,
        )
        found.append((lump, face_order, edge_order))
    return found


# ---- geometry types ----

SURFACE_TYPES = {
    "plane": "PLANE",
    "cylinder": "CYLINDER",
    "cone": "CONE",
    "sphere": "SPHERE",
    "torus": "TORUS",
    "bspline": "BSPLINE",
    "revolution": "REVOLUTION",
    "blend": "BSPLINE",
    "sweep": "BSPLINE",
    "other": "OTHER",
}

CURVE_TYPES = {
    "line": "LINE",
    "circle": "CIRCLE",
    "ellipse": "ELLIPSE",
    "hyperbola": "HYPERBOLA",
    "bspline": "BSPLINE",
    "polyline": "BSPLINE",
    "intersection": "BSPLINE",
    "other": "OTHER",
}


def face_view(value: Any) -> sc.Face:
    """The face view of a Face's value: the view itself, or a sheet's one face"""
    if isinstance(value, sc.Face):
        return value
    if isinstance(value, Body) and value.kind == "sheet":
        faces = value.faces()
        if len(faces) == 1:
            return faces[0]
    raise ValueError(f"{type(value).__name__} is not a face")


def snapped(value: float) -> float:
    """A measurement read from recognised geometry, with the last few bits of
    floating-point noise taken off: a radius of 2 recognised from a stored
    spline can come back as 1.9999999999999998, where OCCT keeps the 2 the
    circle was made with"""
    nearest = round(value, 12)
    if abs(nearest - value) <= 8 * math.ulp(value):
        return nearest
    return value


def surface_type(value: Any) -> Any:
    """What a face's surface is, recognised by the kernel

    A spline surface the kernel's recogniser leaves unrecognised is tested
    against the cylinder through its samples, within the recognition
    tolerance: the recogniser misses some trimmed rational cylinders (the
    side of an arc mirrored in a sketch and extruded). A sphere it finds
    only within the tolerance is tested against the cone through the
    samples, which is taken where it fits far closer; a blend it does not
    recognise is tested against that cone too. A cone whose half angle is
    rounding noise is read as the cylinder it is.
    """
    view = face_view(value)
    found = view.surface_type(GEOM_TYPE_TOLERANCE)
    if _radius_out_of_scale(view, found):
        # the recogniser can call a curved spline face (a loft's wall, a
        # round along it) a cylinder or torus whose radius is many orders
        # past the face's size: no such surface is meant, so the face is
        # read as the cylinder it fits, or else the spline it is stored as
        cylinder = _fitted_cylinder(view, found.stored)
        return cylinder if cylinder is not None else UnrecognisedSurfaceType(found.stored)
    if found.kind in ("bspline", "sweep"):
        cylinder = _fitted_cylinder(view, found.stored)
        if cylinder is not None:
            return cylinder
    if (
        found.kind == "cone"
        and found.half_angle is not None
        and abs(found.half_angle) < _FLAT_CONE_ANGLE
    ):
        # a round the kernel stores as a cone whose angle is rounding noise
        # (a fillet at a corner that turns a degree or two) is a cylinder
        cylinder = _cylinder_of_flat_cone(view, found)
        if cylinder is not None:
            return cylinder
    if found.kind == "sphere" and not found.exact:
        # the recogniser tries a sphere before a cone and takes the first
        # within the tolerance: a narrow band of a cone (a small chamfer
        # round a hole) is within it of a sphere too
        cone = _fitted_cone(view, found.stored, found)
        if cone is not None:
            return cone
    if found.kind == "blend":
        # a chamfer along part of a circle that the recogniser misses
        cone = _fitted_cone(view, found.stored)
        if cone is not None:
            return cone
    if (
        found.kind == "torus"
        and found.radius is not None
        and found.minor_radius is not None
        and found.origin is not None
        and found.axis is not None
        and abs(found.radius) <= 1e-9 * max(1.0, found.minor_radius)
    ):
        # a round whose ball's centre stays put (a cylinder's end rounded by
        # its own radius) is a torus with no hole: the sphere it is
        return FittedSurfaceType(
            "sphere",
            tuple(float(v) for v in found.origin),
            tuple(float(v) for v in found.axis),
            float(found.minor_radius),
            found.stored,
            source=found.source,
            exact=found.exact,
        )
    return found


@dataclass(frozen=True)
class FittedSurfaceType:
    """A cylinder or cone found by fitting a face's samples, read like a
    kernel surface type"""

    kind: str
    origin: tuple[float, float, float]
    axis: tuple[float, float, float]
    radius: float
    stored: str
    x_axis: None = None
    minor_radius: None = None
    half_angle: float | None = None
    apex: tuple[float, float, float] | None = None
    source: str = "fitted"
    exact: bool = False
    recognition_error: None = None


@dataclass(frozen=True)
class UnrecognisedSurfaceType:
    """A spline face whose recognised kind was set aside, read like a kernel
    surface type"""

    stored: str
    kind: str = "bspline"
    origin: None = None
    axis: None = None
    radius: None = None
    x_axis: None = None
    minor_radius: None = None
    half_angle: None = None
    apex: None = None
    source: str = "storage"
    exact: bool = True
    recognition_error: None = None


# a recognised radius this many times the face's extent is not a surface anyone
# drew: a face 1 mm across on it is flat to 1e-7 mm
_RADIUS_SCALE_LIMIT = 1e6


def _radius_out_of_scale(view: Any, found: Any) -> bool:
    """Whether a recognised cylinder, cone, sphere or torus has a radius out
    of all proportion to the face it was recognised on"""
    if found.kind not in ("cylinder", "cone", "sphere", "torus"):
        return False
    radii = [r for r in (found.radius, found.minor_radius) if r is not None]
    if not radii:
        return False
    if not all(math.isfinite(r) for r in radii):
        return True
    try:
        (u0, u1), (v0, v1) = view.uv_bounds()
        points = np.array(
            [
                view.point_at(u, v)
                for u in np.linspace(u0, u1, 3)
                for v in np.linspace(v0, v1, 3)
            ],
            dtype=float,
        )
    except (KernelError, ValueError, TypeError):
        return False
    extent = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
    return extent > 0 and max(radii) > _RADIUS_SCALE_LIMIT * extent


def _fitted_cylinder(view: Any, stored: str) -> FittedSurfaceType | None:
    """The cylinder a face's surface lies on within the recognition
    tolerance, if any"""
    try:
        (u0, u1), (v0, v1) = view.uv_bounds()
        grid = [(u, v) for u in np.linspace(u0, u1, 7) for v in np.linspace(v0, v1, 7)]
        points = np.array([view.point_at(u, v) for u, v in grid], dtype=float)
        normals = np.array([view.normal_at(u, v) for u, v in grid], dtype=float)
    except (KernelError, ValueError, TypeError):
        return None
    lengths = np.linalg.norm(normals, axis=1)
    if np.any(lengths < 1e-12):
        return None
    normals /= lengths[:, None]
    # every normal of a cylinder is square to its axis
    _, spread, frame = np.linalg.svd(normals)
    if spread[2] > 1e-6 * np.sqrt(len(normals)) or spread[1] < 1e-3:
        return None
    axis = frame[2]
    x_dir, y_dir = frame[0], frame[1]
    middle = points.mean(axis=0)
    centred = points - middle
    flat = np.column_stack([centred @ x_dir, centred @ y_dir])
    system = np.column_stack([2 * flat, np.ones(len(flat))])
    rhs = (flat**2).sum(axis=1)
    (a, b, c), *_ = np.linalg.lstsq(system, rhs, rcond=None)
    radius_sq = c + a * a + b * b
    if radius_sq <= 0:
        return None
    radius = float(np.sqrt(radius_sq))
    if radius > 1e6:
        return None
    centre = middle + a * x_dir + b * y_dir
    off_axis = centred - np.outer(centred @ axis, axis)
    to_axis = (points - centre) - np.outer((points - centre) @ axis, axis)
    deviation = np.abs(np.linalg.norm(to_axis, axis=1) - radius).max()
    if deviation > GEOM_TYPE_TOLERANCE or not np.any(off_axis):
        return None
    # the normals point straight away from or towards the axis
    radial = to_axis / np.linalg.norm(to_axis, axis=1)[:, None]
    if np.abs(np.abs((radial * normals).sum(axis=1)) - 1).max() > 1e-6:
        return None
    return FittedSurfaceType(
        "cylinder",
        tuple(float(v) for v in centre),
        tuple(float(v) for v in axis),
        radius,
        stored,
    )


# A cone's half angle below which it is a cylinder: the radius changes by
# less than 1e-9 per unit along the axis
_FLAT_CONE_ANGLE = 1e-9


def _cylinder_of_flat_cone(view: Any, cone: Any) -> FittedSurfaceType | None:
    """The cylinder a cone with a vanishing angle is: on the axis and radius
    its label gives, where it gives them, otherwise fitted to the face"""
    if (
        cone.source == "label"
        and cone.origin is not None
        and cone.axis is not None
        and cone.radius is not None
        and cone.radius > 0
    ):
        return FittedSurfaceType(
            "cylinder",
            tuple(float(v) for v in cone.origin),
            tuple(float(v) for v in cone.axis),
            float(cone.radius),
            cone.stored,
        )
    return _fitted_cylinder(view, cone.stored)


def _fitted_cone(
    view: Any, stored: str, sphere: Any = None
) -> FittedSurfaceType | None:
    """The cone through a face's samples, if they lie within the recognition
    tolerance of it and, given the sphere the recogniser read the face as,
    far closer to the cone than to that sphere"""
    try:
        (u0, u1), (v0, v1) = view.uv_bounds()
        grid = [(u, v) for u in np.linspace(u0, u1, 9) for v in np.linspace(v0, v1, 9)]
        points = np.array([view.point_at(u, v) for u, v in grid], dtype=float)
        normals = np.array([view.normal_at(u, v) for u, v in grid], dtype=float)
    except (KernelError, ValueError, TypeError):
        return None
    lengths = np.linalg.norm(normals, axis=1)
    if np.any(lengths < 1e-12):
        return None
    normals /= lengths[:, None]
    off_sphere = np.inf
    if sphere is not None:
        if sphere.origin is None or sphere.radius is None:
            return None
        off_sphere = np.abs(
            np.linalg.norm(points - np.asarray(sphere.origin, dtype=float), axis=1)
            - float(sphere.radius)
        ).max()
    # a cone's normals all make one angle with its axis, which is square to
    # their spread; the spread must be two-dimensional to fix the axis (a
    # short arc of a chamfer turns its normals only a few degrees)
    _, spread, frame = np.linalg.svd(normals - normals.mean(axis=0))
    if spread[1] < 1e-6 * np.sqrt(len(normals)) or spread[2] > 1e-3 * spread[1]:
        return None
    axis = frame[2]
    # each generator runs through the apex, square to the normal along it
    apex, *_ = np.linalg.lstsq(normals, (normals * points).sum(axis=1), rcond=None)
    rays = points - apex
    reach = np.linalg.norm(rays, axis=1)
    if np.any(reach < 1e-12) or float(np.max(reach)) > 1e6:
        return None
    if float(np.mean(rays @ axis)) < 0:
        axis = -axis
    angles = np.arccos(np.clip((rays @ axis) / reach, -1.0, 1.0))
    half_angle = float(np.mean(angles))
    if not 1e-6 < half_angle < np.pi / 2 - 1e-6:
        return None
    off_cone = np.abs(reach * np.sin(angles - half_angle)).max()
    if off_cone > GEOM_TYPE_TOLERANCE or off_cone >= 1e-2 * off_sphere:
        return None
    return FittedSurfaceType(
        "cone",
        tuple(float(v) for v in apex),
        tuple(float(v) for v in axis),
        0.0,
        stored,
        half_angle=half_angle,
        apex=tuple(float(v) for v in apex),
    )


def curve_type(value: Any) -> Any:
    """What an edge's curve is, recognised by the kernel

    A spline the kernel does not recognise is tested against the circle
    through its samples, within the recognition tolerance: blends store
    circular arcs as rational splines, chamfers as close polynomial ones.
    """
    found = value.curve_type(GEOM_TYPE_TOLERANCE)
    if found.kind == "bspline" and found.stored == "rational_bspline":
        hyperbola = _rational_hyperbola(value)
        if hyperbola is not None:
            return hyperbola
    if found.kind == "bspline" and not _is_parabola(value):
        circle = _fitted_circle(value)
        if circle is not None:
            return circle
    if found.stored in ("rational_bspline", "intersection") and found.kind in (
        "bspline",
        "intersection",
    ):
        # a plane cuts a cylinder or a cone in an ellipse, and an ellipse
        # moved by other than a rigid motion is kept as a rational spline
        ellipse = _fitted_ellipse(value)
        if ellipse is not None:
            return ellipse
    return found


def _is_parabola(value: Any) -> bool:
    """Is an edge's curve a polynomial quadratic of one span: an arc of a
    parabola, never a circle however close to one (a glyph's Bezier), so
    not fitted as one"""
    try:
        if not hasattr(value, "to_record_json"):
            value = value.to_curve()  # an edge of a body
        curve = json.loads(value.to_record_json())["curve"]
    except (AttributeError, KernelError, ValueError, KeyError, TypeError):
        return False
    return (
        curve.get("kind") == "spline"
        and len(curve.get("points", ())) == 3
        and len(curve.get("knots", ())) == 6
    )


def has_constant_speed(value: Any) -> bool:
    """Is an edge's curve a line or circle as stored, so that its parameter
    is proportional to length"""
    found = value.curve_type(GEOM_TYPE_TOLERANCE)
    if found.source != "label" or found.kind not in ("line", "circle"):
        return False
    # a circle's label can sit over a rational quadratic spline, whose speed
    # changes along each span: measure it
    start, end = value.interval
    speeds = [
        float(np.linalg.norm(value.derivative_at(start + share * (end - start))))
        for share in (0.13, 0.41, 0.79)
    ]
    return max(speeds) - min(speeds) <= 1e-9 * max(speeds)


@dataclass(frozen=True)
class FittedCurveType:
    """A circle or an ellipse found by fitting an edge's samples, read like
    a kernel curve type"""

    kind: str
    origin: tuple[float, float, float]
    axis: tuple[float, float, float]
    radius: float
    direction: None = None
    minor_radius: float | None = None
    x_axis: tuple[float, float, float] | None = None
    source: str = "fitted"
    exact: bool = False


# How far, as a share of how far it bends off its chord, a spline may stray
# from the circle through its samples and still be taken for that circle. A
# short piece of any gently bending curve keeps within the recognition
# tolerance of some circle (a short curve where a swept tube runs into a
# cylinder strays 4e-5 from one); a circle's arc of more than a few degrees,
# even one approximated to 1e-6, strays much less than this share of its bend
_CIRCLE_FIT = 1e-3


def _bend(points: np.ndarray) -> float:
    """How far a run of points strays from the line through its ends, or
    from its first point when it closes"""
    start, chord = points[0], points[-1] - points[0]
    length = float(np.linalg.norm(chord))
    offsets = points - start
    if length <= 1e-9 * float(np.ptp(points, axis=0).max()):
        return float(np.linalg.norm(offsets, axis=1).max())
    along = chord / length
    return float(
        np.linalg.norm(offsets - np.outer(offsets @ along, along), axis=1).max()
    )


def _fitted_circle(value: Any) -> FittedCurveType | None:
    """The circle an edge lies on within the recognition tolerance, if any"""
    start, end = value.interval
    points = np.array(
        [value.point_at(float(t)) for t in np.linspace(start, end, 17)], dtype=float
    )
    middle = points.mean(axis=0)
    centred = points - middle
    _, singular, frame = np.linalg.svd(centred)
    if singular[1] <= 1e-12 or singular[2] > GEOM_TYPE_TOLERANCE:
        return None
    x_dir, y_dir, normal = frame
    flat = np.column_stack([centred @ x_dir, centred @ y_dir])
    # least squares circle: x^2 + y^2 = 2 a x + 2 b y + c
    system = np.column_stack([2 * flat, np.ones(len(flat))])
    rhs = (flat**2).sum(axis=1)
    (a, b, c), *_ = np.linalg.lstsq(system, rhs, rcond=None)
    radius_sq = c + a * a + b * b
    if radius_sq <= 0:
        return None
    radius = float(np.sqrt(radius_sq))
    if radius > 1e6:
        return None
    centre = middle + a * x_dir + b * y_dir
    deviation = np.abs(np.linalg.norm(points - centre, axis=1) - radius).max()
    off_plane = np.abs((points - centre) @ normal).max()
    if max(deviation, off_plane) > min(GEOM_TYPE_TOLERANCE, _CIRCLE_FIT * _bend(points)):
        return None
    # the axis about which the edge turns counterclockwise
    turn = np.cross(points[0] - centre, points[1] - centre)
    if turn @ normal < 0:
        normal = -normal
    return FittedCurveType(
        "circle",
        tuple(float(x) for x in centre),
        tuple(float(x) for x in normal),
        radius,
    )


def _fitted_ellipse(value: Any) -> FittedCurveType | None:
    """The ellipse an edge lies on within the recognition tolerance, if any

    Only asked of rational splines and intersection curves: a polynomial
    spline is never exactly a conic, and a short one can come close to many.
    """
    start, end = value.interval
    count = 32
    points = np.array(
        [value.point_at(float(t)) for t in np.linspace(start, end, count + 1)],
        dtype=float,
    )
    middle = points.mean(axis=0)
    centred = points - middle
    _, singular, frame = np.linalg.svd(centred)
    if singular[1] <= 1e-9 * singular[0] or singular[2] > GEOM_TYPE_TOLERANCE:
        return None
    normal = frame[2]
    if np.abs(centred @ normal).max() > GEOM_TYPE_TOLERANCE:
        return None  # not flat
    scale = float(singular[0]) / np.sqrt(len(points))
    flat = centred @ frame[:2].T / scale
    x, y = flat[:, 0], flat[:, 1]
    design = np.column_stack([x * x, x * y, y * y, x, y, np.ones_like(x)])
    a, b, c, d, e, f = np.linalg.svd(design)[2][-1]
    if b * b - 4 * a * c >= 0:
        return None  # a parabola or a hyperbola
    x0, y0 = np.linalg.solve([[2 * a, b], [b, 2 * c]], [-d, -e])
    constant = a * x0 * x0 + b * x0 * y0 + c * y0 * y0 + d * x0 + e * y0 + f
    values, vectors = np.linalg.eigh(np.array([[a, b / 2], [b / 2, c]]))
    if constant == 0 or np.any(-constant / values <= 0):
        return None
    radii = np.sqrt(-constant / values) * scale
    first = int(np.argmax(radii))  # the major axis (the conic's sign varies)
    major, minor = float(radii[first]), float(radii[1 - first])
    if major > 1e6 or abs(major - minor) <= GEOM_TYPE_TOLERANCE:
        return None  # a line or a circle, read as such elsewhere
    centre = middle + scale * (x0 * frame[0] + y0 * frame[1])
    x_dir = vectors[0, first] * frame[0] + vectors[1, first] * frame[1]
    y_dir = np.cross(normal, x_dir)
    # the distance of each sample from the ellipse, to first order
    local = np.column_stack([(points - centre) @ x_dir, (points - centre) @ y_dir])
    level = (local[:, 0] / major) ** 2 + (local[:, 1] / minor) ** 2 - 1
    slope = 2 * np.hypot(local[:, 0] / major**2, local[:, 1] / minor**2)
    if np.any(slope <= 0) or np.abs(level / slope).max() > GEOM_TYPE_TOLERANCE:
        return None
    # the axis about which the edge turns counterclockwise
    turn = np.cross(points[0] - centre, points[count // 4] - centre)
    if turn @ normal < 0:
        normal = -normal
    return FittedCurveType(
        "ellipse",
        tuple(float(v) for v in centre),
        tuple(float(v) for v in normal),
        major,
        minor_radius=minor,
        x_axis=tuple(float(v) for v in x_dir),
    )


def _rational_hyperbola(value: Any) -> FittedCurveType | None:
    """The hyperbola a single rational quadratic span is, if it is one

    A rational quadratic Bezier with end weights w0, w2 and middle weight w1
    is a conic: an ellipse for w1 < sqrt(w0 w2), a parabola for equality and
    a hyperbola above. The kernel stores a hyperbola as such a span whose
    knots are the hyperbolic angles of its end poles (in either order) and
    whose middle weight is cosh of half their difference; only a span of
    that kind (or a trimmed piece of one) is read as the hyperbola, so that
    a weighted spline made from poles stays a spline, as upstream has it.
    """
    curve = value.to_curve() if hasattr(value, "to_curve") else value
    try:
        record = json.loads(curve.to_record_json())["curve"]
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    homogeneous = record.get("homogeneous") or []
    knots = record.get("knots") or []
    if record.get("kind") != "rational_spline" or len(homogeneous) != 3:
        return None
    if len(knots) != 6 or len(set(knots[:3])) != 1 or len(set(knots[3:])) != 1:
        return None
    weights = [float(h[3]) for h in homogeneous]
    if min(weights) <= 0 or weights[1] <= (1 + 1e-9) * np.sqrt(weights[0] * weights[2]):
        return None
    start, end = value.interval
    count = 16
    points = np.array(
        [value.point_at(float(t)) for t in np.linspace(start, end, count + 1)],
        dtype=float,
    )
    middle = points.mean(axis=0)
    centred = points - middle
    _, singular, frame = np.linalg.svd(centred)
    if singular[1] <= 1e-9 * singular[0] or singular[2] > GEOM_TYPE_TOLERANCE:
        return None
    normal = frame[2]
    scale = float(singular[0]) / np.sqrt(len(points))
    flat = centred @ frame[:2].T / scale
    x, y = flat[:, 0], flat[:, 1]
    design = np.column_stack([x * x, x * y, y * y, x, y, np.ones_like(x)])
    a, b, c, d, e, f = np.linalg.svd(design)[2][-1]
    if b * b - 4 * a * c <= 0:
        return None
    x0, y0 = np.linalg.solve([[2 * a, b], [b, 2 * c]], [-d, -e])
    constant = a * x0 * x0 + b * x0 * y0 + c * y0 * y0 + d * x0 + e * y0 + f
    values, vectors = np.linalg.eigh(np.array([[a, b / 2], [b / 2, c]]))
    if constant == 0 or values[0] * values[1] >= 0:
        return None
    # the transverse axis is the one whose eigenvalue has the other sign
    across = 0 if values[0] * constant < 0 else 1
    major = float(np.sqrt(-constant / values[across])) * scale
    minor = float(np.sqrt(constant / values[1 - across])) * scale
    centre = middle + scale * (x0 * frame[0] + y0 * frame[1])
    x_dir = vectors[0, across] * frame[0] + vectors[1, across] * frame[1]
    if float((points[count // 2] - centre) @ x_dir) < 0:
        x_dir = -x_dir
    y_dir = np.cross(normal, x_dir)
    local = np.column_stack([(points - centre) @ x_dir, (points - centre) @ y_dir])
    level = (local[:, 0] / major) ** 2 - (local[:, 1] / minor) ** 2 - 1
    slope = 2 * np.hypot(local[:, 0] / major**2, local[:, 1] / minor**2)
    if np.any(slope <= 0) or np.abs(level / slope).max() > GEOM_TYPE_TOLERANCE:
        return None
    # the span's end poles (the whole span, also of a trimmed curve) at the
    # angles its knots give, and its middle weight cosh of half the span
    ends = np.array([knots[0], knots[-1]], dtype=float)
    span = max(abs(ends[1] - ends[0]), 1e-12)
    if abs(weights[1] / np.sqrt(weights[0] * weights[2]) - np.cosh(span / 2)) > 1e-9 * np.cosh(span / 2):
        return None
    poles = np.array(
        [[float(v) / float(h[3]) for v in h[:3]] for h in (homogeneous[0], homogeneous[2])]
    )
    angles = np.arcsinh((poles - centre) @ y_dir / minor)
    # either way round (a reversed curve keeps its knots) and either side
    # of the transverse axis
    misses = [
        np.abs(angles - sign * order).max()
        for order in (ends, ends[::-1])
        for sign in (1, -1)
    ]
    if min(misses) > 1e-7 * span:
        return None  # a weighted spline that is not a stored hyperbola
    return FittedCurveType(
        "hyperbola",
        tuple(float(v) for v in centre),
        tuple(float(v) for v in normal),
        major,
        minor_radius=minor,
        x_axis=tuple(float(v) for v in x_dir),
    )


# ---- methods not yet ported ----

VALUE_TYPES = (
    Body,
    Group,
    Chain,
    sc.Wire,
    Point,
    Curve,
    sc.Face,
    sc.Edge,
    sc.Vertex,
    sc.Shell,
)


def is_value(obj: Any) -> bool:
    """Is ``obj`` a kernel value a Shape can wrap"""
    return isinstance(obj, VALUE_TYPES)


def _is_foreign_call(error: BaseException) -> bool:
    """Did ``error`` come from handing a kernel value to code written for
    another kernel's objects"""
    if isinstance(error, TypeError):
        message = str(error)
        return "incompatible" in message and "arguments" in message
    if isinstance(error, AttributeError):
        obj = getattr(error, "obj", None)
        # kernel values, and geometry objects, which no longer convert to
        # another kernel's types (``Vector.to_pnt``, ``Plane.wrapped``, ...)
        return isinstance(obj, VALUE_TYPES) or type(obj).__module__ == (
            "build123d.geometry"
        )
    return False


def _guarded(function: Any, gap_id: str, what: str) -> Any:
    def call(*args: Any, **kwargs: Any) -> Any:
        try:
            return function(*args, **kwargs)
        except KernelGapError as error:
            if getattr(error, "operation", None) == "occt-shape":
                raise gap(gap_id, what) from error
            raise
        except (TypeError, AttributeError) as error:
            if _is_foreign_call(error):
                raise gap(gap_id, what) from error
            raise

    call.__name__ = getattr(function, "__name__", "call")
    call.__qualname__ = getattr(function, "__qualname__", call.__name__)
    call.__doc__ = getattr(function, "__doc__", None)
    call.__wrapped__ = function  # type: ignore[attr-defined]
    return call


def guard_unported(cls: type, gap_id: str, ported: Iterable[str] = ()) -> None:
    """Turn the failures of ``cls``'s methods that are not ported yet into gaps

    A method written for another kernel fails when it meets a kernel value,
    with a TypeError or AttributeError, or by producing a shape this kernel
    can't hold. Each method defined on ``cls`` (not inherited, not a dunder,
    not in ``ported``) re-raises those failures as ``KernelGapError`` with
    ``gap_id``. Other errors pass through unchanged.
    """
    ported = set(ported)
    for name, attr in list(vars(cls).items()):
        if (name.startswith("__") and name.endswith("__")) or name in ported:
            continue
        what = f"{cls.__name__}.{name}"
        if isinstance(attr, staticmethod):
            setattr(cls, name, staticmethod(_guarded(attr.__func__, gap_id, what)))
        elif isinstance(attr, classmethod):
            setattr(cls, name, classmethod(_guarded(attr.__func__, gap_id, what)))
        elif isinstance(attr, property):
            setattr(
                cls,
                name,
                property(
                    _guarded(attr.fget, gap_id, what) if attr.fget else None,
                    _guarded(attr.fset, gap_id, what) if attr.fset else None,
                    attr.fdel,
                    attr.__doc__,
                ),
            )
        elif isinstance(attr, types.FunctionType):
            setattr(cls, name, _guarded(attr, gap_id, what))
