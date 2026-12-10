"""
build123d topology

name: history.py
by:   Gumyr
date: September 10, 2026

desc:
    What an operation did to the sub-shapes of its inputs, as the kernel
    reports it: which sub-shapes it left alone, which it rebuilt (modified),
    which it created from another (generated) and which it removed. The
    record from one operation can be merged with the next and the chain read
    from the original inputs to the final result.

    The builders use this to answer Select.LAST and Select.NEW without
    comparing shapes before and after: a face the operation only trimmed is
    a modified face, not a new one.

    The kernel reports what became of faces and edges; solids are followed
    as whole bodies. It keeps no history of vertices, so a selection of
    vertices by what an operation did is a kernel gap.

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
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
from typing_extensions import Self

from . import _kernel as kernel
from ._kernel import Body, gap, sc

# How a sub-shape of a result relates to a sub-shape it came from
KEPT = "kept"  # the same sub-shape, carried through unchanged
MODIFIED = "modified"  # rebuilt: trimmed, split, merged or moved
GENERATED = "generated"  # made from a sub-shape of another kind

# Step: a result sub-shape -> the input sub-shapes it came from, each with how
Step = dict[Any, list[tuple[Any, str]]]


def _then(first: str, second: str) -> str:
    """The relation of two relations one after the other"""
    if GENERATED in (first, second):
        return GENERATED
    if MODIFIED in (first, second):
        return MODIFIED
    return KEPT


def _key(sub: Any) -> Any:
    return kernel.same_key(sub)


def _is_vertex(shape: Any) -> bool:
    return isinstance(shape, (sc.Vertex, kernel.Point))


def tracked_subshapes(values: Iterable[Any]) -> list[Any]:
    """Every distinct edge, face and solid of the given kernel values: what a
    record can speak of (vertices have no history)"""
    found: list[Any] = []
    seen: set = set()
    for value in values:
        if value is None or kernel.is_empty(value):
            continue
        for kind in ("Edge", "Face", "Solid"):
            for sub in kernel.entities(value, kind):
                key = _key(sub)
                if key not in seen:
                    seen.add(key)
                    found.append(sub)
    return found


def _blended_from(
    face: Any, edges: Sequence[Any], middles: Sequence[Any], face_origins: list
) -> Any:
    """The blended edge a new face of a blend was made from: of the edges
    whose faces the new face's neighbours all come from (or, failing any,
    some come from; or, failing any, of all the edges), the one whose middle
    is nearest the face, the first of any as near. None if no distance can be
    measured.

    A blend's new face lies between what is left of the faces of the edge it
    rounds off: looking only there, rather than measuring the face against
    every blended edge, keeps a blend of many edges from costing the square
    of their number.
    """
    around = set()
    for neighbour in face.adjacent_faces():
        around.update(
            index
            for operand, relation, index in face_origins[neighbour.index]
            if operand == 0 and relation == "face"
        )
    sides = [{f.index for f in edge.faces()} for edge in edges]
    numbers = [i for i, own in enumerate(sides) if own <= around]
    if not numbers:
        numbers = [i for i, own in enumerate(sides) if own & around]
    if not numbers:
        numbers = list(range(len(edges)))

    def distance(number: int) -> float:
        try:
            return face.closest_point(middles[number])[2]
        except kernel.KernelError:
            return float("inf")

    found = [distance(n) for n in numbers]
    best = min(range(len(numbers)), key=found.__getitem__)
    return edges[numbers[best]] if found[best] < float("inf") else None


class ShapeHistory:
    """The record of what an operation did to its inputs' sub-shapes.

    Each tracked sub-shape of an input ends up in one of four states in the
    result: untouched (it is still there, unchanged), modified (rebuilt into
    one or more sub-shapes of the same kind), generating (a sub-shape of
    another kind was made from it, as a face is made from an edge by an
    extrusion) or removed.

    A record is a chain of steps, one per kernel operation; each step says,
    for every face, edge and solid of that operation's result, which
    sub-shapes of its operands it came from. Records chain with
    :meth:`merge`, so that a face of the original input still maps to the
    face it became after several operations.

    A record also knows which inputs were already there (``before``) and which
    the operation brought in (``brought``): for ``a + b`` the argument and the
    tool. That is what lets a sub-shape of the result be classified as last or
    new, see :meth:`is_last` and :meth:`is_new`.
    """

    def __init__(
        self,
        history: Iterable[Step] | None = None,
        before: Iterable[Any] = (),
        brought: Iterable[Any] = (),
    ):
        self.steps: list[Step] = [] if history is None else list(history)
        self.before: list[Any] = list(before)
        self.brought: list[Any] = list(brought)
        self._traces: tuple[Trace, Trace] | None = None
        self._resolved: dict[Any, frozenset] = {}

    # ---- Constructors ----

    @classmethod
    def from_kernel(
        cls,
        record: Any,
        operands: Sequence[Body],
        result: Body,
        lumps: Sequence[tuple[Body, list[int], list[int]]] | None = None,
        before: Iterable[Any] = (),
        brought: Iterable[Any] = (),
        blended: Sequence[Any] = (),
    ) -> ShapeHistory:
        """The record of one kernel operation

        Args:
            record: the kernel's ``History`` of the operation
            operands: the bodies it was given, in the kernel's operand order
            result: the body it returned
            lumps: the result split into solids, as
                ``kernel.lumps_with_indices(result)``; the record then speaks
                of the lumps' sub-shapes
            before, brought: the inputs that were there and that were brought
            blended: for a fillet or chamfer, the edges of the first operand
                it rounded off; each new face the kernel attributes to nothing
                is generated from the nearest of them
        """
        if lumps is None:
            lumps = [
                (
                    result,
                    list(range(len(result.faces()))),
                    list(range(len(result.edges()))),
                )
            ]
        step: Step = {}
        operand_faces = [o.faces() for o in operands]
        operand_edges = [o.edges() for o in operands]

        def sources(origins, change, kind):
            found = []
            for operand, relation, index in origins:
                if operand >= len(operands):
                    continue
                if relation in ("face", "offset_of"):
                    source = operand_faces[operand][index]
                    same_kind = kind == "face"
                elif relation == "edge":
                    source = operand_edges[operand][index]
                    same_kind = kind == "edge"
                elif relation == "along_edge":
                    source = operand_edges[operand][index]
                    same_kind = False
                elif relation == "along_face":
                    source = operand_faces[operand][index]
                    same_kind = False
                else:  # swept from a profile curve, a cap: no sub-shape of a body
                    continue
                if not same_kind:
                    how = GENERATED
                elif change == "kept":
                    how = KEPT
                else:
                    how = MODIFIED
                found.append((source, how))
            return found

        face_changes = record.face_changes
        edge_changes = record.edge_changes
        face_origins = list(record.face_origins)
        edge_origins = list(record.edge_origins)
        if blended:
            result_faces = result.faces()
            edges = list(blended)
            middles = []
            for edge in edges:
                start, end = edge.interval
                middles.append(edge.point_at((start + end) / 2))
            for old, origins in enumerate(face_origins):
                if origins or face_changes[old] == "kept":
                    continue
                nearest = _blended_from(result_faces[old], edges, middles, face_origins)
                if nearest is not None:
                    face_origins[old] = [(0, "along_edge", nearest.index)]
        result_edges = result.edges()
        for old, origins in enumerate(edge_origins):
            if origins or edge_changes[old] == "kept":
                continue
            # an edge made where faces meet, as two faces of a boolean
            # intersect, comes from no edge: it is generated from the input
            # faces of the faces it bounds
            between = []
            for face in result_edges[old].faces():
                between.extend(
                    (operand, "along_face", index)
                    for operand, relation, index in face_origins[face.index]
                    if relation in ("face", "offset_of")
                )
            edge_origins[old] = between
        kept: list[tuple[Any, Any]] = []
        merged: list[Any] = []
        for lump, faces, edges in lumps:
            own_faces = lump.faces()
            own_edges = lump.edges()
            contributing: dict[int, list[str]] = {}
            for new, old in enumerate(faces):
                found = sources(face_origins[old], face_changes[old], "face")
                step[_key(own_faces[new])] = found
                if len(found) == 1 and found[0][1] == KEPT:
                    kept.append((own_faces[new], found[0][0]))
                elif sum(how != GENERATED for _source, how in found) > 1:
                    merged.append(own_faces[new])
                for operand, _relation, _index in face_origins[old]:
                    contributing.setdefault(operand, []).append(face_changes[old])
            for new, old in enumerate(edges):
                found = sources(edge_origins[old], edge_changes[old], "edge")
                step[_key(own_edges[new])] = found
                if len(found) == 1 and found[0][1] == KEPT:
                    kept.append((own_edges[new], found[0][0]))
            # a solid is carried through when it is one operand's, unchanged;
            # any other solid of the result is a new one
            solid_sources: list[tuple[Any, str]] = []
            if len(contributing) == 1:
                ((operand, changes),) = contributing.items()
                if (
                    operand < len(operands)
                    and all(c == "kept" for c in changes)
                    and len(changes) == len(operand_faces[operand])
                ):
                    solid_sources.append((operands[operand], KEPT))
                    kept.append((lump, operands[operand]))
                    if operands[operand].solid_count() == 1:
                        shells = operands[operand].shells()
                        if len(shells) == len(lump.shells()):
                            kept.extend(zip(lump.shells(), shells))
            step[_key(lump)] = solid_sources
        # what the operation left alone is, as on OpenCASCADE, the same
        # sub-shape in the result: equal, hashing alike and `is_same`
        kernel.carry_identity(_around_merges(kept, merged))
        return cls([step], before, brought)

    @classmethod
    def of_curves(
        cls,
        inputs: Iterable[Any],
        results: Iterable[Any],
        tolerance: float = 1e-6,
    ) -> ShapeHistory:
        """The record of a boolean of edges and wires, read from the geometry:
        each result edge comes from the input edges it lies along, kept if it
        is one of them and modified (trimmed, split or merged) otherwise. The
        kernel's curve booleans keep no record of their own."""
        sources = tracked_subshapes(inputs)
        step: Step = {}
        for value in results:
            for edge in kernel.entities(value, "Edge"):
                start, end = edge.interval
                probes = [edge.point_at(t) for t in (start, (start + end) / 2, end)]
                found = []
                for source in sources:
                    if _key(source) == _key(edge):
                        found.append((source, KEPT))
                        continue
                    try:
                        on = all(source.closest_point(p)[2] < tolerance for p in probes)
                    except kernel.KernelError:
                        on = False
                    if on:
                        found.append((source, MODIFIED))
                step[_key(edge)] = found
        return cls([step])

    @classmethod
    def _unsupported(cls, *_args: Any, **_kwargs: Any) -> ShapeHistory:
        raise gap("history", "a record of another kernel's algorithm")

    # The records of OpenCASCADE's algorithms have no counterpart here
    from_boolean = _unsupported
    from_unify = _unsupported
    from_algorithm = _unsupported
    from_sewing = _unsupported
    from_relocation = _unsupported

    @classmethod
    def of(cls, *shapes: object) -> ShapeHistory | None:
        """The records the given shapes carry from the operations that made them,
        merged into one, or None if none of them carries one.

        A ``Shape`` made by an operation that records holds the record as
        ``_history``; anything else, including a list of shapes, is looked
        through for shapes that do.
        """
        found: list[ShapeHistory] = []
        for shape in shapes:
            if isinstance(shape, (list, tuple)):
                nested = cls.of(*shape)
                if nested is not None and not any(nested is f for f in found):
                    found.append(nested)
            else:
                history = getattr(shape, "_history", None)
                if isinstance(history, ShapeHistory) and not any(
                    history is f for f in found
                ):
                    found.append(history)
        if not found:
            return None
        if len(found) == 1:
            return found[0]
        # records side by side: each speaks of its own result's sub-shapes
        side_by_side: Step = {}
        for history in found:
            side_by_side.update(history._flattened())
        return cls(
            [side_by_side],
            before=[s for h in found for s in h.before],
            brought=[s for h in found for s in h.brought],
        )

    # ---- Instance Methods ----

    def _flattened(self) -> Step:
        """The whole chain as one step from the last result's sub-shapes"""
        if not self.steps:
            return {}
        return {key: list(self._resolve(key)) for key in self.steps[-1]}

    def _resolve(self, key: Any) -> frozenset:
        """The input sub-shapes a result sub-shape came from, through every
        step, each with how; a sub-shape no step speaks of is itself"""
        cached = self._resolved.get(key)
        if cached is not None:
            return cached
        current: set[tuple[Any, str]] = {(key, KEPT)}
        for step in reversed(self.steps):
            following: set[tuple[Any, str]] = set()
            for sub, how in current:
                origins = step.get(sub)
                if origins is None:
                    following.add((sub, how))
                    continue
                for source, relation in origins:
                    following.add((_key(source), _then(relation, how)))
            current = following
        resolved = frozenset(current)
        self._resolved[key] = resolved
        return resolved

    def add_modified(self, before: Any, after: Any) -> Self:
        """Record that ``before`` was rebuilt into ``after``."""
        if before is None or after is None:
            return self
        self.steps.append({_key(after): [(before, MODIFIED)]})
        self._forget()
        return self

    def add_same(self, before: Body, after: Body) -> Self:
        """Record that ``after`` is ``before`` described anew (moved, or put on
        another frame): its faces, edges and solids, number for number, are
        those of ``before``"""
        if before is after:
            return self
        pairs = [(before, after)]
        for kind in ("faces", "edges"):
            old = getattr(before, kind)()
            new = getattr(after, kind)()
            if len(old) != len(new):
                return self
            pairs.extend(zip(old, new))
        last = self.steps[-1] if self.steps else None
        added: Step = {}
        for was, now in pairs:
            if last is not None and _key(was) in last:
                # a result of the last step: it is now known by another name
                last[_key(now)] = last.pop(_key(was))
            else:
                added[_key(now)] = [(was, KEPT)]
        if added:
            self.steps.append(added)
        self._forget()
        return self

    def merge(self, later: ShapeHistory | None) -> Self:
        """Extend this record with the operation that came after it."""
        if later is not None and later is not self:
            self.steps.extend(later.steps)
            self._forget()
        return self

    def with_inputs(self, before: Iterable[Any], brought: Iterable[Any]) -> Self:
        """Say which inputs were already there and which were brought in."""
        self.before = list(before)
        self.brought = list(brought)
        self._traces = None
        return self

    def _forget(self) -> None:
        self._traces = None
        self._resolved = {}

    def _from(self) -> tuple[Trace, Trace]:
        """The record read from the result's side, for each set of inputs."""
        if self._traces is None:
            self._traces = (Trace(self, self.before), Trace(self, self.brought))
        return self._traces

    def is_last(self, shape: Any) -> bool:
        """Did the operation bring this sub-shape of the result in, or create it?

        A sub-shape that descends from something brought in, untouched or
        rebuilt, is last, including one that also descends from what was there
        before. One that descends only from what was there before is not. One
        the record cannot attribute to any input is new, and so last.
        """
        from_before, from_brought = self._from()
        if from_brought.is_untouched(shape) or from_brought.is_modified(shape):
            return True
        return not (from_before.is_untouched(shape) or from_before.is_modified(shape))

    def is_new(self, shape: Any) -> bool:
        """Did this sub-shape of the result exist in no input, in any form?"""
        from_before, from_brought = self._from()
        for trace in (from_brought, from_before):
            if trace.is_untouched(shape) or trace.is_modified(shape):
                return False
        return True

    def _descendants(self, shape: Any, how: str) -> list[Any]:
        """The sub-shapes of the result that came from ``shape`` as ``how``"""
        if _is_vertex(shape):
            raise gap("history", "what an operation did to a vertex")
        if not isinstance(shape, (sc.Face, sc.Edge, Body)) or not self.steps:
            return []
        key = _key(shape)
        return [
            result
            for result in self.steps[-1]
            if result != key and (key, how) in self._resolve(result)
        ]

    def modified(self, shape: Any) -> list[Any]:
        """What an input sub-shape was rebuilt into, if anything."""
        return self._descendants(shape, MODIFIED)

    def generated(self, shape: Any) -> list[Any]:
        """What was made from an input sub-shape, if anything."""
        return self._descendants(shape, GENERATED)

    def is_removed(self, shape: Any) -> bool:
        """Was an input sub-shape removed by the operation?"""
        if _is_vertex(shape):
            raise gap("history", "what an operation did to a vertex")
        if not isinstance(shape, (sc.Face, sc.Edge, Body)) or not self.steps:
            return False
        key = _key(shape)
        for result in self.steps[-1]:
            for source, how in self._resolve(result):
                if source == key and how != GENERATED:
                    return False
        return True

    def trace(self, inputs: Iterable[Any]) -> Trace:
        """Index the record from the result's side for the given inputs."""
        return Trace(self, inputs)


class Trace:
    """The record of a :class:`ShapeHistory` read from the result's side.

    Built for a set of inputs, it answers for any sub-shape of the result
    whether it was one of those inputs' sub-shapes left untouched, was
    modified from one, or was generated from one.
    """

    def __init__(self, history: ShapeHistory, inputs: Iterable[Any]):
        self.history = history
        self.inputs = {_key(sub) for sub in tracked_subshapes(inputs)}

    def _relations(self, shape: Any) -> set[str]:
        if _is_vertex(shape):
            raise gap("history", "what an operation did to a vertex")
        return {
            how
            for source, how in self.history._resolve(_key(shape))
            if source in self.inputs
        }

    def is_untouched(self, shape: Any) -> bool:
        """Was this result sub-shape an input sub-shape, unchanged?"""
        return KEPT in self._relations(shape)

    def is_modified(self, shape: Any) -> bool:
        """Was this result sub-shape rebuilt from an input sub-shape?"""
        return MODIFIED in self._relations(shape)

    def is_generated(self, shape: Any) -> bool:
        """Was this result sub-shape made from an input sub-shape of another kind?"""
        return GENERATED in self._relations(shape)

    def is_descendant(self, shape: Any) -> bool:
        """Did this result sub-shape come from the inputs in any way?"""
        return bool(self._relations(shape))


def _sheet_pieces(result: Body) -> list[tuple[Body, list[int], list[int]]]:
    """A sheet result as the one-face sheets a boolean of faces gives, each with
    the record indices in ``result`` of its face and of its edges"""
    faces = result.faces()
    if len(faces) <= 1:
        return [
            (
                result,
                list(range(len(faces))),
                list(range(len(result.edges()))),
            )
        ]
    index_of = {_key(edge): i for i, edge in enumerate(result.edges())}
    pieces = []
    for number, face in enumerate(faces):
        sheet = face.to_sheet()
        bounding = face.edges()
        edges = []
        for edge in sheet.edges():
            start, end = edge.interval
            middle = np.array(edge.point_at((start + end) / 2))
            match = None
            for candidate in bounding:
                low, high = candidate.interval
                there = np.array(candidate.point_at((low + high) / 2))
                if np.linalg.norm(there - middle) < 1e-7:
                    match = candidate
                    break
            if match is None or _key(match) not in index_of:
                edges = []
                break
            edges.append(index_of[_key(match)])
        if len(edges) != len(sheet.edges()):
            edges = []  # unmatched: the piece's edges are not attributed
        pieces.append((sheet, [number], edges))
    return pieces


def recorded_operation(
    operation: str, body: Body, tools: Sequence[Body], split: bool
) -> tuple[list[Body], ShapeHistory]:
    """One kernel boolean with its record; the result in solids or one-face
    sheets when ``split``, else whole"""
    answer = sc.boolean(operation, body, list(tools), history=True)
    if answer is None or answer[0] is None or answer[0].kind == "empty":
        return [], ShapeHistory()
    result, record = answer
    operands = [body, *tools]
    if not split:
        lumps = None
    elif result.kind == "sheet":
        lumps = _sheet_pieces(result)
    else:
        lumps = kernel.lumps_with_indices(result)
    history = ShapeHistory.from_kernel(record, operands, result, lumps)
    if lumps is None:
        return [result], history
    return [lump for lump, _faces, _edges in lumps], history


def recorded_boolean(
    arg_bodies: list[Body], tool_bodies: list[Body], operation: str
) -> tuple[list[Body], ShapeHistory]:
    """The boolean of argument and tool bodies, as the kernel's booleans give
    it, with the record of what it did to their faces, edges and solids

    Returns:
        the result's solids (or one-face sheets for a boolean of faces) and the
        record
    """
    if operation == "fuse":
        everything = arg_bodies + tool_bodies
        if len(everything) == 1:
            return kernel.result_values(everything[0]), ShapeHistory()
        return recorded_operation("fuse", everything[0], everything[1:], True)
    if operation == "cut":
        found: list[Body] = []
        side_by_side: Step = {}
        for body in arg_bodies:
            pieces, history = recorded_operation("cut", body, tool_bodies, True)
            found.extend(pieces)
            side_by_side.update(history._flattened())
        return found, ShapeHistory([side_by_side])
    if operation == "intersect":
        if not arg_bodies or not tool_bodies:
            return [], ShapeHistory()
        fused: Step = {}

        def joined(bodies: list[Body]) -> Body | None:
            if len(bodies) == 1:
                return bodies[0]
            pieces, history = recorded_operation("fuse", bodies[0], bodies[1:], False)
            fused.update(history._flattened())
            return pieces[0] if pieces else None

        first = joined(arg_bodies)
        second = joined(tool_bodies)
        if first is None or second is None:
            return [], ShapeHistory()
        found, history = recorded_operation("intersect", first, [second], True)
        return found, ShapeHistory([fused] if fused else []).merge(history)
    raise ValueError(f"Unknown boolean operation {operation}")


def _probe(sub: Any) -> tuple[Any, ...]:
    """A point inside a face, or the ends and middle of an edge"""
    if isinstance(sub, sc.Face):
        (u0, u1), (v0, v1) = sub.uv_bounds()
        return (sub.closest_point(sub.point_at((u0 + u1) / 2, (v0 + v1) / 2))[0],)
    start, end = sub.interval
    return tuple(sub.point_at(t) for t in (start, (start + end) / 2, end))


def _box(sub: Any) -> tuple[np.ndarray, np.ndarray] | None:
    """The axis-aligned box of an edge or a planar face, as (low, high), from
    the curves (a curved face can bulge out of its edges' box: None)"""
    if isinstance(sub, sc.Face):
        if sub.surface_type(kernel.GEOM_TYPE_TOLERANCE).kind != "plane":
            return None
        boxes = [edge.to_curve().bounding_box() for edge in sub.edges()]
        if not boxes:
            return None
        return (
            np.min([low for low, _high in boxes], axis=0),
            np.max([high for _low, high in boxes], axis=0),
        )
    low, high = sub.to_curve().bounding_box()
    return np.asarray(low, dtype=float), np.asarray(high, dtype=float)


def _faces_alike(old: Any, probe: Any, new: Any, check_inside: bool) -> bool:
    """Does ``old``, whose point ``probe`` lies on ``new``'s surface, face the
    same way as ``new``; with ``check_inside``, only when the point is inside
    ``new`` too (an old face on the surface of several new ones)"""
    if check_inside:
        normal = new.normal_at_point(probe)
    else:
        normal = new.normal_at(*new.closest_point(probe)[1])
    if normal is None:
        return False
    return float(np.dot(normal, old.normal_at(*old.closest_point(probe)[1]))) > 0.5


def _lies_on(points: tuple[Any, ...], sub: Any, tolerance: float) -> bool:
    try:
        return all(sub.closest_point(p)[-1] < tolerance for p in points)
    except kernel.KernelError:
        return False


def merged_faces(
    body: Body, tolerance: float = 1e-6
) -> tuple[Body, ShapeHistory] | None:
    """A solid or sheet with the faces that lie on one surface merged, as the kernel's
    ``merge_faces`` gives it, and the record of what became of its faces and
    edges, read from the geometry: each face or edge of the result comes from
    those of ``body`` that lie on it. None when nothing merges."""
    if body.kind not in ("solid", "sheet") or len(body.faces()) < 2:
        return None
    if body.kernel_id in _NOTHING_TO_MERGE or not _may_merge(body):
        return None
    try:
        result = sc.merge_faces(body)
        # a merge can leave an edge the kernel cannot read back (a curve with
        # no B-spline form): keep the faces as they were
        unchanged = len(result.faces()) == len(body.faces()) and len(
            result.edges()
        ) == len(body.edges())
    except kernel.KernelError:
        return None
    if unchanged:
        _remember_clean(body)
        return None
    return result, traced_rebuild(body, result, tolerance)


# Kernel bodies merge_faces left as they were, by kernel id, with a body
# placing each so the id is not reused: cleaning one again (a builder cleans
# what an operation inside it cleaned already), or a moved copy, is free
_NOTHING_TO_MERGE: dict[int, Body] = {}
_MOST_REMEMBERED = 512

# Surfaces whose faces carry a seam, an edge with the face on both sides
_PERIODIC = ("cylinder", "cone", "sphere", "torus")
_ANALYTIC = ("plane", "cylinder", "cone", "sphere", "torus")


def _remember_clean(body: Body) -> None:
    _NOTHING_TO_MERGE[body.kernel_id] = body
    if len(_NOTHING_TO_MERGE) > _MOST_REMEMBERED:
        del _NOTHING_TO_MERGE[next(iter(_NOTHING_TO_MERGE))]


def _close(a: Any, b: Any, tolerance: float) -> bool:
    return a is not None and b is not None and abs(a - b) <= tolerance


def _parallel(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return False
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return abs(float(np.dot(a, b))) >= (1.0 - 1e-6) * float(
        np.linalg.norm(a) * np.linalg.norm(b)
    )


def _one_surface(first: Any, second: Any, scale: float) -> bool:
    """Can two recognised surfaces be one, judged loosely: True unless they are
    of different kinds one of which is analytic, or analytic surfaces of one
    kind with different axes, centres or radii

    A face the recogniser leaves a spline lies on no analytic surface (it
    would be recognised as that surface), and the kernel's merge does not
    take a spline face into an analytic one.
    """
    if first.kind != second.kind:
        return first.kind not in _ANALYTIC and second.kind not in _ANALYTIC
    tolerance = 1e-3 * scale
    if first.kind == "plane":
        return _parallel(first.axis, second.axis)
    if first.kind == "cylinder":
        return (
            _parallel(first.axis, second.axis)
            and _close(first.radius, second.radius, tolerance)
            and _on_axis(second.origin, first.origin, first.axis, tolerance)
        )
    if first.kind == "cone":
        return (
            _parallel(first.axis, second.axis)
            and _close(first.half_angle, second.half_angle, 1e-3)
            and _same_point(first.apex, second.apex, tolerance)
        )
    if first.kind == "sphere":
        return _close(first.radius, second.radius, tolerance) and _same_point(
            first.origin, second.origin, tolerance
        )
    if first.kind == "torus":
        return (
            _close(first.radius, second.radius, tolerance)
            and _close(first.minor_radius, second.minor_radius, tolerance)
            and _parallel(first.axis, second.axis)
            and _same_point(first.origin, second.origin, tolerance)
        )
    return True


def _same_point(a: Any, b: Any, tolerance: float) -> bool:
    """Are two points one, or is either unknown"""
    if a is None or b is None:
        return True
    return float(np.linalg.norm(np.subtract(a, b, dtype=float))) <= tolerance


def _on_axis(point: Any, origin: Any, axis: Any, tolerance: float) -> bool:
    """Does a point lie on the line through ``origin`` along ``axis``, or is
    any of them unknown"""
    if point is None or origin is None or axis is None:
        return True
    offset = np.subtract(point, origin, dtype=float)
    direction = np.asarray(axis, dtype=float)
    direction = direction / np.linalg.norm(direction)
    across = offset - direction * float(np.dot(offset, direction))
    return float(np.linalg.norm(across)) <= tolerance


def _is_seam(edge: Any, face: Any) -> bool:
    """Does an edge lie where a face's surface closes on itself: on the first
    parameter line of a direction in which the surface's two ends meet"""
    (u0, u1), (v0, v1) = face.uv_bounds()
    start, end = edge.interval
    points = [
        np.asarray(edge.point_at(start + (end - start) * f)) for f in (0.25, 0.75)
    ]
    size = max(1.0, float(max(np.max(np.abs(p)) for p in points)))
    tolerance = 1e-6 * size
    lines = (
        (lambda w: face.point_at(u0, w), lambda w: face.point_at(u1, w), v0, v1),
        (lambda w: face.point_at(w, v0), lambda w: face.point_at(w, v1), u0, u1),
    )
    for first, last, low, high in lines:
        if high <= low:
            continue
        samples = np.linspace(low, high, 33)
        ends_meet = all(
            float(np.linalg.norm(np.subtract(first(w), last(w)))) <= tolerance
            for w in samples[::8]
        )
        if not ends_meet:
            continue
        line = np.array([first(w) for w in samples], dtype=float)
        if all(_near_line(p, first, samples, line, tolerance) for p in points):
            return True
    return False


def _near_line(
    point: np.ndarray,
    along: Any,
    samples: np.ndarray,
    line: np.ndarray,
    tolerance: float,
) -> bool:
    """Is a point within ``tolerance`` of the curve ``along(w)``, sampled at
    ``samples`` as ``line``: the nearest sample refined by golden section"""
    nearest = int(np.argmin(np.linalg.norm(line - point, axis=1)))
    low = samples[max(nearest - 1, 0)]
    high = samples[min(nearest + 1, len(samples) - 1)]
    ratio = (math.sqrt(5) - 1) / 2

    def distance(w: float) -> float:
        return float(np.linalg.norm(np.subtract(along(w), point)))

    for _ in range(40):
        a = high - ratio * (high - low)
        b = low + ratio * (high - low)
        if distance(a) < distance(b):
            high = b
        else:
            low = a
    return distance((low + high) / 2) <= tolerance


def _may_merge(body: Body) -> bool:
    """Could the kernel's ``merge_faces`` change ``body``: False only when no
    edge lies between two faces that may be on one surface and no vertex
    joins just two edges between the same faces, the only places it merges.
    A cheap test made before the kernel's, which proves its result and costs
    far more; it answers True whenever it cannot tell."""
    try:
        faces = body.faces()
        low, high = body.bounding_box(tight=False)
        scale = max(1.0, float(np.max(np.abs(np.subtract(high, low)))))
        kinds = {
            face.index: face.surface_type(kernel.GEOM_TYPE_TOLERANCE) for face in faces
        }
        sides: dict[int, frozenset[int]] = {}
        for edge in body.edges():
            on = [face.index for face in edge.faces()]
            sides[edge.index] = frozenset(on)
            if len(set(on)) == 1:
                # a seam of a face of a solid, where the surface closes on
                # itself (a periodic surface's, or a spline's closed round, as
                # a swept tube's): no other face to merge with; anything else
                # (a slit, a sheet's rim) goes to the kernel
                if body.kind != "solid" or not (
                    kinds[on[0]].kind in _PERIODIC or _is_seam(edge, faces[on[0]])
                ):
                    return True
            elif len(on) != 2 or _one_surface(kinds[on[0]], kinds[on[1]], scale):
                return True
        for vertex in body.vertices():
            edges = {edge.index for edge in vertex.edges()}
            if len(edges) == 2:
                a, b = edges
                if sides[a] == sides[b]:
                    return True
    except (kernel.KernelError, KeyError, ValueError, TypeError):
        return True
    return False


def traced_rebuild(body: Body, result: Body, tolerance: float = 1e-6) -> ShapeHistory:
    """The record of ``body`` rebuilt as ``result`` on the same surfaces and
    curves, read from the geometry: each face or edge of the result comes
    from those of ``body`` that lie on it"""
    step: Step = {_key(result): [(body, MODIFIED)]}
    kept: list[tuple[Any, Any]] = []
    for kind in ("faces", "edges"):
        olds = getattr(body, kind)()
        news = getattr(result, kind)()
        probes = [_probe(old) for old in olds]
        points = np.array(probes, dtype=float).reshape(len(olds), -1, 3)
        found: list[list[int]] = []
        for new in news:
            # only the old ones whose probe points are in a new one's box can
            # lie on it: a cheap test that leaves few to project
            near = range(len(olds))
            box = _box(new)
            if box is not None:
                low, high = box
                margin = tolerance + 1e-6 * (1.0 + float(np.linalg.norm(high - low)))
                inside = np.all(
                    (points >= low - margin) & (points <= high + margin), axis=(1, 2)
                )
                near = np.flatnonzero(inside)
            found.append([i for i in near if _lies_on(probes[i], new, tolerance)])
        if kind == "faces":
            claims = Counter(i for sources in found for i in sources)
            found = [
                [
                    i
                    for i in sources
                    if _faces_alike(olds[i], probes[i][0], new, claims[i] > 1)
                ]
                for new, sources in zip(news, found)
            ]
        for new, sources in zip(news, found):
            if len(sources) == 1:
                old = olds[sources[0]]
                if kind == "faces":
                    a, b = old.area(), new.area()
                else:
                    a, b = old.length(), new.length()
                same = abs(a - b) <= tolerance * max(1.0, b)
            else:
                same = False
            how = KEPT if same else MODIFIED
            step[_key(new)] = [(olds[i], how) for i in sources]
            if same:
                kept.append((new, olds[sources[0]]))
    kernel.carry_identity(_away_from_merges(kept))
    return ShapeHistory([step])


def _around_merges(
    kept: list[tuple[Any, Any]], merged: Sequence[Any]
) -> list[tuple[Any, Any]]:
    """The kept faces and edges of an operation's result that stay the same
    sub-shapes where the kernel merged faces lying on one surface, as
    upstream's boolean leaves them to UnifySameDomain: that rebuilds the
    boundary of each face it merges and every face along that boundary"""
    if not merged:
        return kept
    rebuilt = {edge for face in merged for edge in face.edges()}
    return [
        (new, old)
        for new, old in kept
        if new not in rebuilt
        and not (isinstance(new, sc.Face) and any(e in rebuilt for e in new.edges()))
    ]


def _away_from_merges(kept: list[tuple[Any, Any]]) -> list[tuple[Any, Any]]:
    """The kept faces and edges of a rebuild that stay the same sub-shapes:
    as OpenCASCADE's UnifySameDomain rebuilds the boundary of every face it
    merges, and every face along that boundary, an edge is the same only
    where all its faces are kept, and a face only where all its edges are"""
    faces = {f for f, _source in kept if isinstance(f, sc.Face)}
    edges = {
        e
        for e, _source in kept
        if isinstance(e, sc.Edge) and all(f in faces for f in e.faces())
    }
    return [
        (new, old)
        for new, old in kept
        if new in edges
        or (isinstance(new, sc.Face) and all(e in edges for e in new.edges()))
    ]


def sewn_record(
    inputs: Sequence[Any], sewn: Body, tolerance: float = 1e-6
) -> ShapeHistory:
    """The record of a sewing, read from the geometry: the kernel's sewing
    keeps none. Sewing leaves the faces as they are, so each face of ``sewn``
    comes from the input face with its centre and area; it joins edges that
    lie on one another, so each edge comes from the input edges lying along
    it. Both are recorded as modified, as the sewn faces and edges are new
    ones."""
    step: Step = {}
    faces = [face for value in inputs for face in kernel.entities(value, "Face")]
    signatures = []
    for face in faces:
        view = kernel.face_view(face)
        signatures.append((face, view, np.asarray(view.center()), view.area()))
    for new in sewn.faces():
        centre, area = np.asarray(new.center()), new.area()
        found = []
        for face, view, other_centre, other_area in signatures:
            if np.linalg.norm(other_centre - centre) <= tolerance * max(
                1.0, area
            ) and abs(other_area - area) <= tolerance * max(1.0, area):
                # a one-face sheet is tracked as itself, and records of the
                # booleans that made it speak of its face
                found.append((face, MODIFIED))
                if view is not face:
                    found.append((view, MODIFIED))
        step[_key(new)] = found
    edges = [
        (edge, _probe(edge), edge.length())
        for value in inputs
        for edge in kernel.entities(value, "Edge")
    ]
    for new in sewn.edges():
        length = new.length()
        step[_key(new)] = [
            (edge, MODIFIED)
            for edge, points, other_length in edges
            if abs(other_length - length) <= tolerance * max(1.0, length)
            and _lies_on(points, new, tolerance)
        ]
    return ShapeHistory([step])
