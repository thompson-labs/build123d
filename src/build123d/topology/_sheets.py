"""
Faces and shells on solidcore

name: _sheets.py

desc:
    The kernel side of build123d's faces, shells and sketches. A free face is
    a one-face sheet body and a free shell a sheet body of connected faces
    (see port/DESIGN.md). This module makes them: planar faces from wires,
    with the surface parameterised as build123d expects, faces turned over,
    sheets split into their faces or shells, faces sewn into shells, and the
    2D booleans of sketches.

    Parameterisation of planar faces: the kernel chooses a plane's frame and
    a padded square domain of its own. build123d reads a face's normalized
    parameters (``position_at(0, 0)`` is a corner of the face's bounds), so
    planar faces made here are put on a frame given by the caller (a sketch's
    plane, a rectangle's plane) or the conventional frame of their normal,
    with the domain the face's own bounds in that frame.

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

import json
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from . import _kernel as kernel
from ._kernel import Body, Chain, Curve, KernelError, KernelGapError, gap, sc

# A frame on a plane: origin, x direction, y direction (unit, square)
Frame = tuple[np.ndarray, np.ndarray, np.ndarray]


# ---- wires as the kernel takes them ----


def curves_of(value: Any) -> list[Curve]:
    """The free curves of an edge, wire or compound of them, in order"""
    if isinstance(value, sc.Wire):
        return list(value.curves)
    if isinstance(value, (sc.Edge, Curve)):
        return [kernel.to_free(value)]
    if isinstance(value, Chain):
        return [kernel.to_free(e) if isinstance(e, sc.Edge) else e for e in value]
    if isinstance(value, kernel.Group):
        return [c for item in kernel.top_level(value) for c in curves_of(item)]
    if isinstance(value, list):
        return [c for item in value for c in curves_of(item)]
    raise ValueError(f"{kernel.kind_of(value)} is not an edge or a wire")


def binding_wire(value: Any, sequence: bool = False) -> sc.Wire:
    """A wire value as the binding's Wire, its edges end to end

    Raises:
        ValueError: the edges do not join into one chain
    """
    if isinstance(value, sc.Wire) and not sequence:
        return value
    curves = curves_of(value)
    if not curves:
        raise ValueError("a wire needs at least one edge")
    try:
        return sc.Wire(curves, sequence=sequence)
    except KernelError:
        if sequence:
            raise ValueError("the edges do not join into one wire") from None
    try:
        return sc.Wire(curves, sequence=True)
    except KernelError as err:
        raise ValueError("the edges do not join into one wire") from err


# ---- frames ----


def default_x_dir(normal: Sequence[float]) -> np.ndarray:
    """The conventional x direction of a plane with this normal

    The axis of least slope of the normal is dropped, so a plane square to a
    world axis has a world axis for x: +X for +Z, -X for -Z, +Y for +X.
    """
    a, b, c = (float(x) for x in normal)
    aa, ab, ac = abs(a), abs(b), abs(c)
    if ab <= aa and ab <= ac:
        found = (-c, 0.0, a) if aa > ac else (c, 0.0, -a)
    elif aa <= ab and aa <= ac:
        found = (0.0, -c, b) if ab > ac else (0.0, c, -b)
    else:
        found = (-b, a, 0.0) if aa > ab else (b, -a, 0.0)
    result = np.asarray(found, dtype=float)
    return result / np.linalg.norm(result)


def frame_of(
    origin: Sequence[float], normal: Sequence[float], x_dir: Sequence[float] | None
) -> Frame:
    """A right-handed frame on a plane, x from ``x_dir`` (or the conventional
    one) made square to the normal"""
    z = np.asarray(normal, dtype=float)
    z = z / np.linalg.norm(z)
    x = default_x_dir(z) if x_dir is None else np.asarray(x_dir, dtype=float)
    x = x - np.dot(x, z) * z
    norm = np.linalg.norm(x)
    if norm < 1e-12:
        x = default_x_dir(z)
    else:
        x = x / norm
    return np.asarray(origin, dtype=float), x, np.cross(z, x)


def frame_matrix(frame: Frame) -> list[list[float]]:
    """The placement that takes the world frame to ``frame``"""
    origin, x, y = frame
    z = np.cross(x, y)
    matrix = np.eye(4)
    matrix[:3, 0], matrix[:3, 1], matrix[:3, 2], matrix[:3, 3] = x, y, z, origin
    return matrix.tolist()


# ---- planar faces on a chosen frame ----


def _map_pcurve(pcurve: dict, a: np.ndarray, b: np.ndarray) -> dict:
    """A pcurve with its points taken through ``uv -> a @ uv + b``"""
    kind = pcurve.get("kind")
    if kind == "spline":
        points = np.asarray(pcurve["points"], dtype=float)
        pcurve["points"] = (points @ a.T + b).tolist()
    elif kind == "rational_spline":
        homogeneous = np.asarray(pcurve["homogeneous"], dtype=float)
        weights = homogeneous[:, 2:3]
        homogeneous[:, :2] = homogeneous[:, :2] @ a.T + weights * b
        pcurve["homogeneous"] = homogeneous.tolist()
    elif kind == "line":
        for key in ("start", "end", "origin", "point"):
            if key in pcurve:
                pcurve[key] = (a @ np.asarray(pcurve[key], dtype=float) + b).tolist()
        for key in ("direction",):
            if key in pcurve:
                pcurve[key] = (a @ np.asarray(pcurve[key], dtype=float)).tolist()
    else:
        raise ValueError(f"unexpected pcurve kind {kind}")
    return pcurve


def _bounds_in(view: sc.Face, frame: Frame) -> tuple[list[float], list[float]]:
    """The u and v ranges a face's boundary spans in a frame"""
    to_local = kernel.inverse(frame_matrix(frame))
    low = np.full(3, np.inf)
    high = np.full(3, -np.inf)
    for edge in view.edges():
        lo, hi = kernel.moved(edge.to_curve(), to_local).bounding_box()
        low = np.minimum(low, lo)
        high = np.maximum(high, hi)
    return [float(low[0]), float(high[0])], [float(low[1]), float(high[1])]


def reframe(body: Body, frames: Sequence[Frame | None] | Frame | None = None) -> Body:
    """A sheet with its planar faces on the given frames, their domains the
    faces' own bounds

    Args:
        body: a sheet body
        frames: one frame for every face, a frame per face (None for the
            conventional frame of that face's normal), or None for the
            conventional frames throughout. A frame whose normal is against
            the face's is turned over to match. Faces that are not planar are
            left as they are.
    """
    if body.kind != "sheet":
        return body
    if body.placement is not None:
        body = body.resolve()
    views = body.faces()
    if frames is None or (len(frames) == 3 and isinstance(frames[0], np.ndarray)):
        per_face: list = [frames] * len(views)
    else:
        per_face = list(frames)
    record = json.loads(body.to_record_json())
    changed = False
    for index, (face, view) in enumerate(zip(record["faces"], views)):
        surface = face.get("surface", {})
        if surface.get("kind") != "plane" or face.get("nurbs") is not None:
            continue
        old_origin = np.asarray(surface["origin"], dtype=float)
        old_u = np.asarray(surface["u_axis"], dtype=float)
        old_v = np.asarray(surface["v_axis"], dtype=float)
        normal = np.cross(old_u, old_v)
        wanted = per_face[index] if index < len(per_face) else None
        if wanted is None:
            centre = np.asarray(view.center(), dtype=float)
            frame = frame_of(centre, normal, None)
        else:
            origin, x_dir, y_dir = (np.asarray(c, dtype=float) for c in wanted)
            if np.dot(np.cross(x_dir, y_dir), normal) < 0:
                # the face's side is in its surface: keep it, flip the frame
                x_dir, y_dir = y_dir, x_dir
            frame = frame_of(origin, np.cross(x_dir, y_dir), x_dir)
        origin, x_dir, y_dir = frame
        a = np.array(
            [
                [old_u @ x_dir, old_v @ x_dir],
                [old_u @ y_dir, old_v @ y_dir],
            ]
        )
        b = np.array([(old_origin - origin) @ x_dir, (old_origin - origin) @ y_dir])
        for loop in face.get("loops", []):
            for use in loop.get("edges", []):
                if use.get("pcurve") is not None:
                    _map_pcurve(use["pcurve"], a, b)
        surface["origin"] = origin.tolist()
        surface["u_axis"] = x_dir.tolist()
        surface["v_axis"] = y_dir.tolist()
        face["domain"] = list(_bounds_in(view, frame))
        changed = True
    if not changed:
        return body
    return Body.from_record_json(json.dumps(record), trusted=True)


def planar_face(
    outer: Any, holes: Iterable[Any] = (), frame: Frame | None = None
) -> Body:
    """A planar face bounded by wire values: a one-face sheet

    Args:
        outer: the boundary wire value
        holes: hole wire values
        frame: the frame the face's surface is parameterised in; None for the
            conventional frame of its normal

    Raises:
        ValueError: a wire is not closed, the wires do not lie in one plane,
            or the kernel could not make one face of them
    """
    outer_wire = binding_wire(outer)
    hole_wires = [binding_wire(h) for h in holes]
    for wire in [outer_wire, *hole_wires]:
        if not wire.is_closed:
            kind = "outer" if wire is outer_wire else "inner"
            raise ValueError(f"Cannot build face(s): {kind} wire is not closed")
    curves = [c for w in [outer_wire, *hole_wires] for c in w.curves]
    try:
        in_plane = sc.plane_of(curves)
    except KernelError:
        in_plane = None
    if in_plane is None:
        raise ValueError("Cannot build face(s): wires not planar")
    try:
        body = sc.make_face(outer_wire, hole_wires)
    except KernelGapError:
        raise
    except KernelError as err:
        raise ValueError(f"Cannot build face(s): {err}") from err
    faces = body.faces()
    if len(faces) != 1:
        raise ValueError(
            f"Cannot build face(s): the wires bound {len(faces)} faces, not one"
        )
    return reframe(body, frame)


def face_on_surface(surface: Any, outer: Any, holes: Iterable[Any] = ()) -> Body:
    """A face on the surface of the face value ``surface``, bounded by wires
    lying on it

    Raises:
        ValueError: a wire is not closed
        RuntimeError: the kernel could not trim the surface by the wires
    """
    outer_wire = binding_wire(outer)
    hole_wires = [binding_wire(h) for h in holes]
    for wire in [outer_wire, *hole_wires]:
        if not wire.is_closed:
            raise ValueError("Cannot build face(s): a wire is not closed")
    view = kernel.face_view(
        kernel.to_free(surface) if isinstance(surface, sc.Face) else surface
    )
    try:
        body = sc.face_on_surface(view.body, view.index, outer_wire, hole_wires)
    except KernelGapError:
        raise
    except KernelError as err:
        raise RuntimeError(
            f"Cannot build face(s): the wires do not bound a face on the surface: {err}"
        ) from err
    return reframe(body)


# ---- sheets and their parts ----


def reversed_sheet(value: Any) -> Body:
    """A face or shell value turned over: its normals the other way"""
    body = kernel.to_free(value)
    if not isinstance(body, Body) or body.kind != "sheet":
        raise gap("closed-sheet", "turning over a closed shell")
    try:
        turned, _edges = sc.reverse_sheet(body)
    except KernelGapError:
        raise
    except KernelError as err:
        raise ValueError(f"Unable to turn the face over: {err}") from err
    return turned


def sheet_faces(body: Body) -> list[Body]:
    """The faces of a sheet, each a one-face sheet of its own"""
    if body.kind != "sheet":
        return [body]
    views = body.faces()
    if len(views) == 1:
        return [body]
    return [v.to_sheet() for v in views]


def split_sheet(body: Body) -> list[Body]:
    """A sheet's connected parts: one sheet per shell"""
    if body.kind != "sheet":
        return [body]
    shells = body.shells()
    if len(shells) <= 1:
        return [body]
    parts = []
    for shell in shells:
        faces = shell.faces()
        if len(faces) == 1:
            parts.append(faces[0].to_sheet())
        else:
            sewn, _closed, _open = sc.sew([f.to_sheet() for f in faces])
            parts.append(sewn)
    return parts


def sew(faces: Sequence[Any], tolerance: float = 1e-6) -> Body:
    """Face or shell values sewn where their edges meet: one body, a sheet or,
    when the faces close, a solid"""
    bodies = [b for f in faces for b in kernel.bodies(f, "sew")]
    if not bodies:
        raise ValueError("nothing to sew")
    if len(bodies) == 1:
        return bodies[0]
    try:
        sewn, _closed, _open = sc.sew(bodies, tolerance)
    except KernelGapError:
        raise
    except KernelError as err:
        raise ValueError(f"Unable to sew the faces: {err}") from err
    return sewn


def is_planar_value(value: Any) -> bool:
    """Is every face of a face or shell value planar"""
    return all(
        f.surface_type(kernel.GEOM_TYPE_TOLERANCE).kind == "plane"
        for f in kernel.entities(value, "Face")
    )


def plane_frame(plane: Any) -> Frame:
    """The frame of a build123d Plane"""
    return (
        np.asarray(tuple(plane.origin), dtype=float),
        np.asarray(tuple(plane.x_dir), dtype=float),
        np.asarray(tuple(plane.y_dir), dtype=float),
    )


def face_frame(value: Any) -> Frame | None:
    """The frame a planar face's surface is parameterised in, None for a
    face that is not planar"""
    view = value if isinstance(value, sc.Face) else kernel.face_view(value)
    found = view.surface_type(kernel.GEOM_TYPE_TOLERANCE)
    if found.kind != "plane" or found.axis is None:
        return None
    origin = found.origin if found.origin is not None else view.point_at(0.0, 0.0)
    return frame_of(origin, found.axis, found.x_axis)


# ---- faces rebuilt from their loops ----


def loop_wire(loop: Sequence[Any]) -> sc.Wire:
    """A face's loop of edges as a binding Wire, in the loop's order"""
    return binding_wire(Chain(loop))


def oriented_loops(face: Any) -> list[list[tuple[sc.Edge, Curve]]]:
    """A face's loops, the outer one first: each edge in the order the loop
    runs, with its curve running the way the loop uses it, so that the face's
    material is on the left of the walk seen down its normal"""
    view = face if isinstance(face, sc.Face) else kernel.face_view(face)
    record = json.loads(view.body.to_record_json())
    edges = view.body.edges()
    loops = []
    for loop in record["faces"][view.index]["loops"]:
        found = []
        for use in loop.get("edges", []):
            curve = edges[use["edge"]].to_curve()
            if not use.get("forward", True):
                curve = curve.reversed()
            found.append((edges[use["edge"]], curve))
        loops.append(found)
    return loops


def face_loops(face: Any) -> list[sc.Wire]:
    """A face's loops as binding Wires, the outer one first, each running
    with the face's material on its left"""
    wires = []
    for loop in oriented_loops(face):
        curves = [curve for _edge, curve in loop]
        try:
            wires.append(sc.Wire(curves, sequence=True))
        except KernelError:
            wires.append(binding_wire(curves))
    return wires


def turns_left(wire: sc.Wire, normal: Sequence[float]) -> bool:
    """Does a closed planar wire run anticlockwise seen down ``normal``"""
    n = np.asarray(normal, dtype=float)
    points = []
    for curve in wire.curves:
        low, high = curve.interval
        points.extend(
            np.asarray(curve.point_at(low + (high - low) * i / 16), dtype=float)
            for i in range(16)
        )
    # twice the signed area, as the sum of the cross products round the loop
    total = np.zeros(3)
    for a, b in zip(points, points[1:] + points[:1]):
        total += np.cross(a, b)
    return float(total @ n) > 0


def corner_indices(
    wire: sc.Wire, points: Sequence[Any], tolerance: float = 1e-6
) -> list[int]:
    """The corners of a wire at the given points: corner ``i`` is where curve
    ``i - 1`` meets curve ``i``"""
    found = []
    starts = [np.asarray(c.start_point, dtype=float) for c in wire.curves]
    for point in points:
        target = np.asarray(tuple(point), dtype=float)
        for index, start in enumerate(starts):
            if index == 0 and not wire.is_closed:
                continue
            if np.linalg.norm(start - target) <= tolerance * max(
                1.0, np.linalg.norm(target)
            ):
                if index not in found:
                    found.append(index)
                break
    return sorted(found)


def rebuilt_face(face: Any, loops: Sequence[sc.Wire]) -> Body:
    """A face of new loops (outer first) on the surface of ``face``, facing
    the way ``face`` does"""
    frame = face_frame(face)
    if frame is not None:
        body = planar_face(loops[0], loops[1:], frame)
        # the kernel picks the side of a face made from wires itself, which
        # can be the other side from the face being rebuilt
        view = face if isinstance(face, sc.Face) else kernel.face_view(face)
        before = np.asarray(view.normal_at(0.0, 0.0), dtype=float)
        after = np.asarray(body.faces()[0].normal_at(0.0, 0.0), dtype=float)
        if float(before.dot(after)) < 0:
            body = reframe(reversed_sheet(body), frame)
        return body
    return face_on_surface(face, loops[0], loops[1:])


def outer_only(face: Any) -> Body:
    """A face value with its holes filled: its surface and outer loop alone,
    taken from its record so that a loop round a periodic surface keeps its
    seam"""
    sheet = kernel.to_free(face) if isinstance(face, sc.Face) else face
    if sheet.placement is not None:
        sheet = sheet.resolve()
    record = json.loads(sheet.to_record_json())
    if len(record["faces"]) != 1:
        raise ValueError("expected a face")
    loops = record["faces"][0]["loops"]
    if len(loops) <= 1:
        return sheet
    record["faces"][0]["loops"] = loops[:1]
    edge_map: dict[int, int] = {}
    for use in loops[0]["edges"]:
        edge_map.setdefault(use["edge"], len(edge_map))
    edges = [None] * len(edge_map)
    vertex_map: dict[int, int] = {}
    for old, new_index in edge_map.items():
        edge = dict(record["edges"][old])
        edge["uses"] = [u for u in edge.get("uses", []) if u["loop"] == 0]
        edge["vertices"] = [
            vertex_map.setdefault(i, len(vertex_map)) for i in edge["vertices"]
        ]
        edges[new_index] = edge
    for use in loops[0]["edges"]:
        use["edge"] = edge_map[use["edge"]]
    vertices = [None] * len(vertex_map)
    for old, new_index in vertex_map.items():
        vertices[new_index] = record["vertices"][old]
    record["edges"] = edges
    record["vertices"] = vertices
    try:
        return Body.from_record_json(json.dumps(record), False)
    except KernelError as err:
        raise RuntimeError(f"Unable to fill the holes of the face: {err}") from err


# ---- faces made from curves ----


def extruded(value: Any, direction: Any) -> Body:
    """An edge or wire value swept straight along ``direction``: a sheet"""
    vector = np.asarray(tuple(direction), dtype=float)
    distance = float(np.linalg.norm(vector))
    if distance == 0.0:
        raise ValueError("Can't extrude by a zero vector")
    # swept back from the far end, so that u runs along the curve, v against
    # the direction, and the normal is the direction crossed with the curve
    shift = [
        [1.0, 0.0, 0.0, float(vector[0])],
        [0.0, 1.0, 0.0, float(vector[1])],
        [0.0, 0.0, 1.0, float(vector[2])],
        [0.0, 0.0, 0.0, 1.0],
    ]
    curves = curves_of(value)
    far = [kernel.moved(curve, shift) for curve in curves]
    try:
        sheet = sc.extrude(far, tuple(-vector / distance), distance, cap=False)
    except KernelGapError:
        raise
    except KernelError as err:
        raise RuntimeError(f"Unable to extrude: {err}") from err
    # the kernel stores the wall of a circular arc as a cylinder, which it
    # may face away from the axis whichever way the arc is swept: turn the
    # sheet over where its normal is not the direction crossed with the curve
    for curve in curves:
        start, end = curve.interval
        middle = (start + end) / 2
        point = np.asarray(curve.point_at(middle), dtype=float)
        expected = np.cross(vector, np.asarray(curve.derivative_at(middle)))
        if np.linalg.norm(expected) < 1e-9:
            continue
        for face in sheet.faces():
            found = face.normal_at_point(tuple(point))
            if found is not None:
                if float(np.dot(found, expected)) < 0:
                    sheet = reversed_sheet(sheet)
                return sheet
    return sheet


def revolved(value: Any, angle: float, axis: Any) -> Body:
    """An edge or wire value revolved ``angle`` radians about an Axis: a sheet"""
    curves = curves_of(value)
    # the kernel turns by a positive angle; a negative one is the same turn
    # about the axis the other way round
    direction = np.asarray(tuple(axis.direction), dtype=float)
    if angle < 0:
        angle, direction = -angle, -direction
    try:
        sheet = sc.revolve(
            curves,
            tuple(axis.position),
            tuple(direction),
            angle,
            cap=False,
        )
    except KernelGapError:
        raise
    except KernelError as err:
        raise ValueError(f"Unable to revolve: {err}") from err
    # the normal is the direction of turning crossed with the profile's, as
    # it is upstream, whichever way the kernel made it
    origin = np.asarray(tuple(axis.position), dtype=float)
    turn_axis = direction
    for curve in curves:
        start, end = curve.interval
        middle = (start + end) / 2
        point = np.asarray(curve.point_at(middle), dtype=float)
        turning = np.cross(turn_axis, point - origin)
        expected = np.cross(turning, np.asarray(curve.derivative_at(middle)))
        if np.linalg.norm(expected) < 1e-9:
            continue
        for face in sheet.faces():
            found = face.normal_at_point(tuple(point))
            if found is not None:
                if float(np.dot(found, expected)) < 0:
                    sheet = reversed_sheet(sheet)
                return sheet
    return sheet


def swept(profile: Any, path: Any, transition: Any = None) -> Body:
    """A profile edge or wire value swept along a path value: a sheet, through
    the whole path wherever along it the profile sits"""
    # pylint: disable=import-outside-toplevel
    from .three_d import _open_section_at_path_start

    try:
        section, curves = _open_section_at_path_start(
            curves_of(profile), list(binding_wire(path).curves)
        )
        return sc.sweep(section, curves, frame="follow", cap=False)
    except KernelGapError:
        raise
    except KernelError as err:
        raise ValueError(f"Unable to sweep: {err}") from err


def lofted(sections: Sequence[Any], ruled: bool = False) -> Body:
    """A sheet through wire values"""
    try:
        return sc.loft(
            [binding_wire(s).curves for s in sections], ruled=ruled, cap=False
        )
    except KernelGapError:
        raise
    except KernelError as err:
        raise ValueError(f"Unable to loft: {err}") from err


def ruled(first: Any, second: Any) -> Body:
    """The ruled surface between two edges, or between two wires edge by edge"""
    a, b = curves_of(first), curves_of(second)
    if isinstance(first, (sc.Wire, Chain)) or isinstance(second, (sc.Wire, Chain)):
        a, b = binding_wire(first).curves, binding_wire(second).curves
    if len(a) != len(b):
        raise ValueError("the wires must have the same number of edges")
    try:
        faces = [sc.ruled_surface(x, y) for x, y in zip(a, b)]
    except KernelGapError:
        raise
    except KernelError as err:
        raise ValueError(f"Unable to make the ruled surface: {err}") from err
    return faces[0] if len(faces) == 1 else sew(faces)


def boundary_face(edges: Sequence[Any], message: str) -> Body:
    """The surface bounded by edge values end to end round one loop

    Raises:
        RuntimeError: ``message``, when the kernel can't fill the loop
    """
    try:
        loop = binding_wire(Chain(edges), sequence=True)
        if not loop.is_closed:
            raise ValueError("the edges do not close")
        if len(loop.curves) == 1 or kernel_planar(loop.curves):
            return planar_face(loop)
        return sc.boundary_surface(loop.curves)
    except KernelGapError:
        raise
    except (KernelError, ValueError) as err:
        raise RuntimeError(message) from err


def kernel_planar(curves: Sequence[Curve]) -> bool:
    """Do curves lie in one plane"""
    try:
        return sc.plane_of(list(curves)) is not None
    except KernelError:
        return False


def _curve_record(poles: Sequence[Any], weights: Sequence[float] | None) -> dict:
    """The record of the Bézier curve through ``poles``"""
    curve = sc.Curve.bezier(
        [tuple(p) for p in poles], list(weights) if weights else None
    )
    return json.loads(curve.to_record_json())["curve"]


def bezier_face(
    poles: Sequence[Sequence[Any]], weights: Sequence[Sequence[float]] | None = None
) -> Body:
    """The Bézier surface with a grid of poles (rows along u) and weights,
    over its whole domain: a one-face sheet

    The face is made as a ruled surface between the first and last rows, of
    the same topology, and its surface and side edges are then put in the
    record as the full patch.
    """
    rows = [[tuple(float(c) for c in p) for p in row] for row in poles]
    u_count, v_count = len(rows), len(rows[0])
    column = lambda j: [rows[i][j] for i in range(u_count)]  # noqa: E731
    column_weights = (
        (lambda j: [weights[i][j] for i in range(u_count)])
        if weights
        else (lambda j: None)
    )
    side = lambda i: rows[i]  # noqa: E731
    side_weights = (lambda i: list(weights[i])) if weights else (lambda i: None)
    first = sc.Curve.bezier(column(0), column_weights(0))
    last = sc.Curve.bezier(column(v_count - 1), column_weights(v_count - 1))
    try:
        template = sc.ruled_surface(first, last)
    except KernelError as err:
        raise ValueError(f"Unable to make the Bézier surface: {err}") from err
    record = json.loads(template.to_record_json())
    face = record["faces"][0]
    u_degree, v_degree = u_count - 1, v_count - 1
    u_knots = [0.0] * (u_degree + 1) + [1.0] * (u_degree + 1)
    v_knots = [0.0] * (v_degree + 1) + [1.0] * (v_degree + 1)
    if weights:
        face["surface"] = {
            "kind": "rational_spline",
            "u_knots": u_knots,
            "v_knots": v_knots,
            "homogeneous": [
                [
                    [c * weights[i][j] for c in rows[i][j]] + [float(weights[i][j])]
                    for j in range(v_count)
                ]
                for i in range(u_count)
            ],
        }
    else:
        face["surface"] = {
            "kind": "spline",
            "u_knots": u_knots,
            "v_knots": v_knots,
            "points": [
                [list(rows[i][j]) for j in range(v_count)] for i in range(u_count)
            ],
        }
    # the template's edges along v (u = 0 and u = 1) are its rulings: make them
    # the patch's first and last rows
    for use in face["loops"][0]["edges"]:
        edge = record["edges"][use["edge"]]
        points = use["pcurve"].get("points") or []
        if len(points) != 2 or abs(points[0][0] - points[1][0]) > 1e-12:
            continue  # not a side at constant u
        i = 0 if points[0][0] < 0.5 else u_count - 1
        edge["curve"] = _curve_record(side(i), side_weights(i))
        edge["interval"] = [0.0, 1.0]
    try:
        return Body.from_record_json(json.dumps(record))
    except KernelError as err:
        raise ValueError(f"Unable to make the Bézier surface: {err}") from err


def surface_derivative(
    view: sc.Face, u: float, v: float, u_order: int, v_order: int
) -> np.ndarray:
    """A partial derivative of a face's surface at kernel parameters (u, v),
    by central differences of the kernel's evaluation"""
    (u0, u1), (v0, v1) = view.uv_bounds()
    order = u_order + v_order
    relative = 1e-5 if order == 1 else 1e-4 if order == 2 else 1e-3
    du = max(abs(u1 - u0), 1e-9) * relative
    dv = max(abs(v1 - v0), 1e-9) * relative

    def point(uu: float, vv: float) -> np.ndarray:
        return np.asarray(view.point_at(uu, vv), dtype=float)

    if (u_order, v_order) == (2, 0):
        return (point(u + du, v) - 2 * point(u, v) + point(u - du, v)) / du**2
    if (u_order, v_order) == (0, 2):
        return (point(u, v + dv) - 2 * point(u, v) + point(u, v - dv)) / dv**2

    def at(uu: float, vv: float, nu: int, nv: int) -> np.ndarray:
        if nu > 0:
            return (at(uu + du, vv, nu - 1, nv) - at(uu - du, vv, nu - 1, nv)) / (
                2 * du
            )
        if nv > 0:
            return (at(uu, vv + dv, nu, nv - 1) - at(uu, vv - dv, nu, nv - 1)) / (
                2 * dv
            )
        return point(uu, vv)

    return at(u, v, u_order, v_order)


def extends_a_curve(wire: sc.Wire, normal: Sequence[float], side: str) -> bool:
    """Does offsetting a closed wire to ``side`` ("left" or "right" of its
    run, about ``normal``) open a gap at a corner where a curve other than a
    line ends: a corner that turns away from that side"""
    axis = np.asarray(normal, dtype=float)
    curves = list(wire.curves)
    for first, second in zip(curves, curves[1:] + curves[:1]):
        if {kernel.curve_type(c).kind for c in (first, second)} == {"line"}:
            continue
        out = np.asarray(first.derivative_at(first.interval[1]), dtype=float)
        into = np.asarray(second.derivative_at(second.interval[0]), dtype=float)
        sizes = float(np.linalg.norm(out) * np.linalg.norm(into))
        if sizes == 0:
            continue
        turn = float(np.cross(out, into) @ axis) / sizes
        if (turn < -1e-6) if side == "left" else (turn > 1e-6):
            return True
    return False


def offset_planar_face(face: Any, amount: float, kind: str) -> list[Body]:
    """A planar face grown (``amount`` > 0) or shrunk within its plane: the
    faces of the result, on the face's frame and with its normal

    Args:
        face: a planar face value
        amount: how far the boundary moves, outwards for a positive amount
        kind: the name of the corner ``Kind``: ARC rounds the
            corners, INTERSECTION and TANGENT extend the sides to meet

    Raises:
        RuntimeError: the kernel could not offset the face
    """
    view = face if isinstance(face, sc.Face) else kernel.face_view(face)
    loops = [loop_wire(loop) for loop in view.loops()]
    # the loops run with the face's material on their left
    side = "right" if amount > 0 else "left"
    try:
        body = sc.offset_profile(loops, abs(amount), side, kind == "ARC")
        body = sc.merge_faces(body)
    except KernelGapError:
        raise
    except KernelError as err:
        raise RuntimeError(f"Unable to offset the face by {amount}: {err}") from err
    frame = face_frame(view)
    normal = np.asarray(view.normal_at(*[sum(r) / 2 for r in view.uv_bounds()]))
    found = []
    for part in sheet_faces(body):
        part = reframe(part, frame)
        part_view = part.faces()[0]
        part_normal = np.asarray(
            part_view.normal_at(*[sum(r) / 2 for r in part_view.uv_bounds()])
        )
        if np.dot(part_normal, normal) < 0:
            part = reversed_sheet(part)
        found.append(part)
    return found


def common_on_boundary(first: Body, second: Body) -> list[Any]:
    """Where a planar sheet lies on the flat faces of a solid in its plane:
    the common part of a solid and a sheet when the kernel's intersection
    finds nothing, as it does for a sheet on a face bounded by curves"""
    kinds = {first.kind, second.kind}
    if kinds != {"solid", "sheet"}:
        return []
    solid, sheet = (first, second) if first.kind == "solid" else (second, first)
    found: list[Any] = []
    for sheet_face in sheet.faces():
        frame = face_frame(sheet_face)
        if frame is None:
            return []
        normal = np.cross(frame[1], frame[2])
        for face in solid.faces():
            other = face_frame(face)
            if (
                other is None
                or abs(abs(float(np.cross(other[1], other[2]) @ normal)) - 1) > 1e-9
                or abs(float((other[0] - frame[0]) @ normal)) > 1e-7
            ):
                continue
            try:
                common = sc.intersect(face.to_sheet(), sheet_face.to_sheet())
            except KernelGapError:
                raise
            except KernelError:
                continue
            found.extend(kernel.result_values(common))
    return found


def like_first(results: list[Any], operands: Sequence[Any]) -> list[Any]:
    """Planar one-face sheets of a boolean put on the frame of the first
    operand's face, as a boolean keeps the surface of the face it trims"""
    if not any(isinstance(r, Body) and r.kind == "sheet" for r in results):
        return results
    first = next(
        (b for b in operands if isinstance(b, Body) and b.kind == "sheet"), None
    )
    frame = face_frame(first.faces()[0]) if first is not None else None
    if frame is None:
        return results
    normal = np.cross(frame[1], frame[2])
    placed = []
    for result in results:
        if isinstance(result, Body) and result.kind == "sheet":
            found = face_frame(result.faces()[0])
            if (
                found is not None
                and abs(np.dot(np.cross(found[1], found[2]), normal)) > 1 - 1e-9
                and abs(np.dot(found[0] - frame[0], normal)) < 1e-7
            ):
                result = reframe(result, frame)
        placed.append(result)
    return placed


def surface_parameters(
    view: sc.Face, point: Sequence[float]
) -> tuple[tuple[float, float], float]:
    """The kernel parameters of the point of a face's surface nearest
    ``point``, within the face's parameter range, and how far it is

    The kernel's search can settle on a local minimum of a doubly curved
    surface such as a torus; when it lands away from the point, a grid of
    samples over the face's range seeds a Gauss-Newton refinement.
    """
    target = np.asarray(point, dtype=float)
    if view.surface_type(kernel.GEOM_TYPE_TOLERANCE).kind == "plane":
        # a plane is affine in its parameters, and they run past the face
        # (the kernel evaluates within the face's range only)
        (u0, u1), (v0, v1) = view.uv_bounds()
        start = np.asarray(view.point_at(u0, v0), dtype=float)
        along_u = (np.asarray(view.point_at(u1, v0), dtype=float) - start) / (u1 - u0)
        along_v = (np.asarray(view.point_at(u0, v1), dtype=float) - start) / (v1 - v0)
        basis = np.column_stack((along_u, along_v))
        (du, dv), *_ = np.linalg.lstsq(basis, target - start, rcond=None)
        on_plane = start + basis @ np.array([du, dv])
        return (u0 + float(du), v0 + float(dv)), float(
            np.linalg.norm(target - on_plane)
        )
    (u0, u1), (v0, v1) = view.uv_bounds()
    try:
        _found, (u, v), separation = view.closest_point(tuple(target))
    except KernelError:
        # the search failed to converge (as at a sphere's pole); the grid
        # below seeds it instead
        separation, u, v = np.inf, (u0 + u1) / 2, (v0 + v1) / 2
    if separation <= 1e-9:
        return (u, v), separation
    count = 24
    best = (separation, u, v)
    for i in range(count + 1):
        uu = u0 + (u1 - u0) * i / count
        for j in range(count + 1):
            vv = v0 + (v1 - v0) * j / count
            gap_ = float(np.linalg.norm(np.asarray(view.point_at(uu, vv)) - target))
            if gap_ < best[0]:
                best = (gap_, uu, vv)
    separation, u, v = best
    for _ in range(50):
        here = np.asarray(view.point_at(u, v), dtype=float)
        d_u = surface_derivative(view, u, v, 1, 0)
        d_v = surface_derivative(view, u, v, 0, 1)
        jacobian = np.column_stack((d_u, d_v))
        step, *_ = np.linalg.lstsq(jacobian, target - here, rcond=None)
        u = min(max(u + step[0], u0), u1)
        v = min(max(v + step[1], v0), v1)
        if np.linalg.norm(step) < 1e-14 * max(1.0, abs(u1 - u0) + abs(v1 - v0)):
            break
    found = float(np.linalg.norm(np.asarray(view.point_at(u, v)) - target))
    return (u, v), found


def parallels_axis(view: sc.Face) -> tuple[float, float, float]:
    """The direction a surface's u parameter turns about, from three points
    of the parallel at the middle of the face's v range"""
    (u0, u1), (v0, v1) = view.uv_bounds()
    v = (v0 + v1) / 2
    a, b, c = (
        np.asarray(view.point_at(u0 + (u1 - u0) * t, v), dtype=float)
        for t in (0.0, 1 / 3, 2 / 3)
    )
    normal = np.cross(b - a, c - b)
    return tuple(normal / np.linalg.norm(normal))


def _pcurve_curve(pcurve: dict) -> sc.Curve:
    """A pcurve as a curve in the XY plane, x the surface's u and y its v"""
    kind = pcurve.get("kind")
    if kind == "spline":
        curve = {
            "kind": "spline",
            "knots": pcurve["knots"],
            "points": [[p[0], p[1], 0.0] for p in pcurve["points"]],
        }
        interval = [pcurve["knots"][0], pcurve["knots"][-1]]
    elif kind == "rational_spline":
        curve = {
            "kind": "rational_spline",
            "knots": pcurve["knots"],
            "homogeneous": [[p[0], p[1], 0.0, p[2]] for p in pcurve["homogeneous"]],
        }
        interval = [pcurve["knots"][0], pcurve["knots"][-1]]
    elif kind == "line" and "start" in pcurve and "end" in pcurve:
        curve = {
            "kind": "line",
            "start": [*pcurve["start"][:2], 0.0],
            "end": [*pcurve["end"][:2], 0.0],
        }
        interval = [0.0, 1.0]
    else:
        raise gap("uv-face", f"a pcurve of kind {kind}")
    return sc.Curve.from_record_json(json.dumps({"curve": curve, "interval": interval}))


def uv_loops(view: sc.Face) -> list[list[tuple[sc.Edge, sc.Curve]]]:
    """A face's loops in its parameter space: for each loop, outer first, its
    edges in order with the curve each traces in the XY plane (x the
    surface's u, y its v), running the way the loop does"""
    record = json.loads(view.body.to_record_json())
    edges = view.body.edges()
    loops = []
    for loop in record["faces"][view.index]["loops"]:
        found = []
        for use in loop["edges"]:
            pcurve = use.get("pcurve")
            if pcurve is None:
                raise gap("uv-face", "an edge with no curve in the face's parameters")
            curve = _pcurve_curve(pcurve)
            if not use.get("forward", True):
                curve = curve.reversed()
            found.append((edges[use["edge"]], curve))
        loops.append(found)
    return loops


def isoline_length(
    view: sc.Face, along_u: bool, fixed: float, a: float, b: float
) -> float:
    """The length on a face's surface of the line of constant v (``along_u``)
    or constant u at ``fixed``, between parameters ``a`` and ``b``"""
    nodes, weights = np.polynomial.legendre.leggauss(6)
    pieces = 64
    total = 0.0
    width = (b - a) / pieces
    order = (1, 0) if along_u else (0, 1)
    for k in range(pieces):
        low = a + k * width
        for node, weight in zip(nodes, weights):
            t = low + (node + 1) * width / 2
            u, v = (t, fixed) if along_u else (fixed, t)
            speed = np.linalg.norm(surface_derivative(view, u, v, *order))
            total += weight * speed * width / 2
    return float(abs(total))


def curve_on_planar_face(
    view: sc.Face, curve: sc.Curve, tolerance: float
) -> tuple[list[sc.Curve], list[tuple[float, float, float]]]:
    """Where a curve meets a planar face: the pieces of it lying on the face,
    and the points where it crosses the face's plane on the face"""
    frame = face_frame(view)
    assert frame is not None
    origin, x_dir, y_dir = (tuple(float(c) for c in a) for a in frame)
    in_plane, points, _parts = curve.plane_intersections(origin, x_dir, y_dir)
    on_face = (
        lambda p: view.project_point(tuple(p), tolerance) is not None
    )  # noqa: E731
    if not in_plane:
        found = []
        for x, y in points:
            point = np.asarray(origin) + x * np.asarray(x_dir) + y * np.asarray(y_dir)
            if on_face(point):
                found.append(tuple(float(c) for c in point))
        return [], found
    start, end = curve.interval
    cuts = {start, end}
    for edge in view.edges():
        for t, _other, _point in curve.intersections(edge.to_curve(), tolerance):
            if start < t < end:
                cuts.add(t)
    ordered = sorted(cuts)
    pieces = []
    for low, high in zip(ordered, ordered[1:]):
        if high - low <= 1e-12:
            continue
        if on_face(curve.point_at((low + high) / 2)):
            if pieces and abs(pieces[-1][1] - low) <= 1e-12:
                pieces[-1] = (pieces[-1][0], high)  # touching, not crossing
            else:
                pieces.append((low, high))
    return [
        curve if (low, high) == (start, end) else curve.trimmed(low, high)
        for low, high in pieces
    ], []


# ---- shadows on a plane ----


def projected_curve(
    curve: sc.Curve,
    origin: Sequence[float],
    normal: Sequence[float],
    direction: Sequence[float],
) -> sc.Curve | None:
    """A curve projected along ``direction`` onto the plane through
    ``origin`` with ``normal``: exact, as the projection is affine; None
    where it collapses to a point"""
    o, n, d = (np.asarray(a, dtype=float) for a in (origin, normal, direction))
    along = float(d @ n)
    if abs(along) < 1e-12:
        raise ValueError("the direction lies in the plane")
    matrix = np.eye(3) - np.outer(d, n) / along
    offset = d * float(o @ n) / along
    image = lambda p: matrix @ np.asarray(p, dtype=float) + offset  # noqa: E731
    record = _circle_as_ellipse(curve) or json.loads(curve.to_record_json())
    found = record["curve"]
    kind = found.get("kind")
    if kind == "line":
        found["start"], found["end"] = (
            image(found[k]).tolist() for k in ("start", "end")
        )
        if np.linalg.norm(np.subtract(found["start"], found["end"])) < 1e-9:
            return None
    elif kind == "spline":
        found["points"] = [image(p).tolist() for p in found["points"]]
    elif kind == "rational_spline":
        found["homogeneous"] = [
            [*(matrix @ np.asarray(h[:3]) + h[3] * offset), h[3]]
            for h in found["homogeneous"]
        ]
    elif kind in ("ellipse", "circle") and "frame" in found:
        frame = found["frame"]
        radii = found.get("radii") or [found["radius"], found["radius"]]
        centre = image(frame["origin"])
        p = matrix @ (radii[0] * np.asarray(frame["x_axis"], dtype=float))
        q = matrix @ (radii[1] * np.asarray(frame["y_axis"], dtype=float))
        # the conjugate semi-diameters p and q turned into the principal axes
        t0 = 0.5 * np.arctan2(2 * float(p @ q), float(p @ p - q @ q))
        major = p * np.cos(t0) + q * np.sin(t0)
        minor = -p * np.sin(t0) + q * np.cos(t0)
        if np.linalg.norm(minor) < 1e-9:
            return None  # edge-on: handled by the caller
        found = {
            "kind": "ellipse",
            "frame": {
                "origin": centre.tolist(),
                "x_axis": (major / np.linalg.norm(major)).tolist(),
                "y_axis": (minor / np.linalg.norm(minor)).tolist(),
            },
            "radii": [float(np.linalg.norm(major)), float(np.linalg.norm(minor))],
        }
        if found["radii"][0] < found["radii"][1]:
            raise gap("projection", "a projected ellipse with its axes swapped")
        record["interval"] = [t - t0 for t in record["interval"]]
    else:
        raise gap("projection", f"projecting a curve of kind {kind}")
    record["curve"] = found
    try:
        projected = sc.Curve.from_record_json(json.dumps(record))
    except KernelError:
        return None
    if found["kind"] == "ellipse":
        return _ellipse_as_circle(projected, found) or projected
    return projected


def _ellipse_as_circle(curve: sc.Curve, found: dict) -> sc.Curve | None:
    """An ellipse of equal radii, as the circle or arc it is (a curve seen
    square to its plane keeps its nature); None for a true ellipse"""
    major, minor = found["radii"]
    if abs(major - minor) > 1e-9 * max(major, 1.0):
        return None
    frame = found["frame"]
    centre = np.asarray(frame["origin"], dtype=float)
    normal = np.cross(frame["x_axis"], frame["y_axis"])
    start = np.asarray(curve.start_point, dtype=float)
    try:
        if curve.is_closed():
            return sc.Curve.circle(
                tuple(centre), tuple(normal), tuple(start - centre), float(major)
            )
        return sc.Curve.arc_about(
            tuple(centre), tuple(normal), tuple(start), tuple(curve.end_point)
        )
    except KernelError:
        return None


def _circle_as_ellipse(curve: sc.Curve) -> dict | None:
    """The record of a circular arc held as a rational spline rewritten as an
    ellipse of equal radii, parameterised by angle from its start; None for
    any other curve"""
    circle = _circle_of(curve)
    if circle is None:
        return None
    centre, axis, radius = circle
    start = np.asarray(curve.start_point, dtype=float) - centre
    x_axis = start / np.linalg.norm(start)
    y_axis = np.cross(axis, x_axis)
    low, _high = curve.interval
    if float(np.asarray(curve.tangent_at(low), dtype=float) @ y_axis) < 0:
        y_axis = -y_axis
    end = np.asarray(curve.end_point, dtype=float) - centre
    sweep = float(np.arctan2(end @ y_axis, end @ x_axis)) % (2 * np.pi)
    if curve.is_closed() if callable(curve.is_closed) else curve.is_closed:
        sweep = 2 * np.pi
    elif sweep < 1e-9:
        return None
    return {
        "curve": {
            "kind": "ellipse",
            "frame": {
                "origin": centre.tolist(),
                "x_axis": x_axis.tolist(),
                "y_axis": y_axis.tolist(),
            },
            "radii": [radius, radius],
        },
        "interval": [0.0, sweep],
    }


def _circle_of(curve: sc.Curve) -> tuple[np.ndarray, np.ndarray, float] | None:
    found = curve.curve_type(kernel.GEOM_TYPE_TOLERANCE)
    if found.kind != "circle" or found.origin is None or found.radius is None:
        return None
    return np.asarray(found.origin), np.asarray(found.axis), float(found.radius)


def _on_circle(
    curve: sc.Curve, circle: tuple[np.ndarray, np.ndarray, float]
) -> bool:
    """Is ``curve`` a piece of ``circle`` too short to be read as one: an arc
    stored as a spline whose bend the type recognition can't see"""
    if curve.curve_type(kernel.GEOM_TYPE_TOLERANCE).source == "label":
        return False  # stored as what it reads as
    centre, axis, radius = circle
    start, end = curve.interval
    for parameter in (start, (start + end) / 2, end):
        offset = np.asarray(curve.point_at(parameter), dtype=float) - centre
        if abs(float(offset @ axis)) > 1e-9:
            return False
        if abs(float(np.linalg.norm(offset)) - radius) > 1e-9:
            return False
    # an arc runs square to its radius, as a chord does not
    tangent = np.asarray(curve.derivative_at(start), dtype=float)
    offset = np.asarray(curve.start_point, dtype=float) - centre
    size = float(np.linalg.norm(tangent))
    return size > 0 and abs(float(tangent @ offset)) <= 1e-9 * size * radius


def _same_circle(one: sc.Curve, other: sc.Curve) -> bool:
    a, b = _circle_of(one), _circle_of(other)
    if a is None and b is not None:
        return _on_circle(one, b)
    if b is None and a is not None:
        return _on_circle(other, a)
    return (
        a is not None
        and b is not None
        and float(np.linalg.norm(a[0] - b[0])) < 1e-6
        and abs(a[2] - b[2]) < 1e-6
        and abs(abs(float(a[1] @ b[1])) - 1) < 1e-9
    )


def _chord(curve: sc.Curve) -> float:
    """The distance between the ends of a curve"""
    return float(np.linalg.norm(np.subtract(curve.end_point, curve.start_point)))


def _same_line(one: sc.Curve, other: sc.Curve) -> bool:
    if (
        one.curve_type(kernel.GEOM_TYPE_TOLERANCE).kind != "line"
        or other.curve_type(kernel.GEOM_TYPE_TOLERANCE).kind != "line"
    ):
        return False
    first = np.subtract(one.end_point, one.start_point)
    second = np.subtract(other.end_point, other.start_point)
    lengths = float(np.linalg.norm(first) * np.linalg.norm(second))
    return (
        lengths > 0
        and float(np.linalg.norm(np.cross(first, second))) < 1e-9 * lengths
        and float(first @ second) > 0
    )


def _joined_pair(
    one: sc.Curve, other: sc.Curve, splines: bool = False
) -> sc.Curve | None:
    """Two curves that meet end to start made one, when they are pieces of
    one line or one circle, or (with ``splines``) two splines that carry on
    smoothly; None otherwise"""
    if np.linalg.norm(np.subtract(one.end_point, other.start_point)) > 1e-7:
        return None
    if splines:
        # pylint: disable=import-outside-toplevel
        from .one_d import _smooth_join

        joined = _smooth_join(one, other)
        if joined is not None and kernel.curve_type(joined).kind != "line":
            return joined
    if _same_line(one, other):
        return sc.Curve.line(one.start_point, other.end_point)
    if _same_circle(one, other):
        # two arcs making up the whole circle stay as they are
        if np.linalg.norm(np.subtract(other.end_point, one.start_point)) <= 1e-7:
            return None
        # through a point well inside the joined arc: the shared end may lie
        # close to either outer end
        longer = one if _chord(one) >= _chord(other) else other
        low, high = longer.interval
        return sc.Curve.arc_through(
            one.start_point, longer.point_at((low + high) / 2), other.end_point
        )
    return None


def straight_chamfer(
    wire: sc.Wire, distance: float, corners: Sequence[int], tolerance: float = 1e-7
) -> sc.Wire | None:
    """A closed loop of lines with its corners ``corners`` cut back by
    ``distance`` along both lines, where two cuts may take the whole of a
    line between them; None for any other loop, or a cut longer than its
    line leaves room for

    Corner ``i`` is where line ``i - 1`` meets line ``i``. A line taken whole
    is left as a zero-length piece for :func:`tidied_loop` to remove.
    """
    curves = list(wire.curves)
    if not wire.is_closed or not curves:
        return None
    if any(kernel.curve_type(c).kind != "line" for c in curves):
        return None
    starts = [np.asarray(c.start_point, dtype=float) for c in curves]
    count = len(starts)
    lengths = [
        float(np.linalg.norm(starts[(i + 1) % count] - starts[i])) for i in range(count)
    ]
    # the length each line loses at its start and at its end
    taken = [0.0] * count
    for corner in corners:
        taken[corner] += distance
        taken[corner - 1] += distance
    if any(t > length + tolerance for t, length in zip(taken, lengths)):
        return None
    points = []
    for index, vertex in enumerate(starts):
        if index in corners:
            before, after = starts[index - 1], starts[(index + 1) % count]
            points.append(vertex + (before - vertex) * distance / lengths[index - 1])
            points.append(vertex + (after - vertex) * distance / lengths[index])
        else:
            points.append(vertex)
    lines = [
        sc.Curve.line(tuple(points[i]), tuple(points[(i + 1) % len(points)]))
        for i in range(len(points))
        if float(np.linalg.norm(points[(i + 1) % len(points)] - points[i])) > tolerance
    ]
    return sc.Wire(lines, sequence=True)


def tidied_loop(
    wire: sc.Wire, tolerance: float = 1e-7, splines: bool = False
) -> sc.Wire:
    """A loop without the zero-length curves a round can leave where it takes
    a whole curve, and with the pieces of one line or one circle that meet
    made one; with ``splines``, also each two splines that carry on smoothly
    (tangents within 1e-12 rad), as OCCT's UnifySameDomain concatenates
    B-splines"""
    curves = [c for c in wire.curves if c.length() > tolerance]
    if (
        splines
        and wire.is_closed
        and len(curves) > 1
        and _joined_pair(curves[-1], curves[0], splines) is not None
    ):
        # where the loop may be joined all round into one closed curve, OCCT
        # keeps the vertex between its first two curves: start there
        curves = curves[1:] + curves[:1]
    merged: list[sc.Curve] = []
    for curve in curves:
        both = _joined_pair(merged[-1], curve, splines) if merged else None
        if both is not None:
            merged[-1] = both
        else:
            merged.append(curve)
    if len(merged) > 1 and wire.is_closed:
        both = _joined_pair(merged[-1], merged[0], splines)
        if both is not None:
            merged[0] = both
            merged.pop()
    if len(merged) == len(wire.curves):
        return wire
    return sc.Wire(merged, sequence=True)


def tidied_sheet(sheet: Body) -> Body:
    """A planar sheet of one face with the pieces of one line or one circle
    in its loops made one, and the splines that carry on smoothly joined, as
    a clean does there; any other sheet as it is"""
    if sheet.kind != "sheet" or len(sheet.faces()) != 1:
        return sheet
    view = sheet.faces()[0]
    if face_frame(view) is None:
        return sheet
    try:
        loops = [loop_wire(loop) for loop in view.loops()]
    except ValueError:
        # a loop whose edges meet only within the body's own tolerance, as
        # where a boolean joined fitted curves, is left as it is
        return sheet
    tidied = [tidied_loop(wire, splines=True) for wire in loops]
    if all(a is b for a, b in zip(tidied, loops)):
        return sheet
    try:
        return rebuilt_face(view, tidied)
    except KernelError:
        return sheet
