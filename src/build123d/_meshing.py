"""
build123d meshes

name: _meshing.py

desc:
    Triangle meshes of shapes, made by the kernel, as numpy arrays. The
    exporters (STL, 3MF, glTF, OBJ) and the display helpers write their files
    from these.

license:

    Copyright 2026 The build123d Authors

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

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from build123d.topology import _kernel as kernel
from build123d.topology._kernel import sc


@dataclass
class BodyMesh:
    """The triangle mesh of one body

    Attributes:
        body: the body that was meshed
        positions: (n, 3) float64 vertex positions, where the body is placed
        normals: (n, 3) float64 vertex normals, or None for a welded mesh
        uvs: (n, 2) float64 surface parameters of each vertex, or None
        triangles: (m, 3) uint32 vertex indices, anticlockwise seen from outside
        triangle_faces: (m,) uint32 index of the body face of each triangle
    """

    body: Any
    positions: np.ndarray
    normals: np.ndarray | None
    uvs: np.ndarray | None
    triangles: np.ndarray
    triangle_faces: np.ndarray

    def face_ranges(self) -> list[tuple[int, int, int]]:
        """Each meshed face as (face index, first vertex, vertex count)

        A mesh that is not welded keeps the vertices of a face together.
        """
        ranges = []
        if not len(self.triangles):
            return ranges
        order = np.argsort(self.triangle_faces, kind="stable")
        faces = self.triangle_faces[order]
        splits = np.flatnonzero(np.diff(faces)) + 1
        for chunk in np.split(order, splits):
            vertices = self.triangles[chunk]
            first = int(vertices.min())
            count = int(vertices.max()) - first + 1
            ranges.append((int(self.triangle_faces[chunk[0]]), first, count))
        return ranges


def _to_arrays(body: Any, buffers: Any) -> BodyMesh:
    positions = np.frombuffer(buffers.positions, dtype="<f8").reshape(-1, 3)
    normals = (
        None
        if buffers.normals is None
        else np.frombuffer(buffers.normals, dtype="<f8").reshape(-1, 3)
    )
    uvs = (
        None
        if buffers.uvs is None
        else np.frombuffer(buffers.uvs, dtype="<f8").reshape(-1, 2)
    )
    triangles = np.frombuffer(buffers.triangles, dtype="<u4").reshape(-1, 3)
    triangle_faces = np.frombuffer(buffers.triangle_faces, dtype="<u4")
    return BodyMesh(body, positions, normals, uvs, triangles, triangle_faces)


def mesh_bodies(
    bodies: Sequence[Any],
    tolerance: float | None = None,
    angular_tolerance: float | None = None,
    *,
    uvs: bool = False,
    welded: bool = False,
) -> list[BodyMesh]:
    """Mesh bodies, each where it is placed

    Args:
        bodies: kernel bodies
        tolerance: largest distance from a triangle to the surface, in model
            units; None for the kernel's default
        angular_tolerance: largest angle between neighbouring triangles of a
            curved face, in radians; None for the kernel's default
        uvs: give each vertex its surface parameters
        welded: one vertex wherever faces meet (no normals then)
    """
    bodies = list(bodies)
    if not bodies:
        return []
    meshed = sc.mesh_many(bodies, tolerance, angular_tolerance, uvs=uvs, welded=welded)
    return [_to_arrays(body, buffers) for body, buffers in zip(bodies, meshed)]


def mesh_value(
    value: Any,
    tolerance: float | None = None,
    angular_tolerance: float | None = None,
    *,
    uvs: bool = False,
    welded: bool = False,
    operation: str = "meshing",
) -> list[BodyMesh]:
    """Mesh the bodies of a kernel value (a shape's ``wrapped``)

    Raises:
        KernelGapError: the value holds edges, wires or vertices, which have
            no triangles
    """
    return mesh_bodies(
        kernel.bodies(value, operation),
        tolerance,
        angular_tolerance,
        uvs=uvs,
        welded=welded,
    )


def merged(meshes: Sequence[BodyMesh]) -> tuple[np.ndarray, np.ndarray]:
    """The positions and triangles of several meshes as one mesh"""
    if not meshes:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.uint32)
    positions = []
    triangles = []
    offset = 0
    for mesh in meshes:
        positions.append(mesh.positions)
        triangles.append(mesh.triangles.astype(np.int64) + offset)
        offset += len(mesh.positions)
    return np.concatenate(positions), np.concatenate(triangles)


def relative_tolerance(body: Any, deflection: float) -> float:
    """A deflection relative to a body's size as a length, as OpenCASCADE's
    relative deflection: a fraction of the body's largest extent

    Every mesh build123d makes (``Shape.tessellate``, the STL, 3MF, glTF and
    OBJ exporters, ``Mesher``) takes its ``tolerance`` this way, as stock
    build123d asks OpenCASCADE for a relative deflection everywhere, so a
    default mesh has as many triangles whatever the model's size.

    OpenCASCADE scales the deflection by each edge's and face's own size; the
    kernel takes one chord height per body, so it gets the bound OpenCASCADE's
    meshes keep in practice, ``deflection`` times the body's largest extent
    (measured on 23 shapes from 1 mm to 1 m: the largest distance of a
    triangle from its surface is at most 0.9e-3 of the body for 1e-3, and at
    most 1.0e-3 for OpenCASCADE). The angular tolerance goes to the kernel
    unchanged. Triangle counts are within 0.5-2x of OpenCASCADE's for most
    shapes, but a long cylinder has several times more: the kernel keeps the
    triangles on a curved face at most twice as long as they are wide, where
    OpenCASCADE spans a cylinder's height with single slivers, and it grades
    the triangles round the edges of a hole. Neither depends on the
    tolerances, so they cannot be traded away here without making spheres,
    tori and lofts several times coarser than OpenCASCADE's.
    """
    low, high = body.bounding_box(tight=False)
    size = max(h - l for l, h in zip(low, high))
    return deflection * size if size > 0 else deflection


def weld(
    positions: np.ndarray, triangles: np.ndarray, digits: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Merge equal vertices and drop triangles that lose an area to it

    Args:
        positions: (n, 3) vertex positions
        triangles: (m, 3) vertex indices
        digits: round the positions to this many decimals before comparing;
            None compares them exactly
    """
    keys = positions if digits is None else np.round(positions, digits)
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    welded = inverse[np.asarray(triangles, dtype=np.int64)]
    keep = (
        (welded[:, 0] != welded[:, 1])
        & (welded[:, 1] != welded[:, 2])
        & (welded[:, 2] != welded[:, 0])
    )
    return unique, welded[keep]


def body_from_triangles(
    positions: np.ndarray, triangles: np.ndarray, tolerance: float = 1e-3
) -> tuple[Any, str]:
    """A body from a triangle mesh: a solid for a closed mesh, else a sheet

    The kernel fits a solid to a closed mesh, with analytic faces where it
    recognises them. A mesh that is not closed is made into a sheet of its
    triangles, sewn where they meet.

    Returns:
        (body, how): ``how`` is "analytic", "faceted" or "sheet"
    """
    positions = np.ascontiguousarray(positions, dtype="<f8")
    triangles = np.ascontiguousarray(triangles, dtype="<u4")
    try:
        return sc.body_from_mesh(positions.tobytes(), triangles.tobytes(), tolerance)
    except sc.KernelError as error:
        if "closed" not in str(error):
            raise
    return triangle_body(positions, triangles, tolerance)


def triangle_body(
    positions: np.ndarray, triangles: np.ndarray, tolerance: float = 1e-6
) -> tuple[Any, str]:
    """A body with one flat face per triangle of a mesh, sewn where they
    meet: a solid for a closed mesh, else a sheet. Triangles with no area are
    left out.

    Returns:
        (body, kind): ``kind`` is the body's kind, "solid" or "sheet"
    """
    facets = []
    for a, b, c in triangles:
        corners = [tuple(map(float, positions[i])) for i in (a, b, c)]
        loop = [sc.Curve.line(corners[i], corners[(i + 1) % 3]) for i in range(3)]
        try:
            facets.append(sc.planar_face(loop))
        except sc.KernelError:
            continue  # a triangle with no area
    if not facets:
        raise ValueError("the mesh has no triangle with an area")
    sewn, _closed, _free = sc.sew(facets, tolerance)
    return sewn, sewn.kind
