"""
build123d 3D Exporters

name: exporters3d.py
by:   Gumyr
date: March 6th, 2024

desc:
    Exporters for 3D models such as STEP.

license:

    Copyright 2024 Gumyr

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

import json
import struct
import tempfile
import warnings
import webbrowser
from datetime import datetime
from io import BytesIO
from os import PathLike, fsdecode
from pathlib import Path
from typing import Any, BinaryIO, cast

import numpy as np
import requests
from anytree import PreOrderIter
from threejs_materials import PbrProperties, inject_materials

from build123d import _step_curves
from build123d._meshing import mesh_bodies, relative_tolerance
from build123d.build_constants import UNITS_PER_METER
from build123d.build_enums import PrecisionMode, Unit
from build123d.geometry import Color, Location
from build123d.topology import (
    Compound,
    Edge,
    Face,
    Shape,
    Shell,
    Solid,
    Vertex,
    Wire,
)
from build123d.topology import _kernel as kernel
from build123d.topology._kernel import gap, sc
from build123d.topology.shape_core import _matrix_of

# The kind a shape without a label is named after in a file, as OpenCASCADE
# names it
_KIND_NAMES = (
    (Compound, "COMPOUND"),
    (Solid, "SOLID"),
    (Shell, "SHELL"),
    (Face, "FACE"),
    (Wire, "WIRE"),
    (Edge, "EDGE"),
    (Vertex, "VERTEX"),
)


def _kind_name(node: Shape) -> str:
    """The name of a shape's kind: SOLID, COMPOUND, ..."""
    if node.children:
        return "COMPOUND"
    for cls, name in _KIND_NAMES:
        if isinstance(node, cls):
            return name
    return "SHAPE"


def _node_names(to_export: Shape, auto_naming: bool) -> dict[int, str]:
    """The name of every node of an object or assembly in a file, by id

    A node without a label inherits the name of its nearest labeled ancestor.
    With ``auto_naming`` that label and every node inheriting it are numbered
    from 0 - "box-0", "box-1" - so every product in the file has a name of
    its own, and a node with no name to inherit is named after its kind.
    Empty nodes, and the nodes below them, have no entry.
    """
    # the labeled nodes whose names unlabeled descendants will inherit
    shared: set[int] = set()
    if auto_naming:
        source: dict[int, Shape | None] = {}
        for node in PreOrderIter(to_export):
            parent = None if node is to_export else node.parent
            above = source.get(id(parent)) if parent is not None else None
            source[id(node)] = node if node.label else above
            if not node.label and above is not None:
                shared.add(id(above))

    names: dict[int, str] = {}
    name_map: dict[int, str] = {}
    numbered: dict[str, int] = {}
    for node in PreOrderIter(to_export):
        if node.is_empty:
            continue
        parent = None if node is to_export else node.parent
        if parent is not None and id(parent) not in names:
            continue
        inherited = name_map.get(id(parent), "") if parent is not None else ""
        name_map[id(node)] = node.label or inherited
        name = node.label
        if auto_naming and (id(node) in shared or (not name and inherited)):
            index = numbered.get(name_map[id(node)], 0)
            name = f"{name_map[id(node)]}-{index}"
            numbered[name_map[id(node)]] = index + 1
        if not name and auto_naming:
            name = _kind_name(node)
        names[id(node)] = name
    return names


def _local_value(node: Shape) -> Any:
    """A node's kernel value in its own frame, without its location"""
    value = node.wrapped
    if kernel.placement_of(value) is None:
        # a value the kernel holds no placement for (a free curve) is where
        # its location puts it, so it is taken back from there
        location = node.location
        if location != Location():
            return kernel.moved(value, kernel.inverse(_matrix_of(location)))
        return value
    return kernel.located(value, None)


def _leaf_step_content(node: Shape) -> tuple[list[Any], list[list[Any]]]:
    """The bodies and the curves of a node without children, in its own
    frame: its faces, shells and solids as bodies, and the curves of each
    of its edges and wires

    Raises:
        KernelGapError: the node holds vertices
    """
    value = _local_value(node)
    bodies, curve_sets = [], []
    for item in kernel.top_level(value):
        kind = kernel.kind_of(item)
        if kind == "Vertex":
            raise gap("step-curves", "STEP export of vertices")
        if kind == "Edge":
            curve_sets.append([kernel.to_free(item)])
        elif kind == "Wire":
            curve_sets.append([kernel.to_free(e) for e in kernel.wire_edges(item)])
        else:
            bodies.append(item)
    if bodies:
        bodies = kernel.bodies(kernel.Group(bodies), "STEP export")
    return bodies, curve_sets


def _rgba(color: Color | None) -> tuple[float, float, float, float] | None:
    """A color as sRGB red, green, blue and alpha"""
    return None if color is None else cast(tuple, tuple(color))


def _step_tree(to_export: Shape, curves: dict[str, tuple[str, list[list[Any]]]]) -> Any:
    """The STEP product tree of an object or assembly

    Every node is a product named as :func:`_node_names` names it. An
    assembly's children are its occurrences, placed at their locations; a
    node without children holds its bodies. A node without a color takes the
    color of its nearest ancestor that has one.

    The kernel writes no curves. A node that holds edges or wires is named
    with a placeholder, under which ``curves`` is given its name and its
    curves, for :func:`_step_curves.add_curves` to write.
    """
    names = _node_names(to_export, auto_naming=True)

    def product(node: Shape, inherited: Color | None, outer: Any = None) -> Any:
        color = node.color if node.color is not None else inherited
        name = names[id(node)]
        if node.children:
            occurrences = []
            for child in node.children:
                if id(child) not in names:
                    continue
                placement = np.asarray(_matrix_of(child.location))
                if outer is not None:
                    placement = outer @ placement
                occurrences.append(
                    (product(child, color), placement.tolist(), names[id(child)])
                )
            return sc.StepNode(name, children=occurrences)
        found, curve_sets = _leaf_step_content(node)
        bodies = [sc.StepBody(body, name=name, color=_rgba(color)) for body in found]
        if curve_sets:
            token = _step_curves.placeholder()
            curves[token] = (name, curve_sets)
            return sc.StepNode(token, bodies=bodies)
        return sc.StepNode(name, bodies=bodies)

    location = to_export.location
    placed = location != Location()
    if to_export.children:
        # the assembly's own location places each of its children
        outer = np.asarray(_matrix_of(location)) if placed else None
        return product(to_export, None, outer)
    root = product(to_export, None)
    if not placed:
        return root
    # a placed shape is written as an assembly of the same name holding one
    # placed instance of it, as OpenCASCADE writes it
    name = names[id(to_export)]
    return sc.StepNode(name, children=[(root, _matrix_of(location), name)])


def _has_bodies(node: Any) -> bool:
    """Whether a STEP product tree holds a body anywhere"""
    return bool(node.bodies) or any(_has_bodies(child) for child, *_ in node.children)


def _nothing_to_export(shape: Shape) -> None:
    """An empty shape has nothing to write; say so instead of writing a bad file"""
    if shape.is_empty:
        raise ValueError(
            f"There is nothing to export: the {type(shape).__name__} is empty"
        )


def _write_bytes(
    data: bytes, file_path: PathLike | str | bytes | BytesIO | BinaryIO
) -> None:
    """Write to a file path or a binary stream"""
    if isinstance(file_path, (PathLike, str, bytes)):
        with open(fsdecode(file_path), "wb") as file:
            file.write(data)
    else:
        file_path.write(data)


def export_brep(
    to_export: Shape,
    file_path: PathLike | str | bytes | BytesIO | BinaryIO,
    binary: bool = False,
    version: int | None = None,
    triangulation: bool = True,
) -> bool:
    """Export this shape to a BREP file

    BREP is OpenCASCADE's own file format, which this kernel does not write:
    use :func:`export_step` to exchange exact geometry.

    Args:
        to_export (Shape): object or assembly
        file_path: Union[PathLike, str, bytes, BytesIO]: brep file path or memory buffer
        binary (bool, optional): write the binary BREP format instead of text.
            Defaults to False.
        version (int, optional): BREP format version, 1 to 3 for text and 1 to 4
            for binary. Defaults to None, the latest version.
        triangulation (bool, optional): include the shape's triangulation.
            Defaults to True.

    Raises:
        KernelGapError: BREP files are not written by this kernel

    Returns:
        bool: write status
    """
    _nothing_to_export(to_export)
    del file_path, binary, version, triangulation
    raise gap("brep", "BREP files, OpenCASCADE's own format")


# ---- glTF ----

# glTF component types and buffer targets
_FLOAT, _UNSIGNED_INT = 5126, 5125
_ARRAY_BUFFER, _ELEMENT_ARRAY_BUFFER = 34962, 34963


class _GltfBuilder:
    """A glTF 2.0 document and its binary buffer, built node by node"""

    def __init__(self):
        self.nodes: list[dict] = []
        self.meshes: list[dict] = []
        self.materials: list[dict] = []
        self.accessors: list[dict] = []
        self.buffer_views: list[dict] = []
        self.blob = bytearray()
        self._material_index: dict[tuple, int] = {}

    def _view(self, data: bytes, target: int, stride: int | None = None) -> int:
        while len(self.blob) % 4:
            self.blob.append(0)
        view: dict[str, Any] = {
            "buffer": 0,
            "byteLength": len(data),
            "byteOffset": len(self.blob),
            "target": target,
        }
        if stride:
            view["byteStride"] = stride
        self.blob += data
        self.buffer_views.append(view)
        return len(self.buffer_views) - 1

    def accessor(self, array: np.ndarray, kind: str) -> int:
        """Add a float vector array (VEC2, VEC3) or a triangle index array"""
        if kind == "SCALAR":
            data = np.ascontiguousarray(array, dtype="<u4").reshape(-1)
            view = self._view(data.tobytes(), _ELEMENT_ARRAY_BUFFER)
            accessor = {
                "bufferView": view,
                "byteOffset": 0,
                "componentType": _UNSIGNED_INT,
                "count": int(data.size),
                "type": "SCALAR",
            }
        else:
            data = np.ascontiguousarray(array, dtype="<f4")
            view = self._view(data.tobytes(), _ARRAY_BUFFER, data.shape[1] * 4)
            accessor = {
                "bufferView": view,
                "byteOffset": 0,
                "componentType": _FLOAT,
                "count": int(data.shape[0]),
                "type": kind,
            }
            if kind == "VEC3":
                accessor["min"] = data.min(axis=0).astype(float).tolist()
                accessor["max"] = data.max(axis=0).astype(float).tolist()
        self.accessors.append(accessor)
        return len(self.accessors) - 1

    def material(self, color: Color) -> int:
        """The index of the material of a color, added once"""
        # pylint: disable=protected-access
        rgba = (*color._linear_rgb, color._alpha)
        if rgba not in self._material_index:
            pbr: dict[str, Any] = {"baseColorFactor": [float(c) for c in rgba]}
            material: dict[str, Any] = {
                "name": f"mat_{len(self.materials)}",
                "pbrMetallicRoughness": pbr,
                "doubleSided": True,
            }
            if rgba[3] < 1.0:
                pbr["metallicFactor"] = 0.0
                material["alphaMode"] = "BLEND"
            self._material_index[rgba] = len(self.materials)
            self.materials.append(material)
        return self._material_index[rgba]

    def document(self, uri: str | None) -> dict:
        """The glTF JSON, with the buffer at ``uri`` or in a GLB's chunk"""
        buffer: dict[str, Any] = {"byteLength": len(self.blob)}
        if uri is not None:
            buffer["uri"] = uri
        document: dict[str, Any] = {
            "asset": {"generator": "build123d", "version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": self.nodes,
        }
        if self.meshes:
            document["meshes"] = self.meshes
        if self.materials:
            document["materials"] = self.materials
        if self.blob:
            document["accessors"] = self.accessors
            document["bufferViews"] = self.buffer_views
            document["buffers"] = [buffer]
        return document


def _gltf_transform(matrix: np.ndarray, scale: float) -> dict[str, list[float]]:
    """A rigid placement as glTF translation and rotation, lengths scaled"""
    result: dict[str, list[float]] = {}
    translation = matrix[:3, 3] * scale
    if np.any(np.abs(translation) > 1e-15):
        result["translation"] = [float(t) for t in translation]
    rotation = matrix[:3, :3]
    if not np.allclose(rotation, np.eye(3), atol=1e-15):
        # the quaternion of a rotation matrix, as x, y, z, w
        m = rotation
        trace = m[0, 0] + m[1, 1] + m[2, 2]
        if trace > 0:
            s = 2.0 * np.sqrt(trace + 1.0)
            q = [
                (m[2, 1] - m[1, 2]) / s,
                (m[0, 2] - m[2, 0]) / s,
                (m[1, 0] - m[0, 1]) / s,
                s / 4,
            ]
        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
            q = [
                s / 4,
                (m[0, 1] + m[1, 0]) / s,
                (m[0, 2] + m[2, 0]) / s,
                (m[2, 1] - m[1, 2]) / s,
            ]
        elif m[1, 1] > m[2, 2]:
            s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
            q = [
                (m[0, 1] + m[1, 0]) / s,
                s / 4,
                (m[1, 2] + m[2, 1]) / s,
                (m[0, 2] - m[2, 0]) / s,
            ]
        else:
            s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
            q = [
                (m[0, 2] + m[2, 0]) / s,
                (m[1, 2] + m[2, 1]) / s,
                s / 4,
                (m[1, 0] - m[0, 1]) / s,
            ]
        norm = float(np.linalg.norm(q))
        result["rotation"] = [float(c) / norm for c in q]
    return result


def export_gltf(
    to_export: Shape,
    file_path: PathLike | str | bytes,
    unit: Unit = Unit.MM,
    binary: bool = False,
    linear_deflection: float = 0.001,
    angular_deflection: float = 0.1,
) -> bool:
    """export_gltf

    The glTF (GL Transmission Format) specification primarily focuses on the efficient
    transmission and loading of 3D models as a compact, binary format that is directly
    renderable by graphics APIs like WebGL, OpenGL, and Vulkan. It's designed to store
    detailed 3D model data, including meshes (vertices, normals, textures, etc.),
    animations, materials, and scene hierarchy, among other aspects.

    Each node of an assembly is a glTF node, placed at its location, and each
    node without children has a mesh. Lengths are written in metres, as glTF
    requires, and the model is turned so that its +Z is glTF's +Y up. The
    color of a node, or else of its nearest ancestor, is its material.

    UV texture coordinates from the underlying surface parameterization are
    included in the glTF output as ``TEXCOORD_0`` accessors. These UVs support
    texture mapping, UV baking, and displacement-map workflows such as
    `BumpMesh <https://bumpmesh.com/>`_.

    Args:
        to_export (Shape): object or assembly
        file_path (Union[PathLike, str, bytes]): glTF file path
        unit (Unit, optional): shape units. Defaults to Unit.MM.
        binary (bool, optional): output format. Defaults to False.
        linear_deflection (float, optional): A linear deflection setting which limits
            the distance between a curve and its tessellation, as a fraction of
            the size of the shape. Setting this value too
            low will result in large meshes that can consume computing resources. Setting
            the value too high can result in meshes with a level of detail that is too
            low. The default is a good starting point for a range of cases.
            Defaults to 1e-3.
        angular_deflection (float, optional): Angular deflection setting which limits
            the angle between subsequent segments in a polyline. Defaults to 0.1.

    Raises:
        RuntimeError: Failed to write glTF file

    Returns:
        bool: write status
    """
    _nothing_to_export(to_export)

    scale = 1.0 / UNITS_PER_METER[unit]
    names = _node_names(to_export, auto_naming=False)
    builder = _GltfBuilder()
    # Map from build123d's right-handed +Z up coordinate system to glTF's
    # right-handed +Y up coordinate system, on the root's location as
    # OpenCASCADE's writer does
    # https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#coordinate-system-and-units
    to_y_up = Location((0, 0, 0), (1, 0, 0), -90)

    def add_node(node: Shape, inherited: Color | None) -> int:
        color = node.color if node.color is not None else inherited
        index = len(builder.nodes)
        gltf_node: dict[str, Any] = {}
        builder.nodes.append(gltf_node)
        location = node.location * to_y_up if node is to_export else node.location
        gltf_node.update(_gltf_transform(np.asarray(_matrix_of(location)), scale))
        name = names.get(id(node), "")
        if name:
            gltf_node["name"] = name
        if node.children:
            children = [
                add_node(child, color) for child in node.children if id(child) in names
            ]
            if children:
                gltf_node["children"] = children
            return index
        value = _local_value(node)
        bodies = [
            item
            for item in kernel.top_level(value)
            if kernel.kind_of(item) not in ("Edge", "Wire", "Vertex")
        ]
        if not bodies:
            return index
        bodies = kernel.bodies(kernel.Group(bodies), "glTF export")
        primitives = []
        for body in bodies:
            mesh = mesh_bodies(
                [body],
                relative_tolerance(body, linear_deflection),
                angular_deflection,
                uvs=True,
            )[0]
            # one primitive per face, as OpenCASCADE's writer does
            for face, first, count in mesh.face_ranges():
                stop = first + count
                attributes = {
                    "POSITION": builder.accessor(
                        mesh.positions[first:stop] * scale, "VEC3"
                    ),
                    "NORMAL": builder.accessor(mesh.normals[first:stop], "VEC3"),
                }
                if mesh.uvs is not None:
                    attributes["TEXCOORD_0"] = builder.accessor(
                        mesh.uvs[first:stop], "VEC2"
                    )
                triangles = mesh.triangles[mesh.triangle_faces == face] - first
                primitive: dict[str, Any] = {
                    "attributes": attributes,
                    "indices": builder.accessor(triangles, "SCALAR"),
                    "mode": 4,
                }
                if color is not None:
                    primitive["material"] = builder.material(color)
                primitives.append(primitive)
        if primitives:
            gltf_mesh: dict[str, Any] = {"primitives": primitives}
            if name:
                gltf_mesh["name"] = name
            gltf_node["mesh"] = len(builder.meshes)
            builder.meshes.append(gltf_mesh)
        return index

    add_node(to_export, None)

    path = Path(fsdecode(file_path))
    try:
        if binary:
            document = builder.document(None)
            json_chunk = json.dumps(document, ensure_ascii=False).encode("utf-8")
            json_chunk += b" " * (-len(json_chunk) % 4)
            bin_chunk = bytes(builder.blob) + b"\0" * (-len(builder.blob) % 4)
            length = 12 + 8 + len(json_chunk) + (8 + len(bin_chunk) if bin_chunk else 0)
            with open(path, "wb") as file:
                file.write(struct.pack("<4sII", b"glTF", 2, length))
                file.write(struct.pack("<I4s", len(json_chunk), b"JSON"))
                file.write(json_chunk)
                if bin_chunk:
                    file.write(struct.pack("<I4s", len(bin_chunk), b"BIN\0"))
                    file.write(bin_chunk)
        else:
            bin_name = path.stem + ".bin"
            document = builder.document(bin_name if builder.blob else None)
            if builder.blob:
                with open(path.parent / bin_name, "wb") as file:
                    file.write(bytes(builder.blob))
            with open(path, "w", encoding="utf-8") as file:
                json.dump(document, file, ensure_ascii=False, indent=1)
    except OSError as error:
        raise RuntimeError(f"Failed to write glTF file: {error}") from error

    # Post-process: inject full PBR materials where nodes have a Material.pbr and
    # normalize the GLTF UVs if material's normalize_uvs is True to
    # ensure different parts of a shape get the same texture pattern size
    # independent of the actual surface size. The glTF nodes are written in
    # the order PreOrderIter visits the shapes.
    node_pbrs: dict[int, PbrProperties] = {}
    for i, node in enumerate(n for n in PreOrderIter(to_export) if id(n) in names):
        if (
            node.material is not None
            and hasattr(node.material, "pbr")
            and isinstance(node.material.pbr, PbrProperties)
        ):
            pbr = node.material.pbr
            if pbr is not None:
                node_pbrs[i] = pbr

    if node_pbrs:
        inject_materials(str(path), node_pbrs)

    return True


def _step_header_name(to_export: Shape, file_path: Any) -> str:
    """The name in a STEP file's header: the shape's label, else the file's"""
    if to_export.label:
        return to_export.label
    if isinstance(file_path, (PathLike, str, bytes)):
        return Path(fsdecode(file_path)).name
    return ""


def export_step(
    to_export: Shape,
    file_path: PathLike | str | bytes | BytesIO | BinaryIO,
    unit: Unit = Unit.MM,
    write_pcurves: bool = True,
    precision_mode: PrecisionMode = PrecisionMode.AVERAGE,
    *,  # Too many positional arguments
    timestamp: str | datetime | None = None,
) -> bool:
    """export_step

    Export a build123d Shape or assembly with color and label attributes.
    Note that if the color of a node in an assembly isn't set, it will be
    assigned the color of its nearest ancestor. Likewise, a node without a
    label is exported under the name of its nearest labeled ancestor, and
    that label and every node inheriting it are numbered from 0 - "box-0",
    "box-1" - so that every product in the file has a name of its own.

    The file is AP242, in millimetres. Each node is a product; an assembly's
    children are placed occurrences of their products, and a shape placed
    more than once is written once. Edges and wires are written as curve
    sets of their product, as OpenCASCADE writes them.

    Args:
        to_export (Shape): object or assembly
        file_path (Union[PathLike, str, bytes, BytesIO]): step file path
        unit (Unit, optional): shape units. Defaults to Unit.MM, the only unit
            this kernel writes.
        write_pcurves (bool, optional): write parametric curves to the STEP file.
            Defaults to True. The kernel's writer decides this itself.
        precision_mode (PrecisionMode, optional): geometric data precision.
            Defaults to PrecisionMode.AVERAGE. The kernel's writer decides
            this itself.

    Raises:
        RuntimeError: Failed to write the file
        KernelGapError: a unit other than millimetres, vertices to write, or
            edges and wires with no face or solid in the file

    Returns:
        bool: success
    """
    _nothing_to_export(to_export)
    del write_pcurves, precision_mode  # the kernel's writer has no such options
    if unit != Unit.MM:
        raise gap("step-units", f"STEP files in {unit.name.lower()}")

    curves: dict[str, tuple[str, list[list[Any]]]] = {}
    root = _step_tree(to_export, curves)
    if curves and not _has_bodies(root):
        raise gap(
            "step-curves",
            "STEP export of edges and wires alone, with no face or solid",
        )
    if timestamp is None:
        time_stamp = datetime.now().isoformat(timespec="seconds")
    elif isinstance(timestamp, datetime):
        time_stamp = timestamp.isoformat()
    else:
        time_stamp = timestamp
    text = sc.export_step_assembly(
        root,
        file_name=_step_header_name(to_export, file_path),
        time_stamp=time_stamp,
        system="build123d",
    )
    if curves:
        text = _step_curves.add_curves(text, curves)
    try:
        _write_bytes(text.encode("utf-8"), file_path)
    except OSError as error:
        raise RuntimeError("Failed to write STEP file") from error
    return True


def _stl_bytes(
    positions: np.ndarray, triangles: np.ndarray, ascii_format: bool, name: str
) -> bytes:
    """An STL file of a triangle mesh"""
    corners = positions[np.asarray(triangles, dtype=np.int64)]  # (m, 3, 3)
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    lengths[lengths == 0] = 1.0
    normals = normals / lengths[:, None]
    if ascii_format:
        lines = [f"solid {name}"]
        for normal, (a, b, c) in zip(normals, corners):
            lines.append(f" facet normal {normal[0]:e} {normal[1]:e} {normal[2]:e}")
            lines.append("  outer loop")
            for p in (a, b, c):
                lines.append(f"   vertex {p[0]:e} {p[1]:e} {p[2]:e}")
            lines.append("  endloop")
            lines.append(" endfacet")
        lines.append(f"endsolid {name}")
        return ("\n".join(lines) + "\n").encode("ascii")
    records = np.zeros(
        len(corners), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]
    )
    records["n"] = normals
    records["v"] = corners
    header = b"STL exported by build123d".ljust(80, b" ")
    return header + struct.pack("<I", len(corners)) + records.tobytes()


def export_stl(
    to_export: Shape,
    file_path: PathLike | str | bytes,
    tolerance: float = 1e-3,
    angular_tolerance: float = 0.1,
    ascii_format: bool = False,
) -> bool:
    """Export STL

    Exports a shape to a specified STL file.

    Args:
        to_export (Shape): object or assembly
        file_path (Union[PathLike, str, bytes]): The path and file name to write the STL output to.
        tolerance (float, optional): A linear deflection setting which limits the distance
            between a curve and its tessellation, as a fraction of the size of
            each solid. Setting this value too low will result in
            large meshes that can consume computing resources. Setting the value too high can
            result in meshes with a level of detail that is too low. The default is a good
            starting point for a range of cases. Defaults to 1e-3.
        angular_tolerance (float, optional): Angular deflection setting which limits the angle
            between subsequent segments in a polyline. Defaults to 0.1.
        ascii_format (bool, optional): Export the file as ASCII (True) or binary (False)
            STL format. Defaults to False (binary).

    Returns:
        bool: Success

    Raises:
        FileNotFoundError: The destination directory does not exist.
    """
    _nothing_to_export(to_export)
    output_path = Path(fsdecode(file_path))
    if not output_path.parent.is_dir():
        raise FileNotFoundError(output_path.parent)

    bodies = kernel.bodies(to_export.wrapped, "STL export")
    positions, triangles = [], []
    offset = 0
    for body in bodies:
        mesh = mesh_bodies(
            [body], relative_tolerance(body, tolerance), angular_tolerance
        )[0]
        positions.append(mesh.positions)
        triangles.append(mesh.triangles.astype(np.int64) + offset)
        offset += len(mesh.positions)
    data = _stl_bytes(
        np.concatenate(positions) if positions else np.zeros((0, 3)),
        np.concatenate(triangles) if triangles else np.zeros((0, 3), np.int64),
        ascii_format,
        to_export.label or "shape",
    )
    with open(output_path, "wb") as file:
        file.write(data)
    return True


def export_obj(
    to_export: Shape,
    file_path: PathLike | str | bytes | BytesIO | BinaryIO,
    linear_deflection: float = 0.001,
    angular_deflection: float = 0.1,
    include_uvs: bool = True,
    atlas_packing: bool = True,
    atlas_gutter: float = 0.0,
) -> bool:
    """export_obj

    Exports a shape to Wavefront OBJ format.  When *include_uvs* is True
    (default), per-vertex UV texture coordinates are extracted from
    the surface parameterization and written as ``vt`` records.
    These UVs enable texture mapping, UV baking, and displacement-map
    workflows such as `BumpMesh <https://bumpmesh.com/>`_ which can add
    displacement heightmap tessellations to 3D-printable meshes.

    When *atlas_packing* is True (default), all face UVs are packed into a
    single texture atlas preserving each face's physical aspect ratio.

    Args:
        to_export (Shape): object or assembly
        file_path (Union[PathLike, str, bytes, BytesIO, BinaryIO]): OBJ file
            path or writable binary stream (for pyodide/WASM environments).
        linear_deflection (float, optional): Tessellation linear deflection.
            Defaults to 1e-3.
        angular_deflection (float, optional): Tessellation angular deflection.
            Defaults to 0.1.
        include_uvs (bool, optional): Include UV texture coordinates.
            Defaults to True.
        atlas_packing (bool, optional): Pack per-face UVs into a single atlas.
            Only used when *include_uvs* is True. Defaults to True.
        atlas_gutter (float, optional): Normalized empty margin around each UV
            island in a packed atlas. Only used when *atlas_packing* is True.
            Defaults to 0.0.

    Returns:
        bool: success
    """
    _nothing_to_export(to_export)
    if include_uvs:
        vertices, triangles, normals, uvs = to_export.tessellate_with_uvs(
            linear_deflection,
            angular_deflection,
            atlas_packing=atlas_packing,
            atlas_gutter=atlas_gutter,
        )
    else:
        vertices, triangles = to_export.tessellate(
            linear_deflection, angular_deflection
        )
        normals = []
        uvs = []

    lines: list[str] = ["# Wavefront OBJ exported by build123d\n"]

    for v in vertices:
        lines.append(f"v {v.X:.9g} {v.Y:.9g} {v.Z:.9g}\n")

    if include_uvs:
        for u_tex, v_tex in uvs:
            lines.append(f"vt {u_tex:.9g} {v_tex:.9g}\n")

        for n in normals:
            lines.append(f"vn {n.X:.9g} {n.Y:.9g} {n.Z:.9g}\n")

        for i0, i1, i2 in triangles:
            a, b, c = i0 + 1, i1 + 1, i2 + 1
            lines.append(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}\n")
    else:
        for i0, i1, i2 in triangles:
            a, b, c = i0 + 1, i1 + 1, i2 + 1
            lines.append(f"f {a} {b} {c}\n")

    content = "".join(lines)

    if isinstance(file_path, (PathLike, str, bytes)):
        with open(fsdecode(file_path), "w", encoding="utf-8") as f:
            f.write(content)
    else:
        # BytesIO / BinaryIO stream
        file_path.write(content.encode("utf-8"))

    return True


def export_to_pcbway(
    to_export: Shape,
    unit: Unit = Unit.MM,
    write_pcurves: bool = True,
    precision_mode: PrecisionMode = PrecisionMode.AVERAGE,
) -> str:
    """Export a shape to PCBWay for quoting.

    This function writes ``to_export`` to a temporary STEP file, uploads that file
    to PCBWay's external web service, opens the returned pricing page in the
    default browser, and returns the pricing page URL.

    Args:
        to_export (Shape): object or assembly
        unit (Unit, optional): shape units. Defaults to Unit.MM.
        write_pcurves (bool, optional): write parametric curves to the STEP file.
            Defaults to True.
        precision_mode (PrecisionMode, optional): geometric data precision.
            Defaults to PrecisionMode.AVERAGE.

    Returns:
        str: URL of the pricing page
    """
    # PCBWay specific URLs for build123d uploads
    upload_url = "https://www.pcbway.com/common/Build123dUpFile"
    redirect_url = ""

    # Export the part to a temp file
    step_file = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".step", delete=False) as tmp:
            step_file = Path(tmp.name)

        # Re-open the tmp file to help with Windows compatibility
        export_step(
            to_export,
            step_file,
            unit=unit,
            write_pcurves=write_pcurves,
            precision_mode=precision_mode,
        )

        # Transfer the step file
        with open(step_file, "rb") as f:
            response = requests.post(
                upload_url,
                files={"file": (step_file.name, f, "application/step")},
                timeout=(10, 120),
            )
        response.raise_for_status()

        try:
            result = response.json()
        except ValueError as exc:
            raise RuntimeError(
                f"PCBWay returned a non-JSON response: {response.text[:500]}"
            ) from exc
        redirect_url = result.get("redirect")
        if result.get("state") != "SUCCESS" or not isinstance(redirect_url, str):
            raise RuntimeError(
                f"PCBWay upload failed or returned no redirect: {result}"
            )

    # Always remove the tmp file
    finally:
        if step_file is not None:
            step_file.unlink(missing_ok=True)

    if not webbrowser.open(redirect_url, new=2):
        warnings.warn(f"webbrowser failed to open on pricing page {redirect_url}")

    return redirect_url
