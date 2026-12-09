"""
build123d imports

name: importers.py
by:   Gumyr
date: March 1st, 2023

desc:
    This python module contains importers from multiple file formats.

license:

    Copyright 2022 Gumyr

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

import os
import re
import unicodedata
from io import BytesIO
from os import PathLike, fsdecode
from pathlib import Path
from typing import Any, BinaryIO, Literal, TextIO

import numpy as np
import svgpathtools

from build123d._meshing import body_from_triangles, weld
from build123d._svg import ColorAndLabel, import_svg_document
from build123d.build_constants import CM, FT, IN, MC, MM, M
from build123d.build_enums import Align, Unit
from build123d.geometry import (
    TOL_DIGITS,
    TOLERANCE,
    Color,
    Location,
    Vector,
    to_align_offset,
)
from build123d.topology import (
    Compound,
    Face,
    Shape,
    ShapeList,
    Wire,
)
from build123d.topology import _kernel as kernel
from build123d.topology._kernel import gap, sc


def import_brep(
    file_name: PathLike | str | bytes | BytesIO | BinaryIO, binary: bool = False
) -> Shape:
    """Import shape from a BREP file

    BREP is OpenCASCADE's own file format, which this kernel does not read:
    use :func:`import_step` to exchange exact geometry.

    Args:
        file_name (Union[PathLike, str, bytes, BytesIO]): brep file path or memory
            buffer
        binary (bool, optional): read the binary BREP format instead of text.
            Defaults to False.

    Raises:
        KernelGapError: BREP files are not read by this kernel

    Returns:
        Shape: build123d object
    """
    del file_name, binary
    raise gap("brep", "BREP files, OpenCASCADE's own format")


def _clean_label(name: str) -> str:
    """A name from a file as a label

    Control characters are dropped. A "/" separates the levels of a label
    path, in the viewer's object tree as in an assembly, so a label cannot
    hold one; other punctuation is kept so that labels survive a STEP round
    trip unchanged.
    """
    clean_name = "".join(ch for ch in name if unicodedata.category(ch)[0] != "C")
    return clean_name.replace("/", "_")


def _body_color(step_body: Any) -> tuple | None:
    """The color of a STEP body: its own, else that of its largest colored face"""
    if step_body.color is not None:
        return step_body.color
    face_colors = step_body.face_colors
    if not face_colors:
        return None
    faces = {face.index: face for face in step_body.body.faces()}
    largest = max(
        face_colors,
        key=lambda index: faces[index].area() if index in faces else -1.0,
    )
    return face_colors[largest]


def import_step(filename: PathLike | str | bytes) -> Compound:
    """import_step

    Extract shapes from a STEP file and return them as a Compound object.

    Each product of the file's assembly tree is a node: an assembly is a
    Compound whose children are its placed occurrences, and a part is the
    shape it holds (a Solid, a Face or Shell, or a Compound of several). Nodes
    carry the products' names as labels and their colors. A file with a
    single part returns that part.

    Lengths are read in millimetres, whatever unit the file is in.

    Args:
        filename (Union[PathLike, str, bytes]): file path of STEP file to import

    Raises:
        FileNotFoundError: no such file

    Returns:
        Compound: contents of STEP file
    """
    if not os.path.exists(filename):
        raise FileNotFoundError(filename)
    with open(fsdecode(filename), "rb") as file:
        text = file.read().decode("utf-8", errors="replace")

    try:
        roots = sc.import_step_assembly(text)
    except sc.KernelError as error:
        if "not supported yet" in str(error):
            # geometry the kernel's reader cannot convert yet
            raise gap("step-import", f"reading this STEP file: {error}") from error
        raise

    def build(node: Any) -> Shape:
        """The shape of a product, its occurrences below it"""
        parts: list[Shape] = []
        for step_body in node.bodies:
            part = Shape.cast(step_body.body)
            color = _body_color(step_body)
            if color is not None:
                part.color = Color(*color)
            parts.append(part)

        children: list[Shape] = []
        for child_node, placement, _instance in node.children:
            child = build(child_node)
            if placement is not None:
                child.move(Location._from_matrix(placement))
            children.append(child)

        shape: Shape
        if not children and len(parts) == 1:
            shape = parts[0]
        elif not children:
            shape = Compound(parts)
            colors = {
                tuple(p.color) for p in parts if p.color is not None  # type: ignore
            }
            if len(colors) == 1:
                shape.color = parts[0].color
        else:
            shape = Compound()
            shape.children = parts + children
        if node.color is not None:
            shape.color = Color(*node.color)
        shape.label = _clean_label(node.name)
        return shape

    root = Compound()
    root.children = [build(node) for node in roots]
    # Remove empty Compound wrapper if single free object. Detach it from
    # the wrapper too — a shape returned with a stale anytree parent makes
    # export_step build an empty document (its label lookup walks .parent).
    if len(root.children) == 1:
        root = root.children[0]
        root.parent = None

    # A shape exported with a location is written as an assembly holding one
    # instance of it, both of the shape's name. Return the shape itself, as
    # one exported without a location is returned.
    if isinstance(root, Compound) and len(root.children) == 1:
        placed = root.children[0]
        if (
            not placed.children
            and placed.label == root.label
            and root.location == Location()
        ):
            placed.parent = None
            if placed.color is None:
                placed.color = root.color
            root = placed

    return root


def _read_stl(path: str) -> tuple[np.ndarray, np.ndarray]:
    """The corners of an STL file's triangles: (m, 3, 3) positions"""
    with open(path, "rb") as file:
        data = file.read()
    if len(data) >= 84:
        (count,) = np.frombuffer(data[80:84], dtype="<u4")
        if 84 + 50 * int(count) == len(data):
            records = np.frombuffer(
                data,
                dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")],
                count=int(count),
                offset=84,
            )
            return records["v"].astype(np.float64), records["n"].astype(np.float64)
    text = data.decode("ascii", errors="replace")
    if not text.lstrip().lower().startswith("solid"):
        raise ValueError(f"Could not import {path}: not an STL file")
    numbers = re.findall(
        r"vertex\s+(\S+)\s+(\S+)\s+(\S+)", text, flags=re.IGNORECASE
    )
    if len(numbers) % 3:
        raise ValueError(f"Could not import {path}: a facet without three vertices")
    corners = np.array(numbers, dtype=np.float64).reshape(-1, 3, 3)
    return corners, np.zeros((len(corners), 3))


def import_stl(file_name: PathLike | str | bytes, model_unit: Unit = Unit.MM) -> Face:
    """import_stl

    Extract shape from an STL file.

    The kernel fits a solid to a closed mesh, with planes, cylinders and other
    analytic faces where it recognises them and flat triangles elsewhere; a
    mesh that is not closed is returned as a shell of its triangles. Use
    :class:`~build123d.mesher.Mesher` to read 3MF files as well.

    Args:
        file_name (Union[PathLike, str, bytes]): file path of STL file to import
        model_unit (Unit, optional): the default unit used when creating the model. For
            example, Blender defaults to Unit.M. Defaults to Unit.MM.

    Raises:
        ValueError: Could not import file
        ValueError: Invalid model_unit

    Returns:
        Shape: STL model, a Solid for a closed mesh
    """
    conversion_factor = {
        Unit.MC: MC,  # MICRO
        Unit.MM: MM,  # MILLIMETER
        Unit.CM: CM,  # CENTIMETER
        Unit.M: M,  # METER
        Unit.IN: IN,  # INCH
        Unit.FT: FT,  # FOOT
    }
    try:
        scale_factor = conversion_factor[model_unit]
    except KeyError as exc:
        raise ValueError(
            f"model_scale must be one of: {[unit.name for unit in Unit]}"
        ) from exc

    corners, _normals = _read_stl(fsdecode(file_name))
    if not len(corners):
        raise ValueError(f"Could not import {fsdecode(file_name)}: no triangles")
    positions, triangles = weld(
        corners.reshape(-1, 3), np.arange(len(corners) * 3).reshape(-1, 3)
    )
    body, _how = body_from_triangles(
        positions * scale_factor, triangles, 1e-3 * scale_factor
    )
    return Shape.cast(body)


def import_svg_as_buildline_code(
    file_name: PathLike | str | bytes,
    precision: int = TOL_DIGITS,
) -> tuple[str, str]:
    """translate_to_buildline_code

    Translate the contents of the given svg file into executable build123d/BuildLine code.

    Args:
        file_name (PathLike | str | bytes]): svg file name
        precision (int): # digits to round values to. Defaults to # digits in TOLERANCE

    Returns:
        tuple[str, str]: code, builder instance name
    """

    def fmt_value(value) -> str:
        if isinstance(value, complex):
            return f"({value.real:0.{precision}g}, {value.imag:0.{precision}g})"
        return f"{value:0.{precision}g}"

    def arc_to_code(curve: svgpathtools.Arc) -> str:
        center = curve.center
        start = curve.start
        end = curve.end
        x_radius = abs(curve.radius.real)
        y_radius = abs(curve.radius.imag)
        start_angle = float(curve.theta)
        arc_size = float(curve.delta)
        rotation = float(curve.rotation)

        if abs(x_radius - y_radius) <= TOLERANCE:
            radius = x_radius if curve.large_arc == curve.sweep else -x_radius
            return (
                "RadiusArc("
                f"({start.real:0.{precision}g}, {start.imag:0.{precision}g}), "
                f"({end.real:0.{precision}g}, {end.imag:0.{precision}g}), "
                f"{radius:0.{precision}g}, "
                f"{not curve.large_arc})"
            )

        return (
            "EllipticalCenterArc("
            f"({center.real:0.{precision}g}, {center.imag:0.{precision}g}), "
            f"{x_radius:0.{precision}g}, "
            f"{y_radius:0.{precision}g}, "
            f"start_angle={start_angle:0.{precision}g}, "
            f"arc_size={arc_size:0.{precision}g}, "
            f"rotation={rotation:0.{precision}g})"
        )

    translator = {
        "Line": ["Line", "start", "end"],
        "CubicBezier": ["Bezier", "start", "control1", "control2", "end"],
        "QuadraticBezier": ["Bezier", "start", "control", "end"],
    }
    file_name = fsdecode(file_name)
    paths, _path_attributes = svgpathtools.svg2paths(file_name)
    builder_name = os.path.basename(file_name).split(".")[0]
    builder_name = builder_name if builder_name.isidentifier() else "builder"
    buildline_code = [
        "from build123d import *",
        f"with BuildLine() as {builder_name}:",
    ]
    for path in paths:
        for curve in path:
            class_name = type(curve).__name__
            if class_name == "Arc":
                buildline_code.append(f"    {arc_to_code(curve)}")
                continue
            values = [curve.__dict__[parm] for parm in translator[class_name][1:]]
            values_str = ",".join(fmt_value(v) for v in values)
            buildline_code.append(f"    {translator[class_name][0]}({values_str})")

    return ("\n".join(buildline_code), builder_name)


def import_svg(
    svg_file: str | Path | TextIO,
    *,
    flip_y: bool = True,
    align: Align | tuple[Align, Align] | None = Align.MIN,
    ignore_visibility: bool = False,
    label_by: Literal["id", "class", "inkscape:label"] | str = "id",
) -> ShapeList[Wire | Face]:
    """import_svg

    Args:
        svg_file (Union[str, Path, TextIO]): svg file
        flip_y (bool, optional): flip objects to compensate for svg orientation. Defaults to True.
        align (Align | tuple[Align, Align] | None, optional): alignment of the SVG's viewbox,
            if None, the viewbox's origin will be at `(0,0,0)`. Defaults to Align.MIN.
        ignore_visibility (bool, optional): Defaults to False.
        label_by (str, optional): XML attribute to use for imported shapes' `label` property.
            Defaults to "id".
            Use `inkscape:label` to read labels set from Inkscape's "Layers and Objects" panel.

    Raises:
        ValueError: unexpected shape type

    Returns:
        ShapeList[Union[Wire, Face]]: objects contained in svg
    """
    shapes = []
    label_by = re.sub(
        r"^inkscape:(.+)", r"{http://www.inkscape.org/namespaces/inkscape}\1", label_by
    )
    imported = import_svg_document(
        svg_file,
        flip_y=flip_y,
        ignore_visibility=ignore_visibility,
        metadata=ColorAndLabel.label_by(label_by),
    )

    doc_xy = Vector(imported.viewbox.x, imported.viewbox.y)
    doc_wh = Vector(imported.viewbox.width, imported.viewbox.height)
    offset = to_align_offset(doc_xy, doc_xy + doc_wh, align)

    for face_or_wire, color_and_label in imported:
        if isinstance(face_or_wire, kernel.WIRES):
            shape = Wire(face_or_wire)
            filled = False
        elif isinstance(face_or_wire, sc.Body) and face_or_wire.kind == "sheet":
            shape = Face(face_or_wire)
            filled = True
        else:  # should not happen
            raise ValueError(f"unexpected shape type: {type(face_or_wire).__name__}")

        if offset.X != 0 or offset.Y != 0:  # avoid copying if we don't need to
            shape = shape.translate(offset)

        if not shape.is_empty:
            shape.color = Color(*color_and_label.color_for(filled))
        shape.label = color_and_label.label
        shapes.append(shape)

    return ShapeList(shapes)
