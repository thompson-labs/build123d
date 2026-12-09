"""
build123d SVG documents

name: _svg.py

desc:
    Reads the shapes of an SVG document as kernel curves, wires and faces:
    each visible shape or path becomes faces if it is filled and wires if it
    is not. The document is parsed by svgelements, which applies the CSS,
    the transforms and the units, and every segment becomes the curve it
    describes: lines, quadratic and cubic Béziers, circular and elliptical
    arcs.

    Not covered: clipping (by clipping paths and the viewport), and graphic
    properties such as strokes and pattern fills. Degenerate and
    self-crossing paths may give invalid faces and wires.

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

import logging
import math
import pathlib
import warnings
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any, NamedTuple, TextIO

import numpy as np
import svgelements

from build123d.topology._kernel import sc

logger = logging.getLogger(__name__)

_TOLERANCE = 1e-6

Affine = np.ndarray  # 3x3, acting on (x, y, 1)


class ViewBox(NamedTuple):
    """The document's size and the position of its view box, in millimetres"""

    width: float
    height: float
    x: float
    y: float


class ItemsFromDocument:
    """The items of a document, and its view box"""

    def __init__(self, elements: Iterable[Any], viewbox: ViewBox) -> None:
        self.elements = elements
        self.viewbox = viewbox

    def __iter__(self) -> Iterator[Any]:
        return iter(self.elements)


class ColorAndLabel:
    """The fill and stroke colors and the label of an SVG element"""

    def __init__(
        self,
        element: Any,
        parents: Sequence[Any],
        label_by: str = "id",
    ) -> None:
        self.fill_color = self._color(element.fill)
        self.stroke_color = self._color(element.stroke) or (0, 0, 0, 1)
        self.label = self._label(element, label_by)
        self.parent_labels = tuple(self._label(parent, label_by) for parent in parents)

    def color_for(self, filled: bool) -> tuple[float, ...]:
        """The fill color of a face (if it has one), else the stroke color"""
        return self.fill_color if filled and self.fill_color else self.stroke_color

    @staticmethod
    def _color(color: Any) -> tuple[float, ...] | None:
        if color and color.value:
            try:
                rgba = color.red, color.green, color.blue, color.alpha
                return tuple(float(v) / 255 for v in rgba)
            except TypeError:
                return 0, 0, 0, 1
        return None

    @staticmethod
    def _label(element: Any, label_by: str) -> str:
        try:
            return str(element.values[label_by])
        except (KeyError, AttributeError):
            return ""

    @classmethod
    def label_by(cls, label_by: str = "id") -> Callable[[Any, Sequence[Any]], Any]:
        """A metadata factory labelling elements by the attribute ``label_by``"""

        def factory(element: Any, parents: Sequence[Any]) -> ColorAndLabel:
            return cls(element, parents, label_by=label_by)

        return factory


# ---- curves ----


def _apply(affine: Affine, x: float, y: float) -> tuple[float, float, float]:
    px, py, _ = affine @ (x, y, 1.0)
    return (float(px), float(py), 0.0)


def _point(affine: Affine, point: Any) -> tuple[float, float, float]:
    return _apply(affine, float(point.real), float(point.imag))


def _ellipse_arc(
    affine: Affine,
    center: tuple[float, float],
    rx: float,
    ry: float,
    rotation: float,
    start: float | None = None,
    sweep: float | None = None,
) -> Any:
    """The image under ``affine`` of an ellipse (or the arc of it from the
    parametric angle ``start`` through ``sweep``, radians)

    p(t) = centre + rx cos(t) u + ry sin(t) v, with u and v the x and y axes
    turned by ``rotation``. Under an affine map the conjugate radii rx u and
    ry v stay conjugate; the principal axes of the image come from them.
    """
    linear = affine[:2, :2]
    cos_r, sin_r = math.cos(rotation), math.sin(rotation)
    a = linear @ np.array([rx * cos_r, rx * sin_r])
    b = linear @ np.array([-ry * sin_r, ry * cos_r])
    # p(t) = c + a cos t + b sin t = c + M (cos t, sin t), M = [a b]; with
    # M = U S Vt, p = c + U S (cos s, sin s) where (cos s, sin s) = Vt (cos t, sin t)
    matrix = np.column_stack((a, b))
    u_mat, singular, vt = np.linalg.svd(matrix)
    if np.linalg.det(vt) < 0:  # keep the parameter turning the same way
        vt[1] *= -1
        u_mat[:, 1] *= -1
    offset = math.atan2(vt[1, 0], vt[0, 0])  # s = t + offset
    major, minor = float(singular[0]), float(singular[1])
    x_dir = (float(u_mat[0, 0]), float(u_mat[1, 0]), 0.0)
    y_dir = (float(u_mat[0, 1]), float(u_mat[1, 1]), 0.0)
    centre = _apply(affine, *center)
    # the image runs the other way round when the map mirrors
    turns_back = np.linalg.det(linear) < 0
    if turns_back:
        y_dir = (-y_dir[0], -y_dir[1], 0.0)
        offset = -offset
    normal = (0.0, 0.0, 1.0)

    if abs(major - minor) <= _TOLERANCE * max(major, 1.0):
        if start is None or sweep is None:
            return sc.Curve.circle(centre, normal, x_dir, major)
        s0 = start + offset if not turns_back else -(start) + offset
        s1 = s0 + (sweep if not turns_back else -sweep)
        p0 = _circle_point(centre, x_dir, y_dir, major, s0)
        p1 = _circle_point(centre, x_dir, y_dir, major, s1)
        if s1 > s0:
            arc = sc.Curve.arc_about(centre, normal, p0, p1)
            return arc
        return sc.Curve.arc_about(centre, normal, p1, p0).reversed()

    ellipse = sc.Curve.ellipse(centre, x_dir, y_dir, major, minor)
    if start is None or sweep is None:
        return ellipse
    s0 = start + offset if not turns_back else -start + offset
    s1 = s0 + (sweep if not turns_back else -sweep)
    low, high = min(s0, s1), max(s0, s1)
    shift = math.floor(low / (2 * math.pi)) * 2 * math.pi
    arc = ellipse.trimmed(low - shift, high - shift)
    return arc if s1 > s0 else arc.reversed()


def _circle_point(
    centre: Sequence[float],
    x_dir: Sequence[float],
    y_dir: Sequence[float],
    radius: float,
    angle: float,
) -> tuple[float, float, float]:
    c, s = math.cos(angle), math.sin(angle)
    return (
        centre[0] + radius * (c * x_dir[0] + s * y_dir[0]),
        centre[1] + radius * (c * x_dir[1] + s * y_dir[1]),
        0.0,
    )


def _segment_curve(affine: Affine, segment: Any) -> Any | None:
    """The kernel curve of one path segment, or None for a move or a dot"""
    if isinstance(segment, svgelements.Move):
        return None
    if isinstance(segment, (svgelements.Line, svgelements.Close)):
        if segment.start is None or segment.end is None or segment.start == segment.end:
            return None
        return sc.Curve.line(_point(affine, segment.start), _point(affine, segment.end))
    if isinstance(segment, svgelements.QuadraticBezier):
        return sc.Curve.bezier(
            [_point(affine, p) for p in (segment.start, segment.control, segment.end)]
        )
    if isinstance(segment, svgelements.CubicBezier):
        return sc.Curve.bezier(
            [
                _point(affine, p)
                for p in (
                    segment.start,
                    segment.control1,
                    segment.control2,
                    segment.end,
                )
            ]
        )
    if isinstance(segment, svgelements.Arc):
        if segment.start == segment.end:
            return None
        return _ellipse_arc(
            affine,
            (float(segment.center.real), float(segment.center.imag)),
            float(segment.radius.real),
            float(segment.radius.imag),
            float(segment.get_rotation()),
            math.radians(float(segment.theta)),
            math.radians(float(segment.delta)),
        )
    logger.warning("unexpected segment type: %s", type(segment).__name__)
    return sc.Curve.line(_point(affine, segment.start), _point(affine, segment.end))


def _closed(curves: list[Any]) -> list[Any]:
    """The curves of a closed subpath, with a closing line if they don't meet"""
    start = np.array(curves[0].start_point)
    end = np.array(curves[-1].end_point)
    if np.linalg.norm(start - end) > _TOLERANCE:
        curves = curves + [sc.Curve.line(tuple(end), tuple(start))]
    return curves


def _wire(curves: list[Any]) -> Any:
    """A wire of curves that run on from one another"""
    return sc.Wire(curves)


def _element_affine(element: Any) -> Affine:
    """The transform svgelements left on an element, as a 3x3 matrix"""
    t = element.transform
    return np.array([[t.a, t.c, t.e], [t.b, t.d, t.f], [0.0, 0.0, 1.0]], dtype=float)


def wires_from_svg_element(element: Any, document: Affine) -> list[Any]:
    """The wires of one shape element, mapped by ``document``"""
    affine = document @ _element_affine(element)
    if isinstance(element, (svgelements.Circle, svgelements.Ellipse)):
        curve = _ellipse_arc(
            affine,
            (float(element.cx), float(element.cy)),
            float(element.rx),
            float(element.ry),
            0.0,
        )
        return [_wire([curve])]

    path = svgelements.Path(element)
    if not len(path):
        return []
    path.reify()
    affine = document @ _element_affine(path)
    wires = []
    for subpath in path.as_subpaths():
        if not subpath:
            continue
        subpath = svgelements.Path(subpath)
        is_closed = isinstance(subpath[-1], svgelements.Close)
        curves = []
        for segment in subpath:
            try:
                curve = _segment_curve(affine, segment)
            except (sc.KernelError, ValueError):
                logger.debug("invalid segment %s in %s", segment, subpath)
                continue
            if curve is not None:
                curves.append(curve)
        if not curves:
            continue
        if is_closed:
            curves = _closed(curves)
        try:
            wires.append(_wire(curves))
        except sc.KernelError:
            logger.debug("segments of %s do not run on", subpath)
    return wires


# ---- faces ----


def _polygon(wire: Any, samples: int = 16) -> np.ndarray:
    """Points round a wire, (n, 2)"""
    points = []
    for curve in wire.curves:
        low, high = curve.interval
        for t in np.linspace(low, high, samples, endpoint=False):
            points.append(curve.point_at(float(t))[:2])
    return np.array(points)


def _signed_area(polygon: np.ndarray) -> float:
    x, y = polygon[:, 0], polygon[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _inside(point: np.ndarray, polygon: np.ndarray) -> bool:
    """Whether a point is inside a polygon (even-odd rule)"""
    x, y = point
    xs, ys = polygon[:, 0], polygon[:, 1]
    xn, yn = np.roll(xs, -1), np.roll(ys, -1)
    crosses = (ys > y) != (yn > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        at = xs + (y - ys) * (xn - xs) / (yn - ys)
    return bool(np.count_nonzero(crosses & (x < at)) % 2)


class InvalidWiresForFace(ValueError):
    """Wires that do not bound faces"""


def faces_from_wire_soup(wires: Sequence[Any]) -> list[Any]:
    """Faces from unorganized, possibly nested (but not crossing) closed wires

    A wire inside an odd number of others is a hole in the smallest of them.
    Each face's normal is +Z.
    """
    wires = list(wires)
    if not all(wire.is_closed for wire in wires):
        raise InvalidWiresForFace("open wire")
    polygons = [_polygon(wire) for wire in wires]
    areas = [_signed_area(p) for p in polygons]
    # the outer loop of a face runs anticlockwise, seen from +Z
    wires = [w if a > 0 else w.reversed() for w, a in zip(wires, areas)]
    areas = [abs(a) for a in areas]

    included_in: dict[int, set[int]] = {}
    for i, polygon in enumerate(polygons):
        probe = polygon[len(polygon) // 2] if len(polygon) else None
        for j, other in enumerate(polygons):
            if i == j or probe is None or areas[i] >= areas[j]:
                continue
            if _inside(probe, other):
                included_in.setdefault(i, set()).add(j)

    def depth(i: int) -> int:
        return len(included_in.get(i, ()))

    # even depth: an outer loop; odd depth: a hole in its nearest ancestor
    outers_and_inners: dict[int, tuple[Any, list[Any]]] = {
        i: (wires[i], []) for i in range(len(wires)) if depth(i) % 2 == 0
    }
    for i in range(len(wires)):
        if depth(i) % 2:
            parent = max(included_in[i], key=depth)
            outers_and_inners[parent][1].append(wires[i].reversed())

    faces = []
    for outer, inners in outers_and_inners.values():
        try:
            faces.append(sc.make_face(outer, inners))
        except sc.KernelError as error:
            raise InvalidWiresForFace(str(error)) from error
    return faces


# ---- the document ----


def _svg_dimensions(svg: Any) -> tuple[float, float]:
    has_width = "width" in svg.values
    has_height = "height" in svg.values
    box = svg.viewbox
    if has_width and has_height:
        return float(svg.width), float(svg.height)
    if has_width and box:
        return float(svg.width), float(box.height * svg.width / box.width)
    if has_height and box:
        return float(box.width * svg.height / box.height), float(svg.height)
    if box:
        return float(box.width), float(box.height)
    return 0.0, 0.0


def _possibly_problematic_svg_dimensions(parsed_svg: Any) -> bool:
    """svgelements doesn't fully deduce dimensions in some cases where only
    one of `width` and `height` is specified"""
    viewbox = parsed_svg.viewbox
    if viewbox is None:
        return False
    attr_width = parsed_svg.values.get("width")
    attr_height = parsed_svg.values.get("height")
    has_absolute_width = bool(attr_width) and not str(attr_width).endswith("%")
    has_absolute_height = bool(attr_height) and not str(attr_height).endswith("%")
    return (
        has_absolute_width
        and not has_absolute_height
        and float(parsed_svg.width) != float(viewbox.width)
    ) or (
        has_absolute_height
        and not has_absolute_width
        and float(parsed_svg.height) != float(viewbox.height)
    )


def _shape_elements(
    svg_file: str | pathlib.Path | TextIO, ignore_visibility: bool
) -> ItemsFromDocument:
    """The shape elements of a document with their parent groups"""

    def walk(element: Any, parents: tuple = ()) -> Iterator[tuple[Any, tuple]]:
        if isinstance(element, svgelements.Shape):
            yield element, parents
        elif isinstance(element, (svgelements.Group, svgelements.Use)):
            for child in element:
                yield from walk(child, (*parents, element))

    source = (
        str(pathlib.Path(svg_file).expanduser().resolve())
        if isinstance(svg_file, (str, pathlib.Path))
        else svg_file
    )
    parsed_svg = svgelements.SVG.parse(
        source,
        parse_display_none=ignore_visibility,
        ppi=25.4,  # inches to millimetres
    )

    def elements() -> Iterator[tuple[Any, tuple]]:
        for element, parents in walk(parsed_svg):
            if not ignore_visibility:
                try:
                    if element.values["visibility"] in ("hidden", "collapse"):
                        continue
                except (KeyError, AttributeError):
                    pass
            if len(svgelements.Path(element)):
                yield element, parents

    if _possibly_problematic_svg_dimensions(parsed_svg):
        warnings.warn(
            "position of SVG document with only one of `width` or `height` "
            "may be incorrect",
            stacklevel=4,
        )

    width, height = _svg_dimensions(parsed_svg)
    if viewbox := parsed_svg.viewbox:
        x = float(viewbox.x * width / viewbox.width)
        y = float(viewbox.y * height / viewbox.height)
    else:
        x = y = 0.0
    return ItemsFromDocument(elements(), ViewBox(width, height, x, y))


def import_svg_document(
    svg_file: str | pathlib.Path | TextIO,
    *,
    flip_y: bool = True,
    ignore_visibility: bool = False,
    metadata: Callable[[Any, Sequence[Any]], Any] | None = None,
) -> ItemsFromDocument:
    """The shapes of an SVG document as faces and wires

    Each visible shape and path is one or more faces (sheet bodies) if it is
    filled, and one or more wires if it is not; a filled shape that bounds no
    face is given as its wires.

    Args:
        svg_file: the document
        flip_y: mirror the y coordinates to undo SVG's top left origin
        ignore_visibility: read hidden elements as well
        metadata: called with each element and its parents; the items are
            then (shape, metadata) pairs

    Returns:
        the items, with the document's view box (moved as ``flip_y`` moves
        it) as ``viewbox``
    """
    elements = _shape_elements(svg_file, ignore_visibility)
    box = elements.viewbox
    # the document's frame: translated by the view box, then mirrored in X
    document = np.array([[1.0, 0, box.x], [0, 1.0, box.y], [0, 0, 1.0]])
    if flip_y:
        document = np.diag([1.0, -1.0, 1.0]) @ document
        viewbox = ViewBox(box.width, box.height, box.x, -box.y - box.height)
    else:
        viewbox = box

    def items() -> Iterator[Any]:
        for element, parents in elements:
            wires = wires_from_svg_element(element, document)
            filled = element.fill.value is not None
            shapes: list[Any] = wires
            if filled and wires:
                try:
                    shapes = faces_from_wire_soup(wires)
                except InvalidWiresForFace:
                    logger.warning("filled shape could not be converted to face")
            if metadata is None:
                yield from shapes
            else:
                data = metadata(element, parents)
                for shape in shapes:
                    yield shape, data

    return ItemsFromDocument(items(), viewbox)
