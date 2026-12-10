"""
build123d topology

name: _glyphs.py
by:   Gumyr
date: December 10, 2026

desc:
    The shapes of text: each glyph of a font made into kernel values, faces
    for an outline font and open wires for a single stroke font, and placed
    where the text layout puts it.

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

from math import comb
from typing import Any, Sequence

import numpy as np

from build123d.build_enums import TextAlign
from build123d.geometry import Plane
from build123d.text import PIXELS_PER_EM, FontFace, GlyphSegment, layout_text

from . import _kernel as kernel
from . import _sheets
from ._kernel import Group, sc

# samples per curved segment when a contour is classified as a polygon
_SAMPLES = 64


def _bezier_points(poles: np.ndarray, count: int) -> np.ndarray:
    """``count`` points along a Bézier curve, its end excluded"""
    degree = len(poles) - 1
    t = np.linspace(0.0, 1.0, count, endpoint=False)[:, None]
    return sum(
        comb(degree, i) * (1 - t) ** (degree - i) * t**i * poles[i]
        for i in range(degree + 1)
    )


class _Contour:
    """A closed contour of a glyph, in model units, kept with the polygon it
    is classified by"""

    def __init__(self, segments: list[GlyphSegment], scale: float):
        self.segments = [
            (s.kind, np.asarray(s.points, dtype=float) * scale) for s in segments
        ]
        self.polygon = np.concatenate(
            [
                (
                    poles[:1]
                    if kind == "line"
                    else _bezier_points(poles, _SAMPLES)
                )
                for kind, poles in self.segments
            ]
        )
        x, y = self.polygon[:, 0], self.polygon[:, 1]
        self.area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
        self.midpoints = np.array(
            [
                (poles[0] + poles[-1]) / 2
                if kind == "line"
                else _bezier_points(poles, 2)[1]  # at t = 0.5
                for kind, poles in self.segments
            ]
        )

    def reverse(self):
        """Run the contour the other way round"""
        self.segments = [(kind, poles[::-1]) for kind, poles in self.segments[::-1]]
        self.polygon = self.polygon[::-1]
        self.area = -self.area

    def contains(self, points: np.ndarray) -> np.ndarray:
        """Which of ``points`` are inside the contour (even-odd rule)"""
        x0, y0 = self.polygon[:, 0], self.polygon[:, 1]
        x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
        px, py = points[:, 0:1], points[:, 1:2]
        crosses = (y0 > py) != (y1 > py)
        with np.errstate(divide="ignore", invalid="ignore"):
            x_at = x0 + (py - y0) * (x1 - x0) / (y1 - y0)
        return np.count_nonzero(crosses & (px < x_at), axis=1) % 2 == 1

    def inside(self, other: _Contour) -> bool:
        """True when every segment of this contour is inside ``other``"""
        return bool(np.all(other.contains(self.midpoints)))

    def wire(self, reverse: bool = False) -> Any:
        """The contour as a kernel wire, run backwards if ``reverse``"""
        if reverse:
            return _wire([(kind, poles[::-1]) for kind, poles in self.segments[::-1]])
        return _wire(self.segments)


def _curve(kind: str, poles: np.ndarray) -> Any:
    points = [(float(x), float(y), 0.0) for x, y in poles]
    if kind == "line":
        return sc.Curve.line(points[0], points[1])
    return sc.Curve.bezier(points)


def _wire(segments: Sequence[tuple[str, np.ndarray]]) -> Any:
    return kernel.free_wire([_curve(kind, poles) for kind, poles in segments], True)


def glyph_value(face: FontFace, char: str, size: float) -> Any | None:
    """The shape of one character at its origin: a face, or a compound of
    faces when the glyph has several, for an outline font; a compound of
    wires for a single stroke font. None for a glyph with no outline."""
    scale = size / PIXELS_PER_EM
    outline = face.outline(char)
    if not outline:
        return None
    if face.single_stroke:
        return Group(
            _wire([(s.kind, np.asarray(s.points) * scale) for s in segments])
            for segments in outline
        )

    contours = [_Contour(segments, scale) for segments in outline]
    for contour in contours:
        if contour.area < 0:
            contour.reverse()  # every contour counter-clockwise first

    # a contour inside an even number of others is an outline, any other a
    # hole; each outline takes the holes inside it, the deepest outline first
    count = len(contours)
    inside = [
        [j for j in range(count) if j != i and contours[j].inside(contours[i])]
        for i in range(count)
    ]
    depth = [sum(i in inside[j] for j in range(count)) for i in range(count)]
    outlines = sorted(
        (i for i in range(count) if depth[i] % 2 == 0), key=lambda i: -depth[i]
    )
    used: set[int] = set()
    frame = _sheets.plane_frame(Plane.XY)
    faces = []
    for i in outlines:
        used.add(i)
        holes = [j for j in inside[i] if j not in used]
        used.update(holes)
        faces.append(
            _sheets.planar_face(
                contours[i].wire(), [contours[j].wire(True) for j in holes], frame
            )
        )
    if not faces:
        return None
    return faces[0] if len(faces) == 1 else Group(faces)


def text_values(
    face: FontFace,
    txt: str,
    size: float,
    text_align: tuple[TextAlign, TextAlign],
) -> list[Any]:
    """The glyphs of ``txt`` laid out on the XY plane"""
    scale = size / PIXELS_PER_EM
    glyphs: dict[str, Any] = {}
    values = []
    for char, (x, y) in layout_text(face, txt, text_align):
        if char not in glyphs:
            glyphs[char] = glyph_value(face, char, size)
        glyph = glyphs[char]
        if glyph is None:
            continue
        matrix = [
            [1.0, 0.0, 0.0, x * scale],
            [0.0, 1.0, 0.0, y * scale],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
        values.append(kernel.moved(glyph, matrix))
    return values
