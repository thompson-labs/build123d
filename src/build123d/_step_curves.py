"""
Curves in a STEP file

name: _step_curves.py
by:   build123d contributors

desc:
    The kernel's STEP writer writes bodies. Edges and wires - the bend lines
    of a flat pattern, a construction sketch - are written here, as
    OpenCASCADE writes them: each edge or wire of a product is a
    GEOMETRIC_CURVE_SET among the items of the product's
    SHAPE_REPRESENTATION, its curves exact (a line, a circle, an ellipse or
    a B-spline, trimmed where the edge ends).

    The products are written by the kernel, each holding a curve under a
    name of its own (see :func:`placeholder`), then filled in here: their
    representations are given the curve sets, and the names put back.

license:

    Copyright 2026 build123d contributors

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
import math
import re
import uuid
from collections.abc import Sequence
from typing import Any

import numpy as np

from build123d.topology._kernel import gap

# a curve is a circle where the kernel finds one within this
_CIRCLE_TOLERANCE = 1e-9


def placeholder() -> str:
    """A product name no node has, standing for a product with curves
    until its curves are written"""
    return f"b3d-curves-{uuid.uuid4().hex}"


def step_string(text: str) -> str:
    """A string as STEP writes one, quotes included (ISO 10303-21)"""
    out = []
    for char in text:
        if char == "'":
            out.append("''")
        elif char == "\\":
            out.append("\\\\")
        elif 32 <= ord(char) < 127:
            out.append(char)
        else:
            units = char.encode("utf-16-be")
            out.append("\\X2\\" + units.hex().upper() + "\\X0\\")
    return "'" + "".join(out) + "'"


def _real(value: float) -> str:
    """A number as a STEP REAL, which always has a decimal point"""
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"STEP has no number {value}")
    text = repr(value + 0.0).upper()
    mantissa, _, exponent = text.partition("E")
    if "." not in mantissa:
        mantissa += "."
    return mantissa + (f"E{int(exponent)}" if exponent else "")


def _reals(values: Sequence[float]) -> str:
    return "(" + ",".join(_real(v) for v in values) + ")"


def _knot_vector(knots: Sequence[float]) -> tuple[list[int], list[float]]:
    """The distinct knots of a full knot vector and how often each appears"""
    distinct: list[float] = []
    counts: list[int] = []
    for knot in knots:
        if distinct and knot == distinct[-1]:
            counts[-1] += 1
        else:
            distinct.append(float(knot))
            counts.append(1)
    return counts, distinct


class _Entities:
    """The entities appended to a file, numbered on from its last"""

    def __init__(self, first: int):
        self.next = first
        self.lines: list[str] = []

    def add(self, text: str) -> int:
        """Append an entity; its number"""
        number = self.next
        self.next += 1
        self.lines.append(f"#{number}={text};")
        return number

    def point(self, xyz: Sequence[float]) -> int:
        """A CARTESIAN_POINT"""
        return self.add(f"CARTESIAN_POINT('',{_reals(xyz)})")

    def direction(self, xyz: Sequence[float]) -> int:
        """A DIRECTION, of unit length"""
        vector = np.asarray(xyz, dtype=float)
        return self.add(f"DIRECTION('',{_reals(vector / np.linalg.norm(vector))})")

    def frame(self, origin, z_axis, x_axis) -> int:
        """An AXIS2_PLACEMENT_3D"""
        return self.add(
            f"AXIS2_PLACEMENT_3D('',#{self.point(origin)},"
            f"#{self.direction(z_axis)},#{self.direction(x_axis)})"
        )

    def trimmed(self, basis: int, ends, parameters) -> int:
        """``basis`` trimmed between two points, at two parameters"""
        first, last = (self.point(end) for end in ends)
        return self.add(
            f"TRIMMED_CURVE('',#{basis},(#{first},PARAMETER_VALUE({_real(parameters[0])})),"
            f"(#{last},PARAMETER_VALUE({_real(parameters[1])})),.T.,.PARAMETER.)"
        )

    def curve(self, curve: Any) -> int:
        """An exact curve for a kernel curve, trimmed where it ends"""
        circle = self._circle(curve)
        if circle is not None:
            return circle
        record = json.loads(curve.to_record_json())
        if record["curve"]["kind"] not in ("line", "ellipse", "spline", "rational_spline"):
            record = json.loads(curve.to_nurbs().to_record_json())
        geometry, interval = record["curve"], record["interval"]
        ends = (curve.start_point, curve.end_point)
        kind = geometry["kind"]
        if kind == "line":
            start, end = (np.asarray(p, dtype=float) for p in ends)
            length = float(np.linalg.norm(end - start))
            if length == 0.0:
                raise ValueError("a line of no length has no direction to write")
            vector = self.add(f"VECTOR('',#{self.direction(end - start)},1.)")
            line = self.add(f"LINE('',#{self.point(start)},#{vector})")
            return self.trimmed(line, ends, (0.0, length))
        if kind == "ellipse":
            frame = geometry["frame"]
            x_axis = np.asarray(frame["x_axis"], dtype=float)
            z_axis = np.cross(x_axis, np.asarray(frame["y_axis"], dtype=float))
            major, minor = geometry["radii"]
            ellipse = self.add(
                f"ELLIPSE('',#{self.frame(frame['origin'], z_axis, x_axis)},"
                f"{_real(major)},{_real(minor)})"
            )
            return self.trimmed(ellipse, ends, interval)
        if kind in ("spline", "rational_spline"):
            knots = geometry["knots"]
            if kind == "spline":
                points = np.asarray(geometry["points"], dtype=float)
                weights = None
            else:
                homogeneous = np.asarray(geometry["homogeneous"], dtype=float)
                weights = homogeneous[:, 3]
                points = homogeneous[:, :3] / weights[:, None]
            degree = len(knots) - len(points) - 1
            counts, distinct = _knot_vector(knots)
            poles = ",".join(f"#{self.point(p)}" for p in points)
            multiplicities = "(" + ",".join(str(c) for c in counts) + ")"
            if weights is None:
                spline = self.add(
                    f"B_SPLINE_CURVE_WITH_KNOTS('',{degree},({poles}),.UNSPECIFIED.,"
                    f".F.,.F.,{multiplicities},{_reals(distinct)},.UNSPECIFIED.)"
                )
            else:
                spline = self.add(
                    f"(BOUNDED_CURVE()B_SPLINE_CURVE({degree},({poles}),.UNSPECIFIED.,"
                    f".F.,.F.)B_SPLINE_CURVE_WITH_KNOTS({multiplicities},"
                    f"{_reals(distinct)},.UNSPECIFIED.)CURVE()GEOMETRIC_REPRESENTATION_ITEM()"
                    f"RATIONAL_B_SPLINE_CURVE({_reals(weights)})REPRESENTATION_ITEM(''))"
                )
            if (interval[0], interval[1]) == (distinct[0], distinct[-1]):
                return spline
            return self.trimmed(spline, ends, interval)
        raise gap("step-curves", f"STEP export of a {kind} curve")

    def _circle(self, curve: Any) -> int | None:
        """A circle, trimmed to an arc where it is one, for a curve the
        kernel finds to be exactly a circle; None for any other curve"""
        found = curve.curve_type(_CIRCLE_TOLERANCE)
        if found.kind != "circle" or not found.exact or found.radius is None:
            return None
        if found.origin is None or found.axis is None:
            return None
        center = np.asarray(found.origin, dtype=float)
        axis = np.asarray(found.axis, dtype=float)
        start = np.asarray(curve.start_point, dtype=float)
        x_axis = (
            np.asarray(found.x_axis, dtype=float)
            if found.x_axis is not None
            else start - center
        )
        x_axis = x_axis - np.dot(x_axis, axis) * axis / np.dot(axis, axis)
        ends = (curve.start_point, curve.end_point)
        if curve.is_closed():  # whole, from where it starts, as OpenCASCADE writes it
            circle = self.add(
                f"CIRCLE('',#{self.frame(center, axis, start - center)},{_real(found.radius)})"
            )
            return self.trimmed(circle, ends, (0.0, 2 * math.pi))
        middle = np.asarray(curve.position_at(0.5), dtype=float)

        def angles(normal):
            y_axis = np.cross(normal, x_axis)

            def angle(point):
                offset = np.asarray(point, dtype=float) - center
                return math.atan2(np.dot(offset, y_axis), np.dot(offset, x_axis))

            first = angle(ends[0])
            last = first + (angle(ends[1]) - first) % (2 * math.pi)
            between = first + (angle(middle) - first) % (2 * math.pi)
            return first, last, between

        first, last, between = angles(axis)
        if not first < between < last:  # the arc runs the other way round
            axis = -axis
            first, last, between = angles(axis)
        circle = self.add(
            f"CIRCLE('',#{self.frame(center, axis, x_axis)},{_real(found.radius)})"
        )
        return self.trimmed(circle, ends, (first, last))


def add_curves(text: str, curves: dict[str, tuple[str, list[list[Any]]]]) -> str:
    """The text of a STEP file the kernel wrote, with curves added

    Args:
        text: the file, written with a placeholder name for each product
            that holds curves
        curves: for each placeholder, the product's name and its curve
            sets: one list of kernel curves for each edge or wire
    """
    numbers = [int(n) for n in re.findall(r"^#(\d+)=", text, re.M)]
    entities = _Entities(max(numbers) + 1)
    for token, (name, sets) in curves.items():
        found = re.search(
            rf"^(#\d+=SHAPE_REPRESENTATION\('{re.escape(token)}',\()([^)]*)(\),#\d+\);)$",
            text,
            re.M,
        )
        if found is None:
            raise RuntimeError(f"the STEP writer wrote no representation for {name}")
        items = []
        for curve_set in sets:
            members = ",".join(f"#{entities.curve(c)}" for c in curve_set)
            items.append(f"#{entities.add(f'GEOMETRIC_CURVE_SET({chr(39) * 2},({members}))')}")
        listed = ",".join(filter(None, [found.group(2), *items]))
        text = "".join(
            (text[: found.start()], found.group(1), listed, found.group(3), text[found.end() :])
        )
        text = text.replace(f"'{token}'", step_string(name))
    end = text.rindex("ENDSEC;")
    return text[:end] + "\n".join(entities.lines) + "\n" + text[end:]
