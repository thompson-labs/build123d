"""
build123d geometry

name: geometry.py
by:   Gumyr
date: March 2nd, 2023

desc:
    This python module contains geometric objects used by the topology.py
    module to form the build123d direct api.

license:

    Copyright 2023 Gumyr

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

# other pylint warning to temp remove:
#   too-many-arguments, too-many-locals, too-many-public-methods,
#   too-many-statements, too-many-instance-attributes, too-many-branches
import colorsys
import functools
import itertools
import json
import logging
import operator
import warnings
from collections.abc import Iterable, Iterator, Sequence
from math import (
    acos,
    asin,
    atan2,
    copysign,
    cos,
    degrees,
    log10,
    pi,
    prod,
    radians,
    sin,
    sqrt,
)
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Protocol,
    Type,
    TypeAlias,
    TypeVar,
    cast,
    overload,
)

import numpy as np
import webcolors  # type: ignore
from typing_extensions import deprecated

from build123d._named_colors import NAMED_COLORS
from build123d.build_enums import Align, Align2D, Align3D, Extrinsic, Intrinsic

if TYPE_CHECKING:  # pragma: no cover
    from .topology import Edge, Face, Shape, Vertex

    _ShapeT = TypeVar("_ShapeT", bound=Shape)

# Create a build123d logger to distinguish these logs from application logs.
# If the user doesn't configure logging, all build123d logs will be discarded.
logging.getLogger("build123d").addHandler(logging.NullHandler())
logger = logging.getLogger("build123d")

TOLERANCE = 1e-6
TOL_DIGITS = abs(int(log10(TOLERANCE)))
TOL = 1e-2
DEG2RAD = pi / 180.0
RAD2DEG = 180 / pi
GEOM_KEY_DIGITS = TOL_DIGITS - 1


def _rounded_key(
    values: Iterable[float], digits: int = GEOM_KEY_DIGITS
) -> tuple[float, ...]:
    """Return a rounded tuple key for geometry equality and hashing."""
    return tuple(round(value, digits) for value in values)


def _canonical_quaternion_key(
    quaternion: tuple[float, float, float, float], digits: int = GEOM_KEY_DIGITS
) -> tuple[float, ...]:
    """Return a rounded (x, y, z, w) quaternion key with a canonical sign."""
    components = list(quaternion)
    for value in components:
        if abs(value) > TOLERANCE:
            if value < 0:
                components = [-component for component in components]
            break
    return _rounded_key(components, digits)


# ---------------------------------------------------------------------------
# Plain-number linear algebra
#
# Points and directions are 3-tuples of floats, 3x3 matrices are tuples of
# three row tuples. The arithmetic follows the conventions build123d has always
# had (those of OpenCASCADE's gp package): directions are normalised by
# dividing each coordinate by the length, rotations about an axis use the
# Rodrigues form, Euler angles use the same sequences and branch rules, and a
# placement is kept as a rotation, a uniform scale factor and a translation.
# ---------------------------------------------------------------------------

_Triple: TypeAlias = tuple[float, float, float]
_Mat3: TypeAlias = tuple[_Triple, _Triple, _Triple]

# The smallest length a direction may have (the smallest normal double)
_RESOLUTION = 2.2250738585072014e-308
_IDENTITY3: _Mat3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
_ORIGIN: _Triple = (0.0, 0.0, 0.0)


def _unit(x: float, y: float, z: float, what: str = "vector") -> _Triple:
    """Return (x, y, z) scaled to length 1; raise ValueError for a null vector"""
    length = sqrt(x * x + y * y + z * z)
    if length <= _RESOLUTION:
        raise ValueError(f"{what} has zero length")
    return (x / length, y / length, z / length)


def _as_float(value: Any, what: str = "value") -> float:
    """value as a float; raise TypeError for anything that isn't a number"""
    if not isinstance(value, (str, bytes)):
        try:
            return float(value)
        except (TypeError, ValueError):
            pass
    raise TypeError(f"{what} must be a number, not {type(value).__name__}")


def _vector_arg(value: Any, what: str = "vec") -> Vector:
    """value if it is a Vector; raise TypeError otherwise"""
    if isinstance(value, Vector):
        return value
    raise TypeError(f"{what} must be a Vector, not {type(value).__name__}")


def _axis_arg(value: Any, what: str = "axis") -> Axis:
    """value if it is an Axis; raise TypeError otherwise"""
    if isinstance(value, Axis):
        return value
    raise TypeError(f"{what} must be an Axis, not {type(value).__name__}")


def _cross(a: Sequence[float], b: Sequence[float]) -> _Triple:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _unit_cross(a: Sequence[float], b: Sequence[float], what: str) -> _Triple:
    """Normalised a × b"""
    return _unit(*_cross(a, b), what=what)


def _unit_cross_cross(n: Sequence[float], v: Sequence[float], what: str) -> _Triple:
    """Normalised n × (v × n): v made perpendicular to the unit vector n"""
    x, y, z = n
    a1, a2, a3 = v
    b1, b2, b3 = n
    return _unit(
        y * (a1 * b2 - a2 * b1) - z * (a3 * b1 - a1 * b3),
        z * (a2 * b3 - a3 * b2) - x * (a1 * b2 - a2 * b1),
        x * (a3 * b1 - a1 * b3) - y * (a2 * b3 - a3 * b2),
        what=what,
    )


def _unit_angle(a: Sequence[float], b: Sequence[float]) -> float:
    """Angle in radians, in [0, pi], between two unit vectors

    acos is used where it is well conditioned and asin of the cross product's
    length elsewhere, so angles near 0 and 180 degrees are accurate.
    """
    cosine = _dot(a, b)
    if -0.70710678118655 < cosine < 0.70710678118655:
        return acos(cosine)
    cross = _cross(a, b)
    sine = sqrt(_dot(cross, cross))
    return pi - asin(sine) if cosine < 0.0 else asin(sine)


def _mat_vec(m: _Mat3, v: Sequence[float]) -> _Triple:
    """m @ v"""
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def _mat_mul(a: _Mat3, b: _Mat3) -> _Mat3:
    """a @ b"""
    return cast(
        _Mat3,
        tuple(
            tuple(
                a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c]
                for c in range(3)
            )
            for r in range(3)
        ),
    )


def _transpose(m: _Mat3) -> _Mat3:
    return cast(_Mat3, tuple(zip(*m)))


def _axis_rotation(direction: Sequence[float], angle: float) -> _Mat3:
    """Rotation matrix for a turn of angle radians about direction

    R = I + sin(angle) K + (1 - cos(angle)) K², K being the cross product
    matrix of the unit direction.
    """
    a, b, c = _unit(*direction, what="rotation axis")
    s = sin(angle)
    k = 1.0 - cos(angle)
    return (
        (1.0 + (-c * c - b * b) * k, -c * s + a * b * k, b * s + a * c * k),
        (c * s + a * b * k, 1.0 + (-a * a - c * c) * k, -a * s + b * c * k),
        (-b * s + a * c * k, a * s + b * c * k, 1.0 + (-a * a - b * b) * k),
    )


# Euler sequences: (first axis, odd permutation, proper Euler angles, extrinsic).
# An intrinsic sequence is computed as the extrinsic one with the axis order and
# the first and last angles swapped.
_EULER_SEQUENCES: dict[Intrinsic | Extrinsic, tuple[int, bool, bool, bool]] = {
    Extrinsic.XYZ: (1, False, False, True),
    Extrinsic.XZY: (1, True, False, True),
    Extrinsic.YZX: (2, False, False, True),
    Extrinsic.YXZ: (2, True, False, True),
    Extrinsic.ZXY: (3, False, False, True),
    Extrinsic.ZYX: (3, True, False, True),
    Intrinsic.XYZ: (3, True, False, False),
    Intrinsic.XZY: (2, False, False, False),
    Intrinsic.YZX: (1, True, False, False),
    Intrinsic.YXZ: (3, False, False, False),
    Intrinsic.ZXY: (2, True, False, False),
    Intrinsic.ZYX: (1, False, False, False),
    Extrinsic.XYX: (1, False, True, True),
    Extrinsic.XZX: (1, True, True, True),
    Extrinsic.YZY: (2, False, True, True),
    Extrinsic.YXY: (2, True, True, True),
    Extrinsic.ZXZ: (3, False, True, True),
    Extrinsic.ZYZ: (3, True, True, True),
    Intrinsic.XYX: (1, False, True, False),
    Intrinsic.XZX: (1, True, True, False),
    Intrinsic.YZY: (2, False, True, False),
    Intrinsic.YXY: (2, True, True, False),
    Intrinsic.ZXZ: (3, False, True, False),
    Intrinsic.ZYZ: (3, True, True, False),
}


def _euler_axes(order: Intrinsic | Extrinsic) -> tuple[int, int, int, bool, bool, bool]:
    first, odd, two_axes, extrinsic = _EULER_SEQUENCES[order]
    second = 1 + (first + (1 if odd else 0)) % 3
    third = 1 + (first + (0 if odd else 1)) % 3
    return first, second, third, odd, two_axes, extrinsic


def _quaternion_from_euler(
    order: Intrinsic | Extrinsic, alpha: float, beta: float, gamma: float
) -> tuple[float, float, float, float]:
    """(x, y, z, w) quaternion of three Euler angles in radians"""
    i, j, k, odd, two_axes, extrinsic = _euler_axes(order)
    a, b, c = (alpha, beta, gamma) if extrinsic else (gamma, beta, alpha)
    if odd:
        b = -b
    ci, cj, ch = cos(0.5 * a), cos(0.5 * b), cos(0.5 * c)
    si, sj, sh = sin(0.5 * a), sin(0.5 * b), sin(0.5 * c)
    cc, cs, sc, ss = ci * ch, ci * sh, si * ch, si * sh
    values = [0.0, 0.0, 0.0, 0.0]  # w, x, y, z
    if two_axes:
        values[i] = cj * (cs + sc)
        values[j] = sj * (cc + ss)
        values[k] = sj * (cs - sc)
        values[0] = cj * (cc - ss)
    else:
        values[i] = cj * sc - sj * cs
        values[j] = cj * ss + sj * cc
        values[k] = cj * cs - sj * sc
        values[0] = cj * cc + sj * ss
    if odd:
        values[j] = -values[j]
    return (values[1], values[2], values[3], values[0])


def _quaternion_matrix(quaternion: tuple[float, float, float, float]) -> _Mat3:
    """Rotation matrix of a (x, y, z, w) quaternion"""
    x, y, z, w = quaternion
    s = 2.0 / (x * x + y * y + z * z + w * w)
    x2, y2, z2 = x * s, y * s, z * s
    xx, xy, xz = x * x2, x * y2, x * z2
    yy, yz, zz = y * y2, y * z2, z * z2
    wx, wy, wz = w * x2, w * y2, w * z2
    return (
        (1.0 - (yy + zz), xy - wz, xz + wy),
        (xy + wz, 1.0 - (xx + zz), yz - wx),
        (xz - wy, yz + wx, 1.0 - (xx + yy)),
    )


def _matrix_quaternion(m: _Mat3) -> tuple[float, float, float, float]:
    """(x, y, z, w) quaternion of a rotation matrix"""
    trace = m[0][0] + m[1][1] + m[2][2]
    if trace > 0.0:
        x, y, z, w = (
            m[2][1] - m[1][2],
            m[0][2] - m[2][0],
            m[1][0] - m[0][1],
            trace + 1.0,
        )
        factor = 0.5 / sqrt(w)
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        x, y, z, w = (
            1.0 + m[0][0] - m[1][1] - m[2][2],
            m[0][1] + m[1][0],
            m[0][2] + m[2][0],
            m[2][1] - m[1][2],
        )
        factor = 0.5 / sqrt(x)
    elif m[1][1] > m[2][2]:
        x, y, z, w = (
            m[0][1] + m[1][0],
            1.0 + m[1][1] - m[0][0] - m[2][2],
            m[1][2] + m[2][1],
            m[0][2] - m[2][0],
        )
        factor = 0.5 / sqrt(y)
    else:
        x, y, z, w = (
            m[0][2] + m[2][0],
            m[1][2] + m[2][1],
            1.0 + m[2][2] - m[0][0] - m[1][1],
            m[1][0] - m[0][1],
        )
        factor = 0.5 / sqrt(z)
    return (x * factor, y * factor, z * factor, w * factor)


def _euler_from_matrix(
    m: _Mat3, order: Intrinsic | Extrinsic
) -> tuple[float, float, float]:
    """Euler angles in radians of a rotation matrix"""
    i, j, k, odd, two_axes, extrinsic = _euler_axes(order)

    def at(row: int, col: int) -> float:
        return m[row - 1][col - 1]

    if two_axes:
        sy = sqrt(at(i, j) * at(i, j) + at(i, k) * at(i, k))
        if sy > 16 * _EPSILON:
            alpha = atan2(at(i, j), at(i, k))
            gamma = atan2(at(j, i), -at(k, i))
        else:
            alpha = atan2(-at(j, k), at(j, j))
            gamma = 0.0
        beta = atan2(sy, at(i, i))
    else:
        cy = sqrt(at(i, i) * at(i, i) + at(j, i) * at(j, i))
        if cy > 16 * _EPSILON:
            alpha = atan2(at(k, j), at(k, k))
            gamma = atan2(at(j, i), at(i, i))
        else:
            alpha = atan2(-at(j, k), at(j, j))
            gamma = 0.0
        beta = atan2(-at(k, i), cy)
    if odd:
        alpha, beta, gamma = -alpha, -beta, -gamma
    if not extrinsic:
        alpha, gamma = gamma, alpha
    return alpha, beta, gamma


_EPSILON = 2.220446049250313e-16


def _default_x_dir(z_dir: Sequence[float]) -> _Triple:
    """A unit vector perpendicular to the unit vector z_dir

    One coordinate of the result is zero: the one matching the smallest
    coordinate of z_dir.
    """
    a, b, c = z_dir
    a_abs, b_abs, c_abs = abs(a), abs(b), abs(c)
    if b_abs <= a_abs and b_abs <= c_abs:
        x_dir = (-c, 0.0, a) if a_abs > c_abs else (c, 0.0, -a)
    elif a_abs <= b_abs and a_abs <= c_abs:
        x_dir = (0.0, -c, b) if b_abs > c_abs else (0.0, c, -b)
    else:
        x_dir = (-b, a, 0.0) if a_abs > b_abs else (b, -a, 0.0)
    return _unit(*x_dir)


def _frame(
    z_dir: Sequence[float], x_dir: Sequence[float]
) -> tuple[_Triple, _Triple, _Triple]:
    """Right-handed unit frame (x, y, z) with z along z_dir

    x_dir is made perpendicular to z_dir; it must not be parallel to it.
    """
    z = _unit(*z_dir, what="z_dir")
    x = _unit(*x_dir, what="x_dir")
    x = _unit_cross_cross(z, x, "x_dir parallel to z_dir")
    y = _unit_cross(z, x, "y_dir")
    return x, y, z


class _Trsf:
    """A similarity transformation: x ↦ scale · (rotation @ x) + translation

    ``rotation`` is a proper rotation matrix and ``scale`` a non-zero factor
    (negative for a point reflection). Values are immutable; every operation
    returns a new one.
    """

    __slots__ = ("rotation", "scale", "translation")

    def __init__(
        self,
        rotation: _Mat3 = _IDENTITY3,
        translation: _Triple = _ORIGIN,
        scale: float = 1.0,
    ):
        self.rotation = rotation
        self.translation = translation
        self.scale = scale

    def __reduce__(self):
        return (_Trsf, (self.rotation, self.translation, self.scale))

    @classmethod
    def from_axis_rotation(
        cls, origin: Sequence[float], direction: Sequence[float], angle: float
    ) -> _Trsf:
        """Rotation by angle radians about the line through origin along direction"""
        rotation = _axis_rotation(direction, angle)
        turned = _mat_vec(rotation, (-origin[0], -origin[1], -origin[2]))
        return cls(
            rotation,
            (turned[0] + origin[0], turned[1] + origin[1], turned[2] + origin[2]),
        )

    @classmethod
    def from_affine(cls, matrix: Sequence[Sequence[float]]) -> _Trsf:
        """Split a 3x4 or 4x4 similarity matrix into rotation, scale and translation"""
        linear = [[float(matrix[r][c]) for c in range(3)] for r in range(3)]
        det = (
            linear[0][0] * (linear[1][1] * linear[2][2] - linear[1][2] * linear[2][1])
            - linear[0][1] * (linear[1][0] * linear[2][2] - linear[1][2] * linear[2][0])
            + linear[0][2] * (linear[1][0] * linear[2][1] - linear[1][1] * linear[2][0])
        )
        if abs(det) <= _RESOLUTION:
            raise ValueError("A placement can't be made from a singular matrix")
        scale = copysign(abs(det) ** (1.0 / 3.0), det)
        if abs(scale - 1.0) <= 4 * _EPSILON:
            scale = 1.0
        rotation = cast(
            _Mat3, tuple(tuple(value / scale for value in row) for row in linear)
        )
        translation = cast(_Triple, tuple(float(matrix[r][3]) for r in range(3)))
        return cls(rotation, translation, scale)

    def __mul__(self, other: _Trsf) -> _Trsf:
        """The transformation applying other first and then self"""
        moved = _mat_vec(self.rotation, other.translation)
        if self.scale != 1.0:
            moved = (
                moved[0] * self.scale,
                moved[1] * self.scale,
                moved[2] * self.scale,
            )
        t = self.translation
        return _Trsf(
            _mat_mul(self.rotation, other.rotation),
            (t[0] + moved[0], t[1] + moved[1], t[2] + moved[2]),
            self.scale * other.scale,
        )

    def inverted(self) -> _Trsf:
        """The inverse transformation"""
        rotation = _transpose(self.rotation)
        factor = 1.0 / self.scale
        t = _mat_vec(rotation, self.translation)
        return _Trsf(rotation, (t[0] * -factor, t[1] * -factor, t[2] * -factor), factor)

    def powered(self, exponent: int) -> _Trsf:
        """This transformation applied exponent times"""
        result = _Trsf()
        base = self if exponent >= 0 else self.inverted()
        remaining = abs(exponent)
        while remaining:
            if remaining & 1:
                result = result * base
            remaining >>= 1
            if remaining:
                base = base * base
        return result

    def point(self, p: Sequence[float]) -> _Triple:
        """Transform a point"""
        x, y, z = _mat_vec(self.rotation, p)
        if self.scale != 1.0:
            x, y, z = x * self.scale, y * self.scale, z * self.scale
        t = self.translation
        return (x + t[0], y + t[1], z + t[2])

    def direction(self, d: Sequence[float]) -> _Triple:
        """Transform a direction (unit length in and out)"""
        x, y, z = _unit(*_mat_vec(self.rotation, d))
        return (-x, -y, -z) if self.scale < 0.0 else (x, y, z)

    def affine(self) -> np.ndarray:
        """The 4x4 homogeneous matrix"""
        result = np.identity(4)
        result[:3, :3] = np.array(self.rotation) * self.scale
        result[:3, 3] = self.translation
        return result


def _frame_trsf(
    to_rows: tuple[_Triple, _Triple, _Triple],
    to_origin: Sequence[float],
    from_cols: tuple[_Triple, _Triple, _Triple],
    from_origin: Sequence[float],
) -> _Trsf:
    """The transformation taking coordinates in one frame to another

    from_cols are the (x, y, z) unit vectors of the source frame and
    to_rows those of the target frame, both in global coordinates.
    """
    rows = cast(_Mat3, tuple(to_rows))
    to_loc = _mat_vec(rows, to_origin)
    from_loc = _mat_vec(rows, from_origin)
    return _Trsf(
        _mat_mul(rows, _transpose(cast(_Mat3, tuple(from_cols)))),
        (
            -to_loc[0] + from_loc[0],
            -to_loc[1] + from_loc[1],
            -to_loc[2] + from_loc[2],
        ),
    )


def _single(value: float) -> float:
    """value rounded to single precision"""
    return float(np.float32(value))


def _srgb_to_linear(value: float) -> float:
    """sRGB component to linear RGB"""
    return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4


def _linear_to_srgb(value: float) -> float:
    """Linear RGB component to sRGB"""
    return value * 12.92 if value <= 0.0031308 else 1.055 * value ** (1 / 2.4) - 0.055


@functools.cache
def _named_colors_by_name() -> dict[str, tuple[float, float, float]]:
    """Linear RGB of the X11 based named colors by every accepted upper case name"""
    lookup = {}
    for name, aliases, _, linear_rgb in NAMED_COLORS:
        rgb = cast(_Triple, tuple(_single(value) for value in linear_rgb))
        for key in (name, *aliases):
            lookup.setdefault(key, rgb)
    return lookup


@functools.cache
def _named_colors_srgb() -> tuple[tuple[str, ...], np.ndarray]:
    """Names of the named colors and their sRGB values (single precision)"""
    names = tuple(name for name, _, _, _ in NAMED_COLORS)
    srgb = np.array([srgb for _, _, srgb, _ in NAMED_COLORS], dtype=np.float32)
    return names, srgb


def _nearest_named_color(srgb: Sequence[float]) -> str:
    """Name of the X11 based named color nearest to an sRGB color

    Distances are compared in single precision; of equally near colors the
    first in the table wins.
    """
    names, table = _named_colors_srgb()
    delta = table - np.array(srgb, dtype=np.float32)
    distance = delta[:, 0] * delta[:, 0] + delta[:, 1] * delta[:, 1]
    distance = distance + delta[:, 2] * delta[:, 2]
    return names[int(np.argmin(distance))]


class TopologyHooks:
    """Shape queries that the geometry classes hand to the topology layer

    The geometry classes are plain Python and hold no kernel objects, but a
    few of their constructors and methods take a shape. Those calls are
    forwarded to an instance of this class:

    =============================  ======================================
    Hook                           Used by
    =============================  ======================================
    :meth:`bounding_box`           ``BoundBox(shape)``,
                                   ``BoundBox.from_topo_ds``
    :meth:`oriented_bounding_box`  ``OrientedBoundBox(shape)``
    :meth:`edge_start`             ``Axis(edge)``
    :meth:`planar_face_frame`      ``Plane(face)``
    :meth:`face_normal`            ``Plane.get_topods_face_normal``
    :meth:`transformed_shape`      ``Plane.to_local_coords(shape)``,
                                   ``Plane.from_local_coords(shape)``
    =============================  ======================================

    The topology layer subclasses it and installs its implementation with
    :func:`set_topology_hooks`; until then each method raises
    ``NotImplementedError``. The geometry classes check their arguments
    before calling a hook: a hook is only given a non-empty shape of the
    expected type.

    Points and directions are returned as (x, y, z) sequences of floats.
    """

    def bounding_box(
        self, shape: Any, optimal: bool
    ) -> tuple[VectorLike, VectorLike, float] | None:
        """Axis aligned bounds of a shape

        Args:
            shape: a Shape (from ``BoundBox(shape)``) or the kernel object of
                one (from ``BoundBox.from_topo_ds``)
            optimal: compute tight bounds rather than fast, looser ones

        Returns:
            (min corner, max corner, gap) or None for an empty shape. The
            box reported is the corners enlarged by gap on every side.
        """
        raise NotImplementedError("needs the topology layer")

    def oriented_bounding_box(
        self, shape: Any
    ) -> (
        tuple[VectorLike, VectorLike, VectorLike, VectorLike, tuple[float, ...]] | None
    ):
        """Smallest box around a shape in a frame of the box's own choosing

        Args:
            shape: a non-empty Shape

        Returns:
            (center, x direction, y direction, z direction, half sizes along
            those directions), the directions being a right-handed unit
            frame, or None if the shape has no extent
        """
        raise NotImplementedError("needs the topology layer")

    def edge_start(self, edge: Any) -> tuple[VectorLike, VectorLike]:
        """Start point and tangent of the curve under an edge

        Args:
            edge: a non-empty Edge

        Returns:
            (point, tangent) of the edge's curve, placed where the edge is,
            at the curve's first parameter (whatever the edge's orientation)
        """
        raise NotImplementedError("needs the topology layer")

    def planar_face_frame(self, face: Any) -> tuple[VectorLike, VectorLike, VectorLike]:
        """Frame of a planar Face

        Args:
            face: a planar Face

        Returns:
            (center of mass, x direction, normal). The x direction is that of
            the underlying surface: its own x direction for a plane, its first
            derivative in u at parameters (0.5, 0.5) for a bounded (e.g.
            B-spline) surface. The normal is as :meth:`face_normal` gives it.
        """
        raise NotImplementedError("needs the topology layer")

    def face_normal(self, face: Any) -> VectorLike:
        """Normal of a face, taking its orientation into account, at the point
        of its surface nearest the global origin

        Args:
            face: the kernel object of a Face (``Face.wrapped``)
        """
        raise NotImplementedError("needs the topology layer")

    def transformed_shape(self, shape: Any, matrix: Matrix) -> Any:
        """A copy of shape, of the same type, transformed by a matrix

        Args:
            shape: a non-empty Shape
            matrix: a rigid motion (rotation and translation)

        Raises:
            ValueError: Unknown object type
        """
        raise NotImplementedError("needs the topology layer")


_topology_hooks = TopologyHooks()


def set_topology_hooks(hooks: TopologyHooks) -> None:
    """Install the topology layer's implementation of :class:`TopologyHooks`"""
    global _topology_hooks  # pylint: disable=global-statement
    if not isinstance(hooks, TopologyHooks):
        raise TypeError(f"Expected TopologyHooks, got {type(hooks).__name__}")
    _topology_hooks = hooks


def _is_shape(obj: Any) -> bool:
    """Is obj a topological Shape (the only objects with a ``wrapped`` kernel value)"""
    return hasattr(obj, "wrapped")


def _is_face(obj: Any) -> bool:
    """Is obj a topological Face"""
    if not _is_shape(obj):
        return False
    from build123d.topology import Face  # pylint: disable=import-outside-toplevel

    return isinstance(obj, Face)


def _is_edge(obj: Any) -> bool:
    """Is obj a topological Edge"""
    if not _is_shape(obj):
        return False
    from build123d.topology import Edge  # pylint: disable=import-outside-toplevel

    return isinstance(obj, Edge)


def _is_vertex(obj: Any) -> bool:
    """Is obj a topological Vertex"""
    if not _is_shape(obj):
        return False
    from build123d.topology import Vertex  # pylint: disable=import-outside-toplevel

    return isinstance(obj, Vertex)


# Directions closer than this to perpendicular to a plane's normal (as a dot
# product) are taken as parallel to the plane when intersecting
_ANGULAR_RESOLUTION = 1e-12
# Planes whose normals' cross product is shorter than this are taken as parallel
_PLANE_PARALLEL_TOLERANCE = 1e-8
# Below this angle (radians) the point found on two planes' line is refined
_SMALL_PLANE_ANGLE = 2e-6


def _plane_plane_line(first: Plane, second: Plane) -> tuple[_Triple, _Triple] | None:
    """(point, unit direction) of the line where two planes meet, None if parallel"""
    n1, n2 = first._axes[2], second._axes[2]
    o1, o2 = first._origin, second._origin
    d1 = -_dot(n1, o1)
    d2 = -_dot(n2, o2)
    along = _cross(n1, n2)
    if sqrt(_dot(along, along)) <= _PLANE_PARALLEL_TOLERANCE:
        return None
    dist1 = n2[0] * o1[0] + n2[1] * o1[1] + n2[2] * o1[2] + d2
    dist2 = n1[0] * o2[0] + n1[1] * o2[1] + n1[2] * o2[2] + d1
    cosine = _dot(n1, n2)
    denominator = 1.0 - cosine * cosine
    if abs(denominator) <= 1e-16:
        denominator = 1e-16
    param1 = dist1 / denominator
    param2 = -dist2 / denominator
    toward1 = _cross(n1, along)
    toward2 = _cross(n2, along)
    point = tuple(
        ((o1[i] + param1 * toward1[i]) + (o2[i] + param2 * toward2[i])) * 0.5
        for i in range(3)
    )
    direction = _unit(*along)
    if sqrt(_dot(along, along)) < _SMALL_PLANE_ANGLE:
        # At small angles the point above can be far off both planes: when it
        # is, drop it onto the first plane, then slide it within that plane,
        # across the line, onto the second
        off1 = n1[0] * point[0] + n1[1] * point[1] + n1[2] * point[2] + d1
        off2 = n2[0] * point[0] + n2[1] * point[1] + n2[2] * point[2] + d2
        if abs(off1) > 1e-12 or abs(off2) > 1e-12:
            normal1 = _unit(*n1)
            point = _line_plane_point(point, normal1, n1, d1)
            across = _unit_cross(direction, normal1, "direction")
            if abs(_dot(n2, across)) < _PLANE_PARALLEL_TOLERANCE:
                return None
            point = _line_plane_point(point, across, n2, d2)
    return cast(_Triple, point), direction


def _line_plane_point(
    origin: Sequence[float], direction: Sequence[float], normal: _Triple, d: float
) -> _Triple:
    """Where the line meets the plane normal·p + d = 0 (the line must cross it)"""
    distance = normal[0] * origin[0] + normal[1] * origin[1] + normal[2] * origin[2] + d
    param = -distance / _dot(normal, direction)
    return (
        origin[0] + param * direction[0],
        origin[1] + param * direction[1],
        origin[2] + param * direction[2],
    )


def _parse_intersect_args(*args, **kwargs):
    axis, plane, vector, location, shape = (None,) * 5

    if args:
        if isinstance(args[0], Axis):
            axis = args[0]
        elif isinstance(args[0], Plane):
            plane = args[0]
        elif isinstance(args[0], Location):
            location = args[0]
        elif isinstance(args[0], (Vector, tuple)):
            vector = Vector(args[0])
        elif hasattr(args[0], "wrapped"):
            shape = args[0]
        else:
            raise ValueError(f"Unexpected argument type {type(args[0])}")

    unknown_args = ", ".join(
        set(kwargs.keys()).difference(["axis", "plane", "location", "vector", "shape"])
    )
    if unknown_args:
        raise ValueError(f"Unexpected argument(s) {unknown_args}")

    axis = kwargs.get("axis", axis)
    plane = kwargs.get("plane", plane)
    vector = kwargs.get("vector", vector)
    location = kwargs.get("location", location)
    shape = kwargs.get("shape", shape)

    return axis, plane, vector, location, shape


class Vector:
    """Create a 3-dimensional vector

    Args:
        x (float): x component
        y (float): y component
        z (float): z component
        vec (Vector | Sequence(float) | Vertex): vector representations

    Note that if no z value is provided it's assumed to be zero. If no values are provided
    the returned Vector has the value of 0, 0, 0.

    """

    build123d_type: ClassVar[str] = "Vector"

    # Note: Vector can't be made into a Sequence as NumPy attempts to be "helpful" by
    # auto-converting array-like objects (objects with __len__() and indexing) into NumPy
    # arrays during certain arithmetic operations.

    _x: float
    _y: float
    _z: float
    _dim = 0

    @overload
    def __init__(self, X: float, Y: float, Z: float):  # pragma: no cover
        ...

    @overload
    def __init__(self, X: float, Y: float):  # pragma: no cover
        ...

    @overload
    def __init__(self, v: Vector):  # pragma: no cover
        ...

    @overload
    def __init__(self, v: Sequence[float]):  # pragma: no cover
        ...

    @overload
    def __init__(self, v: Vertex):  # pragma: no cover
        ...

    @overload
    def __init__(self):  # pragma: no cover
        ...

    def __init__(self, *args, **kwargs):
        self.vector_index = 0
        x, y, z = 0.0, 0.0, 0.0
        values: tuple[float, float, float] | None = None

        unknown_args = ", ".join(set(kwargs.keys()).difference(["v", "X", "Y", "Z"]))
        if unknown_args:
            raise ValueError(f"Unexpected argument(s) {unknown_args}")

        if args and all(isinstance(args[i], (int, float)) for i in range(len(args))):
            coordinates = list(args)
            coordinates += [0.0] * max(0, (3 - len(args)))
            x, y, z = coordinates[0:3]
        elif len(args) == 1 or "v" in kwargs:
            first_arg = args[0] if args else None
            first_arg = kwargs.get("v", first_arg)  # override with kwarg
            if isinstance(first_arg, Vector):
                values = (first_arg._x, first_arg._y, first_arg._z)
            elif isinstance(first_arg, (tuple, Iterable)):
                # a Vertex iterates over its coordinates too
                try:
                    coordinates = [float(value) for value in first_arg]
                except (TypeError, ValueError) as exc:
                    raise TypeError("Expected floats") from exc
                if len(coordinates) < 3:
                    coordinates += [0.0] * (3 - len(coordinates))
                values = (coordinates[0], coordinates[1], coordinates[2])
            else:
                raise TypeError("Expected floats, Vector, Vertex or iterable")
        x = kwargs.get("X", x)
        y = kwargs.get("Y", y)
        z = kwargs.get("Z", z)
        if values is None:
            values = (_as_float(x, "X"), _as_float(y, "Y"), _as_float(z, "Z"))
        self._x, self._y, self._z = values

    @classmethod
    def _of(cls, x: float, y: float, z: float) -> Vector:
        """Fast constructor from three floats"""
        vector = cls.__new__(cls)
        vector.vector_index = 0
        vector._x, vector._y, vector._z = x, y, z
        return vector

    def _xyz(self) -> tuple[float, float, float]:
        return (self._x, self._y, self._z)

    def __iter__(self):
        return iter((self._x, self._y, self._z))

    @property
    def X(self) -> float:
        """Get x value"""
        return self._x

    @X.setter
    def X(self, value: float) -> None:
        """Set x value"""
        self._x = float(value)

    @property
    def Y(self) -> float:
        """Get y value"""
        return self._y

    @Y.setter
    def Y(self, value: float) -> None:
        """Set y value"""
        self._y = float(value)

    @property
    def Z(self) -> float:
        """Get z value"""
        return self._z

    @Z.setter
    def Z(self, value: float) -> None:
        """Set z value"""
        self._z = float(value)

    @property
    def length(self) -> float:
        """Vector length"""
        return sqrt(self._x * self._x + self._y * self._y + self._z * self._z)

    def cross(self, vec: Vector) -> Vector:
        """Mathematical cross function"""
        return Vector._of(*_cross(self._xyz(), _vector_arg(vec)._xyz()))

    def dot(self, vec: Vector) -> float:
        """Mathematical dot function"""
        vec = _vector_arg(vec)
        return self._x * vec._x + self._y * vec._y + self._z * vec._z

    def sub(self, vec: VectorLike) -> Vector:
        """Mathematical subtraction function"""
        if isinstance(vec, Vector):
            other = vec
        elif isinstance(vec, tuple):
            other = Vector(vec)
        else:
            raise ValueError("Only Vectors or tuples can be subtracted from Vectors")
        return Vector._of(self._x - other._x, self._y - other._y, self._z - other._z)

    def __sub__(self, vec: VectorLike) -> Vector:
        """Mathematical subtraction operator -"""
        return self.sub(vec)

    def add(self, vec: VectorLike) -> Vector:
        """Mathematical addition function"""
        if isinstance(vec, Vector):
            other = vec
        elif isinstance(vec, tuple):
            other = Vector(vec)
        else:
            raise ValueError("Only Vectors or tuples can be added to Vectors")
        return Vector._of(self._x + other._x, self._y + other._y, self._z + other._z)

    def __add__(self, vec: VectorLike) -> Vector:
        """Mathematical addition operator +"""
        return self.add(vec)

    def __radd__(self, vec: Vector) -> Vector:
        """Mathematical reverse addition operator +"""
        vec = Vector(0, 0, 0) if vec == 0 else vec  # sum starts with 0
        return self.add(vec)

    def multiply(self, scale: float) -> Vector:
        """Mathematical multiply function"""
        scale = _as_float(scale, "scale")
        return Vector._of(self._x * scale, self._y * scale, self._z * scale)

    def __mul__(self, scale: float) -> Vector:
        """Mathematical multiply operator *"""
        return self.multiply(scale)

    def __truediv__(self, denom: float) -> Vector:
        """Mathematical division operator /"""
        return self.multiply(1.0 / denom)

    def __rmul__(self, scale: float) -> Vector:
        """Mathematical multiply operator *"""
        return self.multiply(scale)

    def normalized(self) -> Vector:
        """Scale to length of 1

        Raises:
            ValueError: the vector has zero length
        """
        return Vector._of(*_unit(*self._xyz()))

    def reverse(self) -> Vector:
        """Return a vector with the same magnitude but pointing in the opposite direction"""
        return self * -1.0

    def center(self) -> Vector:
        """center

        Returns:
          The center of myself is myself.
          Provided so that vectors, vertices, and other shapes all support a
          common interface, when center() is requested for all objects on the
          stack.

        """
        return self

    def _angle_to(self, vec: Vector) -> float:
        """Unsigned angle in radians; both vectors must be non-null"""
        return _unit_angle(_unit(*self._xyz()), _unit(*_vector_arg(vec)._xyz()))

    def get_angle(self, vec: Vector) -> float:
        """Unsigned angle between vectors"""
        return self._angle_to(vec) * RAD2DEG

    def get_signed_angle(self, vec: Vector, normal: Vector | None = None) -> float:
        """Signed Angle Between Vectors

        Return the signed angle in degrees between two vectors with the given normal
        based on this math: angle = atan2((Va × Vb) ⋅ Vn, Va ⋅ Vb)

        Args:
            vec (Vector): Second Vector
            normal (Vector, optional): normal direction. Defaults to None.

        Returns:
            float: Angle between vectors
        """
        reference = (
            (0.0, 0.0, -1.0) if normal is None else _vector_arg(normal, "normal")._xyz()
        )
        first, second = _unit(*self._xyz()), _unit(*_vector_arg(vec)._xyz())
        reference = _unit(*reference)
        angle = _unit_angle(first, second)
        if _dot(_cross(first, second), reference) < 0.0:
            angle = -angle
        return angle * RAD2DEG

    def is_normal(self, other: VectorLike, angular_tolerance: float = 1e-5) -> bool:
        """are vectors normal

        Returns True if this and another vector are normal to each other. That is, if
        the angle between the two vectors is equal to 90° within the angular_tolerance.

        Args:
            other (VectorLike): vector to compare to
            angular_tolerance (float, optional): max angular deviation in degrees.
                Defaults to 1e-5.

        Raises:
            ValueError: vectors must be non null

        Returns:
            bool: vectors are normal
        """
        other = Vector(other)
        if self.length == 0 or other.length == 0:
            raise ValueError("vectors must be non null")
        return abs(pi / 2.0 - self._angle_to(other)) <= radians(angular_tolerance)

    def is_opposite(self, other: VectorLike, angular_tolerance: float = 1e-5) -> bool:
        """are vectors opposite

        Returns True if this and another vector are parallel with opposite directions.
        That is, if the angle between the two vectors is equal to 180° within the
        angular_tolerance.

        Args:
            other (VectorLike): vector to compare to
            angular_tolerance (float, optional): max angular deviation in degrees.
                Defaults to 1e-5.

        Raises:
            ValueError: vectors must be non null

        Returns:
            bool: vectors are opposite
        """
        other = Vector(other)
        if self.length == 0 or other.length == 0:
            raise ValueError("vectors must be non null")
        return pi - self._angle_to(other) <= radians(angular_tolerance)

    def is_parallel(self, other: VectorLike, angular_tolerance: float = 1e-5) -> bool:
        """are vectors parallel

        Returns True if this and another vector are parallel with same orientation or
        opposite orientation. That is, if the angle between the two vectors is equal
        to 0° or 180° within the angular_tolerance.

        Args:
            other (VectorLike): vector to compare to
            angular_tolerance (float, optional): max angular deviation in degrees.
                Defaults to 1e-5.

        Raises:
            ValueError: vectors must be non null

        Returns:
            bool: vectors are parallel
        """
        other = Vector(other)
        if self.length == 0 or other.length == 0:
            raise ValueError("vectors must be non null")
        angle = self._angle_to(other)
        tolerance = radians(angular_tolerance)
        return angle <= tolerance or pi - angle <= tolerance

    def project_to_line(self, line: Vector) -> Vector:
        """Returns a new vector equal to the projection of this Vector onto the line
        represented by Vector <line>

        Args:
            line (Vector): project to this line

        Returns:
            Vector: Returns the projected vector.

        """
        line_length = line.length

        return line * (self.dot(line) / (line_length * line_length))

    def distance_to_plane(self, plane: Plane) -> float:
        """Minimum unsigned distance between vector and plane"""
        return plane._distance(self._xyz())

    def signed_distance_from_plane(self, plane: Plane) -> float:
        """Signed distance from plane to point vector."""
        return (self - plane.origin).dot(plane.z_dir)

    def project_to_plane(self, plane: Plane) -> Vector:
        """Vector is projected onto the plane provided as input.

        Args:
            plane (Plane): plane to project onto

        Returns:
            Vector: the projected vector
        """
        base = plane.origin
        normal = plane.z_dir

        return self - normal * (((self - base).dot(normal)) / normal.length**2)

    def __neg__(self) -> Vector:
        """Flip direction of vector operator -"""
        return self * -1

    def __abs__(self) -> float:
        """Vector length operator abs()"""
        return self.length

    def __and__(self, other: Axis | Location | Plane | VectorLike | Shape):
        """intersect vector with other &"""
        return self.intersect(other)

    def __format__(self, spec) -> str:
        """Format Vector"""

        def trim_float(x: float, precision: int) -> float:
            return round(x, precision) if abs(x) > TOLERANCE else 0.0

        last_char = spec[-1] if spec else None
        if last_char in ("f", "g"):
            if "." in spec:
                precision = int(spec[:-1].split(".")[-1])
            else:
                precision = 6 if last_char == "f" else 12

            x = trim_float(self.X, precision)
            y = trim_float(self.Y, precision)
            z = trim_float(self.Z, precision)

            return f"({x:{spec}}, {y:{spec}}, {z:{spec}})"

        return str(tuple(self))

    def __repr__(self) -> str:
        """Represent Vector"""
        return f"{type(self).__name__}{self:.13g}"

    def __str__(self) -> str:
        """Display Vector"""
        x, y, z = format(self, ".6g")[1:-1].split(", ")
        return f"{type(self).__name__}: (X={x}, Y={y}, Z={z})"

    def __eq__(self, other: object) -> bool:
        """Vectors equal operator =="""
        if not isinstance(other, Vector):
            return NotImplemented
        return self._key() == other._key()

    def __hash__(self) -> int:
        """Hash of Vector"""
        return hash(self._key())

    def _key(self) -> tuple[float, ...]:
        """Canonical key used for equality and hashing."""
        return _rounded_key((self._x, self._y, self._z))

    def __round__(self, ndigits: int | None = None):
        return Vector(
            round(self.X, ndigits), round(self.Y, ndigits), round(self.Z, ndigits)
        )

    def __copy__(self) -> Vector:
        """Return copy of self"""
        return Vector(self.X, self.Y, self.Z)

    def __deepcopy__(self, _memo) -> Vector:
        """Return deepcopy of self"""
        return Vector(self.X, self.Y, self.Z)

    def transform(self, affine_transform: Matrix, is_direction: bool = False) -> Vector:
        """Multiply this vector by a transformation matrix

        Returns ``affine_transform @ self``: the vector rotated, scaled, sheared
        and translated as the matrix prescribes. Any affine matrix is accepted,
        not only rotations, translations and uniform scales.

        Args:
            affine_transform (Matrix): affine transformation matrix
            is_direction (bool, optional): treat self as a direction: turned by
                the matrix but not translated, and returned with unit length.
                Defaults to False (a point, which is translated).

        Returns:
            Vector: transformed vector
        """
        rows = affine_transform._rows
        linear = cast(_Mat3, tuple(row[:3] for row in rows))
        x, y, z = _mat_vec(linear, self._xyz())
        if is_direction:
            # a direction has no position: the translation is left out
            return Vector._of(x, y, z).normalized()
        return Vector._of(x + rows[0][3], y + rows[1][3], z + rows[2][3])

    def rotate(self, axis: Axis, angle: float) -> Vector:
        """Rotate about axis

        Rotate about the direction of the given Axis by an angle in degrees. A
        vector has no position, so where the axis is doesn't matter.

        Args:
            axis (Axis): Axis of rotation
            angle (float): angle in degrees

        Returns:
            Vector: rotated vector
        """
        rotation = _axis_rotation(_axis_arg(axis)._direction, radians(angle))
        return Vector._of(*_mat_vec(rotation, self._xyz()))

    @overload
    def intersect(self, vector: VectorLike) -> Vector | None:
        """Find intersection of vector and vector"""

    @overload
    def intersect(self, location: Location) -> Vector | None:
        """Find intersection of vector and location"""

    @overload
    def intersect(self, axis: Axis) -> Vector | None:
        """Find intersection of vector and axis"""

    @overload
    def intersect(self, plane: Plane) -> Vector | None:
        """Find intersection of vector and plane"""

    @overload
    def intersect(self, shape: Shape) -> Shape | None:
        """Find intersection of vector and shape"""

    def intersect(self, *args, **kwargs):
        """Find intersection of vector and geometric object or shape"""
        axis, plane, vector, location, shape = _parse_intersect_args(*args, **kwargs)

        if axis is not None:
            return axis.intersect(self)

        if plane is not None:
            return plane.intersect(self)

        if vector is not None and self == vector:
            return vector

        if location is not None:
            return location.intersect(self)

        if shape is not None:
            return shape.intersect(self)

        return None


VectorLike: TypeAlias = (
    Vector | tuple[float, float] | tuple[float, float, float] | Sequence[float]
)
"""
VectorLike: Represents a position in space.

- `Vector`: A vector object from `build123d`.
- `tuple[float, float]`: A 2D coordinate (x, y).
- `tuple[float, float, float]`: A 3D coordinate (x, y, z).
- `Sequence[float]`: A general sequence of floats (e.g., for higher dimensions).
"""


class AxisMeta(type):
    """Axis meta class to enable class properties"""

    @property
    def X(cls) -> Axis:
        """X Axis"""
        return cls((0, 0, 0), (1, 0, 0))

    @property
    def Y(cls) -> Axis:
        """Y Axis"""
        return cls((0, 0, 0), (0, 1, 0))

    @property
    def Z(cls) -> Axis:
        """Z Axis"""
        return cls((0, 0, 0), (0, 0, 1))


class Axis(metaclass=AxisMeta):
    """Axis

    Axis defined by point and direction or by two points

    Args:
        origin (VectorLike): start point
        direction (VectorLike): direction
        end_point (VectorLike): point used with origin to define direction
        edge (Edge): origin & direction defined by start of edge
        location (Location): location to convert to axis

    Attributes:
        position (Vector): the global position of the axis origin
        direction (Vector): the normalized direction vector
    """

    build123d_type: ClassVar[str] = "Axis"

    _dim = 1
    _position: _Triple
    _direction: _Triple

    @overload
    def __init__(self, location: Location) -> None:
        """Axis from location"""

    @overload
    def __init__(self, origin: VectorLike, direction: VectorLike) -> None:
        """Axis: point and direction"""

    @overload
    def __init__(self, origin: VectorLike, *, end_point: VectorLike) -> None:
        """Axis: point and end point"""

    @overload
    def __init__(self, edge: Edge) -> None:
        """Axis: start of Edge"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:

        origin = kwargs.pop("origin", None)
        direction = kwargs.pop("direction", None)
        end_point = kwargs.pop("end_point", None)
        edge = kwargs.pop("edge", None)
        location = kwargs.pop("location", None)

        # Handle unexpected kwargs
        if kwargs:
            raise ValueError(f"Unexpected argument(s): {', '.join(kwargs.keys())}")

        # Handle positional arguments
        if len(args) == 1:
            arg = args[0]
            if isinstance(arg, Location):
                location = arg
            elif _is_edge(arg):
                edge = arg
            elif isinstance(arg, (Vector, tuple)):
                origin = arg
            else:
                raise ValueError(f"Unrecognized single argument: {arg}")
        elif len(args) == 2:
            origin, direction = args

        # Convert end point to direction
        if end_point is not None:
            if direction is not None:
                raise ValueError("Axis end_point cannot be used with direction")
            direction = Vector(end_point) - Vector(origin)

        # Handle edge-based construction
        if edge is not None:
            if not _is_edge(edge) or edge.wrapped is None:
                raise ValueError(f"Invalid edge argument: {edge}")
            origin, direction = _topology_hooks.edge_start(edge)

        # Convert location to axis
        if location is not None:
            located = Axis.Z.located(location)
            self._position, self._direction = located._position, located._direction
            return

        try:
            position = Vector(origin)._xyz()
            direction_vector = Vector(direction).normalized()
            unit_direction = _unit(*direction_vector._xyz())
        except Exception as exc:
            raise ValueError("Invalid Axis parameters") from exc

        self._position = position
        self._direction = unit_direction

    @classmethod
    def _of(cls, position: _Triple, direction: _Triple) -> Axis:
        """Axis from a point and a unit direction, without checks"""
        axis = cls.__new__(cls)
        axis._position, axis._direction = position, direction
        return axis

    @property
    def position(self) -> Vector:
        """The position or origin of the Axis"""
        return Vector._of(*self._position)

    @position.setter
    def position(self, position: VectorLike):
        """Set the position or origin of the Axis"""
        self._position = Vector(position)._xyz()

    @property
    def direction(self) -> Vector:
        """The normalized direction of the Axis"""
        return Vector._of(*self._direction)

    @direction.setter
    def direction(self, direction: VectorLike):
        """Set the direction of the Axis"""
        self._direction = _unit(*Vector(direction)._xyz(), what="direction")

    @property
    def location(self) -> Location:
        """Return self as Location"""
        return Location(Plane(origin=self.position, z_dir=self.direction))

    def __copy__(self) -> Axis:
        """Return copy of self"""
        return Axis(self.position, self.direction)

    def __deepcopy__(self, _memo) -> Axis:
        """Return deepcopy of self"""
        return Axis(self.position, self.direction)

    def __hash__(self) -> int:
        """Hash of Axis"""
        return hash(self._key())

    def __format__(self, spec) -> str:
        """Format Axis"""
        last_char = spec[-1] if spec else None
        if last_char in ("f", "g"):
            return f"({self.position:{spec}}, {self.direction:{spec}})"

        return f"({tuple(self.position)}, {tuple(self.direction)})"

    def __repr__(self) -> str:
        """Represent Axis"""
        return f"{type(self).__name__}{self:.{TOL_DIGITS}g}"

    def __str__(self) -> str:
        """Display Axis"""
        return (
            f"{type(self).__name__}: "
            f"(position={self.position:.{TOL_DIGITS}g}, direction={self.direction:.{TOL_DIGITS}g})"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Axis):
            return NotImplemented
        return self._key() == other._key()

    def _key(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Canonical key used for equality and hashing."""
        return (_rounded_key(self._position), _rounded_key(self._direction))

    def located(self, new_location: Location):
        """relocates self to a new location possibly changing position and direction"""
        trsf = new_location._trsf
        return Axis._of(trsf.point(self._position), trsf.direction(self._direction))

    def is_coaxial(
        self,
        other: Axis,
        angular_tolerance: float = 1e-5,
        linear_tolerance: float = 1e-5,
    ) -> bool:
        """are axes coaxial

        True if the angle between self and other is lower or equal to angular_tolerance and
        the distance between self and other is lower or equal to linear_tolerance.

        Args:
            other (Axis): axis to compare to
            angular_tolerance (float, optional): max angular deviation. Defaults to 1e-5.
            linear_tolerance (float, optional): max linear deviation. Defaults to 1e-5.

        Returns:
            bool: axes are coaxial
        """
        p1, p2 = self._position, _axis_arg(other, "other")._position
        offset1 = _cross(
            (p1[0] - p2[0], p1[1] - p2[1], p1[2] - p2[2]), other._direction
        )
        offset2 = _cross((p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]), self._direction)
        same_direction = _unit_angle(self._direction, other._direction) <= (
            angular_tolerance * (pi / 180)
        )
        return (
            same_direction
            and sqrt(_dot(offset1, offset1)) <= linear_tolerance
            and sqrt(_dot(offset2, offset2)) <= linear_tolerance
        )

    def is_normal(self, other: Axis, angular_tolerance: float = 1e-5) -> bool:
        """are axes normal

        Returns True if the direction of this and another axis are normal to each other. That is,
        if the angle between the two axes is equal to 90° within the angular_tolerance.

        Args:
            other (Axis): axis to compare to
            angular_tolerance (float, optional): max angular deviation. Defaults to 1e-5.

        Returns:
            bool: axes are normal
        """
        angle = _unit_angle(self._direction, _axis_arg(other, "other")._direction)
        return abs(pi / 2.0 - angle) <= angular_tolerance * (pi / 180)

    def is_opposite(self, other: Axis, angular_tolerance: float = 1e-5) -> bool:
        """are axes opposite

        Returns True if the direction of this and another axis are parallel with
        opposite orientation. That is, if the angle between the two axes is equal
        to 180° within the angular_tolerance.

        Args:
            other (Axis): axis to compare to
            angular_tolerance (float, optional): max angular deviation. Defaults to 1e-5.

        Returns:
            bool: axes are opposite
        """
        angle = _unit_angle(self._direction, _axis_arg(other, "other")._direction)
        return pi - angle <= angular_tolerance * (pi / 180)

    def is_parallel(self, other: Axis, angular_tolerance: float = 1e-5) -> bool:
        """are axes parallel

        Returns True if the direction of this and another axis are parallel with same
        orientation or opposite orientation. That is, if the angle between the two axes is
        equal to 0° or 180° within the angular_tolerance.

        Args:
            other (Axis): axis to compare to
            angular_tolerance (float, optional): max angular deviation. Defaults to 1e-5.

        Returns:
            bool: axes are parallel
        """
        angle = _unit_angle(self._direction, _axis_arg(other, "other")._direction)
        tolerance = angular_tolerance * (pi / 180)
        return angle <= tolerance or pi - angle <= tolerance

    def is_skew(self, other: Axis, tolerance: float = 1e-5) -> bool:
        """are axes skew

        Returns True if this axis and another axis are skew, meaning they are neither
        parallel nor coplanar. Two axes are skew if they do not lie in the same plane
        and never intersect.

        Mathematically, this means:

        - The axes are **not parallel** (the cross product of their direction vectors
          is nonzero).

        - The axes are **not coplanar** (the vector between their positions is not
          aligned with the plane spanned by their directions).

        If either condition is false (i.e., the axes are parallel or coplanar), they are
        not skew.

        Args:
            other (Axis): axis to compare to
            tolerance (float, optional): max deviation. Defaults to 1e-5.

        Returns:
            bool: axes are skew
        """
        if self.is_parallel(other, tolerance):
            # If parallel, check if they are coincident
            parallel_offset = (self.position - other.position).cross(self.direction)
            # True if distinct, False if coincident
            return parallel_offset.length > tolerance

        # Compute the determinant
        coplanarity = (self.position - other.position).dot(
            self.direction.cross(other.direction)
        )

        # If determinant is near zero, they are coplanar; otherwise, they are skew
        return abs(coplanarity) > tolerance

    def angle_between(self, other: Axis) -> float:
        """calculate angle between axes

        Computes the angular value, in degrees, between the direction of self and other
        between 0° and 360°.

        Args:
            other (Axis): axis to compare to

        Returns:
            float: angle between axes
        """
        return (
            _unit_angle(self._direction, _axis_arg(other, "other")._direction) * RAD2DEG
        )

    def reverse(self) -> Axis:
        """Return a copy of self with the direction reversed"""
        x, y, z = self._direction
        return type(self)._of(self._position, (-x, -y, -z))

    def __neg__(self) -> Axis:
        """Flip direction operator -"""
        return self.reverse()

    def __and__(
        self, other: Axis | Location | Plane | VectorLike | Shape
    ) -> Vector | Location | Axis | None:
        """intersect vector with other &"""
        return self.intersect(other)

    def _intersect_axis(self, axis: Axis) -> Vector | Axis | None:
        """Find intersection of this axis and another axis."""
        if self.is_coaxial(axis):
            return self
        if self.is_skew(axis):
            return None

        p1 = np.array([*self.position])
        d1 = np.array([*self.direction])
        p2 = np.array([*axis.position])
        d2 = np.array([*axis.direction])

        system_of_equations = np.array([d1, -d2, np.cross(d1, d2)]).T
        origin_diff = p2 - p1
        t1, _, _ = np.linalg.lstsq(system_of_equations, origin_diff, rcond=None)[0]

        intersection_point = p1 + t1 * d1
        return Vector(*intersection_point)

    def _intersect_vector(self, vector: VectorLike) -> Vector | None:
        """Find intersection of this axis and a point."""
        vector = Vector(vector)
        vec_to_point = vector - self.position
        projected_length = vec_to_point.dot(self.direction)
        projected_vec = self.direction * projected_length + self.position
        return vector if vector == projected_vec else None

    def _intersect_location(self, location: Location) -> Vector | Location | None:
        """Find intersection of this axis and a location."""
        location_dir = Plane(location).z_dir
        if self.intersect(location.position) is None:
            return None
        if location_dir == self.direction:
            return location
        return location.position

    @overload
    def intersect(self, vector: VectorLike) -> Vector | None:
        """Find intersection of axis and vector"""

    @overload
    def intersect(self, location: Location) -> Vector | Location | None:
        """Find intersection of axis and location"""

    @overload
    def intersect(self, axis: Axis) -> Vector | Axis | None:
        """Find intersection of axis and axis"""

    @overload
    def intersect(self, plane: Plane) -> Vector | Axis | None:
        """Find intersection of axis and plane"""

    @overload
    def intersect(self, shape: Shape) -> Shape | None:
        """Find intersection of axis and shape"""

    def intersect(self, *args, **kwargs):
        """Find intersection of axis and geometric object or shape"""
        axis, plane, vector, location, shape = _parse_intersect_args(*args, **kwargs)

        if axis is not None:
            return self._intersect_axis(axis)

        if plane is not None:
            return plane.intersect(self)

        if vector is not None:
            return self._intersect_vector(vector)

        if location is not None:
            return self._intersect_location(location)

        if shape is not None:
            return shape.intersect(self)

        return None


class BoundBox:
    """An axis-aligned bounding box for a shape.

    In addition to its extents, a :class:`BoundBox` provides spatial
    predicates. :meth:`covers` and :meth:`covered_by` test inclusive
    enclosure; :meth:`contains` and :meth:`within` require enclosure with
    relevant-dimensional interior; and :meth:`contains_properly` additionally
    excludes boundary contact. :meth:`intersects` and :meth:`disjoint`
    test whether the distance between boxes is within the given tolerance.
    :meth:`touches` identifies contact without shared interior, while
    :meth:`overlaps` identifies shared interior where neither box contains
    the other.

    Predicate comparisons account for degenerate bounding boxes. An axis that
    is degenerate and coincident in both boxes is excluded from interior
    comparisons, so coplanar bounding rectangles compare in two dimensions and
    collinear bounding lines compare in one. Degenerate axes at different
    coordinates remain distinct: for example, rectangles on parallel planes
    do not have a shared interior. This behavior concerns bounding-box extents
    only; it does not infer the topological dimension of the underlying shape.

    A box keeps the extents it was built from and a gap: the margin by which
    those extents are enlarged on every side. ``min`` and ``max`` include the
    gap. ``BoundBox()`` is the empty box.
    """

    @overload
    def __init__(self) -> None:
        """The empty bounding box"""

    @overload
    def __init__(
        self,
        shape: Shape,
        tolerance: float | None = None,
        optimal: bool = True,
    ) -> None:
        """Construct a bounding box from a Shape"""

    def __init__(self, *args, **kwargs):
        shape = kwargs.pop("shape", None)
        tolerance = kwargs.pop("tolerance", None)
        optimal = kwargs.pop("optimal", True)

        # If any unexpected kwargs remain
        if kwargs:
            raise TypeError(f"Unexpected keyword arguments: {', '.join(kwargs)}")

        # Fill from positional args if not given via kwargs
        if args:
            first_arg = args[0]
            if _is_shape(first_arg):
                shape = first_arg
                if len(args) > 1:
                    if isinstance(args[1], float):
                        tolerance = args[1]
                    elif args[1]:
                        raise TypeError(
                            f"Second parameter must be a float or None not {args[1]}"
                        )
                if len(args) > 2:
                    if not isinstance(args[2], bool):
                        raise TypeError(f"Third parameter must be a bool not {args[2]}")
                    optimal = args[2]
            else:
                raise TypeError(
                    f"Invalid positional arguments: {', '.join(map(str, args))}"
                )

        del tolerance  # accepted for compatibility; it never enlarged the box
        extents = None
        if shape is not None:
            if not _is_shape(shape):
                raise TypeError(f"Invalid argument for shape: {shape}")
            if shape.wrapped is not None:
                extents = _topology_hooks.bounding_box(shape, optimal)
        self._set_extents(extents)

    def _set_extents(
        self, extents: tuple[VectorLike, VectorLike, float] | None
    ) -> None:
        """Set the box from (min corner, max corner, gap), or None for empty"""
        if extents is None:
            self._lo = self._hi = _ORIGIN
            self._gap = 0.0
            self._void = True
            x_min, y_min, z_min, x_max, y_max, z_max = (0.0,) * 6
        else:
            low, high, gap = extents
            self._lo = cast(_Triple, tuple(float(v) for v in low))
            self._hi = cast(_Triple, tuple(float(v) for v in high))
            self._gap = abs(float(gap))
            self._void = False
            x_min, y_min, z_min = (v - self._gap for v in self._lo)
            x_max, y_max, z_max = (v + self._gap for v in self._hi)
        self.min = Vector(x_min, y_min, z_min)  #: location of minimum corner
        self.max = Vector(x_max, y_max, z_max)  #: location of maximum corner
        self.size = Vector(x_max - x_min, y_max - y_min, z_max - z_min)  #: overall size

    @classmethod
    def _from_extents(
        cls, extents: tuple[VectorLike, VectorLike, float] | None
    ) -> BoundBox:
        """Box from (min corner, max corner, gap), or the empty box for None"""
        box = cls.__new__(cls)
        box._set_extents(extents)
        return box

    def _extents(self) -> tuple[_Triple, _Triple, float] | None:
        return None if self._void else (self._lo, self._hi, self._gap)

    @property
    def measure(self) -> float:
        """Return the overall Lebesgue measure of the bounding box.

        - For 1D objects: length
        - For 2D objects: area
        - For 3D objects: volume
        """
        return prod([x for x in self.size if x > TOLERANCE])

    @property
    def is_empty(self) -> bool:
        """True for the bounding box of nothing

        An empty box has zero size at the origin, adds nothing to another box,
        and contains, covers, touches and intersects nothing.
        """
        return self._void

    @property
    def diagonal(self) -> float:
        """body diagonal length (i.e. object maximum size)"""
        if self._void:
            return 0.0
        gap = self._gap
        dx, dy, dz = (high - low + gap + gap for low, high in zip(self._lo, self._hi))
        return (dx * dx + dy * dy + dz * dz) ** 0.5

    def __repr__(self):
        """Display bounding box parameters"""
        return (
            f"bbox: {self.min.X} <= x <= {self.max.X}, {self.min.Y} <= y <= {self.max.Y}, "
            f"{self.min.Z} <= z <= {self.max.Z}"
        )

    def center(self) -> Vector:
        """Return center of the bounding box"""
        return (self.min + self.max) / 2

    def add(
        self,
        obj: tuple[float, float, float] | Vector | BoundBox,
        tol: float | None = None,
    ) -> BoundBox:
        """Returns a modified (expanded) bounding box

        obj can be one of several things:
            1. a 3-tuple corresponding to x,y, and z amounts to add
            2. a vector, containing the x,y,z values to add
            3. another bounding box, where a new box will be created that
               encloses both.

        tol is the gap given to the result when this box is empty; otherwise
        the result keeps this box's gap (or the larger gap of the two boxes).

        This bounding box is not changed.

        Args:
          obj: tuple[float, float, float] | Vector | BoundBox]:
          tol: float:  (Default value = None)

        Returns:

        """

        tol = TOL if tol is None else _as_float(tol, "tol")  # tol = TOL (by default)

        extents = self._extents()
        gap = abs(tol) if extents is None else extents[2]

        def merged(low, high, gap, other_low, other_high, other_gap):
            return (
                tuple(map(min, low, other_low)),
                tuple(map(max, high, other_high)),
                max(gap, other_gap),
            )

        if isinstance(obj, (tuple, Vector)):
            point = cast(_Triple, tuple(float(v) for v in obj))
            if len(point) != 3:
                raise TypeError(f"Expected a point (x, y, z), got {obj}")
            if extents is None:
                extents = (point, point, gap)
            else:
                extents = merged(*extents, point, point, 0.0)
        elif isinstance(obj, BoundBox) and not obj._void:
            other = cast(tuple, obj._extents())
            extents = other if extents is None else merged(*extents, *other)

        return BoundBox._from_extents(extents)

    @staticmethod
    @deprecated(
        "Use BoundBox.contains() to identify the bounding box that encloses the other."
    )
    def find_outside_box_2d(bb1: BoundBox, bb2: BoundBox) -> BoundBox | None:
        """Compares bounding boxes

        Compares bounding boxes. Returns none if neither is inside the other.
        Returns the outer one if either is outside the other.

        .. deprecated::
            Use :meth:`contains` to identify the enclosing bounding box.

        Args:
          bb1: BoundBox:
          bb2: BoundBox:

        Returns:

        """

        if (
            bb1.min.X < bb2.min.X
            and bb1.max.X > bb2.max.X
            and bb1.min.Y < bb2.min.Y
            and bb1.max.Y > bb2.max.Y
        ):
            result = bb1
        elif (
            bb2.min.X < bb1.min.X
            and bb2.max.X > bb1.max.X
            and bb2.min.Y < bb1.min.Y
            and bb2.max.Y > bb1.max.Y
        ):
            result = bb2
        else:
            result = None
        return result

    @classmethod
    def from_topo_ds(
        cls,
        shape: Any,
        tolerance: float | None = None,
        optimal: bool = True,
    ) -> BoundBox:
        """Constructs a bounding box from the kernel object of a shape

        Args:
            shape: the shape's kernel object (Shape.wrapped):
            tolerance: float:  (Default value = None)
            optimal: bool:  This algorithm builds precise bounding box (Default value = True)

        Returns:

        """
        del tolerance  # accepted for compatibility; it never enlarged the box
        if shape is None:
            raise TypeError("Expected the kernel object of a shape, not None")
        return cls._from_extents(_topology_hooks.bounding_box(shape, optimal))

    def _interior_axes(
        self, other: BoundBox, tolerance: float
    ) -> tuple[tuple[float, float, float, float], ...] | None:
        """Return axes relevant to an interior comparison.

        An axis that is degenerate and coincident in both boxes does not
        contribute to their interior. For example, coplanar XY rectangles are
        compared in X and Y only. A degenerate axis at different coordinates
        means the boxes cannot have an interior intersection.
        """
        axes = []
        for self_min, self_max, other_min, other_max in zip(
            self.min, self.max, other.min, other.max
        ):
            self_degenerate = self_max - self_min <= tolerance
            other_degenerate = other_max - other_min <= tolerance
            if self_degenerate and other_degenerate:
                self_center = (self_min + self_max) / 2
                other_center = (other_min + other_max) / 2
                if abs(self_center - other_center) > tolerance:
                    return None
            else:
                axes.append((self_min, self_max, other_min, other_max))
        return tuple(axes)

    def _has_interior_overlap(self, other: BoundBox, tolerance: float) -> bool:
        """Check whether two bounding boxes share relevant-dimensional interior."""
        if self._void or other._void:
            return False
        axes = self._interior_axes(other, tolerance)
        return axes is not None and all(
            max(self_min, other_min) < min(self_max, other_max) - tolerance
            for self_min, self_max, other_min, other_max in axes
        )

    def covers(self, other: BoundBox, tolerance: float = TOLERANCE) -> bool:
        """Return whether this bounding box includes every point of *other*.

        Boundary contact is included, so this predicate also applies to
        degenerate bounding boxes such as those of vertices, edges, and faces.
        """
        if self._void or other._void:
            return False
        return all(
            self_min <= other_min + tolerance and other_max <= self_max + tolerance
            for self_min, self_max, other_min, other_max in zip(
                self.min, self.max, other.min, other.max
            )
        )

    def covered_by(self, other: BoundBox, tolerance: float = TOLERANCE) -> bool:
        """Return whether every point of this bounding box is in *other*."""
        return other.covers(self, tolerance)

    def contains(self, other: BoundBox, tolerance: float = TOLERANCE) -> bool:
        """Return whether this bounding box contains *other*.

        Boundary contact is permitted, but *other* must have an interior point
        in this bounding box. Use :meth:`covers` for degenerate bounding boxes.
        """
        return self.covers(other, tolerance) and self._has_interior_overlap(
            other, tolerance
        )

    def contains_properly(self, other: BoundBox, tolerance: float = TOLERANCE) -> bool:
        """Return whether *other* is contained without touching this box's boundary."""
        if self._void or other._void:
            return False
        axes = self._interior_axes(other, tolerance)
        if not axes:
            return False
        return all(
            self_min + tolerance < other_min and other_max < self_max - tolerance
            for self_min, self_max, other_min, other_max in axes
        )

    def within(self, other: BoundBox, tolerance: float = TOLERANCE) -> bool:
        """Return whether this bounding box is contained in *other*."""
        return other.contains(self, tolerance)

    def intersects(self, other: BoundBox, tolerance: float = TOLERANCE) -> bool:
        """Return whether the distance between bounding boxes is within *tolerance*."""
        if self._void or other._void:
            return False
        squared = 0.0
        for self_min, self_max, other_min, other_max in zip(
            self.min, self.max, other.min, other.max
        ):
            if self_max < other_min:
                squared += (other_min - self_max) ** 2
            elif other_max < self_min:
                squared += (self_min - other_max) ** 2
        return sqrt(squared) <= tolerance

    def disjoint(self, other: BoundBox, tolerance: float = TOLERANCE) -> bool:
        """Return whether these bounding boxes do not intersect."""
        return not self.intersects(other, tolerance)

    def touches(self, other: BoundBox, tolerance: float = TOLERANCE) -> bool:
        """Return whether these bounding boxes meet without sharing positive volume."""
        return self.intersects(other, tolerance) and not self._has_interior_overlap(
            other, tolerance
        )

    def overlaps(self, other: BoundBox, tolerance: float = TOLERANCE) -> bool:
        """Return whether these boxes overlap without either one containing the other."""
        return (
            self._has_interior_overlap(other, tolerance)
            and not self.contains(other, tolerance)
            and not other.contains(self, tolerance)
        )

    @deprecated("Use BoundBox.within() instead.")
    def is_inside(self, other: BoundBox, tolerance: float = TOLERANCE) -> bool:
        """Return whether this bounding box is inside *other*.

        .. deprecated::
            Use :meth:`within` instead.
        """
        return self.within(other, tolerance)

    def to_align_offset(self, align: Align2D | Align3D) -> Vector:
        """Amount to move object to achieve the desired alignment"""
        return to_align_offset(self.min, self.max, align)


class Color:
    """
    An sRGB color with an alpha value.

    The red, green and blue values are kept as single precision linear RGB, as
    OpenCASCADE does, so colors compare, print and export exactly as in earlier
    releases. Iterating gives sRGB values rounded to 7 digits.
    """

    @overload
    def __init__(self, color_like: ColorLike):
        """Color from ColorLike

        Args:
            color_like (ColorLike):
                name, ex: "red" or "#ff0000",
                name + alpha, ex: ("red", 0.5) or "#ff000080",
                rgb, ex: (1., 0., 0.),
                rgb + alpha, ex: (1., 0., 0., 0.5),
                hex, ex: 0xff0000,
                hex + alpha, ex: (0xff0000, 0x80),
                Color
        """

    @overload
    def __init__(self, name: str, alpha: float = 1.0):
        """Color from name or hexadecimal string

        `CSS3 Color Names
            <https://en.wikipedia.org/wiki/Web_colors#Extended_colors>`

        `OCCT Color Names
            <https://dev.opencascade.org/doc/refman/html/_quantity___name_of_color_8hxx.html>`_

        Hexadecimal string may be RGB or RGBA format with leading "#"

        Args:
            name (str): color, e.g. "blue" or "#0000ff""
            alpha (float, optional): 0.0 <= alpha <= 1.0. Defaults to 1.0
        """

    @overload
    def __init__(self, red: float, green: float, blue: float, alpha: float = 1.0):
        """Color from sRGB and Alpha values

        Args:
            red (float): 0.0 <= red <= 1.0
            green (float): 0.0 <= green <= 1.0
            blue (float): 0.0 <= blue <= 1.0
            alpha (float, optional): 0.0 <= alpha <= 1.0. Defaults to 1.0
        """

    @overload
    def __init__(self, color_code: int, alpha: int = 0xFF):
        """Color from a hexadecimal color code with an optional alpha value

        Args:
            color_code (hexadecimal int): 0xRRGGBB
            alpha (hexadecimal int): 0x00 <= alpha as hex <= 0xFF
        """

    def __init__(self, *args, **kwargs):
        red, green, blue, alpha, name, color_code = (1.0, 1.0, 1.0, 1.0, None, None)
        default_rgb = (red, green, blue, alpha)

        # Conform inputs to complete color_like tuples
        # color_like does not use other kwargs or args, but benefits from conformity
        color_like = kwargs.get("color_like", None)
        if color_like is not None:
            args = (color_like,)

        if args:
            args = args[0] if isinstance(args[0], tuple) else args

        # Fills missing defaults from b if a is short
        def fill_defaults(a, b):
            return tuple(a[i] if i < len(a) else b[i] for i in range(len(b)))

        if args:
            if len(args) >= 3:
                red, green, blue, alpha = fill_defaults(args, default_rgb)
            else:
                match args[0]:
                    case Color():
                        self._linear_rgb = args[0]._linear_rgb
                        self._alpha = args[0]._alpha
                        return
                    case str():
                        name, alpha = fill_defaults(args, (name, alpha))
                        name = name.strip()
                        if "#" in name:
                            # extract alpha from hex string
                            hex_a = format(int(alpha * 255), "x")
                            if len(name) == 5:
                                hex_a = name[4] * 2
                                name = name[:4]
                            elif len(name) == 9:
                                hex_a = name[7:9]
                                name = name[:7]
                            elif len(name) not in [4, 5, 7, 9]:
                                raise ValueError(
                                    f'"{name}" is not a valid hexadecimal color value.'
                                )
                            try:
                                if hex_a:
                                    alpha = int(hex_a, 16) / 0xFF
                            except ValueError as ex:
                                raise ValueError(
                                    f"Invalid alpha hex string: {hex_a}"
                                ) from ex
                    case int():
                        color_code, alpha = fill_defaults(args, (color_code, alpha))
                    case float():
                        red, green, blue, alpha = fill_defaults(args, default_rgb)
                    case _:
                        raise TypeError(f"Unsupported color definition: {args}")

        # Replace positional values with kwargs unless from color_like
        if color_like is None:
            name = kwargs.get("name", name)
            color_code = kwargs.get("color_code", color_code)
            red = kwargs.get("red", red)
            green = kwargs.get("green", green)
            blue = kwargs.get("blue", blue)
            alpha = kwargs.get("alpha", alpha)

        if name:
            color_format = (name, alpha)
        elif color_code is not None:
            color_format = (color_code, alpha)
        else:
            color_format = (red, green, blue, alpha)

        # Convert color_format to rgb
        match color_format:
            case (name, a) if isinstance(name, str) and isinstance(a, (float, int)):
                red, green, blue = Color._rgb_from_str(name)
                alpha = a
            case (hexa, a) if isinstance(hexa, int) and isinstance(a, (float, int)):
                red, green, blue = Color._rgb_from_int(hexa)
                if a != 1:
                    # alpha == 1 is special case as default, don't divide
                    alpha = a / 0xFF
            case (red, green, blue, alpha) if all(
                isinstance(c, (int, float)) for c in (red, green, blue, alpha)
            ):
                pass
            case _:
                raise TypeError(f"Unsupported color definition: {color_format}")

        if any(value < 0.0 or value > 1.0 for value in (red, green, blue)):
            raise ValueError(
                f"Color values must be within 0.0 and 1.0, not {(red, green, blue)}"
            )
        self._linear_rgb = tuple(
            _single(_srgb_to_linear(value)) for value in (red, green, blue)
        )
        self._alpha = _single(alpha)

    def _srgb(self) -> tuple[float, float, float]:
        """Unrounded sRGB values"""
        red, green, blue = (_linear_to_srgb(value) for value in self._linear_rgb)
        return red, green, blue

    def __iter__(self):
        rgb_tuple = (*self._srgb(), self._alpha)
        return (round(value, 7) for value in rgb_tuple)

    def __copy__(self) -> Color:
        """Return copy of self"""
        return Color(*tuple(self))

    def __deepcopy__(self, _memo) -> Color:
        """Return deepcopy of self"""
        return Color(*tuple(self))

    def __eq__(self, other: object) -> bool:
        """Colors equal operator ==: the same red, green, blue and alpha"""
        if not isinstance(other, Color):
            return NotImplemented
        return self._key() == other._key()

    def __hash__(self) -> int:
        """Hash of Color"""
        return hash(self._key())

    def _key(self) -> tuple[float, ...]:
        """Canonical key used for equality and hashing."""
        return tuple(self)

    def __str__(self) -> str:
        """Generate string"""
        rgb = self._srgb()
        try:
            name = webcolors.rgb_to_name([round(c * 255) for c in rgb])
            qualifier = "is"
        except ValueError:
            # The nearest of the X11 based named colors, not css3
            name = _nearest_named_color(rgb)
            qualifier = "near"
        return f"{type(self).__name__}: {str(tuple(self))} {qualifier} {name.upper()!r}"

    def __repr__(self) -> str:
        """Represent Color"""
        return f"{type(self).__name__}{str(tuple(self))}"

    @classmethod
    def categorical_set(
        cls,
        color_count: int,
        starting_hue: ColorLike | float = 0.0,
        alpha: float | Iterable[float] = 1.0,
    ) -> list[Color]:
        """Generate a palette of evenly spaced colors.

        Creates a list of visually distinct colors suitable for representing
        discrete categories (such as different parts, assemblies, or data
        series). Colors are evenly spaced around the hue circle and share
        consistent lightness and saturation levels, resulting in balanced
        perceptual contrast across all hues.

        Produces palettes similar in appearance to the **Tableau 10** and **D3
        Category10** color sets—both widely recognized standards in data
        visualization for their clarity and accessibility. These values have
        been empirically chosen to maintain consistent perceived brightness
        across hues while avoiding overly vivid or dark colors.

        Args:
            color_count (int): Number of colors to generate.
            starting_hue (ColorLike | float): Either a Color-like object or
                a hue value in the range [0.0, 1.0] that defines the starting color.
            alpha (float | Iterable[float]): Alpha value(s) for the colors. Can be a
                single float or an iterable of length `color_count`.

        Returns:
            list[Color]: List of generated colors.

        Raises:
            ValueError: If starting_hue is out of range or alpha length mismatch.
        """

        # --- Determine starting hue ---
        if isinstance(starting_hue, float):
            if not 0.0 <= starting_hue <= 1.0:
                raise ValueError("Starting hue must be within range 0.0–1.0")
        elif isinstance(starting_hue, int):
            if starting_hue < 0:
                raise ValueError("Starting color integer must be non-negative")
            rgb = tuple(Color(starting_hue))[:3]
            starting_hue = colorsys.rgb_to_hls(*rgb)[0]
        else:
            raise TypeError(
                "Starting hue must be a float in [0,1] or an integer color literal"
            )

        # --- Normalize alpha values ---
        if isinstance(alpha, (float, int)):
            alphas = [float(alpha)] * color_count
        else:
            alphas = list(alpha)
            if len(alphas) != color_count:
                raise ValueError("Number of alpha values must match color_count")

        # --- Generate color list ---
        hues = np.linspace(
            starting_hue, starting_hue + 1.0, color_count, endpoint=False
        )
        colors = [
            cls(*colorsys.hls_to_rgb(h % 1.0, 0.55, 0.9), a)
            for h, a in zip(hues, alphas)
        ]

        return colors

    @staticmethod
    def _rgb_from_int(triplet: int) -> tuple[float, float, float]:
        red, remainder = divmod(triplet, 256**2)
        green, blue = divmod(remainder, 256)
        return red / 255, green / 255, blue / 255

    @staticmethod
    def _rgb_from_str(name: str) -> tuple:
        if "#" not in name:
            try:
                # Use css3 color names by default
                triplet = webcolors.name_to_rgb(name)
            except ValueError as exc:
                # Fall back to the OCCT/X11 color names. These have always
                # given their linear RGB values, which are kept for consistency.
                key = name.upper()
                if key.startswith("QUANTITY_NOC_"):
                    key = key[len("QUANTITY_NOC_") :]
                linear = _named_colors_by_name().get(key)
                if linear is None:
                    raise ValueError(
                        f"{name!r} is not defined as a named color in CSS3 or OCCT/X11"
                    ) from exc
                return linear
        else:
            triplet = webcolors.hex_to_rgb(name)
        return tuple(i / 255 for i in tuple(triplet))


ColorLike: TypeAlias = (
    str  # name, ex: "red"
    | tuple[str, float | int]  # name + alpha, ex: ("red", 0.5)
    | tuple[float | int, float | int, float | int]  # rgb, ex: (1, 0, 0)
    | tuple[
        float | int, float | int, float | int, float | int
    ]  # rgb + alpha, ex: (1, 0, 0, 0.5)
    | int  # hex, ex: 0xff0000
    | tuple[int, int]  # hex + alpha, ex: (0xff0000, 0x80)
    | Color
)


class GeomEncoder(json.JSONEncoder):
    """
    A JSON encoder for build123d geometry objects.

    This class extends ``json.JSONEncoder`` to provide custom serialization for
    geometry objects such as Axis, Color, Location, Plane, and Vector. It converts
    each geometry object into a dictionary containing exactly one key that identifies
    the geometry type (e.g. ``"Axis"``, ``"Vector"``, etc.), paired with a tuple or
    list that represents the underlying data. Any other object types are handled by
    the standard encoder.

    The inverse decoding is performed by the ``geometry_hook`` static method, which
    expects the dictionary to have precisely one key from the known geometry types.
    It then uses a class registry (``CLASS_REGISTRY``) to look up and instantiate
    the appropriate class with the provided values.

    **Usage Example**::

        import json

        # Suppose we have some geometry objects:
        axis = Axis(position=(0, 0, 0), direction=(1, 0, 0))
        vector = Vector(0.0, 1.0, 2.0)

        data = {
            "my_axis": axis,
            "my_vector": vector
        }

        # Encode them to JSON:
        encoded_data = json.dumps(data, cls=GeomEncoder, indent=4)

        # Decode them back:
        decoded_data = json.loads(encoded_data, object_hook=GeomEncoder.geometry_hook)

    """

    def default(self, o):
        """Return a JSON-serializable representation of a known geometry object."""
        if isinstance(o, Axis):
            return {"Axis": (tuple(o.position), tuple(o.direction))}
        if isinstance(o, Color):
            return {"Color": tuple(o)}
        if isinstance(o, Location):
            tup = tuple(o)
            return {"Location": (tuple(tup[0]), tuple(tup[1]))}
        if isinstance(o, Plane):
            return {"Plane": (tuple(o.origin), tuple(o.x_dir), tuple(o.z_dir))}
        if isinstance(o, Vector):
            return {"Vector": tuple(o)}
        # Let the base class default method raise the TypeError
        return super().default(o)

    @staticmethod
    def geometry_hook(json_dict):
        """Convert dictionaries back into geometry objects for decoding."""
        if len(json_dict.items()) != 1:
            raise ValueError(f"Invalid geometry json object {json_dict}")
        for key, value in json_dict.items():
            return CLASS_REGISTRY[key](*value)


#: How far from orthonormal the rotation of a matrix given to Location may
#: be: its singular values within this of 1, so that a rotation written out to
#: five or six decimal places is accepted
_RIGID_TOLERANCE = 1e-5


def _is_matrix_rows(value: Any) -> bool:
    """Is ``value`` nested rows of numbers (a matrix) rather than a point?"""
    if isinstance(value, np.ndarray):
        return value.ndim == 2
    return (
        isinstance(value, (list, tuple))
        and len(value) > 0
        and all(isinstance(row, (list, tuple, np.ndarray)) for row in value)
    )


def _rigid_trsf(matrix: Any) -> _Trsf:
    """The rotation and translation of a 4x4 or 3x4 matrix

    Raises:
        TypeError: the matrix is not rows of numbers
        ValueError: the matrix is not 4x4 or 3x4, not finite, or not a
            rigid placement (a scale, shear, mirror or projection)
    """
    if isinstance(matrix, Matrix):
        rows = np.array(matrix._rows, dtype=float)
    else:
        try:
            rows = np.array(matrix, dtype=float)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"A Location needs a matrix of numbers, not {matrix!r}"
            ) from exc
    if rows.shape not in ((3, 4), (4, 4)):
        raise ValueError(
            f"A Location needs a 4x4 or 3x4 matrix, not one of shape {rows.shape}"
        )
    if not np.all(np.isfinite(rows)):
        raise ValueError("The matrix holds a value that is not finite")
    if rows.shape[0] == 4 and np.abs(rows[3] - (0.0, 0.0, 0.0, 1.0)).max() > (
        _RIGID_TOLERANCE
    ):
        raise ValueError(
            f"The last row of the matrix must be [0, 0, 0, 1], not {rows[3].tolist()}:"
            " a projection is not a Location"
        )
    linear = rows[:3, :3]
    left, scales, right = np.linalg.svd(linear)
    determinant = float(np.linalg.det(linear))
    if determinant <= 0.0 and scales.min() <= _RIGID_TOLERANCE:
        raise ValueError(
            "The matrix flattens space (its determinant is 0): a projection is"
            " not a Location"
        )
    if determinant < 0.0:
        raise ValueError(
            "The matrix mirrors (its determinant is negative): a Location is a"
            " rotation and a translation only; use mirror() for a reflection"
        )
    if np.abs(scales - 1.0).max() > _RIGID_TOLERANCE:
        if scales.max() - scales.min() <= _RIGID_TOLERANCE * scales.max():
            what = f"scales by {float(scales.mean()):.6g}"
        else:
            what = (
                "scales unevenly or shears (its scales are "
                + ", ".join(f"{float(v):.6g}" for v in scales)
                + ")"
            )
        raise ValueError(
            f"The matrix {what}: a Location is a rotation and a translation only;"
            " use scale() for a scale"
        )
    # the nearest exact rotation
    rotation = left @ right
    return _Trsf(
        tuple(tuple(float(v) for v in row) for row in rotation),
        tuple(float(v) for v in rows[:3, 3]),
    )


class Location:
    """Location in 3D space. Depending on usage can be absolute or relative.

    A Location is a rigid placement: a rotation followed by a translation (a
    Location made by the topology layer may also carry a uniform scale). It
    can be used to move Shape objects in both relative and absolute manner. It
    is the preferred type to locate objects in build123d.

    """

    build123d_type: ClassVar[str] = "Location"

    _trsf: _Trsf

    @overload
    def __init__(self) -> None:
        """Location with no position or orientation"""

    @overload
    def __init__(self, location: Location) -> None:
        """Location from Location"""

    @overload
    def __init__(self, position: VectorLike, angle: float = 0) -> None:
        """Location from position and rotation around z-axis by optional angle"""

    @overload
    def __init__(
        self, position: VectorLike, orientation: RotationLike | None = None
    ) -> None:
        """Location from position and optional orientation (see Rotation class)"""

    @overload
    def __init__(
        self,
        position: VectorLike,
        orientation: RotationLike,
        ordering: Extrinsic | Intrinsic,
    ) -> None:
        """Location from position and optional orientation (see Rotation class).
        Orientation determined by optional ordering, defaults to Intrinsic.XYZ
        """

    @overload
    def __init__(self, plane: Plane) -> None:
        """Location from location of Plane."""

    @overload
    def __init__(self, plane: Plane, plane_offset: VectorLike) -> None:
        """Location from location of Plane translated by plane_offset"""

    @overload
    def __init__(
        self, position: VectorLike, direction: VectorLike, angle: float
    ) -> None:
        """Location from position and rotation around direction by angle"""

    @overload
    def __init__(self, matrix: Matrix | Sequence[Sequence[float]]) -> None:
        """Location from a 4x4 (or 3x4) matrix of a rotation and a translation

        The matrix is a :class:`Matrix` or nested rows of numbers, the
        rotation in its first three columns and the translation in the
        fourth, as ``Location.to_matrix`` gives it. Only a rigid placement is
        accepted: a scale, shear or mirror raises ``ValueError``. A rotation
        whose rows are orthonormal within 1e-5 (good to about five decimal
        places) is made exactly orthonormal.
        """

    def __init__(self, *args: Any, **kwargs: Any) -> None:

        self.location_index = 0

        position = kwargs.pop("position", None)
        orientation = kwargs.pop("orientation", None)
        direction = kwargs.pop("direction", None)
        ordering = kwargs.pop("ordering", None)
        angle = kwargs.pop("angle", None)
        plane = kwargs.pop("plane", None)
        location = kwargs.pop("location", None)
        matrix = kwargs.pop("matrix", None)

        # If any unexpected kwargs remain
        if kwargs:
            raise TypeError(f"Unexpected keyword arguments: {', '.join(kwargs)}")

        # Fill from positional args if not given via kwargs
        if args:
            if plane is None and isinstance(args[0], Plane):
                plane = args[0]
            elif location is None and isinstance(args[0], (Location, Rotation)):
                location = args[0]
            elif matrix is None and (
                isinstance(args[0], Matrix) or _is_matrix_rows(args[0])
            ):
                if len(args) > 1:
                    raise TypeError("A Location from a matrix takes nothing else")
                matrix = args[0]
            elif isinstance(args[0], (Vector, Iterable)):
                position = Vector(args[0])  # type: ignore
                if len(args) > 1:
                    if isinstance(args[1], (Vector, Iterable)):
                        orientation = Vector(args[1])  # type: ignore
                    elif isinstance(args[1], (int, float)):
                        angle = args[1]
                if len(args) > 2:
                    if isinstance(args[1], (Vector, Iterable)) and isinstance(
                        args[2], (int, float)
                    ):
                        direction = Vector(args[1])  # type: ignore
                        angle = args[2]
                    elif isinstance(args[2], (Intrinsic, Extrinsic)):
                        ordering = args[2]
                    else:
                        raise TypeError(
                            f"Third parameter must be a float or order not {args[2]}"
                        )
            else:
                raise TypeError(f"Invalid positional arguments: {args}")

        # Construct transformation
        trsf = _Trsf()

        if isinstance(plane, Plane):
            # the inverse of the global-to-plane transformation, with the
            # frame rebuilt from the plane's z and x directions
            axes = _frame(plane._axes[2], plane._axes[0])
            moved = _mat_vec(axes, plane._origin)
            trsf = _Trsf(axes, (-moved[0], -moved[1], -moved[2])).inverted()

        elif angle is not None:
            axis_direction = Vector(direction)._xyz() if direction else (0.0, 0.0, 1.0)
            trsf = _Trsf.from_axis_rotation(_ORIGIN, axis_direction, radians(angle))

        elif orientation is not None:
            angles = [radians(a) for a in orientation]
            rot_order = (
                ordering if isinstance(ordering, (Intrinsic, Extrinsic)) else None
            )
            quaternion = _quaternion_from_euler(rot_order or Intrinsic.XYZ, *angles)
            trsf = _Trsf(_quaternion_matrix(quaternion))

        if position:
            trsf = _Trsf(trsf.rotation, Vector(position)._xyz(), trsf.scale)

        # Final assignment based on input
        if isinstance(location, Location):
            self._trsf = location._trsf
        elif matrix is not None:
            self._trsf = _rigid_trsf(matrix)
        else:
            self._trsf = trsf

    def to_matrix(self) -> Matrix:
        """The 4x4 transformation matrix of this location

        Its first three columns hold the rotation, its fourth the
        translation; ``Location(location.to_matrix())`` is the same location.

        Returns:
            Matrix: the location's transformation
        """
        return Matrix._from_trsf(self._trsf)

    @classmethod
    def _from_trsf(cls, trsf: _Trsf) -> Location:
        location = Location.__new__(Location)
        location.location_index = 0
        location._trsf = trsf
        return location

    @classmethod
    def _from_matrix(cls, matrix: Sequence[Sequence[float]]) -> Location:
        """Location from a 3x4 or 4x4 matrix of a rotation, translation and
        optional uniform scale (for the topology layer)"""
        return cls._from_trsf(_Trsf.from_affine(matrix))

    @property
    def _matrix(self) -> np.ndarray:
        """The 4x4 homogeneous matrix of this location"""
        return self._trsf.affine()

    @property
    def position(self) -> Vector:
        """Extract Position component of self

        Returns:
          Vector: Position part of Location

        """
        return Vector._of(*self._trsf.translation)

    @position.setter
    def position(self, value: VectorLike):
        """Set the position component of this Location

        Args:
            value (VectorLike): New position
        """
        rotation = _quaternion_matrix(_matrix_quaternion(self._trsf.rotation))
        self._trsf = _Trsf(rotation, Vector(value)._xyz())

    @property
    def orientation(self) -> Vector:
        """Extract orientation/rotation component of self

        Returns:
          Vector: orientation part of Location

        """
        return Vector(tuple(self)[1])

    @orientation.setter
    def orientation(self, rotation: VectorLike):
        """Set the orientation component of this Location

        Args:
            rotation (VectorLike): Intrinsic XYZ angles in degrees
        """
        angles = [radians(a) for a in rotation]
        quaternion = _quaternion_from_euler(Intrinsic.XYZ, *angles)
        self._trsf = _Trsf(_quaternion_matrix(quaternion), self._trsf.translation)

    @property
    def x_axis(self) -> Axis:
        """Default X axis when used as a plane"""
        plane = Plane(self)
        return Axis(plane.origin, plane.x_dir)

    @property
    def y_axis(self) -> Axis:
        """Default Y axis when used as a plane"""
        plane = Plane(self)
        return Axis(plane.origin, plane.y_dir)

    @property
    def z_axis(self) -> Axis:
        """Default Z axis when used as a plane"""
        plane = Plane(self)
        return Axis(plane.origin, plane.z_dir)

    def inverse(self) -> Location:
        """Inverted location"""
        return Location._from_trsf(self._trsf.inverted())

    def __copy__(self) -> Location:
        """Lib/copy.py shallow copy"""
        return Location._from_trsf(self._trsf)

    def __deepcopy__(self, _memo) -> Location:
        """Lib/copy.py deep copy"""
        return Location._from_trsf(self._trsf)

    @overload
    def __mul__(self, other: _ShapeT) -> _ShapeT: ...

    @overload
    def __mul__(self, other: Location) -> Location: ...

    @overload
    def __mul__(self, other: Plane) -> Plane: ...

    @overload
    def __mul__(self, other: Iterable[Location]) -> list[Location]: ...

    @overload
    def __mul__(self, other: Iterable[Plane]) -> list[Plane]: ...

    @overload
    def __mul__(self, other: Iterable[_ShapeT]) -> list[_ShapeT]: ...

    def __mul__(self, other: Any) -> Any:
        """Apply this location to a location, movable object, or iterable.

        Locations are composed with other locations. Objects that provide a
        ``moved`` method, such as Shapes and Planes, are moved as a whole.
        Other iterables are converted to a list once and processed element
        by element, either as locations or as movable objects. Unsupported
        operands return ``NotImplemented`` so Python can try reflected
        operator dispatch.
        """

        # Compose locations directly.
        if isinstance(other, Location):
            return Location._from_trsf(self._trsf * other._trsf)

        # Shapes such as Sketch and Compound may also be iterable. Check for
        # a movable object before creating a list, so it is moved as a whole.
        if callable(getattr(other, "moved", None)):
            return other.moved(self)

        # Convert arbitrary iterables to a list once. This also supports one-shot
        # iterators and LocationList without consuming them more than once.
        try:
            others = list(other)
        except TypeError:
            return NotImplemented

        # Apply locations element-wise by composing each one with self.
        if all(isinstance(item, Location) for item in others):
            return [Location._from_trsf(self._trsf * loc._trsf) for loc in others]

        # Apply self element-wise to movable objects such as Shapes and Planes.
        if all(callable(getattr(o, "moved", None)) for o in others):
            return [o.moved(self) for o in others]

        return NotImplemented

    def __pow__(self, exponent: int) -> Location:
        return Location._from_trsf(self._trsf.powered(operator.index(exponent)))

    def __eq__(self, other: object) -> bool:
        """Compare Locations"""
        if not isinstance(other, Location):
            return NotImplemented
        return self._key() == other._key()

    def __hash__(self) -> int:
        """Hash of Location"""
        return hash(self._key())

    def _key(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Canonical key used for equality and hashing."""
        quaternion = _matrix_quaternion(self._trsf.rotation)
        return (self.position._key(), _canonical_quaternion_key(quaternion))

    def __iter__(self) -> Iterator[Vector]:
        rv_trans = Vector._of(*self._trsf.translation)
        # the rotation is read through its quaternion, which keeps the angles of
        # a rotation that has picked up rounding errors stable
        rotation = _quaternion_matrix(_matrix_quaternion(self._trsf.rotation))
        rv_rot = Vector._of(
            *(degrees(angle) for angle in _euler_from_matrix(rotation, Intrinsic.XYZ))
        )
        return iter((rv_trans, rv_rot))

    def __neg__(self) -> Location:
        """Flip the orientation without changing the position operator -"""
        return Location(-Plane(self))

    def __and__(
        self, other: Axis | Location | Plane | VectorLike | Shape
    ) -> Vector | Location | None:
        """intersect axis with other &"""
        return self.intersect(other)

    def center(self) -> Vector:
        """Return center of the location - useful for sorting"""
        return self.position

    def mirror(self, mirror_plane: Plane) -> Location:
        """
        Return a new Location mirrored across the given plane.

        This method reflects both the position and orientation of the current Location
        across the specified mirror_plane using affine vector mathematics.

        Due to the mathematical properties of reflection:
            - The true mirror of a right-handed coordinate system is a *left-handed* one.

        However, `build123d` requires all coordinate systems to be right-handed.
        Therefore, this implementation:
        - Reflects the X and Z directions across the mirror plane
        - Recomputes the Y direction as: `Y = X × Z`

        This ensures the resulting Location maintains a valid right-handed frame,
        while remaining as close as possible to the geometric mirror.

        Args:
            mirror_plane (Plane): The plane to mirror across.

        Returns:
            Location: A new mirrored Location that preserves right-handedness.
        """

        def mirror_dir(v: Vector, pln: Plane) -> Vector:
            return v - 2 * (v.dot(pln.z_dir)) * pln.z_dir

        # Mirror the location position
        to_plane = self.position - mirror_plane.origin
        distance = to_plane.dot(mirror_plane.z_dir)
        pos = self.position - 2 * distance * mirror_plane.z_dir

        # Mirror the orientation
        loc_plane = Plane(self)
        mx_dir = mirror_dir(loc_plane.x_dir, mirror_plane)
        mz_dir = mirror_dir(loc_plane.z_dir, mirror_plane)

        return Location(Plane(origin=pos, x_dir=mx_dir, z_dir=mz_dir))

    def __format__(self, spec) -> str:
        """Format Location"""
        last_char = spec[-1] if spec else None
        if last_char in ("f", "g"):
            return f"({self.position:{spec}}, {self.orientation:{spec}})"

        return f"({tuple(self.position)}, {tuple(self.orientation)})"

    def __repr__(self) -> str:
        """Represent Location"""
        return f"{type(self).__name__}{self:.{TOL_DIGITS}g}"

    def __str__(self) -> str:
        """Display Location"""
        return (
            f"{type(self).__name__}: "
            f"(position={self.position:.{TOL_DIGITS}g}, "
            f"orientation={self.orientation:.{TOL_DIGITS}g})"
        )

    @overload
    def intersect(self, vector: VectorLike) -> Vector | None:
        """Find intersection of location and vector"""

    @overload
    def intersect(self, location: Location) -> Vector | Location | None:
        """Find intersection of location and location"""

    @overload
    def intersect(self, axis: Axis) -> Vector | Location | None:
        """Find intersection of location and axis"""

    @overload
    def intersect(self, plane: Plane) -> Vector | Location | None:
        """Find intersection of location and plane"""

    @overload
    def intersect(self, shape: Shape) -> Shape | None:
        """Find intersection of location and shape"""

    def intersect(self, *args, **kwargs):
        """Find intersection of location and geometric object or shape"""
        axis, plane, vector, location, shape = _parse_intersect_args(*args, **kwargs)

        if axis is not None:
            return axis.intersect(self)

        if plane is not None:
            return plane.intersect(self)

        if vector is not None:
            return vector if self.position == vector else None

        if location is not None:
            return (
                self
                if self == location
                else self.position if self.position == location.position else None
            )

        return shape.intersect(self) if shape is not None else None


class OrientedBoundBox:
    """
    An Oriented Bounding Box

    This class computes the oriented bounding box for a given build123d shape.
    It exposes properties such as the center, principal axis directions, the
    extents along these axes, and the full diagonal length of the box.

    Note: The axes of the oriented bounding box are arbitrary and may not be
    consistent across platforms or time.
    """

    def __init__(self, shape: Shape):
        """
        Create an oriented bounding box from a build123d Shape.

        Args:
            shape (Shape): the shape from which to compute the oriented bounding box.
        """
        if not _is_shape(shape):
            raise TypeError(f"Expected a Shape, got {type(shape).__name__}")
        box = (
            None
            if shape.wrapped is None
            else _topology_hooks.oriented_bounding_box(shape)
        )
        if box is None:
            # nothing: no axes and negative half sizes
            self._center: _Triple = _ORIGIN
            self._axes: tuple[_Triple, _Triple, _Triple] = (_ORIGIN, _ORIGIN, _ORIGIN)
            self._half_sizes: _Triple = (-1.0, -1.0, -1.0)
        else:
            center, x_dir, y_dir, z_dir, half_sizes = box
            self._center = Vector(center)._xyz()
            self._axes = (
                Vector(x_dir)._xyz(),
                Vector(y_dir)._xyz(),
                Vector(z_dir)._xyz(),
            )
            self._half_sizes = cast(_Triple, tuple(float(h) for h in half_sizes))

    @property
    def is_empty(self) -> bool:
        """True for the oriented bounding box of nothing, which has no size or axes"""
        return any(half_size < 0.0 for half_size in self._half_sizes)

    @property
    def corners(self) -> list[Vector]:
        """
        Compute and return the unique corner points of the oriented bounding box
        in the coordinate system defined by the OBB's plane.

        For degenerate shapes (e.g. a line or a planar face), only the unique
        points are returned. For 2D shapes the corners are returned in an order
        that allows a polygon to be directly created from them.

        Returns:
            list[Vector]: The unique corner points.
        """

        # Build a dictionary keyed by a tuple indicating if each axis is degenerate.
        orders = {
            # Straight line cases
            (True, True, False): [(1, 1, 1), (1, 1, -1)],
            (True, False, True): [(1, 1, 1), (1, -1, 1)],
            (False, True, True): [(1, 1, 1), (-1, 1, 1)],
            # Planar face cases
            (True, False, False): [(1, 1, 1), (1, 1, -1), (1, -1, -1), (1, -1, 1)],
            (False, True, False): [(1, 1, 1), (1, 1, -1), (-1, 1, -1), (-1, 1, 1)],
            (False, False, True): [(1, 1, 1), (1, -1, 1), (-1, -1, 1), (-1, 1, 1)],
            # 3D object case
            (False, False, False): list(itertools.product((-1, 1), (-1, 1), (-1, 1))),
        }
        hs = self.size * 0.5
        order = orders[(hs.X < TOLERANCE, hs.Y < TOLERANCE, hs.Z < TOLERANCE)]
        local_corners = [
            Vector(sx * hs.X, sy * hs.Y, sz * hs.Z) for sx, sy, sz in order
        ]
        corners = [self.plane.from_local_coords(c) for c in local_corners]

        return corners

    @property
    def diagonal(self) -> float:
        """
        The full length of the body diagonal of the oriented bounding box,
        which represents the maximum size of the object.

        Returns:
            float: The diagonal length.
        """
        return (4.0 * sum(h * h for h in self._half_sizes)) ** 0.5

    @property
    def location(self) -> Location:
        """
        The Location of the center of the oriented bounding box.

        Returns:
            Location: center location
        """
        return Location(self.plane)

    @property
    def plane(self) -> Plane:
        """
        The oriented coordinate system of the bounding box.

        Returns:
            Plane: The coordinate system defined by the center and primary
                   (X) and tertiary (Z) directions of the bounding box.
        """
        if self.is_empty:
            return Plane.XY  # nothing has no axes of its own
        return Plane(
            origin=self.center(), x_dir=self.x_direction, z_dir=self.z_direction
        )

    @property
    def size(self) -> Vector:
        """
        The full extents of the bounding box along its primary axes.

        Returns:
            Vector: The oriented size (full dimensions) of the box.
        """
        if self.is_empty:
            return Vector(0, 0, 0)
        return Vector._of(*self._half_sizes) * 2.0

    @property
    def x_direction(self) -> Vector:
        """
        The primary (X) direction of the oriented bounding box.

        Returns:
            Vector: The X direction as a unit vector.
        """
        return Vector._of(*self._axes[0])

    @property
    def y_direction(self) -> Vector:
        """
        The secondary (Y) direction of the oriented bounding box.

        Returns:
            Vector: The Y direction as a unit vector.
        """
        return Vector._of(*self._axes[1])

    @property
    def z_direction(self) -> Vector:
        """
        The tertiary (Z) direction of the oriented bounding box.

        Returns:
            Vector: The Z direction as a unit vector.
        """
        return Vector._of(*self._axes[2])

    def center(self) -> Vector:
        """
        Compute and return the center point of the oriented bounding box.

        Returns:
            Vector: The center point of the box.
        """
        return Vector._of(*self._center)

    def is_completely_inside(self, other: OrientedBoundBox) -> bool:
        """
        Determine whether the given oriented bounding box is entirely contained
        within this bounding box.

        This method checks that every corner of 'other' lies within the
        boundaries of this box (see :meth:`is_outside`).

        Args:
            other (OrientedBoundBox): The bounding box to test for containment.

        Returns:
            bool: True if 'other' is completely inside this bounding box; otherwise, False.
        """
        if self.is_empty or other.is_empty:
            return False
        center, axes, half_sizes = other._center, other._axes, other._half_sizes
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            corner = Vector._of(
                *(
                    center[i]
                    + signs[0] * half_sizes[0] * axes[0][i]
                    + signs[1] * half_sizes[1] * axes[1][i]
                    + signs[2] * half_sizes[2] * axes[2][i]
                    for i in range(3)
                )
            )
            if self.is_outside(corner):
                return False
        return True

    def is_outside(self, point: Vector) -> bool:
        """
        Determine whether a given point lies entirely outside this oriented bounding box.

        A point is considered outside if it is neither inside the box nor on its
        surface: its distance from the center along any of the box's axes is
        more than the half size along that axis.

        Args:
            point (Vector): The point to test.

        Returns:
            bool: True if the point is completely outside the bounding box; otherwise, False.
        """
        offset = (
            point.X - self._center[0],
            point.Y - self._center[1],
            point.Z - self._center[2],
        )
        return any(
            abs(_dot(axis, offset)) > half_size
            for axis, half_size in zip(self._axes, self._half_sizes)
        )

    def __repr__(self) -> str:
        return (
            f"OrientedBoundBox(center={self.center()!r}, "
            f"size={self.size!r}, plane={self.plane!r})"
        )


class Rotation(Location):
    """Subclass of Location used only for object rotation

    Attributes:
        X (float): rotation in degrees about X axis
        Y (float): rotation in degrees about Y axis
        Z (float): rotation in degrees about Z axis
        optionally specify rotation ordering with Intrinsic or Extrinsic enums,
            defaults to Intrinsic.XYZ

    """

    @overload
    def __init__(
        self,
        rotation: RotationLike,
        ordering: Extrinsic | Intrinsic = Intrinsic.XYZ,
    ):
        """Rotation from other RotationLike object."""

    @overload
    def __init__(
        self,
        X: float = 0,
        Y: float = 0,
        Z: float = 0,
        ordering: Extrinsic | Intrinsic = Intrinsic.XYZ,
    ):
        """Rotation from Euler angles and ordering (default: Intrinsic.XYZ)."""

    @overload
    def __init__(
        self,
        axis: Axis,
        angle: float,
    ):
        """Rotation about an Axis by an angle in degrees."""

    def __init__(self, *args, **kwargs):
        rotation_like = kwargs.pop("rotation", None)
        x_angle = kwargs.pop("X", None)
        y_angle = kwargs.pop("Y", None)
        z_angle = kwargs.pop("Z", None)
        ordering = kwargs.pop("ordering", None)
        axis = kwargs.pop("axis", None)
        axis_angle = kwargs.pop("angle", None)

        # Handle unexpected kwargs
        if kwargs:
            raise TypeError(f"Unexpected keyword arguments: {', '.join(kwargs)}")

        # Fill from positional args if not given via kwargs
        if args:
            if isinstance(args[0], Axis):
                axis = args[0] if axis is None else axis
                axis_angle = (
                    args[1] if len(args) > 1 and axis_angle is None else axis_angle
                )
                if len(args) > 2:
                    raise TypeError("Too many arguments for axis-angle Rotation")
            elif isinstance(args[0], (Rotation, Vector, tuple)):
                rotation_like = args[0] if rotation_like is None else rotation_like
                ordering = args[1] if len(args) > 1 and ordering is None else ordering
                if len(args) > 2:
                    raise TypeError("Too many arguments for RotationLike Rotation")
            elif isinstance(args[0], (int, float)):
                x_angle = args[0] if x_angle is None else x_angle
                y_angle = args[1] if len(args) > 1 and y_angle is None else y_angle
                z_angle = args[2] if len(args) > 2 and z_angle is None else z_angle
                ordering = args[3] if len(args) > 3 and ordering is None else ordering
                if len(args) > 4:
                    raise TypeError("Too many arguments for Euler-angle Rotation")
            else:
                raise TypeError(f"Invalid positional arguments: {args}")

        has_axis_angle = axis is not None or axis_angle is not None
        has_euler_angles = any(
            angle is not None for angle in (x_angle, y_angle, z_angle)
        )

        # Construct Rotation from one unambiguous overload
        if has_axis_angle:
            if axis is None or axis_angle is None:
                raise TypeError("Both an Axis and angle must be provided")
            if rotation_like is not None or has_euler_angles or ordering is not None:
                raise TypeError("Unsupported or ambiguous Rotation arguments")
            if not isinstance(axis, Axis):
                raise TypeError(f"Axis must be an Axis, not {type(axis).__name__}")
            if not isinstance(axis_angle, (int, float)):
                raise TypeError(
                    f"Angle must be an int or float, not {type(axis_angle).__name__}"
                )

            super().__init__()
            if axis_angle != 0.0:
                self._trsf = _Trsf.from_axis_rotation(
                    axis._position, axis._direction, radians(axis_angle)
                )

        elif rotation_like is not None:
            if has_euler_angles:
                raise TypeError("Unsupported or ambiguous Rotation arguments")
            if ordering is not None and not isinstance(
                ordering, (Extrinsic, Intrinsic)
            ):
                raise TypeError("ordering must be an Extrinsic or Intrinsic value")
            if isinstance(rotation_like, Rotation):
                super().__init__(rotation_like)
            elif isinstance(rotation_like, (Vector, tuple)):
                rotation_angles = list(rotation_like)[:3]
                rotation_angles.extend([0.0] * (3 - len(rotation_angles)))
                if not all(
                    isinstance(angle, (int, float)) for angle in rotation_angles
                ):
                    raise TypeError("Euler angles must be int or float values")
                super().__init__(
                    (0, 0, 0),
                    tuple(rotation_angles),
                    ordering or Intrinsic.XYZ,
                )
            else:
                raise TypeError(
                    "rotation must be a Rotation, Vector, or tuple of Euler angles"
                )

        else:
            euler_angles = (
                x_angle if x_angle is not None else 0.0,
                y_angle if y_angle is not None else 0.0,
                z_angle if z_angle is not None else 0.0,
            )
            if not all(isinstance(angle, (int, float)) for angle in euler_angles):
                raise TypeError("Euler angles must be int or float values")
            if ordering is not None and not isinstance(
                ordering, (Extrinsic, Intrinsic)
            ):
                raise TypeError("ordering must be an Extrinsic or Intrinsic value")
            super().__init__((0, 0, 0), euler_angles, ordering or Intrinsic.XYZ)


Rot = Rotation  # Short form for Algebra users who like compact notation

RotationLike: TypeAlias = Rotation | tuple[float, float, float]
"""
RotationLike: Represents a rotation.

- `Rotation`: A specialized `Location` with the orientation set.
- `tuple[float, float, float]`: Euler rotations about the X, Y, and Z axes.
"""


class Pos(Location):
    """A position only sub-class of Location"""

    @overload
    def __init__(self, v: VectorLike):
        """Position by VectorLike"""

    @overload
    def __init__(self, v: Iterable):
        """Position by Vertex"""

    @overload
    def __init__(self, X: float = 0, Y: float = 0, Z: float = 0):
        """Position by X, Y, Z"""

    def __init__(self, *args, **kwargs):
        x, y, z, v = 0, 0, 0, None

        # Handle args
        if args:
            if all(isinstance(v, (float, int)) for v in args):
                x, y, z = Vector(args)
            elif len(args) == 1:
                x, y, z = Vector(args[0])
            else:
                raise TypeError(f"Invalid inputs to Pos {args}")

        # Handle kwargs
        x = kwargs.pop("X", x)
        y = kwargs.pop("Y", y)
        z = kwargs.pop("Z", z)
        v = kwargs.pop("v", Vector(x, y, z))

        # Handle unexpected kwargs
        if kwargs:
            raise ValueError(f"Unexpected argument(s): {', '.join(kwargs.keys())}")

        if v is not None:
            x, y, z = v
        super().__init__(Vector(x, y, z))


class Matrix:
    """A 3d , 4x4 transformation matrix.

    Used to move geometry in space.

    The provided "matrix" parameter may be None or a nested list of values.

    If given a nested list, it is expected to be of the form:

        [[m11, m12, m13, m14],
         [m21, m22, m23, m24],
         [m31, m32, m33, m34]]

    A fourth row may be given, but it is expected to be: [0.0, 0.0, 0.0, 1.0]
    since this is a transform matrix.

    Any affine transformation may be held: rotations, translations, uniform
    and non-uniform scales, mirrors, shears and projections.
    """

    _rows: tuple[tuple[float, float, float, float], ...]

    @overload
    def __init__(self):  # pragma: no cover
        ...

    @overload
    def __init__(self, matrix: Sequence[Sequence[float]]):  # pragma: no cover
        ...

    def __init__(self, *args, **kwargs):
        default_matrix = None

        # Handle args
        if args:
            if isinstance(args[0], Sequence):
                default_matrix = args[0]
            else:
                raise TypeError(f"{args[0]} is of an unexpected type")

        # Handle kwargs
        matrix = kwargs.pop("matrix", default_matrix)

        # Handle unexpected kwargs
        if kwargs:
            raise ValueError(f"Unexpected argument(s): {', '.join(kwargs.keys())}")

        rows: list[list[float]] = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ]

        # Validate matrix
        if matrix is not None:
            # Validate matrix size & 4x4 last row value
            valid_sizes = all(
                (isinstance(row, Sequence) and (len(row) == 4)) for row in matrix
            ) and len(matrix) in (3, 4)
            if not valid_sizes:
                raise TypeError(
                    f"Matrix constructor requires 2d list of 4x3 or 4x4, but got: {repr(matrix)}"
                )
            if (len(matrix) == 4) and (tuple(matrix[3]) != (0, 0, 0, 1)):
                raise ValueError(
                    f"Expected the last row to be [0,0,0,1], but got: {repr(matrix[3])}"
                )

            for row in matrix[:3]:
                for element in row:
                    if not isinstance(element, (int, float)):
                        raise TypeError("Only float or int are valid in the matrix")
            rows = [[float(element) for element in row] for row in matrix[:3]]

        self._rows = tuple(tuple(row) for row in rows)

    @classmethod
    def _of(cls, rows: Sequence[Sequence[float]]) -> Matrix:
        """Matrix from three rows of four floats, without checks"""
        matrix = cls.__new__(cls)
        matrix._rows = tuple(tuple(float(value) for value in row) for row in rows[:3])
        return matrix

    @classmethod
    def _from_trsf(cls, trsf: _Trsf) -> Matrix:
        scale = trsf.scale
        return cls._of(
            [
                [*(value * scale for value in trsf.rotation[r]), trsf.translation[r]]
                for r in range(3)
            ]
        )

    @property
    def _matrix(self) -> np.ndarray:
        """The 4x4 homogeneous matrix"""
        return np.array([*self._rows, (0.0, 0.0, 0.0, 1.0)])

    def _trsf(self) -> _Trsf:
        """This matrix as a similarity transformation

        Raises:
            ValueError: the matrix is not a rotation or reflection times a
                uniform scale, plus a translation
        """
        if not Matrix._is_similarity([list(row) for row in self._rows]):
            raise ValueError("The matrix is not a similarity transformation")
        return _Trsf.from_affine(self._rows)

    @staticmethod
    def _is_similarity(rows: list[list[float]]) -> bool:
        """Is the 3x3 part a rotation or reflection times a uniform scale?

        ``rows`` are the three rows of the 3x4 matrix as floats. Checked as
        (M / s)ᵀ (M / s) = I with s the cube root of the determinant.
        """
        m = [row[:3] for row in rows]
        det = (
            m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
        )
        if abs(det) < TOLERANCE**3:
            return False  # singular: a projection
        scale = copysign(abs(det) ** (1.0 / 3.0), det)
        for i in range(3):
            for j in range(3):
                dot = sum(m[k][i] * m[k][j] for k in range(3)) / (scale * scale)
                if abs(dot - (1.0 if i == j else 0.0)) > 1e-9:
                    return False
        return True

    def rotate(self, axis: Axis, angle: float):
        """General rotate about axis by angle in degrees

        The rotation is applied before this matrix (``self @ rotation``).
        """
        axis = _axis_arg(axis)
        rotation = _Trsf.from_axis_rotation(
            axis._position, axis._direction, radians(angle)
        )
        self._rows = self.multiply(Matrix._from_trsf(rotation))._rows

    def inverse(self) -> Matrix:
        """Invert Matrix

        Raises:
            ValueError: the matrix is singular
        """
        linear = [list(row[:3]) for row in self._rows]
        det = np.linalg.det(np.array(linear))
        if abs(det) <= _RESOLUTION:
            raise ValueError("A singular matrix can't be inverted")
        inverted = np.linalg.inv(self._matrix)
        return Matrix._of(inverted[:3].tolist())

    @overload
    def multiply(self, other: Vector) -> Vector:  # pragma: no cover
        ...

    @overload
    def multiply(self, other: Matrix) -> Matrix:  # pragma: no cover
        ...

    def multiply(self, other):
        """Matrix multiplication

        With a ``Vector``, the vector transformed; with a ``Matrix``, the
        product that applies ``other`` first and then this matrix.
        """
        if isinstance(other, Vector):
            return other.transform(self)

        return Matrix._of(
            [
                [
                    sum(self[row, k] * other[k, col] for k in range(3))
                    + (self[row, 3] if col == 3 else 0.0)
                    for col in range(4)
                ]
                for row in range(3)
            ]
        )

    def transposed_list(self) -> Sequence[float]:
        """Needed by the cqparts gltf exporter"""

        data = [list(row) for row in self._rows] + [[0.0, 0.0, 0.0, 1.0]]

        return [data[j][i] for i in range(4) for j in range(4)]

    def svd(self) -> tuple[Matrix, Vector, Matrix]:
        """Singular value decomposition of the linear part

        Factors the 3x3 linear part of the transform as
        ``left @ diag(scales) @ right``: read from the right, ``right`` turns
        space, the scales stretch it along the three axes, and ``left`` turns
        it again. Any affine matrix can be read this way, which is what makes
        the decomposition useful: the scales say how much a transform stretches
        and whether it mirrors, ``left`` gives the directions it stretches
        along, and the image of a circle under the transform is an ellipse
        with the scales as semi-axes and the columns of ``left`` as axes.

        Both ``left`` and ``right`` are proper rotations. When the transform
        mirrors, the last scale is negative. Scales come in descending order
        of magnitude, so a transform that acts only in a plane, with a zero
        scale across it, has its two in-plane axes as the first two columns
        of ``left`` and the first two rows of ``right``.

        Returns:
            tuple[Matrix, Vector, Matrix]: ``left``, the scales, ``right``
        """
        linear = np.array([[self[row, col] for col in range(3)] for row in range(3)])
        left, scales, right = np.linalg.svd(linear)
        if np.linalg.det(left) < 0:
            left[:, 2] *= -1
            scales[2] *= -1
        if np.linalg.det(right) < 0:
            right[2, :] *= -1
            scales[2] *= -1

        def as_matrix(rows: np.ndarray) -> Matrix:
            return Matrix([[*rows[row], 0.0] for row in range(3)])

        return as_matrix(left), Vector(*scales), as_matrix(right)

    def __copy__(self) -> Matrix:
        """Return copy of self"""
        return Matrix._of(self._rows)

    def __deepcopy__(self, _memo) -> Matrix:
        """Return deepcopy of self"""
        return Matrix._of(self._rows)

    def __getitem__(self, row_col: tuple[int, int]) -> float:
        """Provide Matrix[r, c] syntax for accessing individual values. The row
        and column parameters start at zero, which is consistent with most
        python libraries.
        """
        if not isinstance(row_col, tuple) or (len(row_col) != 2):
            raise IndexError("Matrix subscript must provide (row, column)")
        row, col = row_col
        if not ((0 <= row <= 3) and (0 <= col <= 3)):
            raise IndexError(f"Out of bounds access into 4x4 matrix: {repr(row_col)}")
        if row < 3:
            return_value = self._rows[row][col]
        else:
            # the 4th row isn't stored because it has an implied value as below:
            return_value = [0.0, 0.0, 0.0, 1.0][col]
        return return_value

    def __repr__(self) -> str:
        """
        Generate a valid python expression representing this Matrix
        """
        matrix_transposed = self.transposed_list()
        matrix_str = ",\n        ".join(str(matrix_transposed[i::4]) for i in range(4))
        return f"Matrix([{matrix_str}])"


class PlaneMeta(type):
    """Plane meta class to enable class properties"""

    @property
    def XY(cls) -> Plane:
        """XY Plane"""
        return Plane((0, 0, 0), (1, 0, 0), (0, 0, 1))

    @property
    def YZ(cls) -> Plane:
        """YZ Plane"""
        return Plane((0, 0, 0), (0, 1, 0), (1, 0, 0))

    @property
    def ZX(cls) -> Plane:
        """ZX Plane"""
        return Plane((0, 0, 0), (0, 0, 1), (0, 1, 0))

    @property
    def XZ(cls) -> Plane:
        """XZ Plane"""
        return Plane((0, 0, 0), (1, 0, 0), (0, -1, 0))

    @property
    def YX(cls) -> Plane:
        """YX Plane"""
        return Plane((0, 0, 0), (0, 1, 0), (0, 0, -1))

    @property
    def ZY(cls) -> Plane:
        """ZY Plane"""
        return Plane((0, 0, 0), (0, 0, 1), (-1, 0, 0))

    @property
    def front(cls) -> Plane:
        """Front Plane"""
        return Plane((0, 0, 0), (1, 0, 0), (0, -1, 0))

    @property
    def back(cls) -> Plane:
        """Back Plane"""
        return Plane((0, 0, 0), (-1, 0, 0), (0, 1, 0))

    @property
    def left(cls) -> Plane:
        """Left Plane"""
        return Plane((0, 0, 0), (0, -1, 0), (-1, 0, 0))

    @property
    def right(cls) -> Plane:
        """Right Plane"""
        return Plane((0, 0, 0), (0, 1, 0), (1, 0, 0))

    @property
    def top(cls) -> Plane:
        """Top Plane"""
        return Plane((0, 0, 0), (1, 0, 0), (0, 0, 1))

    @property
    def bottom(cls) -> Plane:
        """Bottom Plane"""
        return Plane((0, 0, 0), (1, 0, 0), (0, 0, -1))

    @property
    def isometric(cls) -> Plane:
        """Isometric Plane"""
        return Plane(
            (0, 0, 0),
            (1 / 2**0.5, 1 / 2**0.5, 0),
            (1 / 3**0.5, -1 / 3**0.5, 1 / 3**0.5),
        )


class Plane(metaclass=PlaneMeta):
    """Plane

    A plane is positioned in space with a coordinate system such that the plane is defined by
    the origin, x_dir (X direction), y_dir (Y direction), and z_dir (Z direction) of this coordinate
    system, which is the "local coordinate system" of the plane. The z_dir is a vector normal to the
    plane. The coordinate system is right-handed.

    A plane allows the use of local 2D coordinates, which are later converted to
    global, 3d coordinates when the operations are complete.

    Planes can be created from faces as workplanes for feature creation on objects.

    =========   ====== ======== ========
    Name        x_dir  y_dir    z_dir
    =========   ====== ======== ========
    XY           +x     +y       +z
    YZ           +y     +z       +x
    ZX           +z     +x       +y
    XZ           +x     +z       -y
    YX           +y     +x       -z
    ZY           +z     +y       -x
    front        +x     +z       -y
    back         -x     +z       +y
    left         -y     +z       -x
    right        +y     +z       +x
    top          +x     +y       +z
    bottom       +x     -y       -z
    isometric    +x+y   -x+y+z   +x+y-z
    =========   ====== ======== ========

    Args:
        origin (tuple[float, float, float] | Vector): the origin in global coordinates
        x_dir (tuple[float, float, float] | Vector | None): an optional vector
            representing the X Direction. Defaults to None.
        y_dir (tuple[float, float, float] | Vector | None): optional Y direction.
            Mutually exclusive with z_dir. Requires x_dir.
        z_dir (tuple[float, float, float] | Vector | None): the normal direction
            for the plane. Defaults to (0, 0, 1).

    Attributes:
        origin (Vector): global position of local (0,0,0) point
        x_dir (Vector): x direction
        y_dir (Vector): y direction
        z_dir (Vector): z direction
        forward_transform (Matrix): forward location transformation matrix
        reverse_transform (Matrix): reverse location transformation matrix

    Raises:
        ValueError: z_dir must be non null
        ValueError: y_dir must be non null
        ValueError: x_dir must be non null
        ValueError: the specified x_dir is not orthogonal to the provided normal
        ValueError: x_dir and y_dir must not be parallel
        ValueError: the specified x_dir is not orthogonal to the provided normal

    Returns:
        Plane: A plane

    """

    build123d_type: ClassVar[str] = "Plane"

    _origin: _Triple
    _axes: tuple[_Triple, _Triple, _Triple]  # unit x, y and z directions

    @staticmethod
    def get_topods_face_normal(face: Any) -> Vector:
        """Find the normal of a face's kernel object (Face.wrapped) at the point
        of the face nearest the global origin"""
        return Vector(_topology_hooks.face_normal(face))

    @staticmethod
    def _single_arg_as_origin_and_dirs(
        arg0: Any,
    ) -> tuple[Vector, tuple[Vector, Vector] | None]:
        """Parse a single positional argument as an origin or three points."""
        arg0_sequence = list(arg0)
        if all(isinstance(coordinate, (int, float)) for coordinate in arg0_sequence):
            return Vector(arg0_sequence), None

        if len(arg0_sequence) != 3:
            raise TypeError("Expected three VectorLike points")
        try:
            points = [Vector(point) for point in arg0_sequence]
        except Exception as exc:
            raise TypeError("Expected three VectorLike points") from exc

        x_dir = points[1] - points[0]
        z_dir = x_dir.cross(points[2] - points[0])
        return points[0], (x_dir, z_dir)

    @overload
    def __init__(self, points: Iterable[VectorLike]) -> None:
        """Return a plane defined by three points"""

    @overload
    def __init__(
        self,
        origin: VectorLike,
        x_dir: VectorLike | None = None,
        z_dir: VectorLike = (0, 0, 1),
    ) -> None:
        """Return a new plane at origin with x_dir and z_dir"""

    @overload
    def __init__(
        self,
        origin: VectorLike,
        x_dir: VectorLike,
        *,
        y_dir: VectorLike,
    ) -> None:
        """Return a new plane at origin with x_dir and y_dir"""

    @overload
    def __init__(self, face: Face, x_dir: VectorLike | None = None) -> None:
        """Return a plane extending the face.
        Note: for non planar face this will return the underlying work plane"""

    @overload
    def __init__(self, location: Location) -> None:
        """Return a plane aligned with a given location"""

    @overload
    def __init__(self, axis: Axis, x_dir: VectorLike | None = None) -> None:
        """Return a plane with the z_dir aligned with the axis and optional x_dir direction"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Create a plane from a Face, Location, Axis, or coordinates"""

        type_error_message = (
            "Expected Face, Location, Axis, VectorLike, or three points"
        )

        passed_z_dir = "z_dir" in kwargs
        passed_y_dir = "y_dir" in kwargs

        arg_face = kwargs.pop("face", None)
        arg_location = kwargs.pop("location", None)
        arg_axis = kwargs.pop("axis", None)
        arg_origin = kwargs.pop("origin", None)
        arg_x_dir = kwargs.pop("x_dir", None)
        arg_y_dir = kwargs.pop("y_dir", None)
        arg_z_dir = kwargs.pop("z_dir", (0, 0, 1))

        if kwargs:
            raise TypeError(f"Unexpected keyword arguments: {', '.join(kwargs)}")

        if args:
            arg0 = args[0]
            if arg_face is None and _is_face(arg0):
                arg_face = arg0
                if arg_x_dir is None and len(args) > 1:
                    arg_x_dir = args[1]
            elif arg_location is None and isinstance(arg0, Location):
                arg_location = arg0
            elif arg_axis is None and isinstance(arg0, Axis):
                arg_axis = arg0
                if len(args) > 1:
                    try:
                        arg_x_dir = Vector(args[1])
                    except Exception as exc:
                        raise TypeError(type_error_message) from exc
            elif arg_origin is None:
                try:
                    if len(args) == 1 and not any(
                        (arg_x_dir, arg_y_dir, passed_y_dir, passed_z_dir)
                    ):
                        arg_origin, single_arg_dirs = (
                            self._single_arg_as_origin_and_dirs(arg0)
                        )
                        if single_arg_dirs is not None:
                            arg_x_dir, arg_z_dir = single_arg_dirs
                    else:
                        arg_origin = Vector(arg0)

                    if arg_x_dir is None and len(args) > 1:
                        arg_x_dir = Vector(args[1]).normalized()
                    if len(args) > 2:
                        arg_z_dir = Vector(args[2]).normalized()
                except TypeError:
                    raise
                except Exception as exc:
                    raise TypeError(type_error_message) from exc

        x_dir = None
        y_dir = None
        z_dir = None
        if arg_face:
            if not arg_face.is_planar:
                raise ValueError("Planes can only be created from planar faces")
            if arg_origin is not None:
                warnings.warn(
                    "The origin parameter is ignored when creating a Plane from a Face",
                    stacklevel=2,
                )
            face_origin, face_x_dir, face_normal = _topology_hooks.planar_face_frame(
                arg_face
            )
            origin = Vector(face_origin)

            x_dir = Vector(arg_x_dir) if arg_x_dir else Vector(face_x_dir)
            x_dir = round(Vector(x_dir), 14)
            z_dir = round(Vector(face_normal), 14)
        elif arg_location:
            # the frame of the XY plane moved by the location
            trsf = arg_location._trsf
            origin = arg_location.position
            x_dir = round(Vector._of(*trsf.direction((1.0, 0.0, 0.0))), 14)
            # the normal is the cross product of the moved, unnormalised
            # surface derivatives: the first two columns of the linear part
            scale = trsf.scale
            column_x, column_y = (
                tuple(row[col] * scale for row in trsf.rotation) for col in (0, 1)
            )
            z_dir = round(Vector._of(*_cross(column_x, column_y)), 14)
        elif arg_axis:
            origin = arg_axis.position
            x_dir = Vector(arg_x_dir) if arg_x_dir is not None else None
            z_dir = arg_axis.direction
        elif arg_origin is not None:
            origin = Vector(arg_origin)
            x_dir = Vector(arg_x_dir) if arg_x_dir else None
            z_dir = Vector(arg_z_dir)
        else:
            raise TypeError(type_error_message)

        if passed_y_dir and passed_z_dir:
            raise TypeError("Specify either y_dir or z_dir, not both")

        if arg_y_dir is not None:
            if x_dir is None:
                raise ValueError("x_dir must be provided when y_dir is specified")
            if Vector(x_dir).length == 0.0:
                raise ValueError("x_dir must be non null")
            if Vector(arg_y_dir).length == 0.0:
                raise ValueError("y_dir must be non null")

            x_dir = Vector(x_dir).normalized()
            y_input = Vector(arg_y_dir).normalized()

            z_from_xy = x_dir.cross(y_input)
            if z_from_xy.length == 0.0:
                raise ValueError("x_dir and y_dir must not be parallel")

            z_dir = z_from_xy.normalized()
            y_dir = z_dir.cross(x_dir).normalized()
            x_dir = y_dir.cross(z_dir).normalized()
        else:
            if z_dir.length == 0.0:
                raise ValueError("z_dir must be non null")
            z_dir = z_dir.normalized()

            if x_dir is None:
                x_dir = Vector._of(*_default_x_dir(_unit(*z_dir._xyz())))
            else:
                if Vector(x_dir).length == 0.0:
                    raise ValueError("x_dir must be non null")
                x_dir = Vector(x_dir).normalized()

        self._origin = Vector(origin)._xyz()
        self._axes = _frame(z_dir._xyz(), x_dir._xyz())

    @classmethod
    def _of(cls, origin: _Triple, axes: tuple[_Triple, _Triple, _Triple]) -> Plane:
        """Plane from an origin and a right-handed unit frame, without checks"""
        plane = cls.__new__(cls)
        plane._origin, plane._axes = origin, axes
        return plane

    def _distance(self, point: Sequence[float]) -> float:
        """Unsigned distance from the plane to a point"""
        o, z = self._origin, self._axes[2]
        return abs(
            z[0] * (point[0] - o[0])
            + z[1] * (point[1] - o[1])
            + z[2] * (point[2] - o[2])
        )

    def offset(self, amount: float) -> Plane:
        """Move the Plane by amount in the direction of z_dir"""
        return Plane(
            origin=self.origin + self.z_dir * amount, x_dir=self.x_dir, z_dir=self.z_dir
        )

    def __copy__(self) -> Plane:
        """Return copy of self"""
        return Plane._of(self._origin, self._axes)

    def __deepcopy__(self, _memo) -> Plane:
        """Return deepcopy of self"""
        return Plane._of(self._origin, self._axes)

    def __eq__(self, other: object):
        """Are planes equal operator =="""
        if not isinstance(other, Plane):
            return NotImplemented
        return self._key() == other._key()

    def __hash__(self) -> int:
        """Hash of Plane"""
        return hash(self._key())

    def _key(self) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
        """Canonical key used for equality and hashing."""
        return (self.origin._key(), self.x_dir._key(), self.z_dir._key())

    def __neg__(self) -> Plane:
        """Reverse z direction of plane operator -"""
        return Plane(self.origin, self.x_dir, -self.z_dir)

    @overload
    def __mul__(self, other: _ShapeT) -> _ShapeT: ...
    @overload
    def __mul__(self, other: Location | Plane) -> Location: ...
    @overload
    def __mul__(self, other: Iterable[Location | Plane]) -> list[Location]: ...
    def __mul__(
        self, other: Location | Plane | Iterable[Location | Plane]
    ) -> Location | list[Location]:
        if isinstance(other, Location):
            return Location(self) * other
        if isinstance(other, Plane):
            return Location(self) * other.location
        if callable(getattr(other, "moved", None)):
            # a shape, iterable or not, is moved as a whole by its own __rmul__
            return NotImplemented
        try:
            others = list(other)
            if all(isinstance(other, Location | Plane) for other in others):
                return [
                    Location(self)
                    * (other.location if isinstance(other, Plane) else other)
                    for other in others
                ]
        except TypeError:  # not iterable
            pass
        return NotImplemented  # will try __rmul__ on other

    @overload
    def __rmul__(self, other: Location) -> Plane: ...
    @overload
    def __rmul__(self, other: Iterable[Location | Plane]) -> list[Plane]: ...
    def __rmul__(
        self, other: Location | Plane | Iterable[Location | Plane]
    ) -> Plane | list[Plane]:
        return apply_location_like(self, other)

    def __and__(self: Plane, other: Axis | Location | Plane | VectorLike | Shape):
        """intersect plane with other &"""
        return self.intersect(other)

    def __format__(self, spec) -> str:
        """Format Plane"""
        last_char = spec[-1] if spec else None
        if last_char in ("f", "g"):
            return f"({self.origin:{spec}}, {self.x_dir:{spec}}, {self.z_dir:{spec}})"

        return f"({tuple(self.origin)}, {tuple(self.x_dir)}, {tuple(self.z_dir)})"

    def __repr__(self) -> str:
        """Represent Plane"""
        return f"{type(self).__name__}{self:.{TOL_DIGITS}g}"

    def __str__(self) -> str:
        """Display Plane"""
        return (
            f"{type(self).__name__}: "
            f"(origin={self.origin:.{TOL_DIGITS}g}, "
            f"x_dir={self.x_dir:.{TOL_DIGITS}g}, "
            f"z_dir={self.z_dir:.{TOL_DIGITS}g})"
        )

    def reverse(self) -> Plane:
        """Reverse z direction of plane"""
        return -self

    @property
    def origin(self) -> Vector:
        """global position of local (0,0,0) point"""
        return Vector._of(*self._origin)

    @origin.setter
    def origin(self, value: VectorLike):
        """Set the Plane origin"""
        self._origin = Vector(value)._xyz()

    @property
    def z_dir(self) -> Vector:
        """Local Z direction normal to the plane."""
        return Vector._of(*self._axes[2])

    @property
    def x_dir(self) -> Vector:
        """Local X direction of the plane."""
        return Vector._of(*self._axes[0])

    @x_dir.setter
    def x_dir(self, direction: VectorLike):
        """Set the local X direction of the plane; z_dir is kept and the given
        direction is made perpendicular to it."""
        z = self._axes[2]
        x = _unit_cross_cross(
            z, _unit(*Vector(direction)._xyz(), what="x_dir"), "x_dir"
        )
        self._axes = (x, _unit_cross(z, x, "y_dir"), z)

    @property
    def y_dir(self) -> Vector:
        """Local Y direction of the plane."""
        return Vector._of(*self._axes[1])

    @y_dir.setter
    def y_dir(self, direction: VectorLike):
        """Set the local Y direction of the plane; z_dir is kept and the given
        direction is made perpendicular to it."""
        z = self._axes[2]
        x = _unit_cross(_unit(*Vector(direction)._xyz(), what="y_dir"), z, "x_dir")
        self._axes = (x, _unit_cross(z, x, "y_dir"), z)

    def shift_origin(self, locator: Axis | VectorLike | Vertex) -> Plane:
        """shift plane origin

        Creates a new plane with the origin moved within the plane to the given point
        or the intersection with an axis. The plane's x_dir and z_dir are unchanged.

        Args:
            locator (Axis | VectorLike | Vertex): A two-tuple specifies local x and y
                coordinates relative to this plane's origin. A three-tuple, Vector, or
                Vertex specifies a global point within the plane. An Axis specifies its
                intersection with the plane. A two-tuple was previously read as the
                global point (x, y, 0); for a transition period a FutureWarning is
                issued where that reading was valid and differs from the local one.

        Raises:
            ValueError: Vertex isn't within plane
            ValueError: Point isn't within plane
            ValueError: Axis doesn't intersect plane

        Returns:
            Plane: plane with new origin

        """
        if _is_vertex(locator):
            new_origin = Vector(locator)
            if not self.contains(new_origin):
                raise ValueError(f"{locator} is not located within plane")
        elif isinstance(locator, tuple) and len(locator) == 2:
            new_origin = self.from_local_coords(locator)
            # A two-tuple used to mean the global point (x, y, 0). Warn where
            # that reading was valid and lands somewhere else, so existing code
            # is told rather than silently moved. Remove after a release or two.
            global_point = Vector(locator)
            if (
                self.contains(global_point)
                and (global_point - new_origin).length > TOLERANCE
            ):
                warnings.warn(
                    f"shift_origin({locator}) now moves the origin in the plane's "
                    "local coordinates; it previously meant the global point "
                    f"{tuple(global_point)}. Pass a Vector or a three-tuple for a "
                    "global point.",
                    FutureWarning,
                    stacklevel=2,
                )
        elif isinstance(locator, (tuple, Vector)):
            new_origin = Vector(locator)
            if not self.contains(locator):
                raise ValueError(f"{locator} is not located within plane")
        elif isinstance(locator, Axis):
            intersection = self.intersect(locator)
            if not isinstance(intersection, Vector):
                raise ValueError(f"{locator} doesn't intersect the plane")
            new_origin = intersection
        else:
            raise TypeError(f"Invalid locate type: {type(locator)}")
        return Plane(origin=new_origin, x_dir=self.x_dir, z_dir=self.z_dir)

    def rotated(
        self,
        rotation: VectorLike = (0, 0, 0),
        ordering: Extrinsic | Intrinsic | None = None,
    ) -> Plane:
        """Returns a copy of this plane, rotated about its own axes

        The angles are about the plane's own x, y and z directions, not the
        world axes: ``Plane.XZ.rotated((0, 0, 90))`` turns the plane about its
        normal and leaves it in the XZ plane, with its x direction now along
        world Z. For a plane whose axes coincide with the world's, such as
        ``Plane.XY``, the two readings are the same. The origin of the plane is
        unaffected by the rotation.

        Rotations are done in order x, y, z. If you need a different order,
        specify ordering. e.g. Intrinsic.ZYX changes rotation to
        (z angle, y angle, x angle) and rotates in that order.

        Args:
            rotation (VectorLike, optional): (x angle, y angle, z angle), each
                about the plane's own direction of that name. Defaults to (0, 0, 0)
            ordering (Intrinsic |  Extrinsic, optional): order of rotations in
                Intrinsic or Extrinsic rotation mode. Defaults to Intrinsic.XYZ

        Returns:
            Plane: a copy of this plane rotated as requested.
        """

        if ordering is None:
            ordering = Intrinsic.XYZ

        # A rotation applied after the plane's own location acts in the
        # plane's frame, about its origin
        x_angle, y_angle, z_angle = Vector(rotation)  # not a geometric vector
        return Plane(self.location * Rotation((x_angle, y_angle, z_angle), ordering))

    def moved(self, loc: Location | Plane) -> Plane:
        """Change the position & orientation of a copy of self by applying a relative location

        Args:
            loc (Location | Plane): relative change

        Returns:
            Plane: relocated plane
        """
        if isinstance(loc, Plane):
            loc = loc.location
        return Plane(self.location * loc)

    def move(self, loc: Location | Plane) -> Plane:
        """Change the position & orientation of self by applying a relative location

        Args:
            loc (Location | Plane): relative change

        Returns:
            Plane: relocated self
        """
        moved = self.moved(loc)
        self._origin, self._axes = moved._origin, moved._axes
        return self

    def _forward_trsf(self) -> _Trsf:
        """Global to local coordinates"""
        return _frame_trsf(self._axes, self._origin, _IDENTITY3, _ORIGIN)

    def _reverse_trsf(self) -> _Trsf:
        """Local to global coordinates"""
        return _frame_trsf(_IDENTITY3, _ORIGIN, self._axes, self._origin)

    @property
    def forward_transform(self):
        """forward location transformation matrix"""
        return Matrix._from_trsf(self._forward_trsf())

    @property
    def reverse_transform(self):
        """reverse location transformation matrix"""
        return Matrix._from_trsf(self._reverse_trsf())

    @property
    def location(self) -> Location:
        """Return Location representing the origin and z direction"""
        return Location(self)

    def _to_from_local_coords(
        self, obj: VectorLike | Any | BoundBox, to_from: bool = True
    ):
        """_to_from_local_coords

        Reposition the object relative to this plane

        Args:
            obj (VectorLike |  Shape |  BoundBox): an object to reposition. Note that
            type Any refers to all topological classes.
            to_from (bool, optional): direction of transformation. Defaults to True (to).

        Raises:
            ValueError: Unsupported object type

        Returns:
            an object of the same type, but repositioned to local coordinates
        """

        trsf = self._forward_trsf() if to_from else self._reverse_trsf()

        if isinstance(obj, (tuple, Vector)):
            return Vector(obj).transform(Matrix._from_trsf(trsf))
        if isinstance(obj, BoundBox):
            extents = obj._extents()
            if extents is None:
                return BoundBox()
            # the corners holding the extremes differ between the two frames,
            # so all eight corners are transformed; the gap is kept
            low, high, gap = extents
            corners = [
                trsf.point(corner) for corner in itertools.product(*zip(low, high))
            ]
            return BoundBox._from_extents(
                (
                    tuple(map(min, *corners)),
                    tuple(map(max, *corners)),
                    gap,
                )
            )
        if _is_shape(obj):  # Shapes
            if obj.wrapped is None:
                raise ValueError(f"Unable to reposition an empty {type(obj).__name__}")
            return _topology_hooks.transformed_shape(obj, Matrix._from_trsf(trsf))
        raise ValueError(
            f"Unable to repositioned type {type(obj)} with respect to local coordinates"
        )

    def to_local_coords(self, obj: VectorLike | Any | BoundBox):
        """Reposition the object relative to this plane

        Args:
            obj: VectorLike |  Shape |  BoundBox an object to reposition. Note that
            type Any refers to all topological classes.

        Returns:
            an object of the same type, but repositioned to local coordinates

        """
        return self._to_from_local_coords(obj, True)

    def from_local_coords(self, obj: tuple | Vector | Any | BoundBox):
        """Reposition the object relative from this plane

        Args:
            obj: VectorLike |  Shape |  BoundBox an object to reposition. Note that
            type Any refers to all topological classes.

        Returns:
            an object of the same type, but repositioned to world coordinates

        """
        return self._to_from_local_coords(obj, False)

    def location_between(self, other: Plane) -> Location:
        """Return a location representing the translation from self to other"""

        return Location._from_trsf(
            _frame_trsf(other._axes, other._origin, self._axes, self._origin)
        )

    def contains(self, obj: VectorLike | Axis, tolerance: float = TOLERANCE) -> bool:
        """contains

        Is this point or Axis fully contained in this plane?

        Args:
            obj (VectorLike | Axis): point or Axis to  evaluate
            tolerance (float, optional): comparison tolerance. Defaults to TOLERANCE.

        Returns:
            bool: self contains point or Axis

        """
        if isinstance(obj, Axis):
            angle = _unit_angle(self._axes[2], _unit(*obj._direction))
            return_value = (
                self._distance(obj._position) <= tolerance
                and abs(pi / 2.0 - angle) <= tolerance
            )
        else:
            return_value = self._distance(Vector(obj)._xyz()) <= tolerance
        return return_value

    def _intersect_axis(self, axis: Axis) -> Axis | Vector | None:
        """Find intersection of this plane and an axis."""
        if self.contains(axis):
            return axis

        a, b, c = self._axes[2]
        o = self._origin
        p, d = axis._position, axis._direction
        along = a * d[0] + b * d[1] + c * d[2]
        if abs(along) < _ANGULAR_RESOLUTION:
            return None  # parallel to the plane and not in it
        offset = a * p[0] + b * p[1] + c * p[2] - (a * o[0] + b * o[1] + c * o[2])
        param = -offset / along
        return Vector._of(p[0] + param * d[0], p[1] + param * d[1], p[2] + param * d[2])

    def _intersect_plane(self, plane: Plane) -> Axis | Plane | None:
        """Find intersection of this plane and another plane."""
        if self.contains(plane.origin) and self.z_dir == plane.z_dir:
            return self

        line = _plane_plane_line(self, plane)
        if line is None:
            return None
        return Axis._of(*line)

    def _intersect_location(self, location: Location) -> Vector | Location | None:
        """Find intersection of this plane and a location."""
        location_plane = Plane(location)
        if not self.contains(location_plane.origin):
            return None
        if self.z_dir == location_plane.z_dir:
            return location
        return location_plane.origin

    @overload
    def intersect(self, vector: VectorLike) -> Vector | None:
        """Find intersection of plane and vector"""

    @overload
    def intersect(self, location: Location) -> Vector | Location | None:
        """Find intersection of plane and location"""

    @overload
    def intersect(self, axis: Axis) -> Vector | Axis | None:
        """Find intersection of plane and axis"""

    @overload
    def intersect(self, plane: Plane) -> Axis | Plane | None:
        """Find intersection of plane and plane"""

    @overload
    def intersect(self, shape: Shape) -> Shape | None:
        """Find intersection of plane and shape"""

    def intersect(self, *args, **kwargs):
        """Find intersection of plane and geometric object or shape"""

        axis, plane, vector, location, shape = _parse_intersect_args(*args, **kwargs)

        if axis is not None:
            return self._intersect_axis(axis)

        if plane is not None:
            return self._intersect_plane(plane)

        if vector is not None and self.contains(vector):
            return vector

        if location is not None:
            return self._intersect_location(location)

        if shape is not None:
            return shape.intersect(self)

        return None


CLASS_REGISTRY = {
    "Axis": Axis,
    "Color": Color,
    "Location": Location,
    "Plane": Plane,
    "Vector": Vector,
}


def to_align_offset(
    min_point: VectorLike,
    max_point: VectorLike,
    align: Align2D | Align3D,
    center: VectorLike | None = None,
) -> Vector:
    """Amount to move object to achieve the desired alignment"""
    align_offset = []

    if center is None:
        center = (Vector(min_point) + Vector(max_point)) / 2

    if align is None or align is Align.NONE:
        return Vector(0, 0, 0)
    if align is Align.MIN:
        return -Vector(min_point)
    if align is Align.MAX:
        return -Vector(max_point)
    if align is Align.CENTER:
        return -Vector(center)

    for alignment, min_coord, max_coord, center_coord in zip(
        map(Align, align),
        min_point,
        max_point,
        center,
    ):
        if alignment == Align.MIN:
            align_offset.append(-min_coord)
        elif alignment == Align.CENTER:
            align_offset.append(-center_coord)
        elif alignment == Align.MAX:
            align_offset.append(-max_coord)
        elif alignment == Align.NONE:
            align_offset.append(0)
    return Vector(*align_offset)


class NotAllLocationLikeError(TypeError):
    """Raised when an iterable contains objects that cannot be converted to Locations.

    The exception message lists the unique type names of the invalid objects.
    """

    def __init__(self, wrong_types: Iterable[Type[Any]]) -> None:
        super().__init__(", ".join(sorted(t.__name__ for t in set(wrong_types))))


def all_location_like(items: Iterable[Any]) -> list[Location | Plane]:
    """Returns the items as a list unless any of them is not an instance of `Location | Plane`.
    Otherwise raises `NotAllLocationLikeError`."""
    items = list(items)

    if wrong_types := set(
        cast(Type[Any], type(item))
        for item in items
        if not isinstance(item, Location | Plane)
    ):
        raise NotAllLocationLikeError(wrong_types)
    return items


class Movable(Protocol):
    """Something that can be repositioned by a Location or a Plane."""

    def moved(self, loc: Location | Plane) -> Any:
        """Return a copy of self moved to a relative location"""


MovableT = TypeVar("MovableT", bound=Movable)


def apply_location_like(
    obj: MovableT, other: Location | Plane | Iterable[Location | Plane]
) -> MovableT | list[MovableT]:
    """Position obj by a Location or Plane, or once per item of an iterable.

    Shared by the ``__rmul__`` of Plane and Shape so that ``Plane.XZ * shape``
    and ``[Pos(1), Pos(2)] * shape`` behave identically for both.

    Args:
        obj (MovableT): object to reposition
        other (Location | Plane | Iterable): where to put it

    Raises:
        TypeError: other is not location-like, or an iterable of location-like

    Returns:
        MovableT | list[MovableT]: the placed copy, or one per location
    """
    if isinstance(other, Location | Plane):
        return cast(MovableT, obj.moved(other))
    try:
        return [cast(MovableT, obj.moved(loc)) for loc in all_location_like(other)]
    except NotAllLocationLikeError as e:
        raise TypeError(f"{type(obj).__name__} cannot be multiplied by {e}") from e
    except TypeError:  # not iterable
        pass
    raise TypeError(
        f"{type(obj).__name__} cannot be multiplied by {type(other).__name__}"
    )
