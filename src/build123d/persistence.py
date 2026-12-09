"""
build123d pickle support

name: persistence.py
by:   Jojain & bernhard-42
date: September 8th, 2023

desc:
    This python module enables build123d objects to be pickled.

license:

    Copyright 2023 Jojain & bernhard-42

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

import copyreg
import struct
from typing import Any

import numpy as np

from build123d.geometry import Location
from build123d.topology._kernel import Chain, Group, Point, sc

# The bytes of a kernel value: this header, then the value. Each value is a
# one-byte tag and its fields; bodies are the kernel's .smb bytes with their
# pending placement, so a placed body keeps its location.
_MAGIC = b"b3d-kernel-value\x01"

_BODY, _CURVE, _POINT, _GROUP, _CHAIN, _WIRE = b"B", b"C", b"P", b"G", b"H", b"W"
_VIEWS = {b"F": sc.Face, b"E": sc.Edge, b"V": sc.Vertex, b"S": sc.Shell}
_VIEW_TAGS = {cls: tag for tag, cls in _VIEWS.items()}
_VIEW_LISTS = {
    sc.Face: "faces",
    sc.Edge: "edges",
    sc.Vertex: "vertices",
    sc.Shell: "shells",
}


def _restore_body(data: bytes, placement: Any) -> Any:
    """A body from its kernel bytes and its pending placement"""
    # pylint: disable=protected-access
    return sc._core._restore_body(data, placement)


class _Writer:
    def __init__(self) -> None:
        self.parts: list[bytes] = []

    def raw(self, data: bytes) -> None:
        self.parts.append(struct.pack("<Q", len(data)))
        self.parts.append(data)

    def placement(self, matrix: Any) -> None:
        if matrix is None:
            self.parts.append(b"\x00")
        else:
            self.parts.append(b"\x01")
            self.parts.append(np.asarray(matrix, dtype="<f8").reshape(16).tobytes())

    def count(self, n: int) -> None:
        self.parts.append(struct.pack("<I", n))

    def value(self, value: Any) -> None:
        if isinstance(value, sc.Body):
            _restore, (data, placement) = value.__reduce__()
            self.parts.append(_BODY)
            self.raw(data)
            self.placement(placement)
        elif isinstance(value, sc.Curve):
            self.parts.append(_CURVE)
            self.raw(sc.curve_to_bytes(value))
        elif isinstance(value, Point):
            self.parts.append(_POINT)
            self.parts.append(np.asarray(value.base, dtype="<f8").tobytes())
            self.placement(value.placement)
        elif isinstance(value, Group):
            self.parts.append(_GROUP)
            self.placement(value.placement)
            self.count(len(value.items))
            for item in value.items:
                self.value(item)
        elif isinstance(value, Chain):
            self.parts.append(_CHAIN)
            self.count(len(value))
            for item in value:
                self.value(item)
        elif isinstance(value, sc.Wire):
            self.parts.append(_WIRE)
            self.count(len(value.curves))
            for curve in value.curves:
                self.value(curve)
        elif type(value) in _VIEW_TAGS:
            self.parts.append(_VIEW_TAGS[type(value)])
            self.count(value.index)
            self.value(value.body)
        else:
            raise TypeError(f"Unable to serialize {type(value).__name__}")


class _Reader:
    def __init__(self, data: bytes) -> None:
        self.data = memoryview(data)
        self.at = 0

    def take(self, size: int) -> bytes:
        if self.at + size > len(self.data):
            raise ValueError("truncated kernel value")
        chunk = bytes(self.data[self.at : self.at + size])
        self.at += size
        return chunk

    def raw(self) -> bytes:
        (size,) = struct.unpack("<Q", self.take(8))
        return self.take(size)

    def placement(self) -> Any:
        if self.take(1) == b"\x00":
            return None
        return np.frombuffer(self.take(128), dtype="<f8").reshape(4, 4).tolist()

    def count(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def value(self) -> Any:
        tag = self.take(1)
        if tag == _BODY:
            data = self.raw()
            return _restore_body(data, self.placement())
        if tag == _CURVE:
            return sc.curve_from_bytes(self.raw())
        if tag == _POINT:
            base = np.frombuffer(self.take(24), dtype="<f8").tolist()
            return Point(*base, self.placement())
        if tag == _GROUP:
            placement = self.placement()
            items = [self.value() for _ in range(self.count())]
            return Group(items, placement)
        if tag == _CHAIN:
            return Chain(self.value() for _ in range(self.count()))
        if tag == _WIRE:
            return sc.Wire([self.value() for _ in range(self.count())])
        if tag in _VIEWS:
            index = self.count()
            body = self.value()
            return _view_of(body, _VIEWS[tag], index)
        raise ValueError(f"unknown kernel value tag {tag!r}")


def _view_of(body: Any, cls: type, index: int) -> Any:
    """The face, edge, vertex or shell of a body with this index"""
    for view in getattr(body, _VIEW_LISTS[cls])():
        if view.index == index:
            return view
    raise ValueError(f"the body has no {cls.__name__.lower()} {index}")


def serialize_shape(shape: Any) -> bytes:
    """
    Serialize a kernel value (a shape's ``wrapped``) to bytes; this method can
    be used to provide a custom serialization algo for pickle

    A Shape may be given in place of its value.
    """
    value = getattr(shape, "wrapped", shape)
    writer = _Writer()
    writer.parts.append(_MAGIC)
    writer.value(value)
    return b"".join(writer.parts)


def deserialize_shape(buffer: bytes) -> Any:
    """
    This does the opposite as serialize, it construct a kernel value from bytes.
    """
    reader = _Reader(buffer)
    if reader.take(len(_MAGIC)) != _MAGIC:
        raise ValueError("not a serialized kernel value")
    value = reader.value()
    if reader.at != len(reader.data):
        raise ValueError("unexpected bytes after the kernel value")
    return value


def serialize_location(location: Location) -> bytearray:
    """
    Serialize a Location, this method can be used to provide a custom
    serialization algo for pickle

    The translation and the rotation (as a quaternion) are written as single
    precision floats.
    """
    # pylint: disable=protected-access
    matrix = np.asarray(location._matrix, dtype=float)
    translation = matrix[:3, 3]
    x, y, z, w = _quaternion(matrix[:3, :3])

    buffer = bytearray()
    for value in (*translation, x, y, z, w):
        buffer.extend(struct.pack("f", float(value)))
    return buffer


def deserialize_location(buffer: bytes) -> Location:
    """
    This does the opposite as serialize, it construct a Location from bytes.
    """
    values = [v for (v,) in struct.iter_unpack("f", buffer)]
    tx, ty, tz, x, y, z, w = values[:7]
    norm = np.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    matrix = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), tx],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), ty],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), tz],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    return Location._from_matrix(matrix.tolist())  # pylint: disable=protected-access


def _quaternion(rotation: np.ndarray) -> tuple[float, float, float, float]:
    """The unit quaternion (x, y, z, w) of a rotation matrix"""
    m = rotation
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = 2.0 * np.sqrt(trace + 1.0)
        q = (
            (m[2, 1] - m[1, 2]) / s,
            (m[0, 2] - m[2, 0]) / s,
            (m[1, 0] - m[0, 1]) / s,
            s / 4,
        )
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = (
            s / 4,
            (m[0, 1] + m[1, 0]) / s,
            (m[0, 2] + m[2, 0]) / s,
            (m[2, 1] - m[1, 2]) / s,
        )
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = (
            (m[0, 1] + m[1, 0]) / s,
            s / 4,
            (m[1, 2] + m[2, 1]) / s,
            (m[0, 2] - m[2, 0]) / s,
        )
    else:
        s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = (
            (m[0, 2] + m[2, 0]) / s,
            (m[1, 2] + m[2, 1]) / s,
            s / 4,
            (m[1, 0] - m[0, 1]) / s,
        )
    return tuple(float(c) for c in q)  # type: ignore[return-value]


def reduce_shape(shape: Any) -> tuple:
    """Special function used by pickle to serialize or deserialize kernel values"""
    return (deserialize_shape, (serialize_shape(shape),))


def reduce_location(location: Location) -> tuple:
    """Special function used by pickle to serialize or deserialize Locations"""
    return (deserialize_location, (bytes(serialize_location(location)),))


def modify_copyreg():
    """
    Modify the copyreg so that pickle knows what to look for when it tries to
    pickle a kernel value

    Bodies, curves, points and compounds pickle on their own; this registers
    the faces, edges, vertices and shells of bodies, and wires, which do not.
    """
    for cls in (sc.Face, sc.Edge, sc.Vertex, sc.Shell, sc.Wire):
        copyreg.pickle(cls, reduce_shape)
