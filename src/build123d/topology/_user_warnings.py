"""
build123d topology

name: _user_warnings.py

desc:
    Warnings about a call whose result is not fully defined by its
    arguments, shown at the line of the caller's own code that made the
    call, however deep in build123d the warning is decided.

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

import math
import os
import sys
import threading
import warnings
from collections.abc import Iterator
from contextlib import contextmanager

_PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep

_state = threading.local()


def _caller_stacklevel() -> int:
    """The ``stacklevel`` of the first frame outside build123d, counted from
    the function that calls ``warnings.warn``"""
    frame = sys._getframe(1)  # pylint: disable=protected-access
    level = 1
    while frame is not None and os.path.abspath(frame.f_code.co_filename).startswith(
        _PACKAGE
    ):
        frame = frame.f_back
        level += 1
    return level


def warn_user(message: str) -> None:
    """A UserWarning, shown at the caller's line outside build123d"""
    warnings.warn(message, UserWarning, stacklevel=_caller_stacklevel())


def warn_chamfer_sides(
    length: float, length2: float | None, reference: str, sides: str = "face"
) -> None:
    """Warn that an asymmetric chamfer without a reference puts its lengths
    on sides the arguments do not choose

    Nothing is said for a symmetric chamfer, or inside
    :func:`chamfer_sides_warned`, where the caller has already warned.

    Args:
        length: the length measured along the reference
        length2: the other length, None for a symmetric chamfer
        reference: the name of the argument that chooses the side
        sides: what the lengths are measured along, "face" or "edge"
    """
    if length2 is None or math.isclose(length, length2, rel_tol=1e-9, abs_tol=0.0):
        return
    if getattr(_state, "warned", 0):
        return
    warn_user(
        f"chamfer lengths {length:g} and {length2:g} were given without"
        f" {'an' if reference[0] in 'aeiou' else 'a'} {reference}, so which"
        f" {sides} gets which length is not defined: it"
        f" follows the kernel's {sides} order, which may differ from"
        f" OpenCASCADE-based build123d. To choose, pass {reference}= the {sides}"
        f" along which {length:g} is measured."
    )


@contextmanager
def chamfer_sides_warned() -> Iterator[None]:
    """Within this, :func:`warn_chamfer_sides` says nothing: the caller has
    warned once for the whole call"""
    _state.warned = getattr(_state, "warned", 0) + 1
    try:
        yield
    finally:
        _state.warned -= 1
