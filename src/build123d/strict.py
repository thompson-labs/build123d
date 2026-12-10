"""
build123d strict mode

name: strict.py

desc:
    An opt-in check on the results of modelling operations. Off by default,
    so nothing changes unless it is asked for, with
    ``build123d.set_strict(True)`` or the environment variable
    ``BUILD123D_STRICT=1`` (read when build123d is imported).

    In strict mode a boolean, a solid or face operation (fillet, chamfer,
    extrude, revolve, loft, sweep, offset, shell, thicken, split, clean, ...)
    or a builder step that returns

    - an empty shape where its inputs show the result cannot be empty, or
    - a shape the kernel's validity check finds a defect in

    raises :class:`UnexpectedEmptyError` or :class:`InvalidResultError`
    (both :class:`StrictModeError`, a ``KernelError``) naming the operation,
    instead of returning the shape.

    Only the outermost checked call checks: an operation made of others (a
    builder step made of a fuse and a clean) checks its own result once.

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

import functools
import os
import threading
from collections.abc import Callable, Iterable, Iterator
from typing import Any, TypeVar

from solidcore_py import EmptyResultError, KernelDefectError, KernelError

__all__ = [
    "InvalidResultError",
    "StrictModeError",
    "UnexpectedEmptyError",
    "is_strict",
    "set_strict",
    "strict_mode",
]

ENVIRONMENT_VARIABLE = "BUILD123D_STRICT"

# The validity check strict mode runs on each body of a result
CHECK_LEVEL = "geometry"

# How many vertices of an operand are classified when deciding whether a cut
# or an intersection may be empty
_MOST_VERTICES = 64


def _from_environment() -> bool:
    value = os.environ.get(ENVIRONMENT_VARIABLE, "").strip().lower()
    return value not in ("", "0", "false", "no", "off")


_enabled = _from_environment()
_local = threading.local()


def set_strict(enabled: bool = True) -> None:
    """Turn strict mode on or off for the whole process

    Args:
        enabled (bool, optional): check the results of operations. Defaults
            to True.
    """
    global _enabled  # pylint: disable=global-statement
    _enabled = bool(enabled)


def is_strict() -> bool:
    """Is strict mode on"""
    return _enabled


class strict_mode:  # pylint: disable=invalid-name
    """A context manager that sets strict mode for a block and restores the
    previous setting after it

    Example::

        with strict_mode():
            part = box - cylinder   # raises if the cut fails silently
    """

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self._before = _enabled

    def __enter__(self) -> strict_mode:
        self._before = _enabled
        set_strict(self.enabled)
        return self

    def __exit__(self, *exc: Any) -> None:
        set_strict(self._before)


class StrictModeError(KernelError):
    """A result strict mode refuses. ``operation`` names the operation."""


class UnexpectedEmptyError(StrictModeError, EmptyResultError):
    """An operation returned an empty shape where its inputs show the result
    cannot be empty."""


class InvalidResultError(StrictModeError, KernelDefectError):
    """An operation returned a shape the kernel's validity check finds a
    defect in. ``detail`` holds the check's report."""


def _empty_error(operation: str) -> UnexpectedEmptyError:
    error = UnexpectedEmptyError(
        f"{operation} returned an empty shape from inputs that are not empty"
        " [strict mode]"
    )
    error.operation = operation
    error.kind = "UnexpectedEmpty"
    error.detail = "the result holds nothing where the inputs show it cannot be empty"
    error.remedy = "report"
    return error


def _invalid_error(operation: str, report: str) -> InvalidResultError:
    error = InvalidResultError(
        f"{operation} returned a shape that is not valid [strict mode]: {report}"
    )
    error.operation = operation
    error.kind = "InvalidResult"
    error.detail = report
    error.remedy = "report"
    return error


# ---- what is checked ----


def _shapes(value: Any) -> Iterator[Any]:
    """The Shapes in a result or an argument: a Shape, or Shapes in a list or
    tuple (one level of nesting, as ``Keep.BOTH`` returns a pair)"""
    from build123d.topology.shape_core import Shape

    if isinstance(value, Shape):
        yield value
    elif isinstance(value, (list, tuple)):
        for item in value:
            if isinstance(item, Shape):
                yield item
            elif isinstance(item, (list, tuple)):
                yield from (i for i in item if isinstance(i, Shape))


def _all_empty(values: Iterable[Any]) -> bool:
    return all(shape.is_empty for value in values for shape in _shapes(value))


# Kernel bodies already found valid, by kernel id, with a body placing each
# so that the id is not reused while it is remembered. A body and its moved
# copies share a kernel body, and a builder step checks again what the
# operation inside it returned.
_FOUND_VALID: dict[int, Any] = {}
_MOST_REMEMBERED = 256


def _defect(shape: Any) -> str | None:
    """The kernel's report on the first body of a shape it finds a defect in,
    or None"""
    from build123d.topology import _kernel as kernel

    if shape.is_empty:
        return None
    seen: set[int] = set()
    for value in kernel.top_level(shape.wrapped):
        if isinstance(value, kernel.Body):
            body = value
        elif isinstance(value, kernel.VIEWS):
            body = value.body
        else:
            continue  # curves, wires and points carry no topology to check
        key = body.kernel_id
        if key in seen or key in _FOUND_VALID:
            continue
        seen.add(key)
        report = body.check(CHECK_LEVEL)
        if not report.valid:
            return report.text.strip() or f"{report.failures} check(s) failed"
        _FOUND_VALID[key] = body
        if len(_FOUND_VALID) > _MOST_REMEMBERED:
            del _FOUND_VALID[next(iter(_FOUND_VALID))]
    return None


def _check(operation: str, result: Any, inputs_empty: bool, empty_ok: Any) -> None:
    """Raise if ``result`` is empty where it cannot be, or not valid

    Args:
        operation: the name the error carries
        result: what the operation returned
        inputs_empty: were the operation's Shape arguments all empty
        empty_ok: True when an empty result needs no explanation, False when
            it is never right from inputs that are not all empty, or a
            callable that says whether an empty result is possible
    """
    shapes = list(_shapes(result))
    if not shapes or all(shape.is_empty for shape in shapes):
        if empty_ok is True:
            return
        if inputs_empty:
            return
        if callable(empty_ok) and empty_ok():
            return
        raise _empty_error(operation)
    for shape in shapes:
        report = _defect(shape)
        if report is not None:
            raise _invalid_error(operation, report)


def _vertices(shape: Any) -> list[tuple[float, float, float]]:
    points = [tuple(v) for v in shape.vertices()[:_MOST_VERTICES]]
    return [(float(x), float(y), float(z)) for x, y, z in points]


def _solid_bodies(shape: Any) -> list[Any] | None:
    """The bodies of a shape's solids, or None when it is not all solids"""
    if shape.is_empty:
        return []
    solids = shape.solids()
    if not solids or len(shape.faces()) != sum(len(s.faces()) for s in solids):
        return None
    return [s.wrapped for s in solids]


def _outside_all(point: Any, shapes: list[Any]) -> bool:
    """Is a point clear of every shape: outside each one's box, or outside
    each one's solids when it is made of solids"""
    for shape in shapes:
        if shape.is_empty:
            continue
        box = shape.bounding_box()
        if _near_box(box, point):
            bodies = _solid_bodies(shape)
            if bodies is None:
                return False
            if any(body.classify_point(point) != "outside" for body in bodies):
                return False
    return True


def _near_box(box: Any, point: Any, tolerance: float = 1e-6) -> bool:
    """Is a point inside a bounding box or within ``tolerance`` of it"""
    return all(
        lo - tolerance <= p <= hi + tolerance
        for p, lo, hi in zip(point, tuple(box.min), tuple(box.max))
    )


def _inside_any(point: Any, shapes: list[Any]) -> bool:
    """Is a point strictly inside a solid of one of the shapes"""
    for shape in shapes:
        bodies = _solid_bodies(shape)
        if not bodies:
            continue
        if any(body.classify_point(point) == "inside" for body in bodies):
            return True
    return False


def cut_may_be_empty(args: list[Any], tools: list[Any]) -> bool:
    """Can ``args`` less ``tools`` be empty: False when a vertex of an
    argument lies clear of every tool, for then material around it is left"""
    tools = [t for t in tools if not t.is_empty]
    for arg in args:
        if arg.is_empty:
            continue
        if not tools:
            return False
        if any(_outside_all(p, tools) for p in _vertices(arg)):
            return False
    return True


def intersection_may_be_empty(args: list[Any], tools: list[Any]) -> bool:
    """Can the common part of ``args`` and ``tools`` be empty: False when a
    vertex of one side lies strictly inside a solid of the other"""
    args = [a for a in args if not a.is_empty]
    tools = [t for t in tools if not t.is_empty]
    if not args or not tools:
        return True
    for these, those in ((args, tools), (tools, args)):
        for shape in these:
            if any(_inside_any(p, those) for p in _vertices(shape)):
                return False
    return True


# ---- the decorator ----

_F = TypeVar("_F", bound=Callable[..., Any])


def checked(
    operation: str | Callable[..., str],
    *,
    empty_ok: bool | Callable[..., bool] = False,
    result: Callable[..., Any] | None = None,
) -> Callable[[_F], _F]:
    """Check what a method returns, when strict mode is on

    Args:
        operation: the name the error carries, or a function of the call's
            arguments that gives it
        empty_ok: True when the operation may return nothing (a split that
            keeps one side), or a function of the call's arguments that says
            whether an empty result is possible
        result: a function of the call's arguments that gives the shape to
            check, for methods that return None (a builder step)
    """

    def decorate(method: _F) -> _F:
        @functools.wraps(method)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if not _enabled or getattr(_local, "depth", 0):
                return method(*args, **kwargs)
            _local.depth = 1
            try:
                inputs_empty = _all_empty(list(args) + list(kwargs.values()))
                returned = method(*args, **kwargs)
                name = operation(*args, **kwargs) if callable(operation) else operation
                ok: Any = empty_ok
                if callable(empty_ok):
                    ok = functools.partial(empty_ok, *args, **kwargs)
                value = returned if result is None else result(*args, **kwargs)
                _check(name, value, inputs_empty, ok)
            finally:
                _local.depth = 0
            return returned

        return wrapper  # type: ignore[return-value]

    return decorate


# ---- the operations checked ----


def _boolean_name(_shape: Any, _args: Any, _tools: Any, operation: str) -> str:
    return operation


def _boolean_may_be_empty(_shape: Any, args: Any, tools: Any, operation: str) -> bool:
    args, tools = list(_shapes(list(args))), list(_shapes(list(tools)))
    if operation == "cut":
        return cut_may_be_empty(args, tools)
    if operation == "intersect":
        return intersection_may_be_empty(args, tools)
    return False  # a fusion of shapes that are not all empty holds something


boolean = checked(_boolean_name, empty_ok=_boolean_may_be_empty)
"""The check on ``Shape._bool_op``: fuse, cut and intersect"""


def _mode(kwargs: dict[str, Any]) -> Any:
    from build123d.build_enums import Mode

    return kwargs.get("mode", Mode.ADD)


def _step_name(builder: Any, *_objects: Any, **kwargs: Any) -> str:
    return f"{type(builder).__name__} ({_mode(kwargs)})"


def _step_may_be_empty(builder: Any, *objects: Any, **kwargs: Any) -> bool:
    from build123d.build_enums import Mode
    from build123d.topology import Compound

    mode = _mode(kwargs)
    if mode == Mode.PRIVATE:
        return True
    product = builder._shape  # pylint: disable=protected-access
    added = [
        obj
        for obj in objects
        if isinstance(obj, product)
        or (isinstance(obj, Compound) and obj.get_type(product))
    ]
    before = builder.obj_before
    if mode == Mode.SUBTRACT:
        return before is None or cut_may_be_empty([before], added)
    if mode == Mode.INTERSECT:
        return before is None or intersection_may_be_empty([before], added)
    if mode == Mode.ADD and before is not None and not before.is_empty:
        return False
    return _all_empty(added)


builder_step = checked(
    _step_name,
    empty_ok=_step_may_be_empty,
    result=lambda builder, *_a, **_k: builder._obj,  # pylint: disable=protected-access
)
"""The check on a builder's step, ``Builder._add_to_context``"""
