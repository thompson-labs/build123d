# SPDX-License-Identifier: Apache-2.0
"""Exceptions raised by solidcore_py.

Every failure of a kernel call is a :class:`KernelError`. The subclass says what a caller can
do about it; the attributes carry the kernel's own description of the failure as data:

``operation``
    The binding call that failed (``"fillet"``, ``"cut"``, ...).
``kind``
    The kernel operation layer's name for the failure (``"TooLarge"``, ``"NoRoom"``, ...).
``detail``
    The kernel's plain statement of the failure.
``code``, ``routine``, ``error_class``
    The kernel's stable error code, the kernel routine that failed and the kernel's class of the
    error (``"refusal"``, ``"defect"``, ``"port_failure"``, ``"unclassed"``); ``None`` when the
    failure was decided before or outside a kernel routine.
``remedy``
    What to do about it: ``"resize"``, ``"change_input"``, ``"unsupported"``, ``"more_fuel"``,
    ``"report"`` or ``None`` when the kernel names no way out.
``fit``
    For ``remedy == "resize"`` when the kernel computed it, the size that builds, as a dict with
    ``size``, ``measure`` (``"radius"``, ``"distance"``, ``"wall"``, ...), ``bound``
    (``"at_most"`` or ``"at_least"``), ``inclusive`` and ``edge`` (the index of the edge it
    sizes, when it names one); otherwise ``None``.
``change``
    For ``remedy == "change_input"``, which part of the input to change.
``edge``
    The index of the edge the failure is about, when the kernel names one (an edge that cannot
    be blended, or one a blend runs on into); otherwise ``None``.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "KernelError",
    "KernelArgumentError",
    "KernelRefusalError",
    "KernelGapError",
    "KernelDefectError",
    "EmptyResultError",
]


class KernelError(RuntimeError):
    """A failure reported by the kernel or by this binding on its behalf."""

    operation: str | None = None
    kind: str | None = None
    detail: str | None = None
    code: int | None = None
    routine: str | None = None
    error_class: str | None = None
    remedy: str | None = None
    fit: dict[str, Any] | None = None
    change: str | None = None
    edge: int | None = None


class KernelArgumentError(KernelError, ValueError):
    """An argument was refused before the kernel ran: not finite, out of range, or an index
    or sub-shape that does not belong to the body it is used with."""


class KernelRefusalError(KernelError):
    """The geometry cannot be built as asked. ``remedy`` and ``fit`` say how to ask instead."""


class KernelGapError(KernelError, NotImplementedError):
    """The kernel (or this binding) does not support the request. Never a wrong answer: a
    request outside what is supported raises this instead of approximating."""


class KernelDefectError(KernelError):
    """The kernel is at fault: the input should have worked. Worth reporting with the input."""


class EmptyResultError(KernelError):
    """The operation succeeded but its result holds no material."""
