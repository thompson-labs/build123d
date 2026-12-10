"""Run one model script and summarise the shapes it makes.

This file is executed by the interpreter of the environment under test, never
imported by the scoreboard itself, so it uses only the standard library and
build123d's public API. The same code therefore measures build123d on any
kernel.

Usage (normally called by ``run.py``)::

    python harness.py SCRIPT OUT_JSON

The script runs with ``__name__ == "__main__"`` and its own directory as the
working directory. Viewer modules (``ocp_vscode``, ``ocp_viewer``,
``tcv_screenshots``) are replaced by stand-ins that record what is shown.

Shapes are collected from two places:

* every module-level global that is a ``Shape``, a builder (``BuildPart``,
  ``BuildSketch``, ``BuildLine``, ``BuildSheet``; its result is used) or a
  list of shapes; keyed ``global:<name>``
* every argument to ``show``/``show_object``; keyed
  ``show[<call>]:<name>`` where ``<name>`` is the name passed to the viewer or
  the argument's position
"""

from __future__ import annotations

import io
import json
import math
import os
import platform
import sys
import time
import traceback
import types
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

#: The most shapes summarised per script; the rest are counted, not measured.
MAX_SHAPES = 400
#: How much of a script's own output is kept.
OUTPUT_TAIL = 2000
#: The day ``date.today()`` gives a script, so that what it makes from the
#: date (the title block of a ``TechnicalDrawing``) is the same on every run.
FIXED_DATE = (2026, 1, 1)

_VIEWER_NAMES = [
    "show",
    "show_object",
    "show_all",
    "show_clear",
    "reset_show",
    "save_screenshot",
    "set_port",
    "set_defaults",
    "reset_defaults",
    "set_colormap",
    "get_colormap",
    "Camera",
    "Collapse",
    "ColorMap",
    "Animation",
]


class _Viewer:
    """Stand-in for the viewer modules that remembers what was shown."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[tuple[str, object]]]] = []
        self.show_all_called = False

    def show(self, *objs, names=None, **_kwargs):
        named = []
        for i, obj in enumerate(objs):
            name = None
            if names is not None and i < len(names):
                name = names[i]
            named.append((str(name) if name is not None else str(i), obj))
        self.calls.append(("show", named))
        return None

    def show_object(self, obj=None, name=None, *_args, **_kwargs):
        self.calls.append(("show_object", [(str(name) if name else "0", obj)]))
        return None

    def show_all(self, *_args, **_kwargs):
        self.show_all_called = True
        return None

    def module(self, name: str) -> types.ModuleType:
        mod = types.ModuleType(name)
        stub = mock.MagicMock(name=name)
        for attr in _VIEWER_NAMES:
            setattr(mod, attr, getattr(stub, attr))
        mod.show = self.show
        mod.show_object = self.show_object
        mod.show_objects = self.show
        mod.show_all = self.show_all
        mod.__all__ = list(_VIEWER_NAMES)
        mod.__getattr__ = lambda attr: getattr(stub, attr)  # type: ignore[attr-defined]
        return mod


def _exception_record(exc: BaseException) -> dict:
    """Describe an exception: its class, ancestry, message and cause chain."""
    chain = []
    seen = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        chain.append(type(cur).__name__)
        cur = cur.__cause__ or cur.__context__
    tb = traceback.format_exception(type(exc), exc, exc.__traceback__)
    return {
        "type": type(exc).__name__,
        "module": type(exc).__module__,
        "mro": [c.__name__ for c in type(exc).__mro__],
        "chain": chain,
        "message": str(exc)[:2000],
        "traceback": "".join(tb)[-4000:],
    }


def _vec(v) -> list[float]:
    return [float(v.X), float(v.Y), float(v.Z)]


def _num(x) -> float | None:
    x = float(x)
    return x if math.isfinite(x) else None


class _Summariser:
    """Measure shapes with build123d's public API, one field at a time.

    A field that raises is recorded under ``errors`` with the exception, so a
    missing capability shows up against that field and the other fields are
    still measured.
    """

    def __init__(self, b3d: types.ModuleType) -> None:
        self.b3d = b3d
        self.Shape = b3d.Shape
        self.ShapeList = b3d.ShapeList
        self.builders = {
            getattr(b3d, name): attr
            for name, attr in (
                ("BuildPart", "part"),
                ("BuildSketch", "sketch"),
                ("BuildLine", "line"),
                ("BuildSheet", "sheet"),
            )
            if hasattr(b3d, name)
        }

    # -- what counts as a shape ---------------------------------------------

    def resolve(self, obj):
        """Return a shape, a list of shapes, or None for anything else."""
        if isinstance(obj, self.Shape):
            return obj
        for cls, attr in self.builders.items():
            if isinstance(obj, cls):
                try:
                    return getattr(obj, attr)
                except Exception as exc:  # the builder's result itself fails
                    return _Failed(exc)
        if isinstance(obj, (list, tuple, self.ShapeList)) and obj:
            if all(isinstance(o, self.Shape) for o in obj):
                return list(obj)
        return None

    # -- measuring ------------------------------------------------------------

    def summarise(self, obj) -> dict:
        start = time.perf_counter()
        if isinstance(obj, _Failed):
            out = {"kind": "builder", "errors": {"result": _exception_record(obj.exc)}}
        elif isinstance(obj, list):
            out = self._summarise_list(obj)
        elif obj is None:
            out = {"kind": "none"}
        else:
            out = self._summarise_shape(obj)
        out["time"] = round(time.perf_counter() - start, 6)
        return out

    def _field(self, out: dict, errors: dict, name: str, fn) -> None:
        try:
            out[name] = fn()
        except Exception as exc:
            errors[name] = _exception_record(exc)

    def _center(self, shape):
        try:
            c = shape.center(self.b3d.CenterOf.MASS)
        except TypeError:  # Vertex.center() takes no argument
            c = shape.center()
        return _vec(c)

    def _bbox(self, shape):
        bb = shape.bounding_box()
        return {"min": _vec(bb.min), "max": _vec(bb.max)}

    def _counts(self, shape) -> dict:
        return {
            "solids": len(shape.solids()),
            "shells": len(shape.shells()),
            "faces": len(shape.faces()),
            "wires": len(shape.wires()),
            "edges": len(shape.edges()),
            "vertices": len(shape.vertices()),
        }

    @staticmethod
    def _types(subshapes) -> dict:
        return dict(sorted(Counter(s.geom_type.name for s in subshapes).items()))

    @staticmethod
    def _edge_length(shape):
        # Summed over edges rather than read from ``length``, which means a
        # face's side for a Face and does not exist for a Solid.
        return _num(sum(e.length for e in shape.edges()))

    def _summarise_shape(self, shape) -> dict:
        out: dict = {"kind": "shape", "type": type(shape).__name__}
        errors: dict = {}
        f = self._field
        f(out, errors, "empty", lambda: bool(shape.is_empty))
        f(out, errors, "volume", lambda: _num(shape.volume))
        f(out, errors, "area", lambda: _num(shape.area))
        f(out, errors, "edge_length", lambda: self._edge_length(shape))
        f(out, errors, "center_of_mass", lambda: self._center(shape))
        f(out, errors, "bbox", lambda: self._bbox(shape))
        f(out, errors, "counts", lambda: self._counts(shape))
        f(out, errors, "face_types", lambda: self._types(shape.faces()))
        f(out, errors, "edge_types", lambda: self._types(shape.edges()))
        f(out, errors, "valid", lambda: bool(shape.is_valid))
        if errors:
            out["errors"] = errors
        return out

    def _summarise_list(self, shapes: list) -> dict:
        """A list of shapes, measured item by item and added up."""
        items = [self._summarise_shape(s) for s in shapes]
        out: dict = {"kind": "list", "type": "list", "items": len(items)}
        errors: dict = {}
        for item in items:
            for key, err in item.get("errors", {}).items():
                errors.setdefault(key, err)

        def total(key):
            vals = [i[key] for i in items if i.get(key) is not None]
            return _num(sum(vals)) if len(vals) == len(items) else None

        for key in ("volume", "area", "edge_length"):
            if key not in errors:
                out[key] = total(key)
        boxes = [i["bbox"] for i in items if "bbox" in i]
        if boxes and "bbox" not in errors:
            out["bbox"] = {
                "min": [min(b["min"][k] for b in boxes) for k in range(3)],
                "max": [max(b["max"][k] for b in boxes) for k in range(3)],
            }
        if "counts" not in errors:
            counts: Counter = Counter()
            for i in items:
                counts.update(i.get("counts", {}))
            out["counts"] = dict(counts)
        for key in ("face_types", "edge_types"):
            if key not in errors:
                c: Counter = Counter()
                for i in items:
                    c.update(i.get(key, {}))
                out[key] = dict(sorted(c.items()))
        if "valid" not in errors:
            out["valid"] = all(i.get("valid", False) for i in items)
        if errors:
            out["errors"] = errors
        return out


class _Failed:
    def __init__(self, exc: BaseException) -> None:
        self.exc = exc


def _kernel_modules() -> list[str]:
    """Which known kernel bindings build123d pulled in."""
    return sorted(
        name for name in ("OCP", "solidcore_py", "solidcore") if name in sys.modules
    )


def _freeze_today() -> None:
    """Make ``datetime.date.today()`` return :data:`FIXED_DATE`, for build123d
    and the script alike: ``date`` becomes a subclass whose ``today`` is
    fixed, before anything imports it."""
    import datetime

    class _Date(datetime.date):
        @classmethod
        def today(cls):
            return cls(*FIXED_DATE)

    _Date.__name__ = _Date.__qualname__ = "date"
    _Date.__module__ = "datetime"
    datetime.date = _Date


def main(argv: list[str]) -> int:
    script, out_path = os.path.abspath(argv[1]), argv[2]
    record: dict = {"script": script}
    _freeze_today()

    viewer = _Viewer()
    for name in ("ocp_vscode", "ocp_viewer", "tcv_screenshots"):
        sys.modules[name] = viewer.module(name)

    # Import build123d before the clock starts, so the script time is the
    # model's alone.
    t0 = time.perf_counter()
    try:
        import build123d as b3d
    except Exception as exc:  # the environment itself is broken
        record["status"] = "exception"
        record["exception"] = _exception_record(exc)
        record["phase"] = "import"
        _write(out_path, record)
        return 0
    record["import_time"] = round(time.perf_counter() - t0, 6)
    record["env"] = {
        "python": platform.python_version(),
        "build123d": getattr(b3d, "__version__", None),
        "kernel_modules": _kernel_modules(),
    }

    os.chdir(os.path.dirname(script))
    # Import the script's neighbours, not the scoreboard's own modules.
    sys.path[0] = os.path.dirname(script)
    sys.argv = [script]
    g: dict = {"__name__": "__main__", "__file__": script, "__builtins__": __builtins__}
    stdout, stderr = io.StringIO(), io.StringIO()
    t0 = time.perf_counter()
    try:
        with open(script, encoding="utf-8") as fh:
            code = compile(fh.read(), script, "exec")
        with redirect_stdout(stdout), redirect_stderr(stderr):
            exec(code, g)  # pylint: disable=exec-used
        record["status"] = "ok"
    except SystemExit as exc:
        record["status"] = "ok" if exc.code in (0, None) else "exception"
        if record["status"] != "ok":
            record["exception"] = _exception_record(exc)
    except BaseException as exc:  # pylint: disable=broad-except
        record["status"] = "exception"
        record["exception"] = _exception_record(exc)
    record["exec_time"] = round(time.perf_counter() - t0, 6)
    record["stdout_tail"] = stdout.getvalue()[-OUTPUT_TAIL:]
    record["stderr_tail"] = stderr.getvalue()[-OUTPUT_TAIL:]

    if record["status"] == "ok":
        t0 = time.perf_counter()
        record["shapes"], record["shapes_not_measured"] = _collect(
            _Summariser(b3d), g, viewer
        )
        record["summary_time"] = round(time.perf_counter() - t0, 6)
    record["kernel_modules_after"] = _kernel_modules()
    try:
        import resource  # not on Windows

        rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        record["max_rss_mb"] = round(rss_kb / (1024 * 1024 if sys.platform == "darwin" else 1024), 1)
    except ImportError:
        pass
    _write(out_path, record)
    return 0


def _collect(summ: _Summariser, g: dict, viewer: _Viewer) -> tuple[dict, int]:
    wanted: list[tuple[str, object]] = []
    for name, value in list(g.items()):
        if name.startswith("_") or isinstance(value, (types.ModuleType, type)):
            continue
        resolved = summ.resolve(value)
        if resolved is not None:
            wanted.append((f"global:{name}", resolved))
    for call_no, (_kind, args) in enumerate(viewer.calls):
        for name, value in args:
            resolved = summ.resolve(value)
            if resolved is not None:
                wanted.append((f"show[{call_no}]:{name}", resolved))

    shapes: dict = {}
    cache: dict[int, dict] = {}
    for key, obj in wanted[:MAX_SHAPES]:
        # Lists are rebuilt by resolve(), so key the cache on their members.
        ident = id(obj) if not isinstance(obj, list) else hash(tuple(map(id, obj)))
        if ident not in cache:
            cache[ident] = summ.summarise(obj)
        shapes[key] = cache[ident]
    return shapes, max(0, len(wanted) - MAX_SHAPES)


def _write(path: str, record: dict) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=1, sort_keys=True)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
