"""Triage markers for the solidcore port, and a per-test outcome report.

Markers (registered in pyproject.toml):

``@pytest.mark.kernel_gap("gap-id", reason="...")``
    The kernel cannot do this yet. ``gap-id`` names the missing capability,
    the same name the port's ``KernelGapError`` uses where it can.
``@pytest.mark.occt_only(reason="...")``
    The test checks something that only exists in OpenCASCADE (an OCP
    object, a BREP file).
``@pytest.mark.differs_valid(reason="...")``
    The port gives a correct answer in a different form and the test has
    been adjusted to accept it. Documentation only: the test must pass.

When build123d runs on a kernel other than OpenCASCADE, ``kernel_gap`` and
``occt_only`` tests are expected to fail and are turned into non-strict
``xfail``; one that passes shows up as ``xpassed`` so its marker can be
removed. Set ``BUILD123D_PORT_RAW=1`` to leave them as ordinary tests.

The kernel is detected from what importing build123d loads: ``solidcore_py``
means solidcore (even while OCP is still imported by modules not yet ported),
otherwise ``OCP`` means OpenCASCADE. ``BUILD123D_PORT_KERNEL=occt`` (or
``solidcore``) overrides the detection.

With ``BUILD123D_PORT_REPORT=path.json`` set, the outcome of every test and
its triage markers are written to that file at the end of the session (on the
controller only, when run with pytest-xdist).
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time

import pytest

TRIAGE_MARKERS = ("kernel_gap", "occt_only", "differs_valid")
EXPECTED_TO_FAIL = ("kernel_gap", "occt_only")
REPORT_ENV = "BUILD123D_PORT_REPORT"
RAW_ENV = "BUILD123D_PORT_RAW"
KERNEL_ENV = "BUILD123D_PORT_KERNEL"
_PROPERTY = "port_triage"


def _reason(marker) -> str | None:
    if "reason" in marker.kwargs:
        return marker.kwargs["reason"]
    args = marker.args[1:] if marker.name == "kernel_gap" else marker.args
    return args[0] if args else None


def triage_of(item) -> list[dict]:
    """The triage markers on a test (its own, its class's and its module's)."""
    found = []
    for name in TRIAGE_MARKERS:
        for marker in item.iter_markers(name):
            entry = {"marker": name, "reason": _reason(marker)}
            if name == "kernel_gap":
                entry["id"] = marker.args[0] if marker.args else marker.kwargs.get("id")
            if entry not in found:
                found.append(entry)
    return found


def kernel_name() -> str:
    """The kernel the build123d under test runs on: solidcore, occt or unknown."""
    forced = os.environ.get(KERNEL_ENV)
    if forced:
        return forced
    try:
        import build123d  # noqa: F401  pylint: disable=import-outside-toplevel,unused-import
    except Exception:  # pylint: disable=broad-except
        return "unknown"
    if "solidcore_py" in sys.modules:
        return "solidcore"
    return "occt" if "OCP" in sys.modules else "unknown"


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    expect_failures = kernel_name() != "occt" and not os.environ.get(RAW_ENV)
    problems = []
    for item in items:
        triage = triage_of(item)
        for entry in triage:
            if entry["marker"] == "kernel_gap" and not entry.get("id"):
                problems.append(
                    f"{item.nodeid}: kernel_gap needs a gap id, "
                    "e.g. @pytest.mark.kernel_gap('variable-fillet', reason='...')"
                )
        if not triage:
            continue
        # user_properties travel with every report, also from xdist workers.
        item.user_properties.append((_PROPERTY, triage))
        if expect_failures:
            for entry in triage:
                if entry["marker"] in EXPECTED_TO_FAIL:
                    label = entry["marker"] + (f"({entry['id']})" if entry.get("id") else "")
                    reason = f"{label}: {entry['reason'] or 'no reason given'}"
                    item.add_marker(pytest.mark.xfail(reason=reason, strict=False))
                    break
    if problems:
        raise pytest.UsageError("\n".join(problems))


class OutcomeReport:
    """Collects one outcome per test and writes them as JSON."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.tests: dict[str, dict] = {}
        self.start = time.time()

    def _entry(self, report) -> dict:
        entry = self.tests.get(report.nodeid)
        if entry is None:
            path = report.location[0] if report.location else report.nodeid.split("::")[0]
            entry = self.tests[report.nodeid] = {
                "module": path.replace("\\", "/"),
                "outcome": None,
                "duration": 0.0,
                "triage": [],
                "subtests_failed": 0,
                "subtests_passed": 0,
            }
        return entry

    @pytest.hookimpl
    def pytest_runtest_logreport(self, report):
        entry = self._entry(report)
        for key, value in report.user_properties:
            if key == _PROPERTY:
                entry["triage"] = value
        if hasattr(report, "context"):  # a subtest
            if report.failed:
                entry["subtests_failed"] += 1
                entry.setdefault("message", _message(report))
            elif report.passed:
                entry["subtests_passed"] += 1
            return
        entry["duration"] += getattr(report, "duration", 0.0) or 0.0
        xfail = hasattr(report, "wasxfail")
        if report.when == "setup":
            if report.failed:
                entry["outcome"] = "error"
                entry["message"] = _message(report)
            elif report.skipped:
                entry["outcome"] = "xfailed" if xfail else "skipped"
                entry["message"] = _message(report)
        elif report.when == "call":
            if xfail:
                entry["outcome"] = "xfailed" if report.skipped else "xpassed"
            elif report.passed:
                entry["outcome"] = "passed"
            else:
                entry["outcome"] = report.outcome  # failed or skipped
                entry["message"] = _message(report)
        elif report.when == "teardown" and report.failed:
            if entry["outcome"] in (None, "passed"):
                entry["outcome"] = "error"
                entry["message"] = _message(report)

    @pytest.hookimpl
    def pytest_collectreport(self, report):
        # A module that cannot be imported, or that skips itself as a whole
        # (pytest.importorskip at the top, e.g. for an optional dependency).
        if report.failed or report.skipped:
            path = report.nodeid.split("::")[0]
            self.tests[report.nodeid or path] = {
                "module": path,
                "outcome": "collection_error" if report.failed else "skipped",
                "duration": 0.0,
                "triage": [],
                "message": _message(report),
            }

    @pytest.hookimpl
    def pytest_sessionfinish(self, session, exitstatus):
        for entry in self.tests.values():
            if entry["outcome"] == "passed" and entry.get("subtests_failed"):
                entry["outcome"] = "failed"
            if entry["outcome"] is None:
                entry["outcome"] = "error"
        counts: dict[str, int] = {}
        for entry in self.tests.values():
            counts[entry["outcome"]] = counts.get(entry["outcome"], 0) + 1
        data = {
            "meta": {
                "kernel": kernel_name(),
                "python": platform.python_version(),
                "build123d": _version(),
                "started": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(self.start)),
                "duration": round(time.time() - self.start, 1),
                "exitstatus": int(exitstatus),
                "args": session.config.invocation_params.args,
            },
            "counts": dict(sorted(counts.items())),
            "tests": dict(sorted(self.tests.items())),
        }
        directory = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(directory, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=1, default=str)


def _version() -> str | None:
    try:
        import build123d  # pylint: disable=import-outside-toplevel

        return getattr(build123d, "__version__", None)
    except Exception:  # pylint: disable=broad-except
        return None


def _message(report) -> str | None:
    longrepr = getattr(report, "longrepr", None)
    if longrepr is None:
        return None
    if isinstance(longrepr, tuple):  # a skip: (file, line, reason)
        return str(longrepr[-1])[:500]
    crash = getattr(longrepr, "reprcrash", None)
    if crash is not None:
        return str(crash.message)[:500]
    return str(longrepr).strip().splitlines()[-1][:500] if str(longrepr).strip() else None


def register(config) -> None:
    """Install the outcome report if asked for; call from pytest_configure."""
    path = os.environ.get(REPORT_ENV)
    if not path or hasattr(config, "workerinput"):  # xdist workers don't write
        return
    config.pluginmanager.register(OutcomeReport(path), "port_outcome_report")
