"""Shared pytest configuration for the build123d test suite."""

import importlib.util
import sys

import pytest

import port_triage

# OCP is the Python binding of the OpenCASCADE kernel.
HAS_OCP = importlib.util.find_spec("OCP") is not None

try:
    import build123d  # pylint: disable=unused-import
except ModuleNotFoundError:
    # The package's __init__ imports the topology layer, which needs a kernel.
    # Register the package without running __init__ so that the kernel-free
    # modules, such as build123d.geometry, can still be imported and tested.
    _spec = importlib.util.find_spec("build123d")
    if _spec is None or _spec.submodule_search_locations is None:
        raise
    sys.modules["build123d"] = importlib.util.module_from_spec(_spec)


def pytest_configure(config):
    """Triage markers and the outcome report used by the kernel port."""
    config.pluginmanager.register(port_triage, "port_triage")
    port_triage.register(config)


@pytest.fixture(autouse=True)
def _tmp_path_on_test_instance(request, tmp_path):
    """Expose pytest's per-test ``tmp_path`` to unittest.TestCase methods.

    Tests that write files use ``self.tmp_path`` so that each test gets its own
    directory. Writing fixed file names into the working directory races when the
    suite runs in parallel (pytest-xdist) and litters the repository.
    """
    if request.instance is not None:
        request.instance.tmp_path = tmp_path
