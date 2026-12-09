"""Shared pytest configuration for the build123d test suite."""

import importlib.util
import sys

import pytest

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
    """Register the markers that sort tests by what they need"""
    config.addinivalue_line(
        "markers",
        "kernel_gap(name): the test needs something the kernel-free build "
        "doesn't have yet (e.g. 'topology' for shapes); skipped without OCP",
    )
    config.addinivalue_line(
        "markers",
        "occt_only: the test passes or checks OpenCASCADE objects; skipped "
        "without OCP",
    )


def pytest_collection_modifyitems(config, items):
    """Skip the marked tests when OCP isn't installed"""
    if HAS_OCP:
        return
    for item in items:
        gap = item.get_closest_marker("kernel_gap")
        if gap is not None:
            name = gap.args[0] if gap.args else "kernel"
            item.add_marker(pytest.mark.skip(reason=f"needs the {name} layer"))
        elif item.get_closest_marker("occt_only") is not None:
            item.add_marker(pytest.mark.skip(reason="OpenCASCADE objects"))


@pytest.fixture(autouse=True)
def _tmp_path_on_test_instance(request, tmp_path):
    """Expose pytest's per-test ``tmp_path`` to unittest.TestCase methods.

    Tests that write files use ``self.tmp_path`` so that each test gets its own
    directory. Writing fixed file names into the working directory races when the
    suite runs in parallel (pytest-xdist) and litters the repository.
    """
    if request.instance is not None:
        request.instance.tmp_path = tmp_path
