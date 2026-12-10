"""
Strict mode: results that are empty where they cannot be, or not valid,
raise instead of being returned

name: test_strict.py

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

import json
import os
import subprocess
import sys

import pytest
from solidcore_py import Body, EmptyResultError, KernelDefectError, KernelError

import build123d as bd
from build123d import strict
from build123d.topology import shape_core


@pytest.fixture
def strict_on():
    """Strict mode for one test, restored after it"""
    with strict.strict_mode(True):
        yield


def invalid_box() -> Body:
    """A unit box with one corner moved off its edges, which the kernel's check
    finds a defect in"""
    record = json.loads(bd.Solid.make_box(1, 1, 1).wrapped.to_record_json())
    corner = record["vertices"][0]
    corner["point"] = [x + 0.01 for x in corner["point"]]
    body = Body.from_record_json(json.dumps(record), trusted=True)
    assert not body.check("geometry").valid
    return body


@pytest.fixture
def boolean_returns(monkeypatch):
    """Make the kernel boolean return the given values"""

    def patch(values):
        monkeypatch.setattr(
            shape_core, "_boolean", lambda args, tools, operation, records=None: values
        )

    return patch


class TestSwitch:
    def test_off_by_default(self):
        environment = {k: v for k, v in os.environ.items() if k != "BUILD123D_STRICT"}
        out = subprocess.run(
            [sys.executable, "-c", "import build123d; print(build123d.is_strict())"],
            env=environment,
            capture_output=True,
            text=True,
            check=True,
        )
        assert out.stdout.strip() == "False"

    @pytest.mark.parametrize("value, expected", [("1", "True"), ("0", "False")])
    def test_environment_variable(self, value, expected):
        out = subprocess.run(
            [sys.executable, "-c", "import build123d; print(build123d.is_strict())"],
            env={**os.environ, "BUILD123D_STRICT": value},
            capture_output=True,
            text=True,
            check=True,
        )
        assert out.stdout.strip() == expected

    def test_set_strict(self):
        before = bd.is_strict()
        try:
            bd.set_strict(True)
            assert bd.is_strict()
            bd.set_strict(False)
            assert not bd.is_strict()
        finally:
            bd.set_strict(before)

    def test_context_manager_restores(self):
        before = bd.is_strict()
        with strict.strict_mode():
            assert bd.is_strict()
        assert bd.is_strict() == before

    def test_errors_are_kernel_errors(self):
        assert issubclass(bd.StrictModeError, KernelError)
        assert issubclass(bd.UnexpectedEmptyError, bd.StrictModeError)
        assert issubclass(bd.UnexpectedEmptyError, EmptyResultError)
        assert issubclass(bd.InvalidResultError, bd.StrictModeError)
        assert issubclass(bd.InvalidResultError, KernelDefectError)


class TestGoodResults:
    """Correct results pass unchanged"""

    def test_operations(self, strict_on):
        box = bd.Box(10, 10, 10)
        assert (box - bd.Cylinder(3, 20)).volume == pytest.approx(
            1000 - 90 * 3.14159265, rel=1e-4
        )
        assert box.fillet(1, box.edges()).is_valid
        assert bd.Solid.extrude(bd.Face.make_rect(2, 2), (0, 0, 3)).volume == (
            pytest.approx(12)
        )

    def test_empty_results_that_are_right(self, strict_on):
        # nothing in common between boxes apart
        assert (bd.Box(1, 1, 1) & bd.Pos(5, 0, 0) * bd.Box(1, 1, 1)).is_empty
        # a box cut by a larger one around it
        assert (bd.Box(1, 1, 1) - bd.Box(3, 3, 3)).is_empty
        # a split that keeps the side with nothing on it
        above = bd.Box(1, 1, 1).split(bd.Plane.XY.offset(5), keep=bd.Keep.TOP)
        assert above is None or above.is_empty

    def test_builder(self, strict_on):
        with bd.BuildPart() as part:
            bd.Box(5, 5, 5)
            bd.Cylinder(1, 10, mode=bd.Mode.SUBTRACT)
            bd.fillet(part.edges().group_by(bd.Axis.Z)[-1], 0.5)
        assert part.part.is_valid

    def test_builder_intersect_to_nothing(self, strict_on):
        with bd.BuildPart() as part:
            bd.Box(1, 1, 1)
            with bd.Locations((5, 0, 0)):
                bd.Box(1, 1, 1, mode=bd.Mode.INTERSECT)
        assert part.part.is_empty


class TestEmptyResults:
    def test_fuse(self, strict_on, boolean_returns):
        boolean_returns([])
        with pytest.raises(bd.UnexpectedEmptyError) as error:
            bd.Box(1, 1, 1) + bd.Pos(2, 0, 0) * bd.Box(1, 1, 1)
        assert error.value.operation == "fuse"
        assert "fuse" in str(error.value)

    def test_cut_that_leaves_something(self, strict_on, boolean_returns):
        boolean_returns([])
        with pytest.raises(bd.UnexpectedEmptyError) as error:
            bd.Box(2, 2, 2) - bd.Box(1, 1, 1)
        assert error.value.operation == "cut"

    def test_cut_that_may_leave_nothing(self, strict_on, boolean_returns):
        boolean_returns([])
        assert (bd.Box(1, 1, 1) - bd.Box(3, 3, 3)).is_empty

    def test_intersect_of_overlapping(self, strict_on, boolean_returns):
        boolean_returns([])
        with pytest.raises(bd.UnexpectedEmptyError) as error:
            bd.Box(2, 2, 2) & bd.Pos(1, 1, 1) * bd.Box(2, 2, 2)
        assert error.value.operation == "intersect"

    def test_off(self, boolean_returns):
        boolean_returns([])
        with strict.strict_mode(False):
            assert (bd.Box(1, 1, 1) + bd.Pos(2, 0, 0) * bd.Box(1, 1, 1)).is_empty

    def test_builder_names_the_step(self, strict_on, boolean_returns):
        with pytest.raises(bd.UnexpectedEmptyError) as error:
            with bd.BuildPart():
                bd.Box(1, 1, 1)
                boolean_returns([])
                bd.Box(0.5, 0.5, 0.5, mode=bd.Mode.SUBTRACT)
        assert error.value.operation.startswith("BuildPart")
        assert "SUBTRACT" in error.value.operation

    def test_decorated_operation(self, strict_on):
        @strict.checked("make nothing")
        def make_nothing(face):
            return bd.Solid()

        with pytest.raises(bd.UnexpectedEmptyError, match="make nothing"):
            make_nothing(bd.Face.make_rect(1, 1))
        # from nothing, nothing is right
        assert make_nothing(bd.Face()).is_empty


class TestInvalidResults:
    def test_boolean(self, strict_on, boolean_returns):
        boolean_returns([invalid_box()])
        with pytest.raises(bd.InvalidResultError) as error:
            bd.Box(1, 1, 1) + bd.Pos(2, 0, 0) * bd.Box(1, 1, 1)
        assert error.value.operation == "fuse"
        assert "Test #" in error.value.detail
        assert error.value.remedy == "report"

    def test_off(self, boolean_returns):
        boolean_returns([invalid_box()])
        with strict.strict_mode(False):
            result = bd.Box(1, 1, 1) + bd.Pos(2, 0, 0) * bd.Box(1, 1, 1)
        assert not result.is_valid

    def test_builder(self, strict_on, boolean_returns):
        with pytest.raises(bd.InvalidResultError) as error:
            with bd.BuildPart():
                bd.Box(1, 1, 1)
                boolean_returns([invalid_box()])
                bd.Pos(0.5, 0, 0) * bd.Box(1, 1, 1)
        assert error.value.operation.startswith("BuildPart")

    def test_operation_inside_another_checks_once(self, strict_on, monkeypatch):
        calls = []
        original = strict._check

        def counting(*args):
            calls.append(args[0])
            return original(*args)

        monkeypatch.setattr(strict, "_check", counting)
        with bd.BuildPart():
            bd.Box(2, 2, 2)
            bd.Box(1, 1, 1, mode=bd.Mode.SUBTRACT)
        assert all(name.startswith("BuildPart") for name in calls)
