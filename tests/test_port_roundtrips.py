"""
Round trips of shapes through pickle, copy and files

name: test_port_roundtrips.py
by:   build123d contributors

desc:
    Shapes and their attributes must come back from pickle, copy.copy and
    copy.deepcopy as they went in: the same geometry, the same sub-shape
    counts and the same kind of shape.

license:

    Copyright 2026 build123d contributors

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

import copy
import pickle
import unittest

from build123d import (
    Box,
    BuildLine,
    Cylinder,
    Line,
    Polyline,
    Shell,
    Spline,
    Wire,
)


def _pickled(shape):
    return pickle.loads(pickle.dumps(shape))


class TestWireRoundTrip(unittest.TestCase):
    """A wire's edges keep sharing the vertices where they meet"""

    def _wire(self) -> Wire:
        with BuildLine() as outline:
            Polyline((0, 0), (10, 0), (10, 5))
            Spline((10, 5), (5, 8), (0, 5))
            Line((0, 5), (0, 0))
        return Wire(outline.edges())

    def test_pickle_keeps_shared_vertices(self):
        wire = self._wire()
        restored = _pickled(wire)
        self.assertEqual(len(restored.edges()), len(wire.edges()))
        self.assertEqual(len(restored.vertices()), len(wire.vertices()))
        self.assertEqual(len(restored.vertices()), 4)
        self.assertTrue(restored.is_closed)
        self.assertAlmostEqual(restored.length, wire.length, 9)

    def test_deepcopy_keeps_shared_vertices(self):
        wire = self._wire()
        copied = copy.deepcopy(wire)
        self.assertEqual(len(copied.vertices()), 4)
        self.assertAlmostEqual(copied.length, wire.length, 9)


class TestShellOfSolidRoundTrip(unittest.TestCase):
    """The shell of a solid stays a shell, not the solid it came from"""

    def _shell(self) -> Shell:
        part = Box(30, 20, 10) - Cylinder(5, 10)
        return part.shells()[0]

    def _check(self, shell: Shell, other: Shell):
        self.assertIsInstance(other, Shell)
        self.assertEqual(len(shell.solids()), 0)
        self.assertEqual(len(other.solids()), 0)
        self.assertEqual(len(other.shells()), 1)
        self.assertEqual(len(other.faces()), len(shell.faces()))
        self.assertAlmostEqual(other.area, shell.area, 9)
        self.assertEqual(
            tuple(other.bounding_box().max), tuple(shell.bounding_box().max)
        )

    def test_pickle(self):
        shell = self._shell()
        self._check(shell, _pickled(shell))

    def test_deepcopy(self):
        shell = self._shell()
        self._check(shell, copy.deepcopy(shell))

    def test_deepcopy_is_independent(self):
        shell = self._shell()
        moved = copy.deepcopy(shell)
        moved.position += (0, 0, 50)
        self.assertEqual(len(moved.solids()), 0)
        self.assertAlmostEqual(shell.center().Z, 0, 6)
        self.assertAlmostEqual(moved.center().Z, 50, 6)


if __name__ == "__main__":
    unittest.main()
