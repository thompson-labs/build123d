"""Geometry regressions from port/corpus, with independent expectations."""
import unittest

from build123d import Circle, Plane, Polyline, Pos, Rectangle, Transition, loft, sweep


class TestMiterSweep(unittest.TestCase):
    def test_offset_section(self):
        # Moving the profile one unit toward the inside shortens each leg by one.
        section = Plane.YZ * Pos(1, 0) * Rectangle(4, 6)
        part = sweep(section, path=Polyline((0, 0), (40, 0), (40, 26)),
                     transition=Transition.RIGHT)
        self.assertTrue(part.is_valid)
        self.assertAlmostEqual(part.volume, 64 * 24)
        self.assertAlmostEqual(part.area, 64 * 20 + 2 * 24)
        self.assertEqual(len(part.faces()), 8)

    def test_two_turns_in_different_planes(self):
        path = Polyline((0, 0, 0), (40, 0, 0), (40, 0, 20), (40, 20, 20))
        part = sweep(Plane.YZ * Rectangle(4, 8), path=path, transition=Transition.RIGHT)
        self.assertTrue(part.is_valid)
        self.assertAlmostEqual(part.volume, 80 * 32)
        self.assertAlmostEqual(part.area, 80 * 24 + 2 * 32)
        self.assertEqual(len(part.faces()), 10)


class TestAdapterLoft(unittest.TestCase):
    def test_single_wall_across_quarter_turn(self):
        for width, height in [(46, 36), (36, 46), (62, 20)]:
            with self.subTest(width=width, height=height):
                part = loft([Rectangle(width, height), Pos(0, 0, 42) * Circle(14)])
                self.assertTrue(part.is_valid)
                # Four corners and one circle seam divide the walls, plus two caps.
                self.assertEqual(len(part.faces()), 7)
                self.assertAlmostEqual(
                    part.volume, 39025.00908 if width == 62 else 46183.59968, places=3
                )
