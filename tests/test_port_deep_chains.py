"""
Modelling chains of the kind a long build123d script makes

name: test_port_deep_chains.py
by:   build123d contributors

desc:
    Each test is a short chain of operations that went wrong on its own and
    checks the result against values that follow from the geometry.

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

import unittest

from build123d import (
    Axis,
    Box,
    BuildPart,
    BuildSketch,
    Kind,
    Mode,
    Text,
    extrude,
    fillet,
    offset,
)


class TestTextInSketch(unittest.TestCase):
    """Glyphs with holes keep facing the way the sketch faces"""

    def test_glyphs_face_up_after_clean(self):
        for glyph in "e69":
            with self.subTest(glyph=glyph):
                with BuildSketch() as sketch:
                    Text(glyph, font_size=10)
                for face in sketch.sketch.faces():
                    self.assertGreater(face.normal_at().Z, 0.99)

    def test_embossed_and_engraved_text(self):
        with BuildPart() as plaque:
            Box(80, 30, 5)
            start = plaque.part.volume
            with BuildSketch(plaque.faces().sort_by(Axis.Z)[-1]) as raised:
                Text("Hello 123", font_size=10)
            extrude(amount=1)
            embossed = plaque.part.volume
            with BuildSketch(plaque.faces().sort_by(Axis.Z)[0]) as sunk:
                Text("BACK", font_size=8, rotation=180)
            extrude(amount=-1, mode=Mode.SUBTRACT)
            engraved = plaque.part.volume
        # every glyph adds (or takes away) its own area times the depth
        self.assertAlmostEqual(embossed - start, raised.sketch.area, 5)
        self.assertAlmostEqual(embossed - engraved, sunk.sketch.area, 5)


class TestRoundedWall(unittest.TestCase):
    """An inward wall (Kind.ARC) of a part whose rounds meet at corner blends"""

    def test_offset_arc_of_corner_blends(self):
        part = Box(100, 60, 30)
        part = fillet(part.edges().filter_by(Axis.Z), 6)
        part = fillet(part.edges().group_by(Axis.Z)[0], 2)
        opening = part.faces().sort_by(Axis.Z)[-1]
        rounded = offset(part, -2, openings=opening, kind=Kind.ARC)
        square = offset(part, -2, openings=opening, kind=Kind.INTERSECTION)
        # an inward wall rounds only concave edges; this part has none, so
        # both kinds give the same wall
        self.assertTrue(rounded.is_valid)
        self.assertAlmostEqual(rounded.volume, square.volume, 4)
        self.assertGreater(rounded.volume, 0)


if __name__ == "__main__":
    unittest.main()
