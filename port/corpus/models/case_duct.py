from build123d import *

section = RectangleRounded(46, 28, 6) - RectangleRounded(42, 24, 4)
result = extrude(Plane.YZ * section, amount=75)
