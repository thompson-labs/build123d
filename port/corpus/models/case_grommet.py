from build123d import *

case = Box(56, 36, 26) - Pos(0, 0, 2) * Box(52, 32, 26)
result = case - Rot(0, 90, 0) * Cylinder(5, 64)
