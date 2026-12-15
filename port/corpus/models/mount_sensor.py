from build123d import *

plate = Box(38, 30, 6)
result = plate - Pos(5, 0) * Box(14, 16, 10) - Pos(-11, 0) * Cylinder(3, 9)
