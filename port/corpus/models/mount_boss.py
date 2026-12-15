from build123d import *

plate = Box(50, 32, 4) + Pos(0, 0, 7) * Cylinder(9, 12)
result = plate - Pos(0, 0, 5) * Cylinder(3, 22)
