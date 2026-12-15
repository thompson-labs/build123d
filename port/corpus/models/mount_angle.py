from build123d import *

base = Box(60, 35, 4)
wall = Pos(-28, 0, 17) * Box(4, 35, 30)
result = base + wall - Pos(10, 0) * Cylinder(4, 10)
