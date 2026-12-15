from build123d import *

ring = Cylinder(18, 14) - Cylinder(12, 16)
result = ring - Pos(16, 0) * Box(14, 3, 20)
