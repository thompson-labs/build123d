from build123d import *

base = Box(30, 36, 6)
for y in (-15, 15):
    base += Pos(0, y, 15) * Box(30, 6, 26)
result = base - Pos(0, 0, 19) * Rot(90, 0, 0) * Cylinder(4, 50)
