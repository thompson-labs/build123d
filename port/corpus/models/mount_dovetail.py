from build123d import *

s = Plane.XZ * Trapezoid(30, 8, 65)
result = extrude(s, amount=64) - Pos(0, -32) * Cylinder(3, 20)
