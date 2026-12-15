from build123d import *

s = Plane.XZ * Pos(16, 0) * Trapezoid(12, 5, 70)
result = revolve(s, axis=Axis.Z)
