from build123d import *

s = Polygon((6, 0), (8, 0), (8, 10), (30, 36), (28, 36), (6, 10), align=None)
result = revolve(Plane.XZ * s, axis=Axis.Z)
