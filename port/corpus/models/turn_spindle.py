from build123d import *

s = Polygon((0, 0), (10, 0), (10, 6), (5, 6), (5, 46), (0, 46), align=None)
result = revolve(Plane.XZ * s, axis=Axis.Z)
