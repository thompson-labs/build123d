from build123d import *

s = Polygon((5, 0), (14, 0), (14, 3), (9, 3), (9, 22), (5, 22), align=None)
result = revolve(Plane.XZ * s, axis=Axis.Z)
