from build123d import *

s = Polygon((4, 0), (22, 0), (22, 3), (18, 6), (22, 9), (22, 12), (4, 12), align=None)
result = revolve(Plane.XZ * s, axis=Axis.Z)
