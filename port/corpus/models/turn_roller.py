from build123d import *

s = Plane.XY * Pos(0, 10) * Rectangle(52, 12)
result = revolve(s, axis=Axis.X)
