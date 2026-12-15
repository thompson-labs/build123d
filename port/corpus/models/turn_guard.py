from build123d import *

result = revolve(Plane.XZ * Pos(25, 0) * Rectangle(3, 18), axis=Axis.Z, revolution_arc=210)
