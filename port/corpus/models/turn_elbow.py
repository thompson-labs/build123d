from build123d import *

profile = Plane.XZ * Pos(36, 0) * (Circle(9) - Circle(7))
result = revolve(profile, axis=Axis.Z, revolution_arc=90)
