from build123d import *

path = CenterArc((0, 0), 36, 0, 120)
result = sweep(Pos(36, 0) * (Plane.XZ * (Circle(6) - Circle(4))), path=path)
