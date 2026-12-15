from build123d import *

path = Circle(25).edge()
result = sweep(Pos(25, 0) * (Plane.XZ * Rectangle(4, 6)), path=path)
