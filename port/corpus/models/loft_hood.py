from build123d import *

result = loft([Rectangle(64, 44), Plane.XY.offset(30) * Rectangle(32, 24)], ruled=True)
