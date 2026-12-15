from build123d import *

profile = RegularPolygon(14, 6)
result = extrude(chamfer(profile.vertices(), 1) - Circle(5), amount=9)
