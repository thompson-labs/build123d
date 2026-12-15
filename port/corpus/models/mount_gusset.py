from build123d import *

s = Polygon((0, 0), (50, 0), (0, 40), align=None)
result = extrude(s - Pos(12, 12) * Circle(5), amount=5)
