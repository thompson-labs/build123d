from build123d import *

result = loft([Circle(18), Pos(6, 0, 32) * Circle(9)], ruled=True)
