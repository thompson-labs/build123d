from build123d import *

outer = extrude(RectangleRounded(92, 54, 8), amount=32)
inner = extrude(RectangleRounded(88, 50, 6), amount=32)
result = outer - Pos(0, 0, 2) * inner
