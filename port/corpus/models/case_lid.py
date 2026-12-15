from build123d import *

panel = Box(80, 56, 2)
lip = extrude(Rectangle(75, 51) - Rectangle(72, 48), amount=4)
result = panel + Pos(0, 0, 1) * lip
