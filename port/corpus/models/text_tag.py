from build123d import *

result = Box(56, 22, 3) + Pos(0, 0, 1.5) * extrude(Text("A1", 12), amount=1)
