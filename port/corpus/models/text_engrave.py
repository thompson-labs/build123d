from build123d import *

result = Box(64, 24, 4) - Pos(0, 0, 1) * extrude(Text("USB", 10), amount=2)
