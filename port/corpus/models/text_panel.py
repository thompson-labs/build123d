from build123d import *

result = Box(72, 20, 3) - Pos(0, 0, 1) * extrude(Text("ON  OFF", 9), amount=1)
