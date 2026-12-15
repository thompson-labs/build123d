from build123d import *

result = Cylinder(16, 4) + Pos(0, 0, 2) * extrude(Text("0", 14), amount=0.8)
