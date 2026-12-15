from build123d import *

slot = Circle(6) + Pos(0, 8) * Rectangle(5, 16)
result = extrude(Rectangle(36, 46) - slot, amount=3)
