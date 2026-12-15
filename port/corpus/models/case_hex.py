from build123d import *

section = RegularPolygon(26, 6) - RegularPolygon(23, 6)
result = extrude(section, amount=42)
