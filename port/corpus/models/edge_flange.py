from build123d import *

blank = extrude(RegularPolygon(24, 6), amount=6)
result = fillet(blank.edges().filter_by(Axis.Z), 2)
