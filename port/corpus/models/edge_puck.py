from build123d import *

blank = Cylinder(22, 10)
result = fillet(blank.edges().filter_by(GeomType.CIRCLE), 2)
