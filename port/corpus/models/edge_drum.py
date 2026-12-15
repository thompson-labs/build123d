from build123d import *

blank = Cylinder(26, 30)
result = fillet(blank.faces().sort_by(Axis.Z)[-1].edges(), 4) - Cylinder(7, 34)
