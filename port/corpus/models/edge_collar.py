from build123d import *

blank = Cylinder(22, 9) - Cylinder(13, 12)
result = chamfer(blank.faces().sort_by(Axis.Z)[-1].edges(), 1)
