from build123d import *

blank = Cylinder(18, 16)
result = chamfer(blank.edges().sort_by(Axis.Z)[-1:], 2)
