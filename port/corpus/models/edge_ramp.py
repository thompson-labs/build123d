from build123d import *

blank = Box(48, 30, 14)
result = chamfer(blank.edges().filter_by(Axis.Y).sort_by(Axis.Z)[-1:], 5, 9)
