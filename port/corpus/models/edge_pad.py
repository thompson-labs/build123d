from build123d import *

blank = Box(62, 34, 8)
result = fillet(blank.edges().filter_by(Axis.Z), 5)
