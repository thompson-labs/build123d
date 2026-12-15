from build123d import *

blank = Box(70, 42, 6) - Box(54, 26, 10)
result = fillet(blank.edges().filter_by(Axis.Z), 3)
