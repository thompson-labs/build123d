from build123d import *

blank = Box(86, 20, 9)
result = fillet(blank.edges().filter_by(Axis.X), 3)
