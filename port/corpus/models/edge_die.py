from build123d import *

blank = Box(26, 26, 26)
result = chamfer(blank.edges(), 1.5)
