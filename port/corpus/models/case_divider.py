from build123d import *

tray = Box(84, 40, 22) - Pos(0, 0, 2) * Box(80, 36, 22)
result = tray + Pos(0, 0, -1) * Box(2, 37, 18)
