from build123d import *

tray = Box(64, 44, 16) - Pos(0, 0, 2) * Box(60, 40, 16)
post = Cylinder(3, 6) - Cylinder(1.2, 8)
for x in (-24, 24):
    for y in (-14, 14):
        tray += Pos(x, y, -3) * post
result = tray
