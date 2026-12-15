from build123d import *

plate = extrude(SlotOverall(72, 20), amount=4)
for x in (-24, 24):
    plate -= Pos(x, 0, 2) * Cylinder(3, 8)
result = plate
