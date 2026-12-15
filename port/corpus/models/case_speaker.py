from build123d import *

with BuildPart() as p:
    Cylinder(26, 2)
    with PolarLocations(17, 10):
        Hole(3)
    Hole(7)
result = p.part
