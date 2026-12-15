from build123d import *

with BuildPart() as p:
    Cylinder(32, 6)
    with PolarLocations(24, 6):
        Hole(2.5)
    Hole(14)
result = p.part
