from build123d import *

with BuildPart() as p:
    Box(50, 50, 5)
    with GridLocations(31, 31, 2, 2):
        Hole(1.7)
    Hole(11.2)
result = p.part
