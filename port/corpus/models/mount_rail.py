from build123d import *

with BuildPart() as p:
    Box(90, 18, 8)
    with Locations(p.faces().sort_by(Axis.Z)[-1]):
        with GridLocations(32, 1, 3, 1):
            CounterBoreHole(2, 4, 3)
result = p.part
