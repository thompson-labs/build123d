from build123d import *

with BuildPart() as p:
    Box(100, 25, 5)
    with BuildSketch(Plane.XY):
        with GridLocations(20, 1, 4, 1):
            SlotOverall(16, 4, rotation=90)
    extrude(amount=5, both=True, mode=Mode.SUBTRACT)
result = p.part
