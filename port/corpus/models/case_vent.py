from build123d import *

with BuildPart() as p:
    Box(60, 42, 2)
    with BuildSketch():
        with GridLocations(1, 6, 1, 5):
            SlotOverall(44, 3)
    extrude(amount=3, both=True, mode=Mode.SUBTRACT)
result = p.part
