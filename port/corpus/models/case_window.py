from build123d import *

with BuildPart() as p:
    Box(78, 44, 3)
    with BuildSketch():
        RectangleRounded(52, 28, 2)
    extrude(amount=4, both=True, mode=Mode.SUBTRACT)
    with GridLocations(66, 34, 2, 2):
        Hole(1.6)
result = p.part
