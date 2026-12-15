from build123d import *

with BuildPart() as p:
    with BuildSketch():
        RectangleRounded(62, 22, 6)
        with Locations((-20, 0), (20, 0)):
            SlotOverall(12, 5, mode=Mode.SUBTRACT)
    extrude(amount=4)
result = p.part
