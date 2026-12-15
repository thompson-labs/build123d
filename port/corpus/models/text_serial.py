from build123d import *

with BuildPart() as p:
    Box(60, 18, 3)
    with BuildSketch(p.faces().sort_by(Axis.Z)[-1]):
        Text("123", 9)
    extrude(amount=-0.6, mode=Mode.SUBTRACT)
result = p.part
