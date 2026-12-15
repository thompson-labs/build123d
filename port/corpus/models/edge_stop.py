from build123d import *

with BuildPart() as p:
    Box(30, 25, 14)
    chamfer(p.faces().sort_by(Axis.Z)[-1].edges(), 3)
    Hole(3)
result = p.part
