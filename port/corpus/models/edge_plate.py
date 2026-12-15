from build123d import *

with BuildPart() as p:
    Box(62, 36, 8)
    fillet(p.edges().filter_by(Axis.Z), 4)
    chamfer(p.faces().sort_by(Axis.Z)[-1].edges(), 0.8)
result = p.part
