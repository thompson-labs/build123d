from build123d import *

with BuildPart() as p:
    Box(90, 50, 30)
    fillet(p.edges().filter_by(Axis.Z), radius=6)
    offset(amount=-2, openings=p.faces().sort_by(Axis.Z)[-1])
result = p.part
