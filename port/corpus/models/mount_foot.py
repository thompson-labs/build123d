from build123d import *

with BuildPart() as p:
    Box(36, 24, 6)
    with Locations(p.faces().sort_by(Axis.Z)[-1]):
        CounterSinkHole(2.1, 4.5, counter_sink_angle=90)
result = p.part
