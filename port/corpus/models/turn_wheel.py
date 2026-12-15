from build123d import *

with BuildPart() as p:
    with BuildSketch(Plane.XZ):
        with Locations((16, 0)):
            RectangleRounded(18, 12, 2)
    revolve(axis=Axis.Z)
result = p.part
