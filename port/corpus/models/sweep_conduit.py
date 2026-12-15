from build123d import *

with BuildPart() as p:
    with BuildLine() as guide:
        Line((0, 0), (30, 0))
        TangentArc((30, 0), (48, 18), tangent=(1, 0))
    with BuildSketch(Plane.YZ):
        Circle(4)
    sweep(path=guide.wire())
result = p.part
