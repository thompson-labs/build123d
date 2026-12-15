from build123d import *

with BuildPart() as p:
    with BuildSketch():
        Rectangle(54, 36)
    with BuildSketch(Plane.XY.offset(10)):
        Rectangle(38, 26)
    with BuildSketch(Plane.XY.offset(40)):
        Rectangle(28, 18)
    loft(ruled=True)
result = p.part
