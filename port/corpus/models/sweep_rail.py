from build123d import *

path = Line((0, 0), (70, 0))
result = sweep(Plane.YZ * RectangleRounded(10, 6, 2), path=path)
