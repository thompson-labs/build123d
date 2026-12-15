from build123d import *

path = Spline((0, 0, 0), (24, 5, 8), (48, -4, 16), (72, 0, 24))
result = sweep(Plane(origin=path @ 0, z_dir=path % 0) * Circle(2.5), path=path)
