from build123d import *

path = RadiusArc((0, 0), (30, 30), 30)
result = sweep(Plane(origin=path @ 0, z_dir=path % 0) * Circle(2), path=path)
