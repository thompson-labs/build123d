from build123d import *

path = ThreePointArc((-36, 0), (0, 16), (36, 0))
result = sweep(Plane(origin=path @ 0, z_dir=path % 0) * Ellipse(6, 4), path=path)
