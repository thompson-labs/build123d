from build123d import *

path = Helix(8, 32, 12)
result = sweep(Plane(origin=path @ 0, z_dir=path % 0) * Circle(1.5), path=path, is_frenet=True)
