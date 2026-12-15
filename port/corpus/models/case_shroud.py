from build123d import *

body = Sphere(28) - Sphere(26)
result = split(body, bisect_by=Plane.XY, keep=Keep.TOP)
