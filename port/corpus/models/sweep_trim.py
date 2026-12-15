from build123d import *

path = Polyline((0, 0), (40, 0), (40, 26))
result = sweep(Plane.YZ * Rectangle(4, 8), path=path, transition=Transition.RIGHT)
