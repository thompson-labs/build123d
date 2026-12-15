from build123d import *

result = loft([Rectangle(46, 36), Plane.XY.offset(42) * Circle(14)])
