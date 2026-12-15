from build123d import *

body = Box(40, 30, 65)
result = offset(body, amount=-2, openings=body.faces().filter_by(Axis.Z))
