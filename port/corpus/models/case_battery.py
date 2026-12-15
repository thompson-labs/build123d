from build123d import *

body = Box(68, 42, 18)
result = offset(body, amount=-1.5, openings=body.faces().sort_by(Axis.Z)[-1])
