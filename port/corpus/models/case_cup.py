from build123d import *

body = Cylinder(28, 48)
result = offset(body, amount=-2, openings=body.faces().sort_by(Axis.Z)[-1])
