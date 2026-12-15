from build123d import *

profile = Rectangle(32, 18)
profile = fillet(profile.vertices(), 4)
result = extrude(profile, amount=90)
