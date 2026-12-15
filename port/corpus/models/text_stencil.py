from build123d import *

result = Box(48, 18, 2) - extrude(Text("EXIT", 9), amount=3, both=True)
