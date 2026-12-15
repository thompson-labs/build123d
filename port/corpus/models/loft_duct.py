from build123d import *

outer = loft([Circle(20), Pos(0, 0, 30) * Circle(14)])
inner = loft([Circle(18), Pos(0, 0, 30) * Circle(12)])
result = outer - inner
