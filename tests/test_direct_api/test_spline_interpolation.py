"""
Splines interpolated through points: the curve OpenCASCADE's interpolation
makes, with the same parameter range and the same points along it.

license:

    Copyright 2025 Gumyr

    Licensed under the Apache License, Version 2.0 (the "License");
    you may not use this file except in compliance with the License.
    You may obtain a copy of the License at

        http://www.apache.org/licenses/LICENSE-2.0

    Unless required by applicable law or agreed to in writing, software
    distributed under the License is distributed on an "AS IS" BASIS,
    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
    See the License for the specific language governing permissions and
    limitations under the License.
"""

import pytest

from build123d import Edge
from build123d.topology import _kernel as kernel

# arguments, the parameter range, and the points at a quarter, a half and
# four fifths of it, as OpenCASCADE's GeomAPI_Interpolate gives them
CASES = {
    "plain": ({'points': [(1, 1), (2, 1.5), (1, 2), (2, 2.5), (1, 3)]}, (0.0, 4.472135955), [(2.0, 1.5, 0.0), (1.0, 2.0, 0.0), (2.1093333333, 2.6, 0.0)]),
    "end_tangents": ({'points': [(0, 0), (20, 30), (30, 30)], 'tangents': [(1, 1), (0, -1)]}, (0.0, 46.0555127546), [(6.1607771854, 10.0302683436, 0.0), (9.8802065922, 20.0102951495, 0.0), (21.0224309325, 30.527893248, 0.0)]),
    "unscaled": ({'points': [(0, 0, 0), (50, 0, 50), (100, 0, 0)], 'tangents': [(0.5, 0, 0), (2, 0, 0)], 'scale': False}, (0.0, 141.4213562373), [(25.5686891104, 0.0, 25.0), (50.0, 0.0, 50.0), (64.9926840147, 0.0, 17.6)]),
    "every_tangent": ({'points': [(0, 0), (1, 2), (3, 1), (4, 3)], 'tangents': [(1, 1), (1, 0), (1, -1), (0, 1)]}, (0.0, 6.7082039325), [(0.65625, 1.78125, 0.0), (2.125, 1.625, 0.0), (3.496, 1.176, 0.0)]),
    "parameters": ({'points': [(0, 0), (1, 1), (2, 0), (3, 1)], 'parameters': [0.0, 0.2, 0.9, 1.0]}, (0.0, 1.0), [(1.0811011905, 0.9866071429, 0.0), (1.0238095238, 0.1428571429, 0.0), (1.3904761905, -0.4571428571, 0.0)]),
    "periodic": ({'points': [(0, 0), (2, 1), (3, 3), (0, 4), (-2, 2)], 'periodic': True}, (0.0, 13.2912678647), [(2.7672384822, 1.9766351021, 0.0), (1.2201869923, 4.0610056054, 0.0), (-1.9767688417, 1.8319245638, 0.0)]),
}


@pytest.mark.parametrize("name", CASES)
def test_interpolated_spline(name):
    arguments, (first, last), points = CASES[name]
    curve = kernel.to_free(Edge.make_spline(**arguments).wrapped)
    low, high = curve.interval
    assert low == pytest.approx(first, abs=1e-9)
    assert high == pytest.approx(last, abs=1e-9)
    for fraction, expected in zip((0.25, 0.5, 0.8), points):
        found = curve.point_at(low + (high - low) * fraction)
        assert found == pytest.approx(expected, abs=1e-8)


def test_closed_spline_runs_back_smoothly():
    spline = Edge.make_spline([(0, 0), (2, 1), (3, 3), (0, 4), (-2, 2)], periodic=True)
    assert spline.is_closed
    assert (spline % 0 - spline % 1).length < 1e-9


def test_interpolation_refusals():
    with pytest.raises(ValueError):
        Edge.make_spline([(0, 0), (0, 0), (1, 1)])
    with pytest.raises(ValueError):
        Edge.make_spline([(0, 0), (1, 1), (2, 0)], parameters=[0, 1, 1])
    with pytest.raises(ValueError):
        Edge.make_spline([(0, 0), (1, 1), (2, 0)], tangents=[(1, 0)] * 2 + [(0, 0)])
