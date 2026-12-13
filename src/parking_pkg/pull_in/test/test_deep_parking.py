import math

import pytest

from pull_in.parking_path import footprint, generate_path, pose_valid
from pull_in.pull_in_geometry import inside_distance


@pytest.mark.parametrize('depth', [2.5, 4., 6.])
@pytest.mark.parametrize('side', [-1, 1])
def test_forward_path_reaches_deep_target_with_boundary_clearance(depth, side):
    target = ((0., 0., 0.), 3.3, depth)
    dimensions = (.5, .5, .48)
    start = (-1.5, side*3., -side*math.pi/2)
    inset = inside_distance(3.3, depth, *dimensions, .15, .08, .08)
    path = generate_path(start, target, inset, dimensions)
    assert path[-1] == pytest.approx((inset, 0., 0.))
    assert all(pose_valid(p, target, start, (), dimensions, .15, 3.) for p in path)
    for x, y in footprint(path[-1], *dimensions):
        assert x >= .15
        assert x <= depth - .15
        assert abs(y) <= 3.3/2 - .15
