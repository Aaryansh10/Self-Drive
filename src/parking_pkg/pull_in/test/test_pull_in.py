import math
import pytest
from pull_in.pull_in_geometry import inside_distance


def test_full_footprint_clears_entrance_and_back():
    distance = inside_distance(3.0, 2.5, 0.5, 0.5, 0.48, 0.15, 0.2, 0.1)
    for yaw in (-0.1, 0, 0.1):
        for x in (-0.5, 0.5):
            for y in (-0.48, 0.48):
                px = distance + x*math.cos(yaw) - y*math.sin(yaw)
                py = x*math.sin(yaw) + y*math.cos(yaw)
                assert px - 0.2 >= 0.15
                assert px + 0.2 <= 2.5 - 0.15
                assert abs(py) + 0.2 <= 1.5 - 0.15


@pytest.mark.parametrize('width,depth', [(1.0, 3.0), (3.0, 1.0), (float('nan'), 3.0), (3.0, -1.0)])
def test_rejects_slots_without_clearance(width, depth):
    with pytest.raises(ValueError):
        inside_distance(width, depth, 0.5, 0.5, 0.48, 0.15, 0.2, 0.1)
