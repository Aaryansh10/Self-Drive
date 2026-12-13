import math
import pytest
from pull_in.pull_in_geometry import inside_distance


@pytest.mark.parametrize('depth', [2.5, 4., 6.])
def test_full_footprint_clears_entrance_and_back(depth):
    distance = inside_distance(3.0, depth, 0.5, 0.5, 0.48, 0.15, 0.2, 0.1)
    assert distance == pytest.approx(depth - 0.5 - 0.48*math.sin(0.1) - 0.35)
    for yaw in (-0.1, 0, 0.1):
        for x in (-0.5, 0.5):
            for y in (-0.48, 0.48):
                px = distance + x*math.cos(yaw) - y*math.sin(yaw)
                py = x*math.sin(yaw) + y*math.cos(yaw)
                assert px - 0.2 >= 0.15
                assert px + 0.2 <= depth - 0.15
                assert abs(py) + 0.2 <= 1.5 - 0.15


@pytest.mark.parametrize('width,depth', [(1.0, 3.0), (3.0, 1.0), (float('nan'), 3.0), (3.0, -1.0)])
def test_rejects_slots_without_clearance(width, depth):
    with pytest.raises(ValueError):
        inside_distance(width, depth, 0.5, 0.5, 0.48, 0.15, 0.2, 0.1)


def quaternion(roll, pitch, yaw):
    cr,sr=math.cos(roll/2),math.sin(roll/2)
    cp,sp=math.cos(pitch/2),math.sin(pitch/2)
    cy,sy=math.cos(yaw/2),math.sin(yaw/2)
    return (sr*cp*cy-cr*sp*sy, cr*sp*cy+sr*cp*sy,
            cr*cp*sy-sr*sp*cy, cr*cp*cy+sr*sp*sy)


@pytest.mark.parametrize('roll,pitch,yaw',[(.01,.02,1.2),(-.03,.04,-2.),(0.,0.,math.pi)])
def test_robot_yaw_accepts_small_suspension_tilt(roll,pitch,yaw):
    from pull_in.pull_in_geometry import planar_yaw
    q=quaternion(roll,pitch,yaw)
    result=planar_yaw(q,max_tilt=.15)
    assert math.atan2(math.sin(result-yaw),math.cos(result-yaw))==pytest.approx(0.)
    assert planar_yaw(tuple(-v for v in q),max_tilt=.15)==pytest.approx(result)


def test_map_poses_stay_strict_and_bad_robot_orientation_is_rejected():
    from pull_in.pull_in_geometry import planar_yaw
    with pytest.raises(ValueError,match='roll/pitch'):
        planar_yaw(quaternion(.02,0.,0.))
    with pytest.raises(ValueError,match='roll/pitch'):
        planar_yaw(quaternion(.3,0.,0.),max_tilt=.15)
    for q in [(0.,0.,0.,0.),(0.,0.,0.,float('nan')),(0.,0.,0.,2.)]:
        with pytest.raises(ValueError): planar_yaw(q,max_tilt=.15)
