import math
import pytest
from pull_in.parking_path import (generate_path, footprint, grid_free, in_corridor,
                                  local, overlap, pose_valid, slot_polygon, world)

TARGET = ((0., 0., 0.), 3.3, 4.)
DIMS = (.5, .5, .48)

@pytest.mark.parametrize('side', [-1, 1])
def test_forward_turn_and_stop_inside_selected_slot(side):
    start = (-3., side*3., -side*math.pi/2)
    path = generate_path(start, TARGET, .9, DIMS)
    assert path[0] == pytest.approx(start)
    assert path[-1] == pytest.approx((.9, 0., 0.))
    for a,b in zip(path,path[1:]):
        length=math.dist(a[:2],b[:2])
        assert 0 < length <= .031
        assert (b[0]-a[0])*math.cos(a[2])+(b[1]-a[1])*math.sin(a[2]) > 0
        yaw_delta=abs(math.atan2(math.sin(b[2]-a[2]),math.cos(b[2]-a[2])))
        assert yaw_delta/length <= 1/1.5 + .01
        assert b[0] >= a[0]-1e-10
        assert pose_valid(b,TARGET,start,(),DIMS,.15,3.)
    assert all(0 < x < 4. and abs(y) < 3.3/2 for x,y in footprint(path[-1],*DIMS))


def test_rotated_slot_preserves_geometry():
    origin=(12.,-4.,1.1)
    start=(*world((-3.,-3.),origin),origin[2]+math.pi/2)
    path=generate_path(start,(origin,3.3,4.),.9,DIMS)
    assert local(path[-1],origin)==pytest.approx((.9,0.))
    assert path[-1][2]==pytest.approx(origin[2])

@pytest.mark.parametrize('start', [(-.1,-.1,math.pi/2),(-.3,-.3,math.pi/2),(-3.,0.,math.pi),(1.,0.,0.)])
def test_infeasible_forward_approach_rejected(start):
    with pytest.raises(ValueError):
        generate_path(start,TARGET,.9,DIMS)


def test_neighbouring_parallel_slot_is_not_a_transit_route():
    neighbour=((-4.,-3.,0.),6.2,1.5)
    with pytest.raises(ValueError,match='no bounded'):
        generate_path((-3.,-3.,math.pi/2),TARGET,.9,DIMS,other_slots=[neighbour])


def test_edge_crossing_mouth_rejected_even_when_corners_are_in_union():
    polygon=[(-1.,2.),(1.,1.),(1.,.5),(-1.,1.5)]
    assert not in_corridor(polygon,((0.,0.,0.),2.,4.),(-3.,0.,0.),6.)


def test_costmap_checks_polygon_interior_unknown_and_bounds():
    data=[0]*100
    grid=(1.,10,10,(0.,0.,0.),data)
    polygon=[(2.1,2.1),(5.9,2.1),(5.9,5.9),(2.1,5.9)]
    assert grid_free(polygon,grid)
    for cost in (-1,100):
        data[4*10+4]=cost
        assert not grid_free(polygon,grid)
    data[44]=99
    assert grid_free(polygon,grid)  # full footprint already accounts for robot size
    data[44]=0
    assert not grid_free([(-.1,0.),(1.,0.),(1.,1.),(-.1,1.)],grid)


def test_full_path_rejected_when_costmap_blocks_mouth():
    size=120; res=.1
    data=[0]*(size*size)
    # Wall at x=-0.1 across the entire approach, not just the centreline.
    for y in range(size): data[y*size+59]=100
    grid=(res,size,size,(-6.,-6.,0.),data)
    with pytest.raises(ValueError,match='no bounded'):
        generate_path((-3.,0.,0.),TARGET,.9,DIMS,grid=grid)


def test_turn_can_finish_inside_mouth_when_footprint_fits():
    start=(-2.,-2.,math.pi/2)
    path=generate_path(start,TARGET,.768,DIMS)
    assert any(x>0 and abs(yaw)>.01 for x,y,yaw in path)
    assert all(pose_valid(p,TARGET,start,(),DIMS,.15,3.) for p in path)


@pytest.mark.parametrize('side',[-1,1])
def test_exact_radius_turn_fits_normal_side_on_approach(side):
    start=(-1.5,side*3.,-side*math.pi/2)
    path=generate_path(start,TARGET,.768,DIMS)
    assert path[0]==pytest.approx(start)
    assert path[-1]==pytest.approx((.768,0.,0.))
    for a,b in zip(path,path[1:]):
        step=math.dist(a[:2],b[:2])
        assert 0 < step <= .031
        angle=abs(math.atan2(math.sin(b[2]-a[2]),math.cos(b[2]-a[2])))
        assert angle/step<=1/1.5+.001
        assert pose_valid(b,TARGET,start,(),DIMS,.15,3.)
