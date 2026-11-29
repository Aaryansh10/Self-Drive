import ast
import copy
import math
import time
from pathlib import Path
from types import SimpleNamespace as NS
import pytest
from pull_in.pull_in_geometry import inside_distance

@pytest.mark.parametrize("yaw", [0., math.pi/2, -math.pi/2, math.pi-.01])
def test_outward_goals_keep_inward_translation(yaw):
    source = Path(__file__).parents[1] / "pull_in/pull_in_server.py"
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "select")
    scope = dict(copy=copy, math=math, time=time, inside_distance=inside_distance,
                 PoseStamped=lambda **kw: NS(**kw),
                 Time=type("Time", (), {"from_msg": staticmethod(lambda _: NS(nanoseconds=0))}))
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), scope)
    pose = NS(position=NS(x=2., y=3.), orientation=NS(x=0., y=0., z=math.sin(yaw/2), w=math.cos(yaw/2)))
    slot = NS(id=1, back_seen=True, width=3., depth=4., confidence=1., entrance=pose)
    params=dict(slot_timeout=2., robot_frame="base", max_width=4., min_confidence=.6,
                robot_front=.8, robot_rear=.3, robot_half_width=.4, clearance=.15,
                xy_tolerance=.2, yaw_tolerance=.1)
    fake=NS(slots=NS(header=NS(frame_id="odom", stamp=None), slots=[slot]),
            slot_time=time.monotonic(), p=params.__getitem__,
            get_clock=lambda: NS(now=lambda: NS(nanoseconds=0)),
            tf=NS(lookup_transform=lambda *args: NS(transform=NS(translation=NS(x=0., y=0.)))))
    entrance, inside=scope["select"](fake)
    dx=inside.pose.position.x-2.; dy=inside.pose.position.y-3.
    assert dx*math.cos(yaw)+dy*math.sin(yaw) > 1.15
    assert abs(dx*math.sin(yaw)-dy*math.cos(yaw)) < 1e-10
    for goal in (entrance, inside):
        q=goal.pose.orientation
        heading=math.atan2(2*q.w*q.z, 1-2*q.z*q.z)
        assert math.cos(heading-yaw) == pytest.approx(-1.)
    assert pose.orientation.z == math.sin(yaw/2)

@pytest.mark.parametrize("front,rear", [(.8,.3),(.3,.8)])
def test_asymmetric_outward_footprint(front,rear):
    inset=inside_distance(3., 4., front,rear,.4,.15,.2,.1)
    for error in (-.1,0.,.1):
        yaw=math.pi+error
        for x in (-rear,front):
            for y in (-.4,.4):
                inward=inset+x*math.cos(yaw)-y*math.sin(yaw)
                lateral=x*math.sin(yaw)+y*math.cos(yaw)
                assert inward-.2 >= .15-1e-10
                assert inward+.2 <= 4.-.15
                assert abs(lateral)+.2 <= 1.5-.15
