"""Action sequencing tests using generated ROS messages and controllable Nav2 futures."""
from concurrent.futures import Future
from types import SimpleNamespace as NS
import threading
import time
from unittest.mock import Mock

import pytest
pytest.importorskip('nav2_msgs')
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
from parking_interfaces.action import PullIn
from pull_in.pull_in_server import PullInServer


def done(value):
    future = Future()
    future.set_result(value)
    return future


def server(statuses):
    handles = []
    for status in statuses:
        handle = Mock(accepted=True)
        handle.get_result_async.return_value = done(NS(status=status, result=NS(
            error_code=104, error_msg='controller could not make progress')))
        handle.cancel_goal_async.return_value = done(NS())
        handles.append(handle)
    goal = Mock(is_cancel_requested=False, request=NS(slot_id=-1))
    pose = PoseStamped()
    pose.pose.orientation.w = 1.0
    stamp = pose.header.stamp
    fake = NS(lock=threading.Lock(), busy=True, gate=Mock(), feedback=Mock(),
              select=Mock(return_value=(pose, pose, NS())), nav=Mock(), status_pub=Mock(),
              make_path=Mock(return_value=Path()), monitor=Mock(), heartbeat=Mock(), lease_live=False,
              wait_stopped=Mock(),
              idle=True, idle_time=float('inf'), odom=NS(twist=NS(twist=NS(
                  linear=NS(x=0, y=0), angular=NS(z=0)))), odom_time=time.monotonic(),
              tf=Mock(), get_logger=lambda: Mock(),
              get_clock=lambda: NS(now=lambda: NS(to_msg=lambda: stamp, nanoseconds=0)))
    fake.tf.lookup_transform.return_value = NS(header=NS(stamp=stamp), transform=NS(
        translation=NS(x=0, y=0), rotation=NS(x=0, y=0, z=0, w=1)))
    values = dict(handoff_timeout=1., stage_timeout=1., stop_timeout=1., behavior_tree='',
                  robot_frame='link_base', xy_tolerance=.2, yaw_tolerance=.1,
                  stopped_duration=0., stopped_speed=.03, stopped_yaw_rate=.03)
    fake.p = values.__getitem__
    fake.nav.send_goal_async.side_effect = [done(h) for h in handles]
    def wait(predicate, timeout, goal=None):
        if not predicate():
            raise RuntimeError('timeout')
    fake.wait = wait
    return fake, goal, handles


def test_one_finite_path_required_for_success():
    fake, goal, _ = server([GoalStatus.STATUS_SUCCEEDED])
    result = PullInServer.execute(fake, goal)
    assert result.code == PullIn.Result.SUCCESS
    assert fake.nav.send_goal_async.call_count == 1
    sent = fake.nav.send_goal_async.call_args.args[0]
    assert sent.controller_id == "ParkingFollowPath"
    assert sent.goal_checker_id == "parking_goal_checker"
    assert not fake.lease_live
    assert fake.wait_stopped.call_count == 2
    goal.succeed.assert_called_once()
    assert not fake.busy


def test_path_failure_never_retries_or_reports_success():
    fake, goal, _ = server([GoalStatus.STATUS_ABORTED])
    result = PullInServer.execute(fake, goal)
    assert result.code == PullIn.Result.FAILED
    assert fake.nav.send_goal_async.call_count == 1
    goal.abort.assert_called_once()
    assert 'error_code=104' in result.message
    assert 'controller could not make progress' in result.message


def test_tracking_violation_cancels_path():
    fake, goal, handles = server([GoalStatus.STATUS_SUCCEEDED])
    fake.monitor.side_effect = [None, RuntimeError('parking endpoint overshoot; canceling')]
    result = PullInServer.execute(fake, goal)
    assert result.code == PullIn.Result.FAILED
    assert 'overshoot' in result.message
    handles[0].cancel_goal_async.assert_called_once()
    goal.succeed.assert_not_called()


def test_geometry_failure_never_sends_path():
    fake, goal, _ = server([])
    fake.make_path.side_effect = ValueError('no bounded forward path')
    assert PullInServer.execute(fake, goal).code == PullIn.Result.FAILED
    fake.nav.send_goal_async.assert_not_called()


def test_handoff_failure_never_sends_nav_goal():
    fake, goal, _ = server([])
    fake.idle = False
    assert PullInServer.execute(fake, goal).code == PullIn.Result.FAILED
    fake.nav.send_goal_async.assert_not_called()


def test_cancel_propagates_to_active_goal():
    fake, goal, handles = server([GoalStatus.STATUS_SUCCEEDED])
    original_wait = fake.wait
    calls = 0
    def wait(predicate, timeout, goal_arg=None):
        nonlocal calls
        calls += 1
        if calls == 4:
            goal.is_cancel_requested = True
            raise RuntimeError('canceled')
        original_wait(predicate, timeout, goal_arg)
    fake.wait = wait
    assert PullInServer.execute(fake, goal).code == PullIn.Result.FAILED
    handles[0].cancel_goal_async.assert_called_once()
    goal.canceled.assert_called_once()


def test_late_goal_response_is_canceled_and_reset_remains_blocked():
    fake, goal, handles = server([GoalStatus.STATUS_SUCCEEDED])
    pending = Future()
    fake.nav.send_goal_async.side_effect = [pending]
    assert PullInServer.execute(fake, goal).code == PullIn.Result.FAILED
    assert fake.busy
    pending.set_result(handles[0])
    handles[0].cancel_goal_async.assert_called_once()


def test_stopped_outside_goal_tolerance_is_failure():
    fake, goal, _ = server([GoalStatus.STATUS_SUCCEEDED])
    fake.tf.lookup_transform.return_value.transform.translation.x = 0.4
    assert PullInServer.execute(fake, goal).code == PullIn.Result.FAILED
    goal.succeed.assert_not_called()


def selection_server(slots):
    from parking_interfaces.msg import ParkingSlotArray
    msg = ParkingSlotArray()
    msg.header.frame_id = 'odom'
    msg.header.stamp.sec = 10
    msg.slots = slots
    values = dict(slot_timeout=2., robot_frame='link_base', max_width=4., min_confidence=.6,
                  robot_front=.5, robot_rear=.5, robot_half_width=.48, clearance=.15,
                  xy_tolerance=.2, yaw_tolerance=.1)
    fake = NS(slots=msg, slot_time=time.monotonic(), p=values.__getitem__, tf=Mock(),
              get_clock=lambda: NS(now=lambda: NS(nanoseconds=10_000_000_000)))
    fake.tf.lookup_transform.return_value = NS(transform=NS(translation=NS(x=0., y=0.)))
    return fake


def slot(identity, width, x, complete=True):
    from parking_interfaces.msg import ParkingSlot
    s = ParkingSlot(id=identity, width=float(width), depth=3., confidence=.9, back_seen=complete)
    s.entrance.position.x = float(x)
    s.entrance.orientation.w = 1.
    return s


def test_selects_nearest_small_complete_slot_and_freezes_poses():
    fake = selection_server([slot(1, 6.2, 1), slot(2, 3., 2, False),
                             slot(3, 4., 3), slot(4, 3., 4)])
    entrance, inside = PullInServer.select(fake)
    assert entrance.pose.position.x == 3.
    assert inside.pose.position.x > 3.8
    fake.slots.slots[2].entrance.position.x = 100.
    assert entrance.pose.position.x == 3.


def test_stale_slot_message_rejected_even_if_recently_received():
    fake = selection_server([slot(1, 3., 2)])
    fake.slots.header.stamp.sec = 5
    with pytest.raises(ValueError, match='stale'):
        PullInServer.select(fake)


def test_large_or_partial_slots_do_not_trigger():
    fake = selection_server([slot(1, 6.2, 1), slot(2, 3., 2, False)])
    with pytest.raises(ValueError, match='no complete'):
        PullInServer.select(fake)

@pytest.mark.parametrize('position,message', [((1.01,0.,0.),'overshoot'),
                                               ((.5,.3,0.),'tracking error')])
def test_runtime_monitor_rejects_overshoot_and_deviation(position,message):
    from pull_in.parking_path import generate_path
    start=(-3.,0.,0.); target=((0.,0.,0.),3.3,4.); dimensions=(.5,.5,.48)
    samples=generate_path(start,target,.9,dimensions)
    values={'max_tracking_error':.2,'xy_tolerance':.08,'clearance':.15,'approach_corridor_width':3.}
    fake=NS(maneuver=(samples,target,start,[],dimensions),robot_pose=lambda:position,p=values.__getitem__)
    with pytest.raises(RuntimeError,match=message):
        PullInServer.monitor(fake)


def test_runtime_monitor_rejects_new_obstacle():
    from pull_in.parking_path import generate_path
    start=(-3.,0.,0.); target=((0.,0.,0.),3.3,4.); dimensions=(.5,.5,.48)
    samples=generate_path(start,target,.9,dimensions)
    values={'max_tracking_error':.2,'xy_tolerance':.08,'clearance':.15,'approach_corridor_width':3.}
    grid=(.1,120,120,(-6.,-6.,0.),[100]*14400)
    fake=NS(maneuver=(samples,target,start,[],dimensions),robot_pose=lambda:(.5,0.,0.),
            p=values.__getitem__,grid=lambda:grid)
    with pytest.raises(RuntimeError,match='encounters obstacle'):
        PullInServer.monitor(fake)


def test_stale_costmap_is_rejected():
    fake=NS(costmap=NS(),costmap_time=time.monotonic()-2.,p=lambda _:1.)
    with pytest.raises(RuntimeError,match='no fresh local costmap'):
        PullInServer.grid(fake)


def test_stopped_requires_fresh_odometry_and_low_speed():
    from nav_msgs.msg import Odometry
    odom=Odometry();odom.header.stamp.sec=10
    values={'stopped_speed':.03,'stopped_yaw_rate':.03}
    fake=NS(odom=odom,odom_time=time.monotonic(),p=values.__getitem__,
            get_clock=lambda:NS(now=lambda:NS(nanoseconds=10_000_000_000)))
    assert PullInServer.is_stopped(fake)
    odom.twist.twist.linear.x=.1
    assert not PullInServer.is_stopped(fake)
    odom.twist.twist.linear.x=0.
    odom.header.stamp.sec=8
    assert not PullInServer.is_stopped(fake)


def test_availability_requires_feasible_path_and_does_not_replace_active_maneuver():
    fake=NS(busy=False,safe=Mock(),ready=Mock(),status_pub=Mock(),preview_pub=Mock(),is_stopped=lambda:True,odometry_fresh=lambda:True,
            select=Mock(side_effect=ValueError('turn cannot fit')),get_logger=lambda:Mock())
    PullInServer.publish_ready(fake)
    assert not fake.ready.publish.call_args.args[0].data
    assert fake.select.call_args.kwargs=={'with_slot':True,'require_path':True}
    fake.busy=True;fake.select.reset_mock()
    PullInServer.publish_ready(fake)
    fake.select.assert_not_called()
    assert not fake.safe.publish.call_args.args[0].data


def test_unreachable_nearest_does_not_hide_reachable_slot():
    fake=selection_server([slot(1,3.,2),slot(2,3.,4)])
    fake.make_path=Mock(side_effect=[ValueError('turn cannot fit'),Path()])
    fake.preview_pub=Mock()
    _,_,chosen=PullInServer.select(fake,with_slot=True,require_path=True)
    assert chosen.id==2
    assert fake.make_path.call_count==2
    fake.preview_pub.publish.assert_called_once()


def test_explicit_unreachable_slot_never_switches_to_another():
    fake=selection_server([slot(1,3.,2),slot(2,3.,4)])
    fake.make_path=Mock(side_effect=ValueError('turn cannot fit'))
    fake.preview_pub=Mock()
    with pytest.raises(ValueError,match='slot 1: turn cannot fit'):
        PullInServer.select(fake,slot_id=1,with_slot=True,require_path=True)
    assert fake.make_path.call_count==1
    fake.preview_pub.publish.assert_not_called()


def test_missing_odometry_blocks_trigger_before_handoff():
    fake=NS(busy=False,safe=Mock(),ready=Mock(),status_pub=Mock(),preview_pub=Mock(),
            is_stopped=lambda:False,odometry_fresh=lambda:False,p=lambda _: '/odom',
            select=Mock(),get_logger=lambda:Mock())
    PullInServer.publish_ready(fake)
    fake.select.assert_not_called()
    assert not fake.ready.publish.call_args.args[0].data
    assert 'no fresh odometry on /odom' in fake.status_pub.publish.call_args.args[0].data


def test_timeout_identifies_handoff_stage(monkeypatch):
    import pull_in.pull_in_server as module
    monkeypatch.setattr(module.rclpy,'ok',lambda:True)
    fake=NS(phase='HANDOFF',odom=None,idle=False,idle_time=time.monotonic(),odom_time=0.)
    with pytest.raises(RuntimeError,match='timeout in HANDOFF: lane_idle=False'):
        PullInServer.wait(fake,lambda:False,0.)
