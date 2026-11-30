"""ROS integration: real C++ mux/bridge, fake controller, isolated DDS domain.

Run after building mapping_cpp/lane_change and sourcing the install overlay.
No robot or simulator is connected by this test.
"""
import os
from pathlib import Path
import subprocess
import threading
import time

import pytest
pytest.importorskip('rclpy')
pytest.importorskip('nav2_msgs')
from ament_index_python.packages import get_package_prefix, PackageNotFoundError
import rclpy
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import QoSProfile, DurabilityPolicy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path as RosPath
from nav2_msgs.action import FollowPath
from std_msgs.msg import Bool


def until(predicate, timeout=8.):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        if predicate(): return
        time.sleep(.02)
    raise AssertionError('ROS routing test timed out')


@pytest.fixture
def routing(monkeypatch):
    try:
        bridge=Path(get_package_prefix('mapping_cpp'))/'lib/mapping_cpp/path_bridge'
        mux=Path(get_package_prefix('lane_change'))/'lib/lane_change/lane_path_mux'
    except PackageNotFoundError:
        pytest.skip('build/source mapping_cpp and lane_change for routing integration')
    monkeypatch.setenv('ROS_DOMAIN_ID',str(180+os.getpid()%20))
    monkeypatch.setenv('ROS_LOCALHOST_ONLY','1')
    monkeypatch.setenv('ROS_LOG_DIR','/tmp/parking-routing-test-logs')
    rclpy.init()
    node=rclpy.create_node('parking_routing_test')
    group=ReentrantCallbackGroup()
    state={'goals':[], 'finish':False, 'lease':True, 'reject':False, 'canceled':False, 'paths':0}
    def execute(handle):
        state['goals'].append(handle.request)
        while not state['finish'] and not handle.is_cancel_requested:
            handle.publish_feedback(FollowPath.Feedback(distance_to_goal=1.,speed=.1))
            time.sleep(.02)
        if handle.is_cancel_requested:
            state['canceled']=True
            handle.canceled()
        else:
            handle.succeed()
        return FollowPath.Result()
    controller=ActionServer(node,FollowPath,'/follow_path',execute,
        goal_callback=lambda _: GoalResponse.REJECT if state['reject'] else GoalResponse.ACCEPT,
        cancel_callback=lambda _: CancelResponse.ACCEPT,callback_group=group)
    qos=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
    gate=node.create_publisher(Bool,'/lane_follow/enable',qos)
    lease=node.create_publisher(Bool,'/parking/heartbeat',1)
    lane=node.create_publisher(RosPath,'/path/right_centerline',10)
    timer=node.create_timer(.1,lambda: lease.publish(Bool(data=True)) if state['lease'] else None)
    def on_path(_): state['paths']+=1
    sub=node.create_subscription(RosPath,'/path/selected_centerline',on_path,10)
    client=ActionClient(node,FollowPath,'/parking/follow_path',callback_group=group)
    executor=MultiThreadedExecutor(num_threads=4);executor.add_node(node)
    thread=threading.Thread(target=executor.spin,daemon=True);thread.start()
    logs=[open('/tmp/parking-routing-'+name+'.log','w') for name in ('bridge','mux')]
    processes=[subprocess.Popen([str(exe)],stdout=log,stderr=subprocess.STDOUT)
               for exe,log in zip((bridge,mux),logs)]
    try:
        until(client.server_is_ready)
        gate.publish(Bool(data=False));time.sleep(.5)
        path=RosPath();path.header.frame_id='odom'
        for x in (0.,.5,1.):
            p=PoseStamped();p.header.frame_id='odom';p.pose.position.x=x;p.pose.orientation.w=1.
            path.poses.append(p)
        goal=FollowPath.Goal(path=path,controller_id='ParkingFollowPath',goal_checker_id='parking_goal_checker')
        yield state,client,goal,gate,lane
    finally:
        state['finish']=True
        for process in processes: process.terminate()
        for process in processes: process.wait(timeout=5)
        for log in logs: log.close()
        executor.shutdown();thread.join(timeout=5)
        controller.destroy();node.destroy_node();rclpy.shutdown()


def send(client,goal):
    future=client.send_goal_async(goal);until(future.done)
    handle=future.result();assert handle.accepted
    return handle


def test_one_path_no_lane_preemption_and_hold(routing):
    state,client,goal,gate,lane=routing
    handle=send(client,goal);until(lambda:len(state['goals'])==1)
    assert state['goals'][0]==goal
    for _ in range(5):
        lane.publish(goal.path);gate.publish(Bool(data=True));time.sleep(.05)
    assert len(state['goals'])==1 and state['paths']==0
    second=client.send_goal_async(goal);until(second.done)
    assert not second.result().accepted
    result=handle.get_result_async();assert not result.done()
    state['finish']=True;until(result.done)
    assert result.result().status==GoalStatus.STATUS_SUCCEEDED
    lane.publish(goal.path);time.sleep(.2)
    assert state['paths']==0  # held even after successful completion
    gate.publish(Bool(data=True));time.sleep(.2)
    lane.publish(goal.path);until(lambda:state['paths']>0)

@pytest.mark.parametrize('cause',['cancel','lease'])
def test_cancellation_reaches_controller_before_result(routing,cause):
    state,client,goal,gate,lane=routing
    handle=send(client,goal);until(lambda:len(state['goals'])==1)
    result=handle.get_result_async()
    if cause=='cancel':
        future=handle.cancel_goal_async();until(future.done)
    else: state['lease']=False
    until(result.done)
    assert state['canceled']
    expected=GoalStatus.STATUS_CANCELED if cause=='cancel' else GoalStatus.STATUS_ABORTED
    assert result.result().status==expected
    lane.publish(goal.path);time.sleep(.2)
    assert state['paths']==0


def test_controller_rejection_propagates(routing):
    state,client,goal,gate,lane=routing
    state['reject']=True
    handle=send(client,goal);result=handle.get_result_async();until(result.done)
    assert result.result().status==GoalStatus.STATUS_ABORTED
    assert not state['goals']
