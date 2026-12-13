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
        if state.get('drive'):
            state['drive'](handle.request)
            state['finish']=True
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
    state['node']=node;state['executor']=executor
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


def test_full_pull_in_flow_uses_simulator_odom_and_stops(routing):
    # Real pull-in node + real mux + real bridge, with deterministic TF/odom and
    # a fake controller. Verifies action/stop sequencing, not vehicle dynamics.
    import math
    from geometry_msgs.msg import TransformStamped
    from nav_msgs.msg import Odometry, OccupancyGrid
    from tf2_ros import TransformBroadcaster
    from parking_interfaces.msg import ParkingSlot, ParkingSlotArray
    from parking_interfaces.action import PullIn
    from pull_in.pull_in_server import PullInServer
    state,_,_,gate,_=routing
    state['lease']=False  # only the actual pull-in server may renew the lease
    node=state['node'];executor=state['executor']
    server=PullInServer();executor.add_node(server)
    broadcaster=TransformBroadcaster(node)
    odom_pub=node.create_publisher(Odometry,'/odom',10)
    map_pub=node.create_publisher(OccupancyGrid,'/local_costmap/costmap',10)
    slots_pub=node.create_publisher(ParkingSlotArray,'/parking/tracked_slots',10)
    state['pose']=(-1.5,-3.,math.pi/2);state['moving']=False
    ready=[];preview=[]
    ready_sub=node.create_subscription(Bool,'/parking/available',lambda msg:ready.append(msg.data),10)
    preview_sub=node.create_subscription(RosPath,'/parking/preview_path',lambda msg:preview.append(msg),10)
    small=ParkingSlot(id=1,width=3.3,depth=4.,confidence=.95,back_seen=True)
    small.entrance.orientation.w=1.
    big=ParkingSlot(id=2,width=6.,depth=6.,confidence=.99,back_seen=True)
    big.entrance.position.y=8.;big.entrance.orientation.w=1.
    def sensors():
        stamp=node.get_clock().now().to_msg()
        x,y,yaw=state['pose']
        tf=TransformStamped();tf.header.stamp=stamp;tf.header.frame_id='odom';tf.child_frame_id='link_base'
        tf.transform.translation.x=x;tf.transform.translation.y=y
        tf.transform.rotation.z=math.sin(yaw/2);tf.transform.rotation.w=math.cos(yaw/2)
        broadcaster.sendTransform(tf)
        odom=Odometry();odom.header.stamp=stamp;odom.header.frame_id='odom';odom.child_frame_id='link_base'
        odom.twist.twist.linear.x=.2 if state['moving'] else 0.
        odom_pub.publish(odom)
        grid=OccupancyGrid();grid.header.stamp=stamp;grid.header.frame_id='odom'
        grid.info.resolution=.1;grid.info.width=200;grid.info.height=200
        grid.info.origin.position.x=-10.;grid.info.origin.position.y=-10.;grid.info.origin.orientation.w=1.
        grid.data=[0]*40000;map_pub.publish(grid)
        slots=ParkingSlotArray();slots.header.stamp=stamp;slots.header.frame_id='odom';slots.slots=[small,big]
        slots_pub.publish(slots)
    timer=node.create_timer(.05,sensors)
    def drive(goal):
        state['moving']=True
        poses=goal.path.poses
        for pose in poses[::3]+poses[-1:]:
            q=pose.pose.orientation
            state['pose']=(pose.pose.position.x,pose.pose.position.y,math.atan2(2*q.w*q.z,1-2*q.z*q.z))
            time.sleep(.03)
        state['moving']=False
    state['drive']=drive
    client=ActionClient(node,PullIn,'/parking/pull_in',callback_group=ReentrantCallbackGroup())
    try:
        until(lambda: any(ready),timeout=15.)
        assert any(len(msg.poses)>1 for msg in preview)
        future=client.send_goal_async(PullIn.Goal(slot_id=-1));until(future.done)
        handle=future.result();assert handle.accepted
        result=handle.get_result_async();until(result.done,timeout=20.)
        assert result.result().status==GoalStatus.STATUS_SUCCEEDED, result.result().result.message
        assert result.result().result.code==PullIn.Result.SUCCESS
        assert len(state['goals'])==1
        assert not state['moving']
        from pull_in.pull_in_geometry import inside_distance
        expected = inside_distance(3.3, 4., .5, .5, .48, .15, .08, .08)
        assert state['pose'][0] == pytest.approx(expected, abs=.08)
        assert abs(state['pose'][1]) < .08
    finally:
        timer.cancel();executor.remove_node(server);server.destroy_node()
