#!/usr/bin/env python3
"""Live ROS regression check. Run with a built workspace sourced; uses ROS_DOMAIN_ID=87.
Starts its own stop server; no simulator or moving robot is needed.
"""
import os
import math
os.environ['ROS_DOMAIN_ID'] = '87'
from pathlib import Path
import subprocess
import time
import rclpy
from ament_index_python.packages import get_package_prefix
from rclpy.action import ActionClient
from geometry_msgs.msg import Twist, PoseStamped
from nav_msgs.msg import Odometry
from std_msgs.msg import Float32
from vision_interfaces.msg import DetectionArray, Detection2D
from stop_interfaces.action import Stop


def main():
    rclpy.init()
    node = rclpy.create_node('stop_regression')
    odom = node.create_publisher(Odometry, '/odom', 10)
    lane = node.create_publisher(DetectionArray, '/detections_lane', 10)
    drive = node.create_publisher(Twist, '/cmd_vel_drive', 10)
    line_heading_pub = node.create_publisher(PoseStamped, '/function_test/stop_line_heading', 10)
    commands = []
    subscription = node.create_subscription(Twist, '/cmd_vel', lambda m: commands.append(m.linear.x), 10)
    steering = []
    steering_sub = node.create_subscription(Twist, '/cmd_vel', lambda m: steering.append(m.angular.z), 10)
    approach_distances = []
    approach_sub = node.create_subscription(Float32, '/function_test/stop_approach_distance',
                                            lambda m: approach_distances.append(m.data), 10)
    client = ActionClient(node, Stop, 'stop')
    executable = Path(get_package_prefix('stop_action')) / 'lib/stop_action/stop_action'
    process = subprocess.Popen([str(executable), '--ros-args',
                                '--params-file', str(Path(__file__).resolve().parents[1] / 'config/stop_server.yaml'),
                                '-p', 'use_sim_time:=false', '-p', 'goal_timeout:=3.0', '-p', 'pedestrian_clear_time:=0.2',
                                '-p', 'detection_timeout:=0.3', '-p', 'straight_stop_approach:=true',
                                '-p', 'stop_sign_hold_time:=1.5', '-p', 'align_heading_to_stop_line:=true'])
    occupied = True
    send_lane = True
    lateral_speed = 0.0
    heading = 0.0
    line_heading = 0.0
    send_heading = True
    feedback = []

    def pump(duration):
        end = time.monotonic() + duration
        while time.monotonic() < end:
            odometry = Odometry()
            odometry.pose.pose.orientation.z = math.sin(heading / 2)
            odometry.pose.pose.orientation.w = math.cos(heading / 2)
            odometry.twist.twist.linear.y = lateral_speed
            odom.publish(odometry)
            if send_heading:
                line = PoseStamped()
                line.header.frame_id = 'odom'
                line.header.stamp = node.get_clock().now().to_msg()
                line.pose.orientation.z = math.sin(line_heading / 2)
                line.pose.orientation.w = math.cos(line_heading / 2)
                line_heading_pub.publish(line)
            msg = DetectionArray()
            if occupied:
                d = Detection2D()
                d.class_name = 'pedestrian'
                d.depth_valid = True
                d.is_in_lane = True
                msg.detections.append(d)
            if send_lane:
                lane.publish(msg)
            cmd = Twist()
            cmd.linear.x = 0.5
            cmd.angular.z = -0.5
            drive.publish(cmd)
            rclpy.spin_once(node, timeout_sec=0.02)
            time.sleep(0.01)

    def goal(cls, distance=0.01):
        g = Stop.Goal()
        g.target_class = cls
        g.obstacle_distance = distance
        g.hold_time = 9.0  # must not control pedestrian release or sign dwell
        future = client.send_goal_async(g, feedback_callback=lambda msg: feedback.append(msg.feedback))
        deadline = time.monotonic() + 3
        while not future.done() and time.monotonic() < deadline:
            pump(0.05)
        assert future.done(), 'goal response timed out'
        return future.result()

    try:
        assert client.wait_for_server(timeout_sec=10), 'server unavailable'
        pump(0.4)
        assert 0.5 in commands, 'navigation passthrough missing'
        assert any(v < -0.4 for v in steering), 'ordinary steering passthrough missing'
        send_heading = False
        pump(0.6)
        gh = goal('stop_sign', 5.0)
        assert gh.accepted
        pump(0.15)
        commands.clear()
        pump(0.15)
        assert commands and all(v == 0 for v in commands), 'missing stop-line heading allowed motion'
        canceled = gh.cancel_goal_async()
        pump(0.2)
        assert canceled.done() and canceled.result().goals_canceling
        send_heading = True
        pump(0.2)
        gh = goal('stop_sign', 5.0)
        assert gh.accepted
        pump(0.2)  # drain commands published before the goal was accepted
        assert any(d > 4.0 for d in approach_distances), 'approach distance was not published'
        steering.clear()
        pump(0.15)
        assert steering and all(abs(v) < 0.01 for v in steering), 'straight approach allowed a right turn'
        line_heading = 0.2
        pump(0.3)
        steering.clear()
        pump(0.15)
        assert any(v > 0.05 for v in steering), 'stop-line normal did not steer the approach left'
        line_heading = 0.0
        pump(0.4)
        heading = -0.2
        steering.clear()
        pump(0.15)
        assert any(v > 0.05 for v in steering), 'heading hold did not correct rightward drift'
        canceled = gh.cancel_goal_async()
        pump(0.2)
        assert canceled.done() and canceled.result().goals_canceling
        assert approach_distances[-1] < 0.0, 'approach path extension was not cleared'
        heading = 0.0
        pump(0.1)
        assert not goal('barrel').accepted
        assert not goal('pothole').accepted
        assert not goal('stop_line').accepted  # line geometry is part of a stop_sign goal
        gh = goal('pedestrian')
        assert gh.accepted
        result = gh.get_result_async()
        pump(1.2)  # longer than approach timeout
        assert not result.done(), 'pedestrian released while occupied'
        commands.clear()
        pump(0.2)
        assert commands and all(v == 0 for v in commands), 'navigation overrides stop'
        send_lane = False
        occupied = False
        pump(0.6)
        assert not result.done(), 'stale lane data released pedestrian'
        send_lane = True
        pump(0.5)
        assert result.done() and result.result().result.success
        line_heading = 0.3
        pump(0.25)
        gh = goal('stop_sign')
        assert gh.accepted
        result = gh.get_result_async()
        pump(0.3)
        assert result.done() and not result.result().result.success, \
            'misaligned stop was allowed to proceed through the intersection'
        line_heading = 0.0
        pump(0.25)
        gh = goal('stop_sign')
        assert gh.accepted
        result = gh.get_result_async()
        pump(1.1)
        assert not result.done(), 'timed stop ended before 1.5 seconds'
        commands.clear()
        pump(0.7)
        assert result.done() and result.result().result.success, 'timed stop did not finish'
        released = [v for v in commands if v > 0.001]
        assert released and released[0] < 0.06 and max(released) < 0.3, \
            'navigation resumed without a gradual acceleration ramp'
        # Braking must account for speed on either planar axis. At 1 m/s and
        # 0.7 m remaining, the stop-sign braking trigger has already been reached.
        lateral_speed = 1.0
        pump(0.2)
        feedback.clear()
        gh = goal('stop_sign', 0.7)
        assert gh.accepted
        pump(0.3)
        assert any(f.state == 'BRAKING' and f.speed > 0.9 for f in feedback), \
            'planar odometry speed did not trigger braking'
        canceled = gh.cancel_goal_async()
        pump(0.3)
        assert canceled.done() and canceled.result().goals_canceling
        lateral_speed = 0.0
        pump(0.2)
        occupied = True
        gh = goal('pedestrian')
        pump(0.3)
        canceled = gh.cancel_goal_async()
        pump(0.3)
        assert canceled.done() and canceled.result().goals_canceling
        # The test-only terminal class stops without pedestrian clearance and
        # holds zero after returning SUCCESS, even with continuing drive input.
        send_lane = False
        gh = goal('finish_barrel', 0.6)
        assert gh.accepted
        result = gh.get_result_async()
        pump(0.4)
        assert result.done() and result.result().result.success
        commands.clear()
        pump(0.4)
        assert commands and all(v == 0 for v in commands), 'finish stop released navigation'
        assert not goal('pedestrian').accepted, 'terminal hold released by a new goal'
        gh = goal('finish_barrel', 0.0)
        assert gh.accepted, 'repeated immediate halt should be idempotent'
        result = gh.get_result_async()
        commands.clear()
        pump(0.3)
        assert result.done() and result.result().result.success
        assert commands and all(v == 0 for v in commands)
        print('PASS: passthrough, override, class rejection, occupancy/staleness, dwell, cancellation, terminal hold')
    finally:
        process.terminate()
        process.wait(timeout=5)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
