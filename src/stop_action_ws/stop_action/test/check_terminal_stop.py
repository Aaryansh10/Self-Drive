#!/usr/bin/env python3
"""Isolated live ROS test of endpoint stops and actuator latching; no robot needed."""
import os
os.environ['ROS_DOMAIN_ID'] = '89'
from pathlib import Path
import subprocess
import time
import rclpy
from rclpy.action import ActionClient
from ament_index_python.packages import get_package_prefix
from geometry_msgs.msg import Twist, Vector3
from nav_msgs.msg import Odometry
from vision_interfaces.msg import DetectionArray, Detection2D
from stop_interfaces.action import Stop


def run_case(cls, distance, expected=True):
    node = rclpy.create_node('terminal_stop_regression')
    odom = node.create_publisher(Odometry, '/odom', 10)
    lane = node.create_publisher(DetectionArray, '/detections_lane', 10)
    drive = node.create_publisher(Twist, '/cmd_vel_drive', 10)
    commands = []
    sub = node.create_subscription(Twist, '/cmd_vel', lambda m: commands.append(m.linear.x), 10)
    client = ActionClient(node, Stop, 'stop')
    executable = Path(get_package_prefix('stop_action')) / 'lib/stop_action/stop_action'
    process = subprocess.Popen([str(executable), '--ros-args', '-p', 'allow_barrel_stops:=true'])
    in_lane = False

    def pump(seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            odom.publish(Odometry())
            msg = DetectionArray()
            msg.header.stamp = node.get_clock().now().to_msg()
            d = Detection2D(class_name=cls, is_in_lane=in_lane, depth_valid=True)
            d.position.x = distance
            d.distance = distance
            msg.detections.append(d)
            lane.publish(msg)
            drive.publish(Twist(linear=Vector3(x=0.5)))
            rclpy.spin_once(node, timeout_sec=0.02)
            time.sleep(0.01)

    def send():
        goal = Stop.Goal(target_class=cls, obstacle_distance=distance, terminal_stop=True)
        response = client.send_goal_async(goal)
        deadline = time.monotonic() + 3
        while not response.done() and time.monotonic() < deadline:
            pump(0.05)
        assert response.done(), 'goal response timed out'
        return response.result()

    try:
        assert client.wait_for_server(timeout_sec=10)
        pump(0.4)
        if cls == 'barrel':
            assert not send().accepted, 'out-of-lane barrel accepted'
        in_lane = True
        pump(0.4)
        gh = send()
        assert gh.accepted
        result = gh.get_result_async()
        pump(0.7)
        assert result.done(), 'terminal stop waited for pedestrian removal'
        assert result.result().result.success == expected
        commands.clear()
        pump(0.4)
        assert commands and all(v == 0.0 for v in commands), 'drive command escaped terminal latch'
        assert not send().accepted, 'terminal latch reset by another goal'
        print(f'PASS: {cls}, gap={distance}, success={expected}, terminal actuator hold')
    finally:
        process.terminate()
        process.wait(timeout=5)
        client.destroy()
        node.destroy_subscription(sub)
        node.destroy_node()


if __name__ == '__main__':
    rclpy.init()
    try:
        run_case('barrel', 0.5)
        run_case('pedestrian', 1.8)
        run_case('barrel', 0.05, expected=False)
        run_case('hold', 0.0)
    finally:
        rclpy.shutdown()
