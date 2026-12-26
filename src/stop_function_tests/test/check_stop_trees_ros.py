#!/usr/bin/env python3
"""Real stop-test executor/server with synthetic perception; use an isolated ROS domain."""
from pathlib import Path
import signal
import subprocess
import tempfile
import time

import rclpy
from rclpy.action import ActionServer
from rclpy.qos import QoSProfile, DurabilityPolicy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool, String
from fusion_interfaces.msg import TrackedObstacle, TrackedObstacleArray
from vision_interfaces.msg import DetectionArray, Detection2D
from lane_change_interfaces.action import LaneChange

ROOT = Path(__file__).resolve().parents[3]


def check(test, first=None, terminal_pedestrian=False, bypass=False, too_close=False):
    node = rclpy.create_node('stop_tree_regression')
    targets = node.create_publisher(TrackedObstacleArray, '/tracked_obstacles', 10)
    lane = node.create_publisher(DetectionArray, '/detections_lane', 10)
    odom = node.create_publisher(Odometry, '/odom', 10)
    drive = node.create_publisher(Twist, '/cmd_vel_drive', 10)
    results, commands, gates, changes = [], [], [], []
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    subscriptions = [
        node.create_subscription(String, '/function_test/result', lambda m: results.append(m.data), latched),
        node.create_subscription(Bool, '/lane_follow/enable', lambda m: gates.append(m.data), latched),
        node.create_subscription(Twist, '/cmd_vel', lambda m: commands.append(m.linear.x), 10),
    ]

    def change(gh):
        changes.append(gh.request)
        gh.succeed()
        return LaneChange.Result(code=LaneChange.Result.SUCCESS)

    server = ActionServer(node, LaneChange, 'lane_change', change)
    observed = None
    occupied = False
    processes = []

    def pump(seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            msg = TrackedObstacleArray()
            msg.header.stamp = node.get_clock().now().to_msg()
            if observed:
                cls, distance, identity, world_x = observed
                d = TrackedObstacle(class_name=cls, id=identity, hits=5)
                d.range = distance
                d.position_base.x = distance
                d.position_odom.x = world_x
                msg.obstacles.append(d)
            targets.publish(msg)
            perception = DetectionArray()
            perception.header.stamp = msg.header.stamp
            if occupied:
                perception.detections.append(Detection2D(class_name='pedestrian', is_in_lane=True, depth_valid=True))
            lane.publish(perception)
            o = Odometry()
            o.pose.pose.orientation.w = 1.0
            odom.publish(o)
            cmd = Twist()
            cmd.linear.x = 0.5
            drive.publish(cmd)
            rclpy.spin_once(node, timeout_sec=0.02)
            time.sleep(0.01)

    try:
        with tempfile.TemporaryDirectory(prefix='stop-tree-') as logs:
            log = open(Path(logs) / 'process.log', 'w')
            common = ['--ros-args', '-p', 'use_sim_time:=false']
            processes.append(subprocess.Popen([
                str(ROOT / 'install/stop_action/lib/stop_action/stop_action'), '--ros-args',
                '--params-file', str(ROOT / 'src/stop_action_ws/stop_action/config/stop_server.yaml'),
                '--params-file', str(ROOT / 'src/bt/config/function_tests/stop.yaml'),
                '-p', 'use_sim_time:=false'], stdout=log, stderr=log))
            processes.append(subprocess.Popen([
                str(ROOT / 'install/stop_function_tests/lib/stop_function_tests/stop_test_executor'), *common,
                '-p', 'tree_file:=' + str(ROOT / 'src/bt/trees/function_tests' / (test + '.xml')),
                '-p', 'function_test_timeout_ms:=20000'], stdout=log, stderr=log))
            pump(1.5)
            assert all(p.poll() is None for p in processes), Path(logs, 'process.log').read_text()
            if first is None:
                deadline = time.monotonic() + 5.0
                while not results and time.monotonic() < deadline:
                    pump(0.1)
                assert results and results[-1] == 'completed', Path(logs, 'process.log').read_text()
                commands.clear()
                pump(0.4)
                assert gates[-1] is False and commands and all(v == 0 for v in commands)
                print('PASS:', test)
                return
            assert gates and gates[-1] and 0.5 in commands, 'lane following not enabled/passed through'
            occupied = first == 'pedestrian' and not bypass
            observed = (first, 0.05 if too_close else 4.0 if bypass else 1.8 if occupied else 0.8, 1, 10.0)
            pump(1.3)
            if bypass:
                assert len(changes) == 1, 'bypass did not execute'
                pump(0.4)
                assert not results, 'bypassed obstacle became the finish'
                observed = ('barrel', 0.8, 2, 30.0)
                pump(1.2)
            elif first == 'pedestrian' and not terminal_pedestrian:
                assert not results, 'dynamic pedestrian released before clearance'
                occupied = False
                observed = None
                pump(1.0)
                assert not results
                observed = ('barrel', 0.8, 2, 30.0)
                pump(1.2)
            deadline = time.monotonic() + 5.0
            while not results and time.monotonic() < deadline:
                pump(0.1)
            assert results and results[-1] == ('failed' if too_close else 'completed'), Path(logs, 'process.log').read_text()
            commands.clear()
            pump(0.4)
            assert gates[-1] is False and commands and all(v == 0 for v in commands), 'terminal motion escaped'
            print('PASS:', test)
    finally:
        for process in processes:
            process.send_signal(signal.SIGINT)
        for process in processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        server.destroy()
        node.destroy_node()


if __name__ == '__main__':
    rclpy.init()
    try:
        check('fii_1_stop_sign_detection')
        check('fiv_2_pull_in_stop_tail')
        check('fiv_3_parallel_stop_tail')
        check('fiv_1_pull_out_stop_tail', 'barrel')
        check('fvi_1_curved_lane_keeping', 'barrel', too_close=True)
        check('fv_1_static_pedestrian', 'pedestrian', terminal_pedestrian=True)
        check('fv_2_dynamic_pedestrian', 'pedestrian')
        check('fv_4_obstacle_lane_change', 'barrel', bypass=True)
        check('fvi_1_curved_lane_keeping', 'barrel')
        check('fvi_2_curved_lane_change', 'barrel', bypass=True)
        check('fvii_1_pothole', 'pothole', bypass=True)
        check('fv_3_pedestrian_lane_change', 'pedestrian', bypass=True)
    finally:
        rclpy.shutdown()
