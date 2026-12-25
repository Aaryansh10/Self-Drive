#!/usr/bin/env python3
"""Real executor + real stop server, synthetic perception and mock intersection.

Run with the built workspace sourced, on an unused ROS_DOMAIN_ID. No vehicle
or simulator may share that domain. This checks contracts, not physical motion.
"""
from pathlib import Path
import math
import os
import signal
import subprocess
import tempfile
import threading
import time

import rclpy
from rclpy.action import ActionServer, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from geometry_msgs.msg import PoseStamped, TransformStamped, Twist
from nav_msgs.msg import Odometry, Path as PathMsg
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
from std_msgs.msg import Bool, Header, String
from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster
from fusion_interfaces.msg import TrackedObstacle, TrackedObstacleArray
from intersection_interfaces_cpp.action import Intersection
from vision_interfaces.msg import Detection2D, DetectionArray


ROOT = Path(__file__).resolve().parents[3]
PROFILE = ROOT / 'src/bt/config/function_tests/maneuver.yaml'


def terminate(process):
    process.send_signal(signal.SIGINT)
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def main():
    rclpy.init()
    node = rclpy.create_node('function_test_observer')
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    allow_turn = threading.Event()
    cleanup = threading.Event()
    turns, results, gates, commands, line_headings = [], [], [], [], []
    abort_turn = False

    def execute_turn(handle):
        turns.append(handle.request.turn_direction)
        while not allow_turn.is_set() and not cleanup.is_set():
            if handle.is_cancel_requested:
                handle.canceled()
                return Intersection.Result(success=False)
            time.sleep(0.01)
        if abort_turn:
            handle.abort()
            return Intersection.Result(success=False)
        handle.succeed()
        return Intersection.Result(success=True)

    server = ActionServer(node, Intersection, 'intersection', execute_turn,
                          callback_group=ReentrantCallbackGroup(),
                          cancel_callback=lambda _: CancelResponse.ACCEPT)
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    subscriptions = [
        node.create_subscription(String, '/function_test/result', lambda m: results.append(m.data), latched),
        node.create_subscription(Bool, '/lane_follow/enable', lambda m: gates.append(m.data), latched),
        node.create_subscription(Twist, '/cmd_vel', lambda m: commands.append(m.linear.x), 10),
        node.create_subscription(PoseStamped, '/function_test/stop_line_heading',
                                 lambda m: line_headings.append(m), 10),
    ]
    line_pub = node.create_publisher(PointCloud2, '/pc_stopline', qos_profile_sensor_data)
    sign_pub = node.create_publisher(DetectionArray, '/detections_depth', qos_profile_sensor_data)
    lane_pub = node.create_publisher(DetectionArray, '/detections_lane', qos_profile_sensor_data)
    barrel_pub = node.create_publisher(TrackedObstacleArray, '/tracked_obstacles', qos_profile_sensor_data)
    cloud_pub = node.create_publisher(PointCloud2, '/obstacle_cloud', qos_profile_sensor_data)
    path_pub = node.create_publisher(PathMsg, '/intersection_path', latched)
    path_ready_pub = node.create_publisher(Bool, '/intersection_path/ready', latched)
    odom_pub = node.create_publisher(Odometry, '/odom', 10)
    drive_pub = node.create_publisher(Twist, '/cmd_vel_drive', 10)
    tf = StaticTransformBroadcaster(node)
    transform = TransformStamped()
    transform.header.frame_id = 'odom'
    transform.child_frame_id = 'link_base'
    transform.transform.rotation.w = 1.0
    lidar_transform = TransformStamped()
    lidar_transform.header.frame_id = 'link_base'
    lidar_transform.child_frame_id = 'test_lidar'
    lidar_transform.transform.translation.x = 0.1
    lidar_transform.transform.rotation.w = 1.0
    tf.sendTransform([transform, lidar_transform])
    line_enabled = False
    sign_real = False
    barrel_x = None
    barrel_y = 0.0
    cloud_x = None
    cloud_count = 3
    odom_x = 0.0

    def pump(duration):
        end = time.monotonic() + duration
        while time.monotonic() < end:
            header = Header(stamp=node.get_clock().now().to_msg(), frame_id='link_base')
            odometry = Odometry(header=header)
            odometry.pose.pose.position.x = odom_x
            odom_pub.publish(odometry)
            lane_pub.publish(DetectionArray(header=header))
            drive = Twist()
            drive.linear.x = 0.5
            drive_pub.publish(drive)
            signs = DetectionArray(header=header)
            if sign_real:
                signs.detections.append(Detection2D(
                    class_name='sign', score=1.0, is_stop_sign=True, sign_real_prob=1.0,
                    depth_valid=True, distance=0.15, n_pts=11))
            sign_pub.publish(signs)
            if line_enabled:
                line_pub.publish(create_cloud_xyz32(header, [(0.15, y / 10, 0.0) for y in range(-5, 6)]))
            barrels = TrackedObstacleArray(header=header)
            if barrel_x is not None:
                barrel = TrackedObstacle(id=42, class_name='barrel', hits=5,
                                         range=math.hypot(barrel_x, barrel_y))
                barrel.position_base.x = barrel_x
                barrel.position_base.y = barrel_y
                barrels.obstacles.append(barrel)
            barrel_pub.publish(barrels)
            if cloud_x is not None:
                cloud_header = Header(stamp=header.stamp, frame_id='test_lidar')
                points = [
                    (cloud_x - 0.1, -0.1, 0.3), (cloud_x - 0.08, 0.0, 0.4),
                    (cloud_x - 0.06, 0.1, 0.5)]
                cloud_pub.publish(create_cloud_xyz32(cloud_header, points[:cloud_count]))
            time.sleep(0.03)

    def wait_for(predicate, timeout=8):
        end = time.monotonic() + timeout
        while not predicate() and time.monotonic() < end:
            pump(0.06)
        assert predicate(), 'Timed out waiting for ROS integration condition'

    cases = [('turn_left', 1, False, 'normal'), ('turn_right', 2, False, 'normal'),
             ('intersection_lane_keeping', 0, True, 'normal'),
             ('intersection_left_turn', 1, True, 'normal'),
             ('intersection_right_turn', 2, True, 'normal'),
             ('intersection_left_turn', 1, True, 'missing_sign'),
             ('turn_right', 2, False, 'abort'), ('turn_left', 1, False, 'early_barrel'),
             ('turn_left', 1, False, 'early_lidar'), ('turn_right', 2, False, 'lidar_only'),
             ('turn_left', 1, False, 'small_gap'),
             ('turn_left', 1, False, 'timeout')]
    processes = []
    try:
        for test, direction, required, mode in cases:
            turns.clear()
            results.clear()
            gates.clear()
            line_headings.clear()
            allow_turn.clear()
            line_enabled = False
            sign_real = required and mode != 'missing_sign'
            abort_turn = mode == 'abort'
            barrel_x = 0.6  # Starting barrel must not end the test before its turn.
            barrel_y = 0.0
            cloud_x = None
            cloud_count = 3
            odom_x = 0.0
            with tempfile.TemporaryFile(mode='w+') as log:
                try:
                    for binary, base, extra in [
                        ('stop_action/lib/stop_action/stop_action',
                         'src/stop_action_ws/stop_action/config/stop_server.yaml',
                         ['-p', 'align_heading_to_stop_line:=' +
                          ('true' if test == 'intersection_lane_keeping' else 'false')]),
                        ('bt/lib/bt/bt_executor', 'src/bt/config/bt.yaml',
                         ['-p', 'tree_file:=' + str(ROOT / 'src/bt/trees/function_tests' / (test + '.xml')),
                          '-p', 'function_test_timeout_ms:=' + ('1500' if mode == 'timeout' else '120000')]),
                    ]:
                        processes.append(subprocess.Popen([
                            str(ROOT / 'install' / binary), '--ros-args', '--params-file', str(ROOT / base),
                            '--params-file', str(PROFILE), '-p', 'use_sim_time:=false', *extra,
                        ], stdout=log, stderr=subprocess.STDOUT))
                    wait_for(lambda: gates and gates[-1])
                    pump(0.3)
                    assert not turns and not results, 'Starting barrel caused premature completion'
                    barrel_x = None
                    line_enabled = mode != 'timeout'
                    if mode == 'timeout':
                        wait_for(lambda: results == ['failed'])
                        assert not turns
                    if mode != 'timeout':
                        wait_for(lambda: len(turns) == 1)
                        if test == 'intersection_lane_keeping':
                            assert line_headings and line_headings[-1].header.frame_id == 'odom', \
                                'executor did not publish the stop-line heading in odom'
                        assert turns == [direction], (test, turns)
                        wait_for(lambda: gates and not gates[-1])
                        if required:
                            # The intersection goal is planned while stationary;
                            # drive commands remain blocked until a path exists.
                            commands.clear()
                            pump(0.4)
                            assert commands and all(v == 0.0 for v in commands), 'released before path ready'
                            path = PathMsg()
                            path.header.frame_id = 'odom'
                            path.poses.append(PoseStamped())
                            path_pub.publish(path)
                            pump(0.2)
                            commands.clear()
                            pump(0.3)
                            assert commands and all(v == 0.0 for v in commands), 'released before path acceptance'
                            path_ready_pub.publish(Bool(data=True))
                        line_enabled = False
                        if required:
                            pump(2.2)  # dwell and path must both be satisfied
                        if mode in ('early_barrel', 'early_lidar'):
                            if mode == 'early_barrel':
                                barrel_x = 0.6
                            else:
                                cloud_x = 0.6
                                cloud_count = 1
                                pump(0.4)
                                assert not results, 'single LiDAR return triggered a stop'
                                cloud_count = 3
                            wait_for(lambda: results == ['failed'])
                        else:
                            allow_turn.set()
                        if mode == 'abort':
                            wait_for(lambda: results == ['failed'])
                        elif mode not in ('early_barrel', 'early_lidar'):
                            wait_for(lambda: gates[-1])
                            barrel_x = -0.6
                            pump(0.3)
                            assert not results, 'A barrel behind the vehicle ended the test'
                            if mode == 'small_gap':
                                barrel_x = 0.1
                                wait_for(lambda: results == ['failed'])
                            elif mode == 'lidar_only':
                                barrel_x = None
                                cloud_x = 4.0
                                wait_for(lambda: b'Finish obstacle 4.00 m ahead (lidar)' in
                                         os.pread(log.fileno(), 1000000, 0))
                                # Move the synthetic odometer close enough for
                                # the real server to brake and finish its goal.
                                cloud_x = None
                                odom_x = 3.4
                            else:
                                barrel_x = 0.6
                                barrel_y = 1.0  # Radial range exceeds the allowed stop gap.
                            if mode != 'small_gap':
                                wait_for(lambda: results == ['completed'])
                    pump(0.3)  # Failure status precedes confirmation of standstill.
                    commands.clear()
                    pump(0.4)
                    assert commands and all(v == 0.0 for v in commands), 'Terminal stop released drive input'
                    assert not gates[-1]
                    assert turns == ([] if mode == 'timeout' else [direction])
                    assert all(p.poll() is None for p in processes), 'Executor/server exited unexpectedly'
                    print('PASS:', test, mode, flush=True)
                except Exception:
                    log.seek(0)
                    print(log.read())
                    raise
                finally:
                    for process in reversed(processes):
                        terminate(process)
                    processes.clear()
                    path_pub.publish(PathMsg())
                    path_ready_pub.publish(Bool(data=False))
                    pump(0.2)
    finally:
        cleanup.set()
        for process in reversed(processes):
            terminate(process)
        server.destroy()
        executor.shutdown()
        thread.join(timeout=3)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
