#!/usr/bin/env python3
"""Verify bridge readiness on a separate ROS domain with a fake controller."""
from pathlib import Path
import signal
import subprocess
import threading
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path as PathMsg
from nav2_msgs.action import FollowPath
from rclpy.action import ActionServer, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Bool, Float32


def main():
    rclpy.init()
    node = rclpy.create_node('bridge_ready_test')
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    cleanup = threading.Event()
    accepted, canceled, ready = [], [], []

    def follow(handle):
        accepted.append(handle.request.path)
        while not cleanup.is_set():
            if handle.is_cancel_requested:
                canceled.append(True)
                handle.canceled()
                return FollowPath.Result()
            time.sleep(0.01)
        handle.abort()
        return FollowPath.Result()

    server = ActionServer(node, FollowPath, '/follow_path', follow,
                          callback_group=ReentrantCallbackGroup(),
                          cancel_callback=lambda _: CancelResponse.ACCEPT)
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    path_pub = node.create_publisher(PathMsg, '/intersection_path', latched)
    lane_pub = node.create_publisher(PathMsg, '/path/selected_centerline', 10)
    enable_pub = node.create_publisher(Bool, '/lane_follow/enable', latched)
    distance_pub = node.create_publisher(Float32, '/function_test/stop_approach_distance', 10)
    ready_sub = node.create_subscription(Bool, '/intersection_path/ready',
                                         lambda msg: ready.append(msg.data), latched)
    binary = Path(__file__).resolve().parents[3] / 'build/mapping_cpp/path_bridge'
    process = subprocess.Popen([str(binary), '--ros-args', '-p', 'use_sim_time:=false'])

    def wait(predicate):
        end = time.monotonic() + 8.0
        while not predicate() and time.monotonic() < end:
            time.sleep(0.02)
        assert predicate(), 'Timed out waiting for bridge condition'

    try:
        wait(lambda: ready and not ready[-1] and path_pub.get_subscription_count() > 0)
        wait(lambda: lane_pub.get_subscription_count() and distance_pub.get_subscription_count())
        enable_pub.publish(Bool(data=True))
        distance_pub.publish(Float32(data=2.83))
        time.sleep(0.1)
        lane = PathMsg()
        lane.header.frame_id = 'odom'
        for x in (0.0, 0.2, 0.4):
            p = PoseStamped()
            p.header.frame_id = 'odom'
            p.pose.position.x = x
            p.pose.orientation.w = 1.0
            lane.poses.append(p)
        lane_pub.publish(lane)
        wait(lambda: accepted)
        assert len(accepted[-1].poses) == 13
        assert abs(accepted[-1].poses[-1].pose.position.x - 1.4) < 0.001
        distance_pub.publish(Float32(data=-1.0))
        time.sleep(1.1)
        lane_pub.publish(lane)
        wait(lambda: len(accepted) >= 2)
        assert len(accepted[-1].poses) == 3, 'lane path still extended after approach cleared'
        path = PathMsg()
        path.header.frame_id = 'odom'
        pose = PoseStamped()
        pose.header.frame_id = 'odom'
        pose.pose.orientation.w = 1.0
        path.poses = [pose, pose]
        path_pub.publish(path)
        wait(lambda: len(accepted) >= 3 and ready[-1])
        assert len(accepted[-1].poses) == 2, 'intersection path was extended'
        path_pub.publish(PathMsg())
        wait(lambda: canceled and not ready[-1])
        print('PASS: bridge readiness follows path acceptance and clearing')
    finally:
        cleanup.set()
        process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        server.destroy()
        executor.shutdown()
        thread.join(timeout=3)
        node.destroy_subscription(ready_sub)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
