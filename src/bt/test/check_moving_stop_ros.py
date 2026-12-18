#!/usr/bin/env python3
"""Real tracker + BT + stop server with an acceleration/latency-limited robot model.

Run with a sourced workspace and an isolated ROS_DOMAIN_ID. Navigation is a
constant-speed test source obeying the real lane gate; intersection is a stub.
The perception boundary is /detections_lane (fusion has separate regressions).
"""
import argparse
from collections import deque
from pathlib import Path
import subprocess
import time

import rclpy
from rclpy.action import ActionServer
from rclpy.duration import Duration
from rclpy.qos import QoSProfile, DurabilityPolicy
from action_msgs.msg import GoalStatusArray, GoalStatus
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CameraInfo, PointCloud2
from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
from std_msgs.msg import Bool, Header
from tf2_ros import TransformBroadcaster
from vision_interfaces.msg import Detection2D, DetectionArray
from intersection_interfaces_cpp.action import Intersection

ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('target', choices=['stop_sign', 'pedestrian'])
    parser.add_argument('--no-profile-file', action='store_true')
    parser.add_argument('--speed', type=float, default=1.2)
    args = parser.parse_args()
    rclpy.init()
    node = rclpy.create_node('moving_stop_regression')
    lane = node.create_publisher(DetectionArray, '/detections_lane', 10)
    odom = node.create_publisher(Odometry, '/odom', 10)
    drive = node.create_publisher(Twist, '/cmd_vel_drive', 10)
    cloud = node.create_publisher(PointCloud2, '/pc_stopline', 10)
    camera = node.create_publisher(CameraInfo, '/zed_node/monocamera/camera_info', 10)
    tf = TransformBroadcaster(node)
    gate = False
    desired = 0.0
    command_queue = deque()
    statuses = {}
    turns = []
    x, velocity, target_x = 0.0, 0.0, 4.5
    stopped_gap = None
    stopped_since = None
    phase = 'warmup'
    approach_start = float('inf')
    sent_sign = False
    observations = 0

    def command(msg):
        command_queue.append((time.monotonic() + 0.10, msg.linear.x))

    def lane_gate(msg):
        nonlocal gate
        gate = msg.data

    def status(msg):
        for item in msg.status_list:
            statuses[bytes(item.goal_info.goal_id.uuid)] = item.status

    def intersection(gh):
        turns.append((target_x - x, stopped_gap))
        gh.succeed()
        return Intersection.Result(success=True)

    action_server = ActionServer(node, Intersection, 'intersection', intersection)
    node.create_subscription(Twist, '/cmd_vel', command, 10)
    node.create_subscription(Bool, '/lane_follow/enable', lane_gate,
                             QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    node.create_subscription(GoalStatusArray, '/stop/_action/status', status,
                             QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    processes, logs = [], []
    last_step = time.monotonic()

    def step():
        nonlocal last_step, desired, velocity, x, sent_sign, observations, stopped_gap, stopped_since
        t = time.monotonic()
        dt = min(t - last_step, 0.05)
        last_step = t
        while command_queue and command_queue[0][0] <= t:
            desired = command_queue.popleft()[1]
        velocity += max(-2.5 * dt, min(2.5 * dt, desired - velocity))
        x += velocity * dt
        now = node.get_clock().now()
        transform = TransformStamped()
        transform.header = Header(stamp=now.to_msg(), frame_id='odom')
        transform.child_frame_id = 'link_base'
        transform.transform.translation.x = x
        transform.transform.rotation.w = 1.0
        tf.sendTransform(transform)
        movement = Odometry()
        movement.header = transform.header
        movement.pose.pose.position.x = x
        movement.pose.pose.orientation.w = 1.0
        movement.twist.twist.linear.x = velocity
        odom.publish(movement)
        header = Header(stamp=(now - Duration(seconds=0.04)).to_msg(), frame_id='link_base')
        camera.publish(CameraInfo(header=header, width=640, height=480,
                                  k=[100., 0., 320., 0., 100., 240., 0., 0., 1.]))
        distance = target_x - x
        cloud_x = 3.75 if phase == 'warmup' else distance
        cloud.publish(create_cloud_xyz32(header, [(cloud_x, -0.5 + i * 0.1, 0.) for i in range(11)]))
        msg = DetectionArray(header=header)
        if phase == 'approach':
            if args.target == 'stop_sign' and not sent_sign and t - approach_start >= 1.0:
                d = Detection2D(class_id=5, class_name='stop_sign', score=0.99,
                                is_in_lane=True, depth_valid=True, distance=distance)
                d.position.x, d.position.y = distance, 0.6
                msg.detections.append(d)
                observations += 1
                sent_sign = True
            elif args.target == 'pedestrian' and (stopped_since is None or t - stopped_since < 0.7):
                d = Detection2D(class_id=4, class_name='pedestrian', score=0.99,
                                is_in_lane=True, depth_valid=True, distance=(distance**2 + 1.5**2)**0.5)
                d.position.x, d.position.y = distance, 1.5
                msg.detections.append(d)
                observations += 1
            if x > 0.5 and velocity < 0.03 and statuses and stopped_gap is None:
                stopped_gap, stopped_since = distance, t
        lane.publish(msg)
        cmd = Twist()
        cmd.linear.x = args.speed if phase == 'approach' and gate else 0.0
        drive.publish(cmd)
        rclpy.spin_once(node, timeout_sec=0.005)
        time.sleep(0.015)

    try:
        stop = [str(ROOT / 'build/stop_action/stop_action'), '--ros-args']
        if not args.no_profile_file:
            stop += ['--params-file', str(ROOT / 'src/stop_action_ws/stop_action/config/stop_server.yaml')]
        stop += ['-p', 'use_sim_time:=false']
        commands = [('stop', stop),
                    ('memory', [str(ROOT / 'build/lidar_cam_fusion/obstacle_memory')]),
                    ('bt', [str(ROOT / 'build/bt/bt_executor'), '--ros-args', '--params-file',
                            str(ROOT / 'src/bt/config/bt.yaml'), '-p', 'use_sim_time:=false',
                            '-p', 'tree_file:=' + str(ROOT / 'src/bt/trees/main.xml')])]
        # Delay the sign goal until after live verification would have expired.
        if args.target == 'stop_sign':
            commands[-1][1].extend(['-p', 'classes.stop_sign.trigger_distance:=2.0'])
        for name, cmd in commands:
            log = open('/tmp/moving_' + args.target + '_' + name + '.log', 'w')
            logs.append(log)
            processes.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT))
        deadline = time.monotonic() + 12
        while time.monotonic() < deadline:
            step()
            assert all(p.poll() is None for p in processes), 'A node exited; inspect /tmp/moving_*.log'
            if gate and 'bt running:' in Path('/tmp/moving_' + args.target + '_bt.log').read_text():
                break
        else:
            raise AssertionError('BT startup timed out')
        end = time.monotonic() + 1.0
        while time.monotonic() < end:
            step()
        assert not statuses and not turns, 'Raw stop line initiated a maneuver'
        phase = 'approach'
        approach_start = time.monotonic()
        deadline = time.monotonic() + 22
        while time.monotonic() < deadline:
            step()
            assert not turns or stopped_gap is not None, 'Intersection started before stopping'
            assert distance_safe(target_x - x), 'Robot crossed target'
            if any(s == GoalStatus.STATUS_SUCCEEDED for s in statuses.values()):
                if args.target == 'pedestrian' or turns:
                    break
        else:
            raise AssertionError(f'Stop failed: x={x:.3f}, v={velocity:.3f}, gate={gate}, status={statuses}')
        assert len(statuses) == 1, statuses
        assert stopped_gap is not None, 'Never stopped'
        lower, upper = (0.05, 0.3) if args.target == 'stop_sign' else (1.5, 2.1)
        assert lower <= stopped_gap <= upper, f'Stopping gap {stopped_gap:.3f} outside [{lower}, {upper}]'
        if args.target == 'stop_sign':
            assert observations == 1 and len(turns) == 1, (observations, turns)
        else:
            assert not turns, turns
        print(f'PASS {args.target}: gap={stopped_gap:.3f} m, observations={observations}, '
              f'goals={len(statuses)}, turns={len(turns)}, YAML={not args.no_profile_file}')
    finally:
        for process in processes:
            process.terminate()
        for process in processes:
            process.wait(timeout=5)
        for log in logs:
            log.close()
        action_server.destroy()
        node.destroy_node()
        rclpy.shutdown()


def distance_safe(distance):
    return distance > -0.1


if __name__ == '__main__':
    main()
