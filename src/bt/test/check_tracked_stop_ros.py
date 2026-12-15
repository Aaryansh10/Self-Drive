#!/usr/bin/env python3
"""Exercise tracked stop_sign -> real BT -> real stop server, without a manual goal.

Run with the workspace sourced on an isolated ROS_DOMAIN_ID.
"""
from pathlib import Path
import subprocess
import time
import rclpy
from rclpy.qos import QoSProfile, DurabilityPolicy
from action_msgs.msg import GoalStatusArray, GoalStatus
from nav_msgs.msg import Odometry
from fusion_interfaces.msg import TrackedObstacle, TrackedObstacleArray
from vision_interfaces.msg import Detection2D, DetectionArray

ROOT = Path(__file__).resolve().parents[3]


def main():
    rclpy.init()
    node = rclpy.create_node('tracked_stop_regression')
    tracks = node.create_publisher(TrackedObstacleArray, '/tracked_obstacles', 10)
    lane = node.create_publisher(DetectionArray, '/detections_lane', 10)
    odom = node.create_publisher(Odometry, '/odom', 10)
    goals = {}

    def status(msg):
        for item in msg.status_list:
            goals[bytes(item.goal_info.goal_id.uuid)] = item.status

    node.create_subscription(GoalStatusArray, '/stop/_action/status', status,
                             QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    processes, logs = [], []
    obstacle_id = 42
    label = 'Unknown'

    def pump(seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            stamp = node.get_clock().now().to_msg()
            detection = Detection2D(class_name='Stop_Sign' if label == 'stop_sign' else label,
                                    is_in_lane=True, depth_valid=True, distance=0.1, score=1.0)
            msg = DetectionArray(detections=[detection])
            msg.header.stamp, msg.header.frame_id = stamp, 'link_base'
            lane.publish(msg)
            observation = TrackedObstacle(id=obstacle_id, class_name=label, hits=3, range=1.5)
            observation.position_base.x = 0.1
            observation.position_base.y = 1.5  # Already classified as in-lane upstream.
            observation.position_odom.x = 10.0
            output = TrackedObstacleArray(obstacles=[observation], nearest_in_lane_id=obstacle_id)
            output.header = msg.header
            tracks.publish(output)
            movement = Odometry()
            movement.header.stamp = stamp
            odom.publish(movement)
            rclpy.spin_once(node, timeout_sec=0.03)
            time.sleep(0.02)

    try:
        commands = [
            ('stop', [str(ROOT / 'build/stop_action/stop_action'), '--ros-args', '--params-file',
                      str(ROOT / 'src/stop_action_ws/stop_action/config/stop_server.yaml'), '-p', 'use_sim_time:=false']),
            ('bt', [str(ROOT / 'build/bt/bt_executor'), '--ros-args', '--params-file',
                    str(ROOT / 'src/bt/config/bt.yaml'), '-p', 'tree_file:=' + str(ROOT / 'src/bt/trees/main.xml'),
                    '-p', 'use_sim_time:=false'])]
        for name, command in commands:
            log = open('/tmp/tracked_stop_' + name + '.log', 'w')
            logs.append(log)
            processes.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT))
        # Tree construction waits for optional action servers during discovery.
        # Begin the stop assertions only after the real executor starts ticking.
        for _ in range(100):
            pump(0.1)
            assert all(p.poll() is None for p in processes), 'BT or stop server exited; inspect /tmp/tracked_stop_*.log'
            if 'bt running:' in Path('/tmp/tracked_stop_bt.log').read_text():
                break
        else:
            raise AssertionError('BT did not finish startup')
        pump(0.5)
        assert not goals, 'Unknown class triggered stopping'
        label = 'stop_sign'
        pump(5.0)
        assert len(goals) == 1 and all(s == GoalStatus.STATUS_SUCCEEDED for s in goals.values()), goals
        pump(1.0)
        assert len(goals) == 1, 'Completed stop-sign track retriggered'
        obstacle_id = 43
        pump(4.0)
        assert len(goals) == 2 and all(s == GoalStatus.STATUS_SUCCEEDED for s in goals.values()), goals
        print('PASS: real BT automatically stopped at forward line distance, handled the ID once, and stopped for the next ID')
    finally:
        for process in processes:
            process.terminate()
        for process in processes:
            process.wait(timeout=5)
        for log in logs:
            log.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
