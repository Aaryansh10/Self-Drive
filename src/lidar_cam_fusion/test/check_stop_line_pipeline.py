#!/usr/bin/env python3
"""Exercise real fusion -> lane filter -> memory using the reference point-cloud lane inputs.

Source the built workspace and run on an isolated ROS_DOMAIN_ID.
"""
import subprocess
import time
from pathlib import Path
import rclpy
from ament_index_python.packages import get_package_prefix
from rclpy.action import ActionClient
from stop_interfaces.action import Stop
from geometry_msgs.msg import TransformStamped
from sensor_msgs.msg import CameraInfo, PointCloud2
from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
from std_msgs.msg import Header
from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster
from vision_interfaces.msg import DetectionArray, Detection2D
from fusion_interfaces.msg import TrackedObstacleArray


def main():
    rclpy.init()
    node = rclpy.create_node('stop_line_pipeline_test')
    tf = StaticTransformBroadcaster(node)
    transform = TransformStamped()
    transform.header.frame_id = 'odom'
    transform.child_frame_id = 'link_base'
    transform.transform.rotation.w = 1.0
    tf.sendTransform(transform)
    stop_client = ActionClient(node, Stop, 'stop')
    raw = node.create_publisher(DetectionArray, '/detections', 10)
    camera = node.create_publisher(CameraInfo, '/zed_node/monocamera/camera_info', 10)
    line = node.create_publisher(PointCloud2, '/pc_stopline', 10)
    cloud = node.create_publisher(PointCloud2, '/obstacle_cloud', 10)
    lane_clouds = [node.create_publisher(PointCloud2, '/pc_' + name + 'lane', 10)
                   for name in ('white', 'yellow')]
    depths, lanes, tracks = [], [], []
    node.create_subscription(DetectionArray, '/detections_depth', depths.append, 10)
    node.create_subscription(DetectionArray, '/detections_lane', lanes.append, 10)
    node.create_subscription(TrackedObstacleArray, '/tracked_obstacles', tracks.append, 10)
    root = Path(get_package_prefix('lidar_cam_fusion')) / 'lib/lidar_cam_fusion'
    processes, logs = [], []

    def spin(seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.01)

    def publish(points, genuine=True):
        header = Header(stamp=node.get_clock().now().to_msg(), frame_id='link_base')
        camera.publish(CameraInfo(header=header, width=640, height=480,
                                  k=[100., 0., 320., 0., 100., 240., 0., 0., 1.]))
        for pub, y in zip(lane_clouds, (-1.85, 1.85)):
            pub.publish(create_cloud_xyz32(header, [(i / 10., y, 0.) for i in range(100)]))
        line.publish(create_cloud_xyz32(header, points))
        spin(0.04)
        sign = Detection2D(class_id=5 if genuine else 6,
                           class_name='Stop_Sign' if genuine else 'Unknown',
                           score=0.99)  # Legacy OCR fields intentionally left false/zero.
        raw.publish(DetectionArray(header=header, detections=[sign]))
        cloud.publish(create_cloud_xyz32(header, [(8., 0., 0.)]))
        spin(0.06)

    def run(points, genuine=True):
        for _ in range(20):
            publish(points, genuine)
        assert depths and lanes and tracks, 'Missing pipeline output'
        return [o for o in tracks[-1].obstacles if o.class_name == 'stop_sign']

    try:
        for name in ('fusion_node', 'in_lane_filter', 'obstacle_memory'):
            log = open('/tmp/stop_pipeline_' + name + '.log', 'w')
            logs.append(log)
            processes.append(subprocess.Popen([str(root / name), '--ros-args',
                '-p', 'use_sim_time:=false', *(['-p', 'debug:=false'] if name == 'in_lane_filter' else
                               ['-p', 'stop_event_timeout:=1.0'] if name == 'obstacle_memory' else [])],
                stdout=log, stderr=subprocess.STDOUT))
        server = Path(get_package_prefix('stop_action')) / 'lib/stop_action/stop_action'
        log = open('/tmp/stop_pipeline_stop_action.log', 'w')
        logs.append(log)
        processes.append(subprocess.Popen([str(server), '--ros-args', '-p', 'use_sim_time:=false'],
                                           stdout=log, stderr=subprocess.STDOUT))
        assert stop_client.wait_for_server(timeout_sec=5.0), 'No stop action server'
        spin(1.0)
        # Use the original pipeline: fusion's line point is checked against raw lane clouds.
        crossing = [(3.0 + i * 0.001, -0.5 + i * 0.1, 0.) for i in range(11)]
        result = run(crossing)
        d = depths[-1].detections[0]
        lane = lanes[-1].detections[0]
        assert d.depth_valid and abs(d.position.y) < 1.85, d
        assert result, f'Crossing line lost: depth y={d.position.y}, lane={lane.is_in_lane}, depth_valid={lane.depth_valid}'
        assert len(result) == 1 and 3.0 <= result[0].range <= 3.1, result
        assert abs(result[0].position_base.y) < 1.85
        track_id = result[0].id
        # Cloud ordering must not move the representative point or split the track.
        reordered = run(list(reversed(crossing)))
        assert len(reordered) == 1 and reordered[0].id == track_id, reordered
        # Verify the real server accepts this pipeline's live lane evidence and distance.
        goal = Stop.Goal(target_class='stop_sign', obstacle_distance=reordered[0].range, hold_time=2.0)
        future = stop_client.send_goal_async(goal)
        for _ in range(30):
            if future.done():
                break
            publish(crossing)
        assert future.done() and future.result().accepted, 'Pipeline stop goal rejected'
        canceled = future.result().cancel_goal_async()
        spin(0.2)
        assert canceled.done(), 'Stop goal cancellation did not finish'
        assert not run(crossing, genuine=False), 'Unverified sign tracked'
        adjacent = [(3.0, 2.2 + i * 0.1, 0.) for i in range(20)]
        assert not run(adjacent), 'Adjacent-lane line tracked'
        assert run(crossing), 'In-lane line did not recover'
        print('Stop-line pipeline checks passed')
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
