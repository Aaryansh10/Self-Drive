#!/usr/bin/env python3
"""Run with the built workspace sourced, on an isolated ROS_DOMAIN_ID."""
import subprocess
import time
from pathlib import Path

import rclpy
from rclpy.duration import Duration
from ament_index_python.packages import get_package_prefix
from geometry_msgs.msg import TransformStamped
from sensor_msgs.msg import CameraInfo
from fusion_interfaces.msg import TrackedObstacleArray
from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster
from vision_interfaces.msg import DetectionArray, Detection2D


def main():
    rclpy.init()
    node = rclpy.create_node('stop_line_tracking_test')
    camera = node.create_publisher(CameraInfo, '/zed_node/monocamera/camera_info', 10)
    pub = node.create_publisher(DetectionArray, '/detections_lane', 10)
    outputs = []
    sub = node.create_subscription(TrackedObstacleArray, '/tracked_obstacles', outputs.append, 10)
    tf = StaticTransformBroadcaster(node)
    transform = TransformStamped()
    transform.header.frame_id = 'odom'
    transform.child_frame_id = 'link_base'
    transform.transform.rotation.w = 1.0
    tf.sendTransform(transform)
    executable = Path(get_package_prefix('lidar_cam_fusion')) / 'lib/lidar_cam_fusion/obstacle_memory'
    process = subprocess.Popen([str(executable), '--ros-args', '-p', 'use_sim_time:=false', '-p', 'stop_event_timeout:=2.0'])
    sign = Detection2D(class_id=4, class_name='unknown', depth_valid=True,
                       distance=3.0, is_in_lane=True, score=0.9)
    sign.position.x, sign.position.y = 3.0, 0.8
    pedestrian = Detection2D(class_id=1, class_name='pedestrian', depth_valid=True,
                             distance=4.0, is_in_lane=True, score=0.9)
    pedestrian.position.x = 4.0

    def pump(seconds=0.7, stamp_age=0.0):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            msg = DetectionArray()
            msg.header.frame_id = 'link_base'
            msg.header.stamp = (node.get_clock().now() - Duration(seconds=stamp_age)).to_msg()
            msg.detections = [sign, pedestrian]
            camera.publish(CameraInfo(header=msg.header, width=640, height=480,
                                      k=[100., 0., 320., 0., 100., 240., 0., 0., 1.]))
            pub.publish(msg)
            rclpy.spin_once(node, timeout_sec=0.03)
            time.sleep(0.02)
        assert outputs, 'No tracked obstacle output'
        return outputs[-1].obstacles

    try:
        end = time.monotonic() + 5.0
        while pub.get_subscription_count() == 0 and time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.05)
        obstacles = pump()
        assert [o.class_name for o in obstacles] == ['pedestrian'], obstacles
        sign.class_name = 'Stop_Sign'  # Classification is sufficient; legacy fields stay false/zero.
        sign.is_in_lane = False
        assert not any(o.class_name == 'stop_sign' for o in pump())
        sign.is_in_lane = True
        obstacles = pump()
        lines = [o for o in obstacles if o.class_name == 'stop_sign']
        assert len(lines) == 1, obstacles
        assert abs(lines[0].position_base.x - 3.0) < 1e-5, lines[0]
        assert abs(lines[0].position_base.y - 0.8) < 1e-5
        assert any(o.class_name == 'pedestrian' for o in obstacles)
        for probability in (0.0, float('nan'), 1.1):
            sign.sign_real_prob = probability
            assert any(o.class_name == 'stop_sign' for o in pump()), 'Legacy score blocked classified STOP'
        for label in ('Unknown', 'unknown', 'sign'):
            sign.class_name = label
            sign.is_stop_sign, sign.sign_real_prob = True, 1.0
            pump()  # Unknown never refreshes the remembered event.
        assert not any(o.class_name == 'stop_sign' for o in pump(2.2)), 'Unknown refreshed the event TTL'
        sign.class_name = 'stop_sign'
        sign.is_stop_sign, sign.sign_real_prob = False, 0.0
        # Preserve reference memory behavior: no added 0.5 s timestamp rejection.
        assert any(o.class_name == 'stop_sign' for o in pump(stamp_age=2.0))
        assert any(o.class_name == 'stop_sign' for o in pump())
        sign.is_in_lane = False
        assert not any(o.class_name == 'stop_sign' for o in pump())
        print('Stop-line tracking regression passed')
    finally:
        process.terminate()
        process.wait(timeout=5)
        node.destroy_subscription(sub)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
