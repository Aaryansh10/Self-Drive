"""Parking FUNCTION TEST (parallel, FIV.3), C++ server. Robot stopped on the road, parallel to it, a few metres before the box. The detector is widened for the long, shallow box. Then:  ros2 launch parking_cpp parking_parallel_test.launch.py direction:=right"""
import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    share = get_package_share_directory('parking_cpp')
    det_share = get_package_share_directory('parking_detection')
    bt_share = get_package_share_directory('bt')
    sim = ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('direction', default_value='right', description='left | right | any'),
        DeclareLaunchArgument('odom_topic', default_value='/odom'),
        DeclareLaunchArgument('start_detector', default_value='true'),
        DeclareLaunchArgument('start_bt', default_value='true'),
        Node(package='parking_detection', executable='slot_detector', name='slot_detector', output='screen',
             condition=IfCondition(LaunchConfiguration('start_detector')),
             parameters=[os.path.join(det_share, 'config', 'slot_detector.yaml'), {'use_sim_time': sim, 'width_range': [2.0, 9.0], 'depth_min': 1.2}]),
        Node(package='parking_cpp', executable='parallel_server', output='screen',
             parameters=[os.path.join(share, 'config', 'parking.yaml'),
                         {'use_sim_time': sim, 'odom_topic': LaunchConfiguration('odom_topic'),
                          'target_side': LaunchConfiguration('direction')}]),
        Node(package='bt', executable='bt_executor', name='bt', output='screen',
             condition=IfCondition(LaunchConfiguration('start_bt')),
             parameters=[os.path.join(bt_share, 'config', 'bt.yaml'),
                         {'tree_file': os.path.join(share, 'trees', 'parking_function.xml'),
                          'use_sim_time': sim, 'detections_topic': '/tracked_obstacles'}]),
    ])
