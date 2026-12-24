"""Parking FUNCTION TEST (pull-out, FIV.1), C++ server. Robot stopped INSIDE the slot facing the road. Does not need the slot detector. Then:  ros2 launch parking_cpp parking_pull_out_test.launch.py direction:=left"""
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
        DeclareLaunchArgument('direction', default_value='left', description='left | right | any'),
        DeclareLaunchArgument('odom_topic', default_value='/odom'),
        DeclareLaunchArgument('start_detector', default_value='false'),
        DeclareLaunchArgument('start_bt', default_value='true'),
        Node(package='parking_detection', executable='slot_detector', name='slot_detector', output='screen',
             condition=IfCondition(LaunchConfiguration('start_detector')),
             parameters=[os.path.join(det_share, 'config', 'slot_detector.yaml'), {'use_sim_time': sim}]),
        Node(package='parking_cpp', executable='pull_out_server', output='screen',
             parameters=[os.path.join(share, 'config', 'parking.yaml'),
                         {'use_sim_time': sim, 'odom_topic': LaunchConfiguration('odom_topic'),
                          'target_side': LaunchConfiguration('direction')}]),
        Node(package='bt', executable='bt_executor', name='bt', output='screen',
             condition=IfCondition(LaunchConfiguration('start_bt')),
             parameters=[os.path.join(bt_share, 'config', 'bt.yaml'),
                         {'tree_file': os.path.join(share, 'trees', 'parking_pull_out.xml'),
                          'use_sim_time': sim, 'detections_topic': '/tracked_obstacles'}]),
    ])
