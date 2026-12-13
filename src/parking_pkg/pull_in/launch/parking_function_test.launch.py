"""Parking FUNCTION TEST (pull-in): slot detector + pull_in_server + a separate behavior tree.
Lane following is NOT involved. Start these first, each in its own terminal (as in the full course):
  Gazebo sim, vision + mapping_node (/lane_map/white), mapping.launch.py (Nav2 controller),
  lane_path_mux and path_bridge (they host the /parking relays; lane gate stays closed).
Then:  ros2 launch pull_in parking_function_test.launch.py direction:=right
"""
import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    pull_share = get_package_share_directory('pull_in')
    det_share = get_package_share_directory('parking_detection')
    bt_share = get_package_share_directory('bt')
    sim = ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('direction', default_value='any',
                              description="judge-selected side of the slot relative to the robot: left | right | any"),
        DeclareLaunchArgument('odom_topic', default_value='/odom'),
        DeclareLaunchArgument('start_detector', default_value='true'),
        DeclareLaunchArgument('start_bt', default_value='true'),
        Node(package='parking_detection', executable='slot_detector', name='slot_detector', output='screen',
             condition=IfCondition(LaunchConfiguration('start_detector')),
             parameters=[os.path.join(det_share, 'config', 'slot_detector.yaml'), {'use_sim_time': sim}]),
        Node(package='pull_in', executable='pull_in_server', name='pull_in_server', output='screen',
             parameters=[os.path.join(pull_share, 'config', 'pull_in.yaml'),
                         {'use_sim_time': sim, 'odom_topic': LaunchConfiguration('odom_topic'),
                          'target_side': LaunchConfiguration('direction')}]),
        Node(package='bt', executable='bt_executor', name='bt', output='screen',
             condition=IfCondition(LaunchConfiguration('start_bt')),
             parameters=[os.path.join(bt_share, 'config', 'bt.yaml'),
                         {'tree_file': os.path.join(bt_share, 'trees', 'parking_function.xml'),
                          'use_sim_time': sim, 'detections_topic': '/tracked_obstacles'}]),
    ])
    