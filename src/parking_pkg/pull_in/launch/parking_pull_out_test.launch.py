"""Parking FUNCTION TEST (pull-out, FIV.1). Start Gazebo, vision+mapping_node (/lane_map/white), mapping.launch.py
(Nav2 controller), lane_path_mux and path_bridge first, exactly as for pull-in. Do NOT run pull_in_server at the same time.
Place the robot stopped INSIDE the slot facing the road, then:
    ros2 launch pull_in parking_pull_out_test.launch.py direction:=left      (or right)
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
    bt_share = get_package_share_directory('bt')
    sim = ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('direction', default_value='left', description='turn direction after leaving: left | right | any'),
        DeclareLaunchArgument('odom_topic', default_value='/odom'),
        DeclareLaunchArgument('start_bt', default_value='true'),
        # name='pull_in_server' on purpose: it makes the node read the same pull_in.yaml parameters
        Node(package='pull_in', executable='pull_out_server', name='pull_in_server', output='screen',
             parameters=[os.path.join(pull_share, 'config', 'pull_in.yaml'),
                         {'use_sim_time': sim, 'odom_topic': LaunchConfiguration('odom_topic'),
                          'target_side': LaunchConfiguration('direction'),
                          'require_lane_idle': False, 'stop_timeout': 15.0}]),
        Node(package='bt', executable='bt_executor', name='bt', output='screen',
             condition=IfCondition(LaunchConfiguration('start_bt')),
             parameters=[os.path.join(bt_share, 'config', 'bt.yaml'),
                         {'tree_file': os.path.join(bt_share, 'trees', 'parking_pull_out.xml'),
                          'use_sim_time': sim, 'detections_topic': '/tracked_obstacles'}]),
    ])
