"""Start the perception processes needed by the maneuver function tests.

The simulator/robot supplies camera, IMU, lidar, odometry and TF. Navigation,
the path bridge and the test itself are started separately.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    vision_config = os.path.join(
        get_package_share_directory('vision_cpp'), 'config', 'vision.yaml')
    sim = ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('vision_config', default_value=vision_config),
        Node(package='vision_cpp', executable='vision_node', name='vision',
             output='screen', parameters=[LaunchConfiguration('vision_config'),
                                          {'use_sim_time': sim}]),
        Node(package='lidar_perception_cpp', executable='lidar_processor',
             name='lidar_processor', output='screen', parameters=[{'use_sim_time': sim}]),
        Node(package='lidar_cam_fusion', executable='fusion_node', name='fusion_node',
             output='screen', parameters=[{'use_sim_time': sim}]),
        Node(package='lidar_cam_fusion', executable='in_lane_filter', name='in_lane_filter',
             output='screen', parameters=[{'use_sim_time': sim}]),
        Node(package='lidar_cam_fusion', executable='obstacle_memory', name='obstacle_memory',
             output='screen', parameters=[{'use_sim_time': sim}]),
    ])
