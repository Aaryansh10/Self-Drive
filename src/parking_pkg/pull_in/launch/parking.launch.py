"""Detector + action server; mapping.launch.py supplies the shared controller."""
import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    share = get_package_share_directory('pull_in')
    detector_share = get_package_share_directory('parking_detection')
    sim = ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('odom_topic', default_value='/odom',
                              description='Gazebo publishes /odom; override for hardware/EKF'),
        DeclareLaunchArgument('start_detector', default_value='true'),
        DeclareLaunchArgument('start_navigation', default_value='false',
                              description='Optional legacy Nav2 pose navigator; bounded parking does not use it'),
        Node(package='parking_detection', executable='slot_detector', name='slot_detector', output='screen',
             condition=IfCondition(LaunchConfiguration('start_detector')),
             parameters=[os.path.join(detector_share, 'config', 'slot_detector.yaml'), {'use_sim_time': sim}]),
        Node(package='pull_in', executable='pull_in_server', name='pull_in_server', output='screen',
             parameters=[os.path.join(share, 'config', 'pull_in.yaml'), {'use_sim_time': sim,
                         'odom_topic': LaunchConfiguration('odom_topic')}]),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(
            os.path.join(share, 'launch', 'parking_navigation.launch.py')),
            condition=IfCondition(LaunchConfiguration('start_navigation')),
            launch_arguments={'use_sim_time': LaunchConfiguration('use_sim_time')}.items()),
    ])
