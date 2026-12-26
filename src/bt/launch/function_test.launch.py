"""Run one isolated maneuver test with its stop and intersection servers."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


TESTS = (
    'turn_left', 'turn_right', 'intersection_lane_keeping',
    'intersection_left_turn', 'intersection_right_turn',
)


def launch_test(context):
    test = LaunchConfiguration('test').perform(context)
    share = get_package_share_directory('bt')
    profile = os.path.join(share, 'config', 'function_tests', 'maneuver.yaml')
    sim = ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)
    return [
        Node(package='stop_action', executable='stop_action', name='stop_action_server',
             output='screen', parameters=[
                 os.path.join(get_package_share_directory('stop_action'), 'config', 'stop_server.yaml'),
                 profile, {'use_sim_time': sim,
                           'align_heading_to_stop_line': test == 'intersection_lane_keeping',
                           'sensor_to_front_offset': ParameterValue(
                               LaunchConfiguration('sensor_to_front_offset'), value_type=float)}]),
        Node(package='intersection_cpp', executable='intersection_server', output='screen',
             parameters=[profile, {'use_sim_time': sim}]),
        Node(package='bt', executable='bt_executor', name='bt', output='screen',
             parameters=[os.path.join(share, 'config', 'bt.yaml'), profile, {
                 'tree_file': os.path.join(share, 'trees', 'function_tests', test + '.xml'),
                 'use_sim_time': sim,
                 'road_width': ParameterValue(LaunchConfiguration('road_width'), value_type=float),
                 'function_test_timeout_ms': ParameterValue(
                     LaunchConfiguration('timeout_ms'), value_type=int),
             }]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('test', choices=TESTS, description='Rulebook test to execute'),
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('road_width', default_value='7.4'),
        # The simulated Nav2 footprint extends 0.50 m forward from link_base.
        # Override with the measured distance for another vehicle/footprint.
        DeclareLaunchArgument('sensor_to_front_offset', default_value='0.5'),
        DeclareLaunchArgument('timeout_ms', default_value='120000'),
        OpaqueFunction(function=launch_test),
    ])
