"""Run one independent function test; parking stop tails are integration-only."""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

TESTS = (
    'fii_1_stop_sign_detection',
    'fiii_1_lane_keeping', 'fiii_2_left_turn', 'fiii_3_right_turn',
    'fv_1_static_pedestrian', 'fv_2_dynamic_pedestrian',
    'fv_3_pedestrian_lane_change', 'fv_4_obstacle_lane_change',
    'fvi_1_curved_lane_keeping', 'fvi_2_curved_lane_change', 'fvii_1_pothole',
)


def start(context):
    test = LaunchConfiguration('test').perform(context)
    if test not in TESTS:
        raise ValueError('Select a standalone test from: ' + ', '.join(TESTS))
    sim = LaunchConfiguration('use_sim_time').perform(context).lower() == 'true'
    share = get_package_share_directory('bt')
    stop_share = get_package_share_directory('stop_action')
    return [
        Node(package='stop_action', executable='stop_action', name='stop_action_server',
             output='screen', parameters=[os.path.join(stop_share, 'config', 'stop_server.yaml'),
                                         {'use_sim_time': sim, 'allow_barrel_stops': True}]),
        Node(package='intersection_cpp', executable='intersection_server', output='screen',
             parameters=[{'use_sim_time': sim}]),
        Node(package='bt', executable='bt_executor', name='bt', output='screen',
             parameters=[os.path.join(share, 'config', 'bt.yaml'),
                         {'use_sim_time': sim, 'require_stop_before_intersection': True,
                          'tree_file': os.path.join(share, 'trees', 'function_tests', test + '.xml')}]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('test', description='Function test ID; see trees/function_tests/README.md'),
        DeclareLaunchArgument('use_sim_time', default_value='true', choices=['true', 'false']),
        OpaqueFunction(function=start),
    ])
