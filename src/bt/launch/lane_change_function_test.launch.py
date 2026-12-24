"""Standalone lane-change function tests; perception/simulation must already be running."""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch_ros.actions import Node
from launch.substitutions import LaunchConfiguration


def build_nodes(context):
    def arg(name):
        return LaunchConfiguration(name).perform(context)

    scenario = arg('scenario')
    initial = arg('initial_lane')
    curve = arg('curve_direction')
    if scenario not in ('obstacle', 'pedestrian', 'curve', 'pothole'):
        raise ValueError('scenario must be obstacle, pedestrian, curve or pothole')
    if initial not in ('left', 'right') or curve not in ('left', 'right'):
        raise ValueError('initial_lane and curve_direction must be left or right')
    share = get_package_share_directory('bt')
    cfg = os.path.join(share, 'config', 'lane_change_function.yaml')
    common = {'use_sim_time': arg('use_sim_time') == 'true', 'initial_lane': initial,
              'odom_topic': arg('odom_topic')}
    nodes = [
        Node(package='lane_change', executable='lane_change_server', name='lane_change_server',
             output='screen', parameters=[cfg, common,
                                         {'enforce_completion_window': scenario in ('obstacle', 'pedestrian')}]),
        Node(package='lane_change', executable='lane_path_mux', name='lane_path_mux', output='screen',
             parameters=[common, {'output_frame': 'odom'}]),
        Node(package='mapping_cpp', executable='path_bridge', name='path_bridge', output='screen',
             parameters=[common, {'path_update_period': 0.1, 'gate_timeout': 0.75}]),
        Node(package='bt', executable='lane_change_test_executor', name='lane_change_test', output='screen',
             parameters=[cfg, common, {'scenario': scenario, 'curve_direction': curve,
                                      'cruise_speed': 4.5 * 0.44704 if scenario == 'pothole' else 4 * 0.44704,
                                      'change_speed': 4 * 0.44704 if scenario == 'pothole' else 3 * 0.44704,
                                      'report_file': arg('report_file'),
                                      'tree_file': os.path.join(share, 'trees', 'lane_change_function.xml')}]),
    ]
    if arg('start_centerline') == 'true':
        nodes.append(Node(package='path_generation_cpp', executable='centerline_node', name='centerline',
                          output='screen', parameters=[common, {'max_range': 25.0}]))
    if arg('start_navigation') == 'true':
        nav = os.path.join(get_package_share_directory('mapping_cpp'), 'config', 'nav2_params.yaml')
        nodes += [
            Node(package='nav2_controller', executable='controller_server', name='controller_server',
                 output='screen', parameters=[nav, common, {'FollowPath.desired_linear_vel': 5 * 0.44704,
                                                          'FollowPath.lookahead_time': 0.7,
                                                          'FollowPath.min_lookahead_dist': 0.6,
                                                          'FollowPath.max_lookahead_dist': 1.5}]),
            Node(package='nav2_velocity_smoother', executable='velocity_smoother', name='velocity_smoother',
                 output='screen', parameters=[nav, common, {'max_velocity': [5 * 0.44704, 0.0, 1.2],
                                                          'odom_topic': arg('odom_topic')}]),
            Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
                 name='lifecycle_manager_navigation', output='screen', parameters=[nav, common]),
        ]
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('scenario', default_value='obstacle'),
        DeclareLaunchArgument('initial_lane', default_value='right'),
        DeclareLaunchArgument('curve_direction', default_value='left'),
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('odom_topic', default_value='/odom'),
        DeclareLaunchArgument('start_navigation', default_value='true'),
        DeclareLaunchArgument('start_centerline', default_value='true'),
        DeclareLaunchArgument('report_file', default_value='/tmp/lane_change_function_results.jsonl'),
        OpaqueFunction(function=build_nodes),
    ])
