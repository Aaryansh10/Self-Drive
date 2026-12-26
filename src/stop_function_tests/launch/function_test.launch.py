"""Additional stop tests; intersection aliases delegate unchanged to main's launch."""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

ALIASES = {
    'fiii_1_lane_keeping': 'intersection_lane_keeping',
    'fiii_2_left_turn': 'intersection_left_turn',
    'fiii_3_right_turn': 'intersection_right_turn',
}
STOP_TESTS = (
    'fii_1_stop_sign_detection', 'fv_1_static_pedestrian', 'fv_2_dynamic_pedestrian',
    'fv_3_pedestrian_lane_change', 'fv_4_obstacle_lane_change',
    'fvi_1_curved_lane_keeping', 'fvi_2_curved_lane_change', 'fvii_1_pothole',
)


def start(context):
    test = LaunchConfiguration('test').perform(context)
    share = get_package_share_directory('bt')
    if test in ALIASES:
        return [IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(share, 'launch', 'function_test.launch.py')),
            launch_arguments={
                'test': ALIASES[test],
                **{name: LaunchConfiguration(name) for name in
                   ('use_sim_time', 'sensor_to_front_offset', 'timeout_ms', 'road_width')},
            }.items())]
    sim = ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)
    profile = os.path.join(share, 'config', 'function_tests', 'stop.yaml')
    return [
        Node(package='stop_action', executable='stop_action', name='stop_action_server',
             output='screen', parameters=[
                 os.path.join(get_package_share_directory('stop_action'), 'config', 'stop_server.yaml'),
                 profile, {'use_sim_time': sim, 'sensor_to_front_offset': ParameterValue(
                     LaunchConfiguration('sensor_to_front_offset'), value_type=float)}]),
        Node(package='stop_function_tests', executable='stop_test_executor', name='bt',
             output='screen', parameters=[profile, {
                 'tree_file': os.path.join(share, 'trees', 'function_tests', test + '.xml'),
                 'use_sim_time': sim, 'function_test_timeout_ms': ParameterValue(
                     LaunchConfiguration('timeout_ms'), value_type=int)}]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('test', choices=STOP_TESTS + tuple(ALIASES)),
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('sensor_to_front_offset', default_value='0.5'),
        DeclareLaunchArgument('timeout_ms', default_value='120000'),
        DeclareLaunchArgument('road_width', default_value='7.4'),
        OpaqueFunction(function=start),
    ])
