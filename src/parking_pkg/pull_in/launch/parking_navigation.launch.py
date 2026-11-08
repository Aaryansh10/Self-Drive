"""Add pose navigation to the mapping stack without duplicating its controller."""
import copy
import os
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def launch_nodes(context):
    share = get_package_share_directory('pull_in')
    mapping = get_package_share_directory('mapping_cpp')
    with open(os.path.join(mapping, 'config', 'nav2_params.yaml')) as stream:
        params = yaml.safe_load(stream)
    # Use the same obstacle sources and footprint as the existing local costmap.
    global_map = copy.deepcopy(params['local_costmap']['local_costmap']['ros__parameters'])
    global_map.update(global_frame='odom', rolling_window=True, width=30, height=30,
                      track_unknown_space=False)
    sim = LaunchConfiguration('use_sim_time').perform(context).lower() == 'true'
    global_map['use_sim_time'] = sim
    # Parameters passed to planner_server are also available to its costmap node.
    global_parameters = {'global_costmap': {'global_costmap': {'ros__parameters': global_map}}}
    from tempfile import NamedTemporaryFile
    with NamedTemporaryFile(mode='w', prefix='parking_costmap_', suffix='.yaml', delete=False) as stream:
        yaml.safe_dump(global_parameters, stream)
        costmap_file = stream.name
    config = os.path.join(share, 'config', 'parking_navigation.yaml')
    return [
        Node(package='nav2_planner', executable='planner_server', name='planner_server', output='screen',
             parameters=[costmap_file, config, {'use_sim_time': sim}]),
        Node(package='nav2_bt_navigator', executable='bt_navigator', name='bt_navigator', output='screen',
             parameters=[config, {'use_sim_time': sim,
                'default_nav_to_pose_bt_xml': os.path.join(share, 'config', 'parking_navigation.xml'),
                'default_nav_through_poses_bt_xml': os.path.join(share, 'config', 'parking_through_poses.xml')}]),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
             name='lifecycle_manager_parking', output='screen', parameters=[{
                 'use_sim_time': sim, 'autostart': True,
                 'node_names': ['planner_server', 'bt_navigator']}]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        OpaqueFunction(function=launch_nodes),
    ])
