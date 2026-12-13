import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.substitutions import LaunchConfiguration
from launch.actions import DeclareLaunchArgument


def generate_launch_description():
    use_sim_time = LaunchConfiguration('use_sim_time')

    mapping_dir = get_package_share_directory('mapping_cpp')
    nav2_params_file = os.path.join(mapping_dir, 'config', 'nav2_params.yaml')

    declare_use_sim_time_cmd = DeclareLaunchArgument(
        'use_sim_time',
        default_value='true',
        description='Use simulation (Gazebo) clock if true'
    )

    controller_server_node = Node(
        package='nav2_controller',
        executable='controller_server',
        name='controller_server',
        output='screen',
        remappings=[('cmd_vel', '/cmd_vel_nav')],
        parameters=[nav2_params_file, {'use_sim_time': use_sim_time}],
    )

    velocity_smoother_node = Node(
        package='nav2_velocity_smoother',
        executable='velocity_smoother',
        name='velocity_smoother',
        output='screen',
        remappings=[
            ('cmd_vel', '/cmd_vel_nav'),
            ('cmd_vel_smoothed', '/cmd_vel_drive'),
        ],
        parameters=[nav2_params_file, {'use_sim_time': use_sim_time}],
    )

    lifecycle_manager_node = Node(
        package='nav2_lifecycle_manager',
        executable='lifecycle_manager',
        name='lifecycle_manager_navigation',
        output='screen',
        parameters=[
            nav2_params_file,
            {
                'use_sim_time': use_sim_time,
                'autostart': True,
                'node_names': ['controller_server', 'velocity_smoother'],
            },
        ],
    )

    return LaunchDescription([
        declare_use_sim_time_cmd,
        Node(
            package='mapping_cpp',
            executable='mapping_node',
            output='screen',
            parameters=[{'use_sim_time': use_sim_time}],
        ),
        Node(
            package='mapping_cpp',
            executable='map_skeleton_node',
            output='screen',
            parameters=[{'use_sim_time': use_sim_time}],
        ),
        Node(
            package='path_generation_cpp',
            executable='centerline_node',
            output='screen',
            parameters=[{'use_sim_time': use_sim_time}],
        ),
        controller_server_node,
        velocity_smoother_node,
        lifecycle_manager_node,
    ])