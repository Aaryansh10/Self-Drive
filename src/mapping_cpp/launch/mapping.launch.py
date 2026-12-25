import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.substitutions import LaunchConfiguration
from launch.actions import DeclareLaunchArgument

def generate_launch_description():
    # --- Launch Configurations ---
    use_sim_time = LaunchConfiguration('use_sim_time')

    # --- Package Directories ---
    mapping_dir = get_package_share_directory('mapping_cpp')

    # --- Configuration File Paths ---
    nav2_params_file = os.path.join(mapping_dir, 'config', 'nav2_params.yaml')

    # --- Launch Arguments ---
    declare_use_sim_time_cmd = DeclareLaunchArgument(
        'use_sim_time',
        default_value='true',
        description='Use simulation (Gazebo) clock if true'
    )

    controller_server_node = Node(
        package='nav2_controller',
        executable='controller_server',
        name='controller_server',
        remappings=[('cmd_vel', '/cmd_vel_nav')],
        output='screen',
        parameters=[nav2_params_file, LaunchConfiguration('nav_profile'), {'use_sim_time': use_sim_time}]
    )

    lifecycle_manager_node = Node(
        package='nav2_lifecycle_manager',
        executable='lifecycle_manager',
        name='lifecycle_manager_navigation',
        output='screen',
        parameters=[nav2_params_file, {'use_sim_time': use_sim_time}]
    )

    velocity_smoother_node = Node(
        package='nav2_velocity_smoother',
        executable='velocity_smoother',
        name='velocity_smoother',
        remappings=[('cmd_vel', '/cmd_vel_nav'), ('cmd_vel_smoothed', '/cmd_vel_drive')],
        output='screen',
        parameters=[nav2_params_file, LaunchConfiguration('nav_profile'), {'use_sim_time': use_sim_time}],
    )

    return LaunchDescription([
        declare_use_sim_time_cmd,
        DeclareLaunchArgument('nav_profile', default_value=nav2_params_file,
                              description='Optional parameter overlay for controller and smoother'),
        Node(package='mapping_cpp', executable='mapping_node', output='screen',
             parameters=[{'use_sim_time': use_sim_time}]),
        Node(package='mapping_cpp', executable='map_skeleton_node', output='screen',
             parameters=[{'use_sim_time': use_sim_time}]),
        Node(package='path_generation_cpp', executable='centerline_node', output='screen',
             parameters=[{'use_sim_time': use_sim_time}]),
        controller_server_node,
        lifecycle_manager_node,
        velocity_smoother_node
    ])


