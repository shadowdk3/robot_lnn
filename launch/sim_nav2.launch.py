import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    default_map = os.path.expanduser(
        "~/turlebot3_ws/src/turtlebot3/turtlebot3_navigation2/map/warehouse_map.yaml"
    )

    use_sim_time = LaunchConfiguration("use_sim_time")
    map_yaml = LaunchConfiguration("map")

    declare_use_sim_time = DeclareLaunchArgument(
        "use_sim_time",
        default_value="true",
        description="Use simulation (Gazebo) clock if true",
    )

    declare_map = DeclareLaunchArgument(
        "map",
        default_value=default_map,
        description="Full path to map yaml file to load",
    )

    tb3_gazebo_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory("turtlebot3_gazebo"),
                "launch",
                "turtlebot3_world.launch.py",
            )
        )
    )

    # Slight delay lets Gazebo and /clock come up before Nav2 lifecycle nodes start
    nav2_launch = TimerAction(
        period=3.0,
        actions=[
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(
                        get_package_share_directory("turtlebot3_navigation2"),    # for data collect and normal nav
                        # get_package_share_directory("robot_lnn"),      # for lnn model
                        "launch",
                        "navigation2.launch.py",
                    )
                ),
                launch_arguments={
                    "use_sim_time": use_sim_time,
                    "map": map_yaml,
                }.items(),
            )
        ],
    )

    return LaunchDescription([
        declare_use_sim_time,
        declare_map,
        tb3_gazebo_launch,
        nav2_launch,
    ])