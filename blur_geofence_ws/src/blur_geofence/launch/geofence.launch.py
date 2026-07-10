import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node


def generate_launch_description():
    # 이 워크스페이스는 지오펜스만 담당한다.
    # RTK GNSS 노드(/fix 발행)는 기존 rtk_ws 에서 따로 실행한다.
    #   (터미널 1) cd ~/rtk_ws && source install/setup.bash
    #             ros2 run rtk_gnss rtk_node
    #
    # config 인자로 yaml 을 바꿀 수 있다:
    #   실사용:  ros2 launch blur_geofence geofence.launch.py
    #   테스트:  ros2 launch blur_geofence geofence.launch.py config:=geofence_test.yaml
    share = get_package_share_directory('blur_geofence')

    config_arg = DeclareLaunchArgument(
        'config',
        default_value='geofence.yaml',
        description='config/ 안의 yaml 파일명',
    )
    config_path = PathJoinSubstitution([
        share, 'config', LaunchConfiguration('config')])

    return LaunchDescription([
        config_arg,
        Node(
            package='blur_geofence',
            executable='geofence_node',
            name='geofence_node',
            parameters=[config_path],
            output='screen',
        ),
    ])
