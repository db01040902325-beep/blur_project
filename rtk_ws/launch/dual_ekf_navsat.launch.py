import os
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    params = os.path.join(
        os.path.expanduser('~'), 'rtk_ws', 'config', 'ekf.yaml'
    )

    return LaunchDescription([
        # base_link -> gps 정적 변환 (안테나 장착 위치).
        # 인자: x y z yaw pitch roll parent child
        # 지금은 안테나=원점(0,0,0). 실제 장착 후 x,y,z를 미터로 측정해 교체.
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='base_link_to_gps',
            output='screen',
            arguments=['0', '0', '0', '0', '0', '0', 'base_link', 'gps'],
        ),
        Node(
            package='robot_localization',
            executable='ekf_node',
            name='ekf_local',
            output='screen',
            parameters=[params],
            remappings=[('odometry/filtered', 'odometry/filtered/local')],
        ),
        Node(
            package='robot_localization',
            executable='ekf_node',
            name='ekf_global',
            output='screen',
            parameters=[params],
            remappings=[('odometry/filtered', 'odometry/filtered/global')],
        ),
        Node(
            package='robot_localization',
            executable='navsat_transform_node',
            name='navsat_transform',
            output='screen',
            parameters=[params],
            remappings=[
                ('gps/fix', '/fix'),                          # nmea 출력
                ('imu', '/imu/data'),                         # IMU (지금은 미발행)
                ('odometry/filtered', 'odometry/filtered/global'),
                ('odometry/gps', '/odometry/gps'),            # navsat 출력
            ],
        ),
    ])