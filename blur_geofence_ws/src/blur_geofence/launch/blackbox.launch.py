
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node


def generate_launch_description():
    """
    블랙박스 블러 전체 파이프라인 (카메라 + 블러).

    주의: RTK GNSS 노드(/fix 발행)는 기존 rtk_ws 에서 따로 실행한다.
      (별도 터미널) cd ~/rtk_ws && source install/setup.bash
                   ros2 run rtk_gnss rtk_node

    이 launch 는 카메라 → 블러 → geofence 를 함께 띄운다.
    usb_cam 패키지가 설치되어 있어야 한다:
      sudo apt install ros-<distro>-usb-cam
    CSI 카메라로 바꿀 땐 usb_cam 대신 해당 카메라 노드로 교체하면 되고,
    blur_node 는 image_topic 만 맞으면 그대로 동작한다.
    """
    share = get_package_share_directory('blur_geofence')

    geofence_config = os.path.join(share, 'config', 'geofence.yaml')

    video_device = DeclareLaunchArgument(
        'video_device', default_value='/dev/video4',
        description='USB 카메라 장치 경로')
    show_window = DeclareLaunchArgument(
        'show_window', default_value='false',
        description='블러 결과를 화면 창으로 표시할지 (실차: false)')
    image_topic = DeclareLaunchArgument(
        'image_topic', default_value='/image_raw',
        description='카메라 이미지 토픽')

    return LaunchDescription([
        video_device,
        show_window,
        image_topic,

        # 1) 카메라 (usb_cam)
        Node(
            package='usb_cam',
            executable='usb_cam_node_exe',
            name='usb_cam',
            parameters=[{
                'video_device': LaunchConfiguration('video_device'),
                'image_width': 1280,
                'image_height': 720,
                'pixel_format': 'mjpeg2rgb',
                'framerate': 30.0,
            }],
            output='screen',
        ),

        # 2) 지오펜스 (/fix → /blur_active)
        Node(
            package='blur_geofence',
            executable='geofence_node',
            name='geofence_node',
            parameters=[geofence_config],
            output='screen',
        ),

        # 3) 블러 (/image_raw + /blur_active → mp4 저장)
        Node(
            package='blur_geofence',
            executable='blur_node',
            name='blur_node',
            parameters=[{
                'image_topic': LaunchConfiguration('image_topic'),
                'show_window': LaunchConfiguration('show_window'),
            }],
            output='screen',
        ),
    ])