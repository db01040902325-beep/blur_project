#!/usr/bin/env python3
"""
블러 노드 (ROS2)
- /image_raw (sensor_msgs/Image) 구독: usb_cam 등 카메라 노드에서 발행
- /blur_active (std_msgs/Bool) 구독: geofence_node가 발행 (구역 안=True)
    · True  → 차량 블러 + 군사장비 단색 마스킹 (사람은 항상 보호)
    · False → 원본 그대로 (블러 안 함)
- 녹화는 항상 진행 (블랙박스). blur_active 는 "블러를 걸지 말지"만 결정.
- 결과를 mp4 파일로 저장. 화면 표시는 파라미터로 on/off.

원본 blur_video6.py 의 로직(temporal smoothing / 사람 보호 /
단색 마스킹 / 일반차량 복원)을 그대로 옮기고 ROS2로 감쌌다.
"""

import os
import time
from datetime import datetime

import numpy as np
import cv2
from ultralytics import YOLO

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Bool
from cv_bridge import CvBridge


class BlurNode(Node):
    def __init__(self):
        super().__init__('blur_node')

        # ---- 파라미터 ----
        self.declare_parameter('model_path', 'yolo11n-seg.pt')
        self.declare_parameter('image_topic', '/image_raw')
        self.declare_parameter('output_dir',
                               os.path.expanduser('~/blackbox_videos'))
        self.declare_parameter('show_window', False)   # 실차에선 False 권장
        self.declare_parameter('record_fps', 20.0)     # 저장 파일 프레임레이트
        self.declare_parameter('conf_threshold', 0.3)
        self.declare_parameter('img_size', 640)
        self.declare_parameter('segment_sec', 60.0)    # 세그먼트 길이(초). 0 이하면 분할 안 함

        self.model_path = self.get_parameter(
            'model_path').get_parameter_value().string_value
        image_topic = self.get_parameter(
            'image_topic').get_parameter_value().string_value
        self.output_dir = self.get_parameter(
            'output_dir').get_parameter_value().string_value
        self.show_window = self.get_parameter(
            'show_window').get_parameter_value().bool_value
        self.record_fps = self.get_parameter(
            'record_fps').get_parameter_value().double_value
        self.conf = self.get_parameter(
            'conf_threshold').get_parameter_value().double_value
        self.img_size = self.get_parameter(
            'img_size').get_parameter_value().integer_value
        self.segment_sec = self.get_parameter(
            'segment_sec').get_parameter_value().double_value

        # ---- 블러/마스킹 설정 (원본 상수) ----
        self.BLUR_CLASSES = ["car", "truck"]
        self.SOLID_CLASSES = ["bus"]        # 나중에 tank 등으로 교체
        self.PROTECT_CLASSES = ["person"]
        self.SOLID_COLOR = (0, 0, 0)
        self.SOLID_PAD = 8
        self.SOLID_MAX_AREA = 0.6
        self.BLUR_KERNEL = (51, 51)
        self.DECAY = 40
        self.MASK_THRESH = 60

        # ---- 모델 로드 ----
        self.get_logger().info(f"[Blur] YOLO 모델 로드: {self.model_path}")
        self.model = YOLO(self.model_path)
        self.get_logger().info("[Blur] 모델 로드 완료")

        # ---- 상태 ----
        self.blur_active = False   # 최초엔 원본(구역 밖) 가정
        self.accum_mask = None
        self.accum_solid = None
        self.writer = None
        self.frame_size = None
        self.seg_start_time = None   # 현재 세그먼트(파일)를 연 시각
        self.bridge = CvBridge()
        self.prev_time = time.time()

        os.makedirs(self.output_dir, exist_ok=True)

        # ---- 구독 ----
        # /blur_active 는 latch(RELIABLE + TRANSIENT_LOCAL) 로 발행되므로
        # 구독도 반드시 동일하게 맞춰야 마지막 상태를 받는다.
        latched_qos = QoSProfile(
            depth=1,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.create_subscription(
            Bool, '/blur_active', self.on_blur_active, latched_qos)

        # 이미지 토픽은 센서 기본 QoS(BEST_EFFORT, depth 10) 정도가 무난.
        self.create_subscription(
            Image, image_topic, self.on_image, 10)

        self.get_logger().info(
            f"[Blur] 구독 시작: {image_topic}, /blur_active  "
            f"(저장 위치: {self.output_dir})")

    def on_blur_active(self, msg: Bool):
        if msg.data != self.blur_active:
            self.blur_active = msg.data
            state = "ON (블러 적용)" if msg.data else "OFF (원본 저장)"
            self.get_logger().info(f"[Blur] blur_active 변경 → {state}")

    def on_image(self, msg: Image):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().warn(f"[Blur] 이미지 변환 실패: {e}")
            return

        h, w = frame.shape[:2]

        # 저장 writer 관리
        # (1) 아직 없으면 새로 연다.
        # (2) 세그먼트 시간이 지났으면 기존 파일을 닫고 새 파일을 연다(파일 분할).
        if self.writer is None:
            self._open_writer(w, h)
        elif self.segment_sec > 0 and self.seg_start_time is not None and \
                (time.time() - self.seg_start_time) >= self.segment_sec:
            self._rotate_writer(w, h)

        if self.blur_active:
            out = self._process_blur(frame, w, h)
        else:
            # 구역 밖: 원본 그대로. 누적 마스크는 리셋해 다음 진입 시 깨끗하게.
            out = frame
            self.accum_mask = None
            self.accum_solid = None

        # FPS 표시 (화면 표시용)
        now = time.time()
        dt = now - self.prev_time
        self.prev_time = now
        fps = 1.0 / dt if dt > 0 else 0.0

        # 항상 저장 (블랙박스)
        if self.writer is not None:
            self.writer.write(out)

        if self.show_window:
            disp = out.copy()
            tag = "BLUR ON" if self.blur_active else "ORIGINAL"
            cv2.putText(disp, f"{tag}  FPS:{fps:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow("blackbox", disp)
            cv2.waitKey(1)

    def _process_blur(self, frame, w, h):
        """원본 blur_video6.py 의 프레임 처리 로직."""
        if self.accum_mask is None:
            self.accum_mask = np.zeros((h, w), dtype=np.uint8)
            self.accum_solid = np.zeros((h, w), dtype=np.uint8)

        results = self.model(frame, imgsz=self.img_size,
                             conf=self.conf, verbose=False)
        r = results[0]

        detect_mask = np.zeros((h, w), dtype=np.uint8)
        solid_mask = np.zeros((h, w), dtype=np.uint8)
        protect_mask = np.zeros((h, w), dtype=np.uint8)
        blur_seg_mask = np.zeros((h, w), dtype=np.uint8)

        if r.masks is not None:
            names = r.names
            for i in range(len(r.boxes)):
                cls_name = names[int(r.boxes.cls[i])]
                m = r.masks.data[i].cpu().numpy()
                m = cv2.resize(m, (w, h))

                if cls_name in self.BLUR_CLASSES:
                    detect_mask[m > 0.5] = 255
                    blur_seg_mask[m > 0.5] = 255
                elif cls_name in self.SOLID_CLASSES:
                    x1, y1, x2, y2 = \
                        r.boxes.xyxy[i].cpu().numpy().astype(int)
                    box_area = (x2 - x1) * (y2 - y1)
                    if box_area > self.SOLID_MAX_AREA * (w * h):
                        continue
                    x1 = max(0, x1 - self.SOLID_PAD)
                    y1 = max(0, y1 - self.SOLID_PAD)
                    x2 = min(w, x2 + self.SOLID_PAD)
                    y2 = min(h, y2 + self.SOLID_PAD)
                    solid_mask[y1:y2, x1:x2] = 255
                elif cls_name in self.PROTECT_CLASSES:
                    protect_mask[m > 0.5] = 255

        # temporal smoothing: 블러
        self.accum_mask = cv2.subtract(
            self.accum_mask, np.full((h, w), self.DECAY, dtype=np.uint8))
        self.accum_mask[detect_mask == 255] = 255
        blur_mask = (self.accum_mask >= self.MASK_THRESH).astype(np.uint8) * 255

        # temporal smoothing: 단색
        self.accum_solid = cv2.subtract(
            self.accum_solid, np.full((h, w), self.DECAY, dtype=np.uint8))
        self.accum_solid[solid_mask == 255] = 255
        solid_final = \
            (self.accum_solid >= self.MASK_THRESH).astype(np.uint8) * 255

        # 사람 영역 강제 제외
        blur_mask[protect_mask == 255] = 0
        solid_final[protect_mask == 255] = 0

        out = frame.copy()
        blurred = cv2.GaussianBlur(frame, self.BLUR_KERNEL, 0)
        out[blur_mask == 255] = blurred[blur_mask == 255]
        out[solid_final == 255] = self.SOLID_COLOR

        # 단색 박스 안 일반차량은 블러로 복원
        restore = (solid_final == 255) & \
                  (blur_seg_mask == 255) & (protect_mask == 0)
        out[restore] = blurred[restore]

        return out

    def _open_writer(self, w, h):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(self.output_dir, f"blackbox_{ts}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.writer = cv2.VideoWriter(
            path, fourcc, self.record_fps, (w, h))
        self.frame_size = (w, h)
        if self.writer.isOpened():
            self.seg_start_time = time.time()   # 이 세그먼트 시작 시각 기록
            self.get_logger().info(f"[Blur] 녹화 시작: {path}")
        else:
            self.get_logger().error(f"[Blur] VideoWriter 열기 실패: {path}")
            self.writer = None
            self.seg_start_time = None

    def _rotate_writer(self, w, h):
        """현재 세그먼트 파일을 닫고 새 파일을 연다(파일 분할)."""
        if self.writer is not None:
            self.writer.release()
            self.get_logger().info("[Blur] 세그먼트 저장 완료 → 새 파일로 전환")
        self.writer = None
        self.seg_start_time = None
        self._open_writer(w, h)

    def destroy_node(self):
        if self.writer is not None:
            self.writer.release()
            self.get_logger().info("[Blur] 녹화 파일 저장 완료")
        if self.show_window:
            cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = BlurNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()