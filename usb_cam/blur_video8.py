# source ~/usb_cam/vision_env/bin/activate   # 영상 환경 활성화
#
# blur_video8.py  (A안: 커스텀 모델 단일 통합 + person 보수적 보호)
# ─ blur_video7.py에서 COCO 모델 제거, 직접 학습시킨 seg 모델 하나로 통합 ─
#   · 커스텀 seg 모델(best.pt) 하나만 사용 (classes: building/building2/building3/road/person/car/tank)
#   · 군사장비(tank) → 바운딩 박스 단색 마스킹(실루엣 완전 은폐)
#   · 일반 차량(car) → 번호판 존만 블러(실루엣 유지, 번호판만 가림)
#   · 사람(person) → 항상 보호(seg 마스크). ★모델 person 정확도(~0.55)를 감안해 보수적으로:
#       - 낮은 conf 임계값(0.15)으로 최대한 많이 잡음
#       - 마스크 팽창(dilation)으로 경계 여유 확보
#       - person 전용 느린 decay로 한두 프레임 놓쳐도 보호 유지
#   · temporal smoothing(깜빡임 방지)
#   · 파일 재생 시 재생 제어 UI(일시정지 / 5초 탐색 / 처음부터)

from ultralytics import YOLO
import numpy as np
import cv2
import time
import os

# ── 입력 소스 ─────────────────────────
SOURCE = "drive1.mp4"             # "usb" = USB카메라, "csi" = 젯슨 CSI카메라, 또는 "video.mp4" 파일 경로
USB_DEVICE = 4                  # /dev/video4

# ── 커스텀 모델(직접 학습, 단일) ─────────
# 학습된 클래스: building2, building3, building, person, road, car, tank
CUSTOM_MODEL = "best.pt"

# ── 단색 마스킹 대상(군사장비) ──────────
SOLID_CLASSES = ["tank"]
SOLID_CONF = 0.50               # tank는 모델 정확도(~0.86) 높음 → 기존 값 유지
SOLID_COLOR = (0, 0, 0)         # 채울 단색 (BGR). 검정.
SOLID_PAD = 8                   # 박스 여유(픽셀). 실루엣 완전 은폐용 여백.
SOLID_MAX_AREA = 0.6            # 박스 넓이가 프레임의 이 비율 넘으면 오탐으로 보고 무시

# ── 일반 차량(번호판 존 블러) ──────────
CAR_CLASSES = ["car"]
CAR_CONF = 0.40                 # 모델 car 정확도(~0.79) 양호
PLATE_ZONE_RATIO = 0.45         # 차량 박스 하단에서 이 비율만큼을 번호판 존으로
PLATE_ZONE_WIDTH = 0.95         # 비스듬한 각도에서 번호판이 존 밖으로 빠지는 것 방지
BLUR_KERNEL = (51, 51)          # 블러 강도(홀수만)

# ── 사람 보호 (★보수적 설정) ────────────
PROTECT_CLASSES = ["person"]
PROTECT_CONF = 0.15             # ★모델 person recall(~0.55)이 낮아 임계값을 크게 낮춤
PROTECT_DILATE = 15             # ★마스크 팽창 커널(px). 경계/놓침 대비 여유 확보
PROTECT_DECAY = 12              # ★person 전용 느린 decay(작을수록 오래 유지)

# ── 공통 추론/스무딩 설정 ──────────────
IMG_SIZE = 416                  # 추론 입력 크기(작을수록 빠름: 416, 320)
DECAY = 40                      # 단색/번호판 마스크가 사라질 때 매 프레임 줄어드는 양
MASK_THRESH = 60                # 이 값 이상이면 적용
SEEK_SEC = 5                    # 방향키 탐색 단위(초, 파일 재생 시)
# ─────────────────────────────────────


def open_camera(source):
    """입력 소스에 맞춰 VideoCapture 반환. (cap, is_file) 튜플."""
    if source == "usb":
        cap = cv2.VideoCapture(USB_DEVICE)  # /dev/video4 = USB 카메라
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        return cap, False
    elif source == "csi":
        # 젯슨 CSI 카메라용
        pipeline = (
            "nvarguscamerasrc ! "
            "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
            "nvvidconv ! video/x-raw, format=BGRx ! "
            "videoconvert ! video/x-raw, format=BGR ! appsink"
        )
        cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        return cap, False
    else:
        cap = cv2.VideoCapture(source)  # 동영상 파일
        return cap, True


# ── 모델 로드 (단일 커스텀 모델) ──
if not os.path.exists(CUSTOM_MODEL):
    print(f"커스텀 모델을 찾을 수 없음: {CUSTOM_MODEL}")
    print("best.pt를 이 스크립트와 같은 폴더에 두세요.")
    exit()

model = YOLO(CUSTOM_MODEL)
print(f"커스텀 모델 로드: {CUSTOM_MODEL}")
print(f"  클래스: {model.names}")
print(f"  단색(tank): {SOLID_CLASSES} / 차량 번호판(car): {CAR_CLASSES} / 보호(person): {PROTECT_CLASSES}")

# person 마스크 팽창용 커널
protect_kernel = cv2.getStructuringElement(
    cv2.MORPH_ELLIPSE, (PROTECT_DILATE, PROTECT_DILATE)
)

# ── 입력 열기 ──
cap, is_file = open_camera(SOURCE)
if not cap.isOpened():
    print("입력 소스를 열 수 없음:", SOURCE)
    exit()

W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if is_file else 0
seek_frames = int(SEEK_SEC * src_fps)

# ── 누적 마스크(temporal smoothing) ──
accum_solid = np.zeros((H, W), dtype=np.uint8)    # 단색용
accum_plate = np.zeros((H, W), dtype=np.uint8)    # 번호판 블러용
accum_protect = np.zeros((H, W), dtype=np.uint8)  # ★사람 보호용(느린 decay로 별도 유지)


def reset_accum():
    accum_solid[:] = 0
    accum_plate[:] = 0
    accum_protect[:] = 0


def seek_to(frame_idx):
    frame_idx = max(0, min(total - 1, frame_idx))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    reset_accum()   # 잔상 마스크 초기화(탐색 후 유령 마스크 방지)


paused = False
prev_time = time.time()
last_disp = None

if is_file:
    print("조작법: → 앞으로 5초 | ← 뒤로 5초 | r 처음부터 | Space 일시정지 | q 종료")
else:
    print("조작법: q 종료")

while True:
    if not paused:
        ret, frame = cap.read()
        if not ret:
            if is_file:
                print("영상 끝 — r로 처음부터, q로 종료")
                paused = True
                frame = None
            else:
                print("프레임 끝 또는 읽기 실패")
                break

        if frame is not None:
            h, w = frame.shape[:2]
            cur = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) if is_file else 0

            # ── 이번 프레임 마스크들 ──
            det_solid = np.zeros((h, w), dtype=np.uint8)    # 단색(tank) 대상 박스
            det_plate = np.zeros((h, w), dtype=np.uint8)    # 번호판 존 블러 대상
            det_protect = np.zeros((h, w), dtype=np.uint8)  # 보호(person) seg 마스크

            # ── 단일 커스텀 모델 추론 ──
            # 낮은 전역 conf(0.10)로 뽑고, 클래스별 임계값은 아래에서 따로 적용
            r = model(frame, imgsz=IMG_SIZE, conf=0.10, verbose=False)[0]
            for i in range(len(r.boxes)):
                cls_name = r.names[int(r.boxes.cls[i])]
                conf = float(r.boxes.conf[i])

                # 1) 사람 보호 (seg 마스크 우선, 없으면 박스)
                if cls_name in PROTECT_CLASSES and conf >= PROTECT_CONF:
                    if r.masks is not None:
                        m = cv2.resize(r.masks.data[i].cpu().numpy(), (w, h))
                        det_protect[m > 0.5] = 255
                    else:
                        x1, y1, x2, y2 = map(int, r.boxes.xyxy[i].cpu().numpy())
                        det_protect[max(0, y1):min(h, y2), max(0, x1):min(w, x2)] = 255

                # 2) 군사장비(tank) → 박스 단색
                elif cls_name in SOLID_CLASSES and conf >= SOLID_CONF:
                    x1, y1, x2, y2 = r.boxes.xyxy[i].cpu().numpy().astype(int)
                    box_area = (x2 - x1) * (y2 - y1)
                    if box_area > SOLID_MAX_AREA * (w * h):
                        continue  # 오탐 방지
                    x1 = max(0, x1 - SOLID_PAD); y1 = max(0, y1 - SOLID_PAD)
                    x2 = min(w, x2 + SOLID_PAD); y2 = min(h, y2 + SOLID_PAD)
                    det_solid[y1:y2, x1:x2] = 255

                # 3) 일반 차량(car) → 번호판 존만 블러
                elif cls_name in CAR_CLASSES and conf >= CAR_CONF:
                    x1, y1, x2, y2 = map(int, r.boxes.xyxy[i].cpu().numpy())
                    bw = x2 - x1
                    zone_y1 = y2 - int((y2 - y1) * PLATE_ZONE_RATIO)
                    cx = (x1 + x2) // 2
                    half = int(bw * PLATE_ZONE_WIDTH / 2)
                    det_plate[max(0, zone_y1):min(h, y2),
                              max(0, cx - half):min(w, cx + half)] = 255

            # ── ★person 마스크 팽창(경계 여유 + 놓침 대비) ──
            if det_protect.any():
                det_protect = cv2.dilate(det_protect, protect_kernel)

            # ── temporal smoothing ──
            # 단색/번호판: 일반 decay
            decay_arr = np.full((h, w), DECAY, dtype=np.uint8)
            accum_solid[:] = cv2.subtract(accum_solid, decay_arr)
            accum_solid[det_solid == 255] = 255
            accum_plate[:] = cv2.subtract(accum_plate, decay_arr)
            accum_plate[det_plate == 255] = 255
            # ★person: 느린 decay(놓쳐도 오래 보호 유지)
            pdecay_arr = np.full((h, w), PROTECT_DECAY, dtype=np.uint8)
            accum_protect[:] = cv2.subtract(accum_protect, pdecay_arr)
            accum_protect[det_protect == 255] = 255

            solid_mask = (accum_solid >= MASK_THRESH).astype(np.uint8) * 255
            plate_mask = (accum_plate >= MASK_THRESH).astype(np.uint8) * 255
            protect_mask = (accum_protect >= MASK_THRESH).astype(np.uint8) * 255

            # 단색이 우선: 단색 영역의 번호판 블러는 제거
            plate_mask[solid_mask == 255] = 0
            # ★사람은 무조건 보호: 사람 영역에서는 단색/블러 모두 해제
            solid_mask[protect_mask == 255] = 0
            plate_mask[protect_mask == 255] = 0

            # ── 합성 ──
            out = frame.copy()
            if plate_mask.any():
                blurred = cv2.GaussianBlur(frame, BLUR_KERNEL, 0)
                out[plate_mask == 255] = blurred[plate_mask == 255]
            out[solid_mask == 255] = SOLID_COLOR

            # FPS 표시
            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            if is_file:
                cv2.putText(out, f"FPS: {fps:.1f}  frame {cur}/{total}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            else:
                cv2.putText(out, f"FPS: {fps:.1f}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            last_disp = out

    # ── 화면 출력 ──
    if last_disp is not None:
        disp = last_disp.copy()
        if paused:
            cv2.putText(disp, "PAUSED (Space)", (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 200, 255), 2)
        cv2.imshow("blur_video8 A (custom-only, person protected)", disp)

    # ── 키 입력 ──
    if is_file:
        key = cv2.waitKeyEx(1 if not paused else 30)
        if key == -1:
            continue
        k = key & 0xFFFF
        if k == ord('q'):
            break
        elif k == ord(' '):
            paused = not paused
        elif k == ord('r'):
            seek_to(0); paused = False
        elif key in (65363, 2555904) or k == 83:   # →
            seek_to(int(cap.get(cv2.CAP_PROP_POS_FRAMES)) + seek_frames); paused = False
        elif key in (65361, 2424832) or k == 81:   # ←
            seek_to(int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - seek_frames); paused = False
    else:
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
