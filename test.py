import sys
import cv2
import numpy as np
import time
import math
import os
import json
from pathlib import Path
SCRIPT_DIR = Path(__file__).resolve().parent
LOCAL_ULTRALYTICS_INIT = SCRIPT_DIR / "ultralytics" / "__init__.py"
if not LOCAL_ULTRALYTICS_INIT.exists():
    sys.path = [p for p in sys.path if Path(p or ".").resolve() != SCRIPT_DIR]

from ultralytics import YOLO

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from vlm_monitoring import AsyncVLMAlertAnalyzer


model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture("test2.mp4")

ROI = []
drawing = False

ALERT_DISTANCE_PX = 100
PIXELS_PER_METER = 100
VEHICLE_CLASSES = [1, 2, 3, 5, 7]
OUTPUT_DIR = Path("runs")
OUTPUT_VIDEO_PATH = OUTPUT_DIR / "monitor_output_saved.mp4"
ENABLE_VLM = os.getenv("ENABLE_VLM", "0") == "1"
HEADLESS = os.getenv("HEADLESS", "0") == "1"
VLM_MODEL = os.getenv("MONITOR_VLM_MODEL", "Qwen/Qwen2.5-VL-3B-Instruct")
VLM_OUTPUT_DIR = OUTPUT_DIR / "vlm"
VLM_COOLDOWN_SECONDS = float(os.getenv("MONITOR_VLM_COOLDOWN_SECONDS", "15"))
VLM_MAX_NEW_TOKENS = int(os.getenv("MONITOR_VLM_MAX_NEW_TOKENS", "160"))
VLM_DEVICE_MAP = os.getenv("MONITOR_VLM_DEVICE_MAP", "auto")
VLM_TORCH_DTYPE = os.getenv("MONITOR_VLM_TORCH_DTYPE", "auto")
ROI_JSON = os.getenv("ROI_POINTS", "")


def draw_roi(event, x, y, flags, param):
    global ROI, drawing
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ROI.append((x, y))
    elif event == cv2.EVENT_RBUTTONDOWN:
        ROI.clear()


if not HEADLESS:
    cv2.namedWindow("frame")
    cv2.setMouseCallback("frame", draw_roi)


def parse_roi_from_env():
    if not ROI_JSON:
        return []

    try:
        parsed = json.loads(ROI_JSON)
    except json.JSONDecodeError as exc:
        raise ValueError(
            "ROI_POINTS must be valid JSON, for example [[100, 100], [500, 100], [500, 400], [100, 400]]."
        ) from exc

    if not isinstance(parsed, list):
        raise ValueError("ROI_POINTS must decode to a list of [x, y] points.")

    points = []
    for item in parsed:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("Each ROI point must be a two-item list like [x, y].")
        points.append((int(item[0]), int(item[1])))
    return points


def default_full_frame_roi(frame):
    h, w = frame.shape[:2]
    return [(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)]


def in_roi(point):
    if len(ROI) < 3:
        return False
    pts = np.array(ROI, np.int32)
    return cv2.pointPolygonTest(pts, point, False) >= 0


def box_intersects_roi(box):
    if len(ROI) < 3:
        return False

    x1, y1, x2, y2 = box
    pts = np.array(ROI, np.int32)

    # Any box corner inside ROI means the object is still partly in the region.
    corners = [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]
    for corner in corners:
        if cv2.pointPolygonTest(pts, corner, False) >= 0:
            return True

    # Any ROI vertex inside box means the ROI overlaps the box interior.
    for rx, ry in ROI:
        if x1 <= rx <= x2 and y1 <= ry <= y2:
            return True

    # Edge intersection covers the case where neither side's vertices are contained.
    roi_mask = np.zeros((y2 - y1 + 3, x2 - x1 + 3), dtype=np.uint8)
    shifted_roi = pts - np.array([x1 - 1, y1 - 1])
    cv2.fillPoly(roi_mask, [shifted_roi], 255)
    return np.any(roi_mask[1:-1, 1:-1] > 0)


def draw_alert_messages(frame, alerts):
    x = 20
    y = 35
    for text, color in alerts:
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)
        y += 40


def draw_box_label(frame, text, color, x1, y1):
    label_y = y1 - 10 if y1 > 25 else y1 + 25
    cv2.putText(frame, text, (x1, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)


def draw_multiline_panel(frame, title, lines, x=20, y=80):
    if not lines:
        return

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness = 1
    line_gap = 8
    padding = 10

    rendered = [title, *lines]
    text_sizes = [cv2.getTextSize(line, font, font_scale, thickness)[0] for line in rendered]
    max_width = max(size[0] for size in text_sizes)
    line_height = max(size[1] for size in text_sizes)
    panel_height = padding * 2 + len(rendered) * line_height + (len(rendered) - 1) * line_gap
    panel_width = padding * 2 + max_width

    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + panel_width, y + panel_height), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    baseline_y = y + padding + line_height
    for index, line in enumerate(rendered):
        color = (0, 255, 255) if index == 0 else (255, 255, 255)
        cv2.putText(frame, line, (x + padding, baseline_y), font, font_scale, color, thickness, cv2.LINE_AA)
        baseline_y += line_height + line_gap


def draw_roi_overlay(frame):
    if len(ROI) > 1:
        cv2.polylines(frame, [np.array(ROI, np.int32)], True, (255, 255, 0), 2)


person_time = {}
car_positions = {}
car_present = False
car_last_seen = 0
car_left_reported = False
car_left_alert_until = 0
frame_count = 0
skip_frames = 2
near_car_since = None
latest_person_count = 0
latest_car_count = 0
latest_max_person_stay = 0.0
latest_near_duration = 0.0

vlm_monitor = AsyncVLMAlertAnalyzer(
    model_name=VLM_MODEL,
    save_dir=VLM_OUTPUT_DIR,
    enabled=ENABLE_VLM,
    cooldown_seconds=VLM_COOLDOWN_SECONDS,
    max_new_tokens=VLM_MAX_NEW_TOKENS,
    device_map=VLM_DEVICE_MAP,
    torch_dtype=VLM_TORCH_DTYPE,
)


ret, first_frame = cap.read()
ROI = parse_roi_from_env()
if ret:
    if HEADLESS:
        if len(ROI) < 3:
            ROI = default_full_frame_roi(first_frame)
    else:
        while True:
            temp_frame = first_frame.copy()
            draw_roi_overlay(temp_frame)
            cv2.putText(
                temp_frame,
                "Draw ROI with left mouse clicks, right click to clear",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                temp_frame,
                "Press SPACE to start detection",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )
            cv2.imshow("frame", temp_frame)
            key = cv2.waitKey(1)
            if key == 32:
                break
            if key == 27:
                cap.release()
                cv2.destroyAllWindows()
                raise SystemExit

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
fps = cap.get(cv2.CAP_PROP_FPS)
if not fps or fps <= 0:
    fps = 25.0
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
video_writer = cv2.VideoWriter(
    str(OUTPUT_VIDEO_PATH),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (frame_width, frame_height),
)

cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

last_frame_with_detections = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    now = time.time()
    frame_count += 1
    current_cars = {}

    if frame_count % (skip_frames + 1) == 1:
        results = model.track(frame, persist=True)
        active_person_ids = set()
        current_person_count = 0
        current_car_count = 0
        current_max_person_stay = 0.0

        if results[0].boxes.id is not None:
            boxes = results[0].boxes

            for box, track_id in zip(boxes, boxes.id):
                cls = int(box.cls[0])
                tid = int(track_id)

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                bbox = (x1, y1, x2, y2)

                if cls == 0 and box_intersects_roi(bbox):
                    active_person_ids.add(tid)
                    current_person_count += 1
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                    if tid not in person_time:
                        person_time[tid] = now

                    stay = now - person_time[tid]
                    current_max_person_stay = max(current_max_person_stay, stay)

                    if stay < 3:
                        level = "LOW"
                        color = (0, 255, 255)
                    elif stay < 6:
                        level = "MEDIUM"
                        color = (0, 165, 255)
                    else:
                        level = "HIGH"
                        color = (0, 0, 255)

                    draw_box_label(frame, f"PERSON {level}", color, x1, y1)

                elif cls in VEHICLE_CLASSES and box_intersects_roi(bbox):
                    current_cars[tid] = (cx, cy)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

        person_time = {tid: start_time for tid, start_time in person_time.items() if tid in active_person_ids}

        if len(current_cars) > 0:
            car_present = True
            car_last_seen = now
            car_positions = current_cars
            car_left_reported = False
        else:
            if car_present and not car_left_reported and now - car_last_seen > 2:
                car_left_reported = True
                car_present = False
                car_left_alert_until = now + 2

        if results[0].boxes.id is not None:
            boxes = results[0].boxes
            persons = []
            cars = []
            near_car_alert = False

            for box, track_id in zip(boxes, boxes.id):
                cls = int(box.cls[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                bbox = (x1, y1, x2, y2)

                if cls == 0 and box_intersects_roi(bbox):
                    persons.append((cx, cy))
                elif cls in VEHICLE_CLASSES and box_intersects_roi(bbox):
                    cars.append((cx, cy))

            for px, py in persons:
                for cx, cy in cars:
                    dist = math.hypot(px - cx, py - cy)
                    if dist < ALERT_DISTANCE_PX:
                        near_car_alert = True
                        cv2.line(frame, (px, py), (cx, cy), (0, 0, 255), 2)
                        mid_x = (px + cx) // 2
                        mid_y = (py + cy) // 2
                        dist_m = dist / PIXELS_PER_METER
                        cv2.putText(frame, f"{dist_m:.1f}m", (mid_x, mid_y),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            if near_car_alert:
                if near_car_since is None:
                    near_car_since = now
            else:
                near_car_since = None
            current_car_count = len(cars)
        else:
            near_car_since = None

        latest_person_count = current_person_count
        latest_car_count = current_car_count
        latest_max_person_stay = current_max_person_stay
        last_frame_with_detections = frame.copy()
    else:
        if last_frame_with_detections is not None:
            frame = last_frame_with_detections

    latest_near_duration = now - near_car_since if near_car_since is not None else 0.0
    alert_messages = []
    if car_left_alert_until > now:
        alert_messages.append(("!!! CAR LEFT !!!", (0, 0, 255)))
    if near_car_since is not None:
        if latest_near_duration >= 5:
            alert_messages.append(("NEAR CAR HIGH", (0, 0, 255)))
        else:
            alert_messages.append(("NEAR CAR", (0, 255, 255)))
    draw_alert_messages(frame, alert_messages)

    vlm_events = []
    if latest_max_person_stay >= 6:
        vlm_events.append("person_loitering_high")
    if latest_near_duration >= 5:
        vlm_events.append("near_vehicle_high_risk")
    if car_left_alert_until > now:
        vlm_events.append("vehicle_departure")

    if ENABLE_VLM:
        vlm_monitor.submit(
            frame=frame,
            events=vlm_events,
            metadata={
                "active_person_count": latest_person_count,
                "active_vehicle_count": latest_car_count,
                "max_person_stay_seconds": round(latest_max_person_stay, 2),
                "near_vehicle_duration_seconds": round(latest_near_duration, 2),
                "roi_points": ROI.copy(),
            },
        )
        draw_multiline_panel(frame, "VLM Summary", vlm_monitor.latest_overlay_lines())
    draw_roi_overlay(frame)

    if not HEADLESS:
        cv2.imshow("frame", frame)
    video_writer.write(frame)

    if not HEADLESS:
        key = cv2.waitKey(1)
        if key == 27:
            break

cap.release()
video_writer.release()
vlm_monitor.shutdown(wait=False)
if not HEADLESS:
    cv2.destroyAllWindows()
