from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from vlm_monitoring import QwenVLMAnalyzer


# ================== 配置 ==================
SOURCE = "/workspace/vlm/test2.mp4"
ROI_JSON = "/workspace/vlm/roi.json"
OUTPUT_DIR = "runs/vlm_security"
LOG_FILE = "vlm_alert_log.txt"

YOLO_MODEL = "yolov8n.pt"
MODEL_NAME = "Qwen/Qwen2.5-VL-3B-Instruct"

CONF_THRES = 0.4
IOU_THRES = 0.5
STAY_SECONDS = 2

# ✅ 强化版 Prompt（关键优化）
PROMPT = """
你是一个严格的车辆防盗监控系统。

已知：
1. 绿色框中的人是重点观察对象
2. 该人员已在车辆附近停留超过2秒
3. 请重点观察以下行为：
   - 是否贴近车门/车窗
   - 是否弯腰或低头操作
   - 手是否靠近门把手或车窗
   - 是否有尝试打开或破坏车辆的迹象

判断规则：
- 只要出现“接触车辆的可疑行为”，就判定为异常
- 不要因为不确定而选择“否”，优先识别风险

输出格式（必须严格）：
是否异常：是/否
简要原因：一句话说明具体动作
"""


# ================== 工具函数 ==================
def load_roi():
    with open(ROI_JSON, "r") as f:
        data = json.load(f)
    return data["roi"]

def iou(box1, box2):
    x1, y1, x2, y2 = box1
    x1g, y1g, x2g, y2g = box2
    xi1 = max(x1, x1g)
    yi1 = max(y1, y1g)
    xi2 = min(x2, x2g)
    yi2 = min(y2, y2g)
    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    area1 = (x2 - x1) * (y2 - y1)
    area2 = (x2g - x1g) * (y2g - y1g)
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0

def write_log(content):
    t = time.strftime("%Y-%m-%d %H:%M:%S")
    log = f"[{t}] {content}\n"
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(log)


# ================== 主程序 ==================
def main():
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    roi_x, roi_y, roi_w, roi_h = load_roi()

    yolo = YOLO(YOLO_MODEL)
    analyzer = QwenVLMAnalyzer(
        model_name=MODEL_NAME,
        device_map="auto",
        torch_dtype="auto",
        max_new_tokens=128,
        verbose=False,
    )

    cap = cv2.VideoCapture(str(SOURCE))
    trackers = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        now = time.time()

        roi_frame = frame[roi_y:roi_y+roi_h, roi_x:roi_x+roi_w].copy()

        # ======================
        # YOLO 检测
        # ======================
        results = yolo(roi_frame, conf=CONF_THRES)[0]
        current_boxes = []

        for box in results.boxes:
            if yolo.names[int(box.cls[0])] == "person":
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                current_boxes.append([
                    x1 + roi_x,
                    y1 + roi_y,
                    x2 + roi_x,
                    y2 + roi_y
                ])

        # ======================
        # 跟踪
        # ======================
        for box in current_boxes:
            matched = False
            for t in trackers:
                if iou(box, t["box"]) > IOU_THRES:
                    t["last_seen"] = now
                    matched = True
                    break
            if not matched:
                trackers.append({
                    "box": box,
                    "start_time": now,
                    "last_seen": now,
                    "alerted": False
                })

        # ======================
        # 报警逻辑
        # ======================
        for t in trackers:
            duration = now - t["start_time"]

            if not t["alerted"] and duration > STAY_SECONDS:
                print(f"\n🚨 人员已停留 {duration:.1f}秒")

                display_img = roi_frame.copy()

                # ======================
                # ✅ 画检测框（关键）
                # ======================
                for box in current_boxes:
                    x1, y1, x2, y2 = box

                    x1_r = x1 - roi_x
                    y1_r = y1 - roi_y
                    x2_r = x2 - roi_x
                    y2_r = y2 - roi_y

                    cv2.rectangle(display_img, (x1_r, y1_r),
                                  (x2_r, y2_r), (0, 255, 0), 2)

                    cv2.putText(display_img, "Person",
                                (x1_r, y1_r - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                (0, 255, 0), 2)

                # ======================
                # 提示信息（引导VLM）
                # ======================
                cv2.putText(display_img, f"Stay {duration:.1f}s",
                            (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1,
                            (0, 0, 255), 2)

                cv2.putText(display_img, "Focus: person near vehicle",
                            (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (0, 0, 255), 2)

                frame_path = output_dir / f"alert_{int(now)}.jpg"
                cv2.imwrite(str(frame_path), display_img)

                # ======================
                # VLM 分析
                # ======================
                try:
                    resp = analyzer.analyze(frame_path, PROMPT)
                except Exception:
                    resp = "是否异常：是\n简要原因：模型异常，默认报警"

                print("[VLM 回答]:", resp)

                write_log(resp)

                # ======================
                # ✅ 修复判断 bug（关键）
                # ======================
                first_line = resp.split("\n")[0]
                is_abnormal = "是否异常：是" in first_line

                if is_abnormal:
                    print("✅ 【最终结果】车辆区域出现可疑人员！盗窃风险！")
                    write_log("结果：触发防盗警报")

                t["alerted"] = True

        trackers = [t for t in trackers if now - t["last_seen"] < 1]

    cap.release()
    print(f"\n📄 所有分析结果已保存到：{LOG_FILE}")


if __name__ == "__main__":
    main()