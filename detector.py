import os
import time
from collections import deque, Counter
from threading import Thread, Lock

import cv2
import numpy as np
from ultralytics import YOLO


MODEL_DIR = os.path.join(os.path.dirname(__file__), "model_ncnn")
CONFIDENCE = 0.25
IMAGE_SIZE = 640

GREEN, YELLOW, RED = 0, 1, 2
LEVEL_NAMES = ["GREEN", "YELLOW", "RED"]
LEVEL_COLORS = [(0, 170, 0), (0, 200, 255), (0, 0, 220)]


try:
    model = YOLO(MODEL_DIR, task="detect")
    print("People-detection model loaded")
except Exception as error:
    model = None
    print(f"Could not load model from {MODEL_DIR}: {error}")

model_lock = Lock()


def level_from(value, green_limit, yellow_limit):
    if value <= green_limit:
        return GREEN
    if value <= yellow_limit:
        return YELLOW
    return RED


def detect_camera(output, camera_number):
    recent_levels = deque(maxlen=6)
    last_time = time.time()
    fps = 0.0
    last_frame_id = 0

    while True:
        with output.condition:
            while getattr(output, "frame_id", 0) <= last_frame_id:
                output.condition.wait(timeout=2)
            last_frame_id = output.frame_id
            jpeg = output.raw_frame

        if jpeg is None:
            continue

        image = cv2.imdecode(
            np.frombuffer(jpeg, dtype=np.uint8),
            cv2.IMREAD_COLOR
        )

        if image is None:
            continue

        height, width = image.shape[:2]

        if model is not None:
            with model_lock:
                result = model.predict(
                    image,
                    classes=[0],       # class 0 is person
                    conf=CONFIDENCE,
                    imgsz=IMAGE_SIZE,
                    verbose=False
                )[0]

            boxes = (
                result.boxes.xyxy.cpu().numpy().astype(int)
                if len(result.boxes)
                else np.empty((0, 4), dtype=int)
            )

            count = len(boxes)
            mask = np.zeros((height, width), dtype=np.uint8)

            for x1, y1, x2, y2 in boxes:
                mask[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)] = 1

            coverage = mask.sum() / (width * height)
            level = max(
                level_from(count, 2, 5),
                level_from(coverage, 0.10, 0.25)
            )

            recent_levels.append(level)
            shown_level = Counter(recent_levels).most_common(1)[0][0]
            annotated = result.plot(labels=True, conf=True)
            
        else:
            count = 0
            coverage = 0.0
            shown_level = GREEN
            annotated = image.copy()

        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - last_time, 1e-6)
        last_time = now

        if model is None:
            text = f"CAM{camera_number}: Detection unavailable"
            color = (80, 80, 80)
        else:
            text = (
                f"CAM{camera_number} People: {count} "
                f"Cov: {coverage * 100:.0f}% "
                f"{LEVEL_NAMES[shown_level]} {fps:.1f} FPS"
            )
            color = LEVEL_COLORS[shown_level]

        cv2.rectangle(annotated, (0, 0), (width, 48), color, -1)
        cv2.putText(
            annotated,
            text,
            (10, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )

        ok, encoded = cv2.imencode(".jpg", annotated)

        if ok:
            with output.condition:
                output.frame = encoded.tobytes()
                output.condition.notify_all()


def start_detectors(output0, output1):
    for camera_number, output in enumerate((output0, output1)):
        Thread(
            target=detect_camera,
            args=(output, camera_number),
            daemon=True
        ).start()
            