import os
import time
from collections import deque, Counter
from threading import Thread, Lock

import cv2
import numpy as np
from ultralytics import YOLO
import serial

MODEL_DIR = os.path.join(os.path.dirname(__file__), "humanimal_ncnn_model")
CONFIDENCE = 0.25
IMAGE_SIZE = 320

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

led_lock = Lock()
camera_led = {}               # camera number -> (time, metric, letter)
last_seen_any = None
last_person_state = "C"
FRESH_SECONDS = 5.0           # ignore a camera whose detector stopped updating


def update_led_state(camera_number, boxes, width, height, history):
    global last_seen_any

    now = time.monotonic()
    metric = 0.0
    letter = None

    if len(boxes):
        largest = 0.0
        for x1, y1, x2, y2 in boxes:
            bw = max(0, min(int(x2), width) - max(int(x1), 0))
            bh = max(0, min(int(y2), height) - max(int(y1), 0))
            largest = max(largest, bw * bh / (width * height))

        raw = min(1.0, largest + 0.10 * (len(boxes) - 1))
        while history and now - history[0][0] > 1.5:
            history.popleft()

        metric = 0.7 * history[-1][1] + 0.3 * raw if history else raw
        delta = metric - history[0][1] if history else 0.0
        was_retreating = bool(history and history[-1][2] == "H")

        if delta < -0.03 or (was_retreating and delta <= -0.005):
            letter = "H"
        elif metric >= 0.75:
            letter = "G"
        elif metric >= 0.50:
            letter = "F"
        elif metric >= 0.20:
            letter = "E"
        elif delta > 0.03:
            letter = "D"
        else:
            letter = "C"

        history.append((now, metric, letter))
    else:
        history.clear()

    with led_lock:
        camera_led[camera_number] = (now, metric, letter)
        if letter is not None:
            last_seen_any = now


def choose_led_state():
    global last_person_state

    with led_lock:
        now = time.monotonic()
        fresh = [item for item in camera_led.values()
                 if now - item[0] <= FRESH_SECONDS]

        if not fresh:
            return None       # let the Teensy resume its normal behavior

        visible = [item for item in fresh if item[2] is not None]
        if visible:
            last_person_state = max(visible, key=lambda item: item[1])[2]
            return last_person_state

        if last_seen_any is None:
            return "B"
        elapsed = now - last_seen_any
        
        if elapsed <= 1.0:
            return last_person_state
        
        return last_person_state


def teensy_sender():
    port = None
    reported_error = False

    while True:
        try:
            letter = choose_led_state()
            if letter is not None:
                if port is None:
                    port = serial.Serial("/dev/ttyACM0", 115200, write_timeout=1)
                    print("Teensy connected", flush=True)
                    reported_error = False
                port.write(letter.encode("ascii"))
                print(f"Sending to Teensy: {letter}", flush=True)
        except (serial.SerialException, OSError) as error:
            if not reported_error:
                print(f"Teensy unavailable: {error}", flush=True)
                reported_error = True
            if port is not None:
                port.close()
                port = None
            time.sleep(2)
            continue

        time.sleep(0.5)


def level_from(value, green_limit, yellow_limit):
    if value <= green_limit:
        return GREEN
    if value <= yellow_limit:
        return YELLOW
    return RED


def detect_camera(output, camera_number):
    recent_levels = deque(maxlen=6)
    led_history = deque()
    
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
            update_led_state(camera_number, boxes, width, height, led_history)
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

        ok, encoded = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 65])

        if ok:
            with output.condition:
                output.frame = encoded.tobytes()
                output.condition.notify_all()


def start_detectors(output0, output1):
    Thread(target=teensy_sender, daemon=True).start()
    
    for camera_number, output in enumerate((output0, output1)):
        Thread(
            target=detect_camera,
            args=(output, camera_number),
            daemon=True
        ).start()
            