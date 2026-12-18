import os
import time
from collections import deque
from threading import Thread, Lock

import cv2
import numpy as np
from ultralytics import YOLO
import serial

MODEL_DIR = os.path.join(os.path.dirname(__file__), "humanimal_ncnn_model")
CONFIDENCE = 0.25
IMAGE_SIZE = 320

# ---------------- LED SETTINGS ----------------
EXTRA_PERSON = 0.10           # +10% fill per extra person

# Box fill thresholds (share of the frame covered by the closest person's box)
BAND_20, BAND_50, BAND_75 = 0.10, 0.30, 0.45

# GETTING CLOSER shows only while fill climbs from 25% up to 50%
CLOSER_FROM, CLOSER_TO = 0.15, 0.20
# GETTING FARTHER shows only while fill falls from over 80% down to 60%
FARTHER_FROM, FARTHER_TO = 0.40, 0.30

LOST_GRACE, IDLE_AFTER = 1.0, 10.0
SEND_INTERVAL = 0.25          # how often the state letter is sent to the Teensy
FRESH_SECONDS = 5.0           # ignore a camera whose detector stopped updating
# ----------------------------------------------

# A just lost everyone   B idle   C person detected   D getting closer
# E 20%+   F 50%+   G 75%+   H getting farther
STATE_BGR = {"A": (0, 234, 255), "B": (255, 255, 255), "C": (0, 234, 255), "D": (23, 187, 76),
             "E": (208, 224, 64), "F": (255, 0, 0), "G": (255, 15, 127), "H": (0, 0, 255)}

try:
    model = YOLO(MODEL_DIR, task="detect")
    print("People-detection model loaded")
except Exception as error:
    model = None
    print(f"Could not load model from {MODEL_DIR}: {error}")

model_lock = Lock()

led_lock = Lock()
camera_led = {}               # camera number -> (time, fill, person_seen)
last_seen_any = None
closer_armed = False          # armed = fill came from the right side of the zone
farther_armed = False
current_letter = "B"

camera_info = {}
camera_info_lock = Lock()

def get_camera_info():
    with camera_info_lock:
        return camera_info.copy()


def update_led_state(camera_number, boxes, width, height, history):
    """Smooth this camera's fill and store it. Returns the fill."""
    global last_seen_any

    now = time.monotonic()
    metric = 0.0
    seen = False

    while history and now - history[0][0] > 1.5:
        history.popleft()

    if len(boxes):
        largest = 0.0
        for x1, y1, x2, y2 in boxes:
            bw = max(0, min(int(x2), width) - max(int(x1), 0))
            bh = max(0, min(int(y2), height) - max(int(y1), 0))
            largest = max(largest, bw * bh / (width * height))

        raw = min(1.0, largest + EXTRA_PERSON * (len(boxes) - 1))
        metric = 0.7 * history[-1][1] + 0.3 * raw if history else raw
        history.append((now, metric))
        seen = True
    else:
        history.clear()

    with led_lock:
        camera_led[camera_number] = (now, metric, seen)
        if seen:
            last_seen_any = now

    return metric


def choose_led_state():
    """Runs the state rules on the closest fill across both cameras.
    Returns a letter A-H, or None if no camera is updating."""
    global closer_armed, farther_armed, current_letter

    with led_lock:
        now = time.monotonic()
        fresh = [item for item in camera_led.values()
                 if now - item[0] <= FRESH_SECONDS]

        if not fresh:
            return None       # let the Teensy resume its normal behavior

        visible = [item for item in fresh if item[2]]

        if visible:
            fill = max(item[1] for item in visible)   # closest person across cameras

            # CLOSER: arm at/below 25%, active while climbing between 25% and 50%
            if fill <= CLOSER_FROM:
                closer_armed = True
            elif fill >= CLOSER_TO:
                closer_armed = False
            closer_active = closer_armed and CLOSER_FROM < fill < CLOSER_TO

            # FARTHER: arm at/above 80%, active while falling between 80% and 60%
            if fill >= FARTHER_FROM:
                farther_armed = True
            elif fill <= FARTHER_TO:
                farther_armed = False
            farther_active = farther_armed and FARTHER_TO < fill < FARTHER_FROM

            if farther_active:      current_letter = "H"
            elif closer_active:     current_letter = "D"
            elif fill >= BAND_75:   current_letter = "G"
            elif fill >= BAND_50:   current_letter = "F"
            elif fill >= BAND_20:   current_letter = "E"
            else:                   current_letter = "C"
            return current_letter

        # nobody visible
        closer_armed = farther_armed = False
        if last_seen_any is None or now - last_seen_any > IDLE_AFTER + LOST_GRACE:
            current_letter = "B"
        elif now - last_seen_any > LOST_GRACE:
            current_letter = "A"
        # otherwise inside the grace period: keep the previous letter
        return current_letter


def get_current_letter():
    with led_lock:
        return current_letter


def teensy_sender():
    port = None
    reported_error = False
    last_sent = None

    while True:
        try:
            letter = choose_led_state()
            if letter is not None:
                if port is None:
                    port = serial.Serial("/dev/ttyACM0", 115200, write_timeout=1)
                    print("Teensy connected", flush=True)
                    reported_error = False
                port.write(letter.encode("ascii"))
                if letter != last_sent:
                    print(f"Sending to Teensy: {letter}", flush=True)
                    last_sent = letter
            else:
                last_sent = None
        except (serial.SerialException, OSError) as error:
            if not reported_error:
                print(f"Teensy unavailable: {error}", flush=True)
                reported_error = True
            if port is not None:
                port.close()
                port = None
            time.sleep(2)
            continue

        time.sleep(SEND_INTERVAL)


def detect_camera(output, camera_number):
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
            fill = update_led_state(camera_number, boxes, width, height, led_history)
            annotated = result.plot(labels=True, conf=True)
            letter = get_current_letter()
            color = STATE_BGR[letter]
        else:
            count = 0
            fill = 0.0
            letter = "-"
            annotated = image.copy()
            color = (80, 80, 80)

        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - last_time, 1e-6)
        last_time = now

        if model is None:
            text = f"CAM{camera_number}: Detection unavailable"
            text_color = (255, 255, 255)
        else:
            text = (
                f"CAM{camera_number} People: {count} "
                f"Fill: {fill * 100:.0f}% State {letter} {fps:.1f} FPS"
            )
            text_color = (0, 0, 0)

        with camera_info_lock:
            camera_info[camera_number] = {
                "text": text,
                "color": f"#{color[2]:02X}{color[1]:02X}{color[0]:02X}",
                "text_color": f"#{text_color[2]:02X}{text_color[1]:02X}{text_color[0]:02X}"
            }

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
