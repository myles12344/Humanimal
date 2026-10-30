from flask import Flask, Response, render_template_string, redirect, request, jsonify
from picamera2 import Picamera2
from libcamera import controls

import cv2
import numpy as np
import time
import json
import threading
import logging
import os
import glob
import socket
import subprocess
from collections import deque

from hailo_platform import (
    HEF,
    VDevice,
    HailoStreamInterface,
    ConfigureParams,
    InputVStreamParams,
    OutputVStreamParams,
    FormatType,
    InferVStreams,
)

# ============================================================
# CONFIG
# ============================================================

CAMERA_NUM = 0          # (multiplexer port)
CAPTURE_SIZE = (1920, 1080)
CAMERA_FPS = 10

PREVIEW_FPS = 10
FLASK_STREAM_FPS = 810
JPEG_QUALITY = 60

# Browser preview only.
FLASK_PREVIEW_WIDTH = 1280

OUTPUT_JSON = "coverage.json"

HEF_PATH = "yolov8m.hef"

# Lowered for sensitivity while testing.
# Raise to 0.35 later if false positives become annoying.
CONFIDENCE_THRESHOLD = 0.25
PERSON_CLASS_ID = 0

# Live browser tuning panel.
# Visit http://PI_IP:5000/ for preview + sliders.
# Visit http://PI_IP:5000/stream for the raw fullscreen MJPEG stream.
DEBUG_TUNING_PANEL = True

# Multiplies calculated coverage values before preview, console, and coverage.json.
# 1.0 = original behavior, 2.0 = double coverage response.
COVERAGE_MULTIPLIER = 2.0

# Slider safety limits.
CONFIDENCE_MIN = 0.05
CONFIDENCE_MAX = 0.90
COVERAGE_MULTIPLIER_MIN = 0.25
COVERAGE_MULTIPLIER_MAX = 8.0

# Live effect tuning is sent directly to wled.py over localhost UDP.
# No extra settings file is used.
WLED_CONTROL_HOST = "127.0.0.1"
WLED_CONTROL_PORT = 9876

# Defaults match the existing wled.py animation as closely as possible.
WHEEL_FOLLOW_SPEED = 0.133
COLOR_WHEEL_START = 0.0
COLOR_WHEEL_TRAVEL = 1.0
BREATHING_SPEED = 1.0
SHIMMER_STRENGTH = 0.7
MINIMUM_BRIGHTNESS = 0.2
MAXIMUM_BRIGHTNESS = 1.0
NEIGHBOR_ECHO = 0.90
OPPOSITE_ECHO = 0.80

# Adds extra animation speed as coverage rises.
# 0.0 preserves the original animation behavior exactly.
# 1.0 means up to 2x animation speed at full coverage.
ANIMATION_SPEED_PER_COVERAGE = 0.0

# UI safety ranges.
WHEEL_FOLLOW_SPEED_MIN = 0.02
WHEEL_FOLLOW_SPEED_MAX = 0.40
COLOR_WHEEL_START_MIN = 0.0
COLOR_WHEEL_START_MAX = 1.0
COLOR_WHEEL_TRAVEL_MIN = 0.0
COLOR_WHEEL_TRAVEL_MAX = 2.0
BREATHING_SPEED_MIN = 0.25
BREATHING_SPEED_MAX = 3.0
SHIMMER_STRENGTH_MIN = 0.0
SHIMMER_STRENGTH_MAX = 1.0
MINIMUM_BRIGHTNESS_MIN = 0.0
MINIMUM_BRIGHTNESS_MAX = 1.0
MAXIMUM_BRIGHTNESS_MIN = 0.05
MAXIMUM_BRIGHTNESS_MAX = 1.0
NEIGHBOR_ECHO_MIN = 0.0
NEIGHBOR_ECHO_MAX = 1.0
OPPOSITE_ECHO_MIN = 0.0
OPPOSITE_ECHO_MAX = 1.0
ANIMATION_SPEED_PER_COVERAGE_MIN = 0.0
ANIMATION_SPEED_PER_COVERAGE_MAX = 10.0

# Persistent tuning preset. Live effect changes still use localhost UDP; this
# file is only used by Save / Revert and to restore the last saved preset at boot.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SAVED_SETTINGS_PATH = os.path.join(SCRIPT_DIR, "plasticola_saved_tuning.json")

# Camera vision tuning is intentionally separate from LED tuning.
# With no saved camera preset, Plasticola uses the original automatic camera behavior.
CAMERA_TUNING_PATH = os.path.join(SCRIPT_DIR, "plasticola_camera_tuning.json")
CAMERA_TUNING_DEFAULTS = {
    "manual": False,
    "exposure_us": 10000,
    "analogue_gain": 1.0,
    "exposure_value": 0.0,
    "contrast": 1.0,
}
CAMERA_EXPOSURE_FALLBACK_MIN = 100
CAMERA_EXPOSURE_FALLBACK_MAX = 100000
CAMERA_GAIN_FALLBACK_MIN = 1.0
CAMERA_GAIN_FALLBACK_MAX = 16.0
CAMERA_CONTRAST_MIN = 0.5
CAMERA_CONTRAST_MAX = 2.0
CAMERA_EXPOSURE_VALUE_MIN = -2.0
CAMERA_EXPOSURE_VALUE_MAX = 2.0

# Small privileged helper used only for NetworkManager profile operations.
WIFI_HELPER = "/usr/local/sbin/plasticola-wifi-helper"

# Factory defaults. Camera values come from the attached known-good camera.py.
# Effect values match the original/current Plasticola animation behavior.
FACTORY_DEFAULTS = {
    "confidence_threshold": 0.25,
    "coverage_multiplier": 2.0,
    "wheel_follow_speed": 0.133,
    "color_wheel_start": 0.0,
    "color_wheel_travel": 1.0,
    "breathing_speed": 1.0,
    "shimmer_strength": 0.7,
    "minimum_brightness": 0.2,
    "maximum_brightness": 1.0,
    "neighbor_echo": 0.90,
    "opposite_echo": 0.80,
    "animation_speed_per_coverage": 0.0,
}

# High-accuracy mode:
# Each camera quadrant gets its own Hailo inference pass.
# This uses more of the Hailo-8 and gives each camera view more effective model resolution.
INFERENCE_MODE = "quadrants"
# Options: "quadrants", "full_frame"

# Accuracy:
# Preserve aspect ratio before feeding YOLO/Hailo.
USE_LETTERBOX_FOR_HAILO = True

# Important:
# Keep this color behavior from the working version.
#
# If colors are right, leave normal.
# If colors are blue/wrong, open:
#   http://PI_IP:5000/color/swap_rb
#
# If swap_rb looks wrong, open:
#   http://PI_IP:5000/color/normal
PREVIEW_COLOR_MODE = "normal"
# Options: "normal", "swap_rb", "gray"

# Hailo input should usually be raw Picamera2 RGB888.
# Change to "swap_rb" only if detections are weird and you confirm model input color is wrong.
MODEL_COLOR_MODE = "normal"
# Options: "normal", "swap_rb"

DRAW_GUIDES = True
DRAW_BOXES = True
DRAW_METERS = True

# Hailo YOLOv8 NMS usually gives [y1, x1, y2, x2, score].
NMS_COORD_ORDER = "yxyx"
# Options: "yxyx", "xyxy"

# Stitched frame layout from the new Arducam quad frame:
#
# [ top_left     ][ top_right    ]
# [ bottom_left  ][ bottom_right ]
#
# Corrected physical side mapping:
# old/front label is actually LEFT
# old/back label is actually FRONT
# old/left label is actually RIGHT
# old/right label is actually BACK
QUADRANT_TO_SIDE = {
    "top_left": "left",
    "top_right": "front",
    "bottom_left": "right",
    "bottom_right": "back",
}

SIDES = ["front", "back", "left", "right"]

# Overlay colors are for OpenCV/imencode frame.
COLOR_WHITE = (255, 255, 255)
COLOR_YELLOW = (0, 255, 255)
COLOR_GREEN = (0, 255, 0)
COLOR_GRAY = (60, 60, 60)

# ============================================================
# SHARED STATE
# ============================================================

app = Flask(__name__)
logging.getLogger("werkzeug").setLevel(logging.ERROR)

# UDP sender used only for local camera.py -> wled.py live effect controls.
wled_control_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

stop_event = threading.Event()

camera_lock = threading.Lock()
result_lock = threading.Lock()
jpeg_lock = threading.Lock()
settings_lock = threading.Lock()
camera_tuning_lock = threading.Lock()

# Flask changes these values; capture_loop applies them to Picamera2 so camera
# controls stay on the camera thread instead of being changed from Flask threads.
camera_tuning = dict(CAMERA_TUNING_DEFAULTS)
camera_tuning_version = 0
camera_control_limits = {
    "exposure_min": CAMERA_EXPOSURE_FALLBACK_MIN,
    "exposure_max": CAMERA_EXPOSURE_FALLBACK_MAX,
    "gain_min": CAMERA_GAIN_FALLBACK_MIN,
    "gain_max": CAMERA_GAIN_FALLBACK_MAX,
}

latest_camera_frame = None
latest_camera_frame_id = 0

latest_boxes_camera = []
latest_coverage = {side: 0.0 for side in SIDES}

latest_jpeg = None
latest_jpeg_id = 0

stats = {
    "capture_fps": 0.0,
    "inference_fps": 0.0,
    "preview_fps": 0.0,
    "capture_ms": 0.0,
    "preprocess_ms": 0.0,
    "hailo_ms": 0.0,
    "post_ms": 0.0,
    "draw_ms": 0.0,
    "encode_ms": 0.0,
    "people": 0,
}

capture_times = deque(maxlen=30)
inference_times = deque(maxlen=30)
preview_times = deque(maxlen=30)

# ============================================================
# COLOR HELPERS
# ============================================================

def apply_preview_color_mode(frame):
    global PREVIEW_COLOR_MODE

    with settings_lock:
        mode = PREVIEW_COLOR_MODE

    if mode == "swap_rb":
        return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    if mode == "gray":
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    return frame


def apply_model_color_mode(frame):
    if MODEL_COLOR_MODE == "swap_rb":
        return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    return frame


# ============================================================
# GENERAL HELPERS
# ============================================================

def now():
    return time.perf_counter()


def update_rate(history, timestamp):
    history.append(timestamp)

    if len(history) < 2:
        return 0.0

    elapsed = history[-1] - history[0]

    if elapsed <= 0:
        return 0.0

    return (len(history) - 1) / elapsed


def find_hef_path():
    candidates = [
        HEF_PATH,
        "./yolov8m.hef",
        "/usr/share/hailo-models/yolov8m.hef",
        "/usr/share/hailo-rpi5-examples/resources/yolov8m.hef",
        "/usr/share/hailo-rpi5-examples/yolov8m.hef",
        os.path.expanduser("~/hailo-rpi5-examples/resources/yolov8m.hef"),
        os.path.expanduser("~/hailo-rpi5-examples/yolov8m.hef"),
    ]

    for path in candidates:
        if os.path.exists(path):
            return path

    matches = []
    matches.extend(glob.glob("/usr/share/**/*yolov8m*.hef", recursive=True))
    matches.extend(glob.glob(os.path.expanduser("~/**/*yolov8m*.hef"), recursive=True))

    if matches:
        return matches[0]

    raise FileNotFoundError("Could not find yolov8m.hef. Put it next to this script or set HEF_PATH.")


def quadrant_from_center(cx, cy, width, height):
    mid_x = width / 2
    mid_y = height / 2

    if cx < mid_x and cy < mid_y:
        return "top_left"

    if cx >= mid_x and cy < mid_y:
        return "top_right"

    if cx < mid_x and cy >= mid_y:
        return "bottom_left"

    return "bottom_right"


def side_from_quadrant(quadrant):
    return QUADRANT_TO_SIDE.get(quadrant, "unknown")


def side_label_positions(width, height):
    mid_x = width // 2
    mid_y = height // 2

    by_quadrant = {
        "top_left": (30, 60),
        "top_right": (mid_x + 30, 60),
        "bottom_left": (30, mid_y + 60),
        "bottom_right": (mid_x + 30, mid_y + 60),
    }

    positions = {}

    for quadrant, side in QUADRANT_TO_SIDE.items():
        positions[side] = by_quadrant[quadrant]

    return positions


def atomic_write_json(path, data):
    tmp_path = path + ".tmp"

    with open(tmp_path, "w") as f:
        json.dump(data, f, indent=2)

    os.replace(tmp_path, path)


def clamp(value, low, high):
    return max(low, min(high, value))


def get_camera_control_limits():
    with camera_tuning_lock:
        return dict(camera_control_limits)


def get_camera_tuning():
    with camera_tuning_lock:
        return dict(camera_tuning)


def apply_camera_tuning_dict(data):
    """Update desired camera controls. capture_loop applies them live."""
    global camera_tuning_version

    if not isinstance(data, dict):
        return get_camera_tuning()

    with camera_tuning_lock:
        limits = dict(camera_control_limits)

        if "manual" in data:
            value = data["manual"]
            if isinstance(value, str):
                camera_tuning["manual"] = value.lower() in ("1", "true", "yes", "on")
            else:
                camera_tuning["manual"] = bool(value)

        try:
            if "exposure_us" in data:
                camera_tuning["exposure_us"] = int(clamp(
                    float(data["exposure_us"]),
                    limits["exposure_min"],
                    limits["exposure_max"],
                ))
            if "analogue_gain" in data:
                camera_tuning["analogue_gain"] = float(clamp(
                    float(data["analogue_gain"]),
                    limits["gain_min"],
                    limits["gain_max"],
                ))
            if "exposure_value" in data:
                camera_tuning["exposure_value"] = float(clamp(
                    float(data["exposure_value"]),
                    CAMERA_EXPOSURE_VALUE_MIN,
                    CAMERA_EXPOSURE_VALUE_MAX,
                ))
            if "contrast" in data:
                camera_tuning["contrast"] = float(clamp(
                    float(data["contrast"]),
                    CAMERA_CONTRAST_MIN,
                    CAMERA_CONTRAST_MAX,
                ))
        except (TypeError, ValueError):
            pass

        camera_tuning_version += 1
        return dict(camera_tuning)


def camera_controls_from_tuning(tuning):
    """Translate the compact UI state into Picamera2 controls."""
    if tuning.get("manual"):
        return {
            "AeEnable": False,
            "ExposureTime": int(tuning["exposure_us"]),
            "AnalogueGain": float(tuning["analogue_gain"]),
            "Contrast": float(tuning["contrast"]),
            "AwbEnable": True,
        }

    # Automatic mode intentionally returns to the original camera behavior:
    # AEC/AGC and AWB enabled, neutral exposure compensation and contrast.
    return {
        "AeEnable": True,
        "ExposureValue": float(tuning["exposure_value"]),
        "Contrast": float(tuning["contrast"]),
        "AwbEnable": True,
    }


def save_camera_tuning():
    payload = get_camera_tuning()
    atomic_write_json(CAMERA_TUNING_PATH, payload)
    return payload


def load_camera_tuning():
    try:
        with open(CAMERA_TUNING_PATH, "r") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False

    apply_camera_tuning_dict(data)
    return True


def reset_camera_tuning():
    return apply_camera_tuning_dict(CAMERA_TUNING_DEFAULTS)


def run_wifi_helper(action, payload=None, timeout=20):
    """Run the tightly-scoped root NetworkManager helper."""
    if not os.path.exists(WIFI_HELPER):
        return {"ok": False, "error": "Wi-Fi helper is not installed yet."}

    try:
        result = subprocess.run(
            ["sudo", "-n", WIFI_HELPER, action],
            input="" if payload is None else json.dumps(payload),
            text=True,
            capture_output=True,
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"ok": False, "error": str(e)}

    output = result.stdout.strip()
    try:
        data = json.loads(output) if output else {}
    except json.JSONDecodeError:
        data = {"ok": False, "error": output or result.stderr.strip() or "Wi-Fi helper failed."}

    if result.returncode != 0 and data.get("ok", True):
        data = {"ok": False, "error": result.stderr.strip() or "Wi-Fi helper failed."}

    return data


def delayed_wifi_connect():
    # Give Flask enough time to return its response before wlan0 changes networks.
    time.sleep(1.0)
    result = run_wifi_helper("connect", timeout=90)
    print(f"[WIFI] connect result: {result}", flush=True)


def get_runtime_settings():
    with settings_lock:
        return {
            "confidence_threshold": float(CONFIDENCE_THRESHOLD),
            "coverage_multiplier": float(COVERAGE_MULTIPLIER),
            "debug_tuning_panel": bool(DEBUG_TUNING_PANEL),
            "wheel_follow_speed": float(WHEEL_FOLLOW_SPEED),
            "color_wheel_start": float(COLOR_WHEEL_START),
            "color_wheel_travel": float(COLOR_WHEEL_TRAVEL),
            "breathing_speed": float(BREATHING_SPEED),
            "shimmer_strength": float(SHIMMER_STRENGTH),
            "minimum_brightness": float(MINIMUM_BRIGHTNESS),
            "maximum_brightness": float(MAXIMUM_BRIGHTNESS),
            "neighbor_echo": float(NEIGHBOR_ECHO),
            "opposite_echo": float(OPPOSITE_ECHO),
            "animation_speed_per_coverage": float(ANIMATION_SPEED_PER_COVERAGE),
        }


def apply_settings_dict(data):
    """Apply a settings dictionary to the live camera/effect values."""
    global CONFIDENCE_THRESHOLD, COVERAGE_MULTIPLIER
    global WHEEL_FOLLOW_SPEED, COLOR_WHEEL_START, COLOR_WHEEL_TRAVEL
    global BREATHING_SPEED, SHIMMER_STRENGTH
    global MINIMUM_BRIGHTNESS, MAXIMUM_BRIGHTNESS
    global NEIGHBOR_ECHO, OPPOSITE_ECHO
    global ANIMATION_SPEED_PER_COVERAGE

    if not isinstance(data, dict):
        return

    def value(name, current, low, high):
        if name not in data:
            return current
        try:
            return clamp(float(data[name]), low, high)
        except (TypeError, ValueError):
            return current

    with settings_lock:
        CONFIDENCE_THRESHOLD = value("confidence_threshold", CONFIDENCE_THRESHOLD, CONFIDENCE_MIN, CONFIDENCE_MAX)
        COVERAGE_MULTIPLIER = value("coverage_multiplier", COVERAGE_MULTIPLIER, COVERAGE_MULTIPLIER_MIN, COVERAGE_MULTIPLIER_MAX)
        WHEEL_FOLLOW_SPEED = value("wheel_follow_speed", WHEEL_FOLLOW_SPEED, WHEEL_FOLLOW_SPEED_MIN, WHEEL_FOLLOW_SPEED_MAX)
        COLOR_WHEEL_START = value("color_wheel_start", COLOR_WHEEL_START, COLOR_WHEEL_START_MIN, COLOR_WHEEL_START_MAX)
        COLOR_WHEEL_TRAVEL = value("color_wheel_travel", COLOR_WHEEL_TRAVEL, COLOR_WHEEL_TRAVEL_MIN, COLOR_WHEEL_TRAVEL_MAX)
        BREATHING_SPEED = value("breathing_speed", BREATHING_SPEED, BREATHING_SPEED_MIN, BREATHING_SPEED_MAX)
        SHIMMER_STRENGTH = value("shimmer_strength", SHIMMER_STRENGTH, SHIMMER_STRENGTH_MIN, SHIMMER_STRENGTH_MAX)
        MINIMUM_BRIGHTNESS = value("minimum_brightness", MINIMUM_BRIGHTNESS, MINIMUM_BRIGHTNESS_MIN, MINIMUM_BRIGHTNESS_MAX)
        MAXIMUM_BRIGHTNESS = value("maximum_brightness", MAXIMUM_BRIGHTNESS, MAXIMUM_BRIGHTNESS_MIN, MAXIMUM_BRIGHTNESS_MAX)
        NEIGHBOR_ECHO = value("neighbor_echo", NEIGHBOR_ECHO, NEIGHBOR_ECHO_MIN, NEIGHBOR_ECHO_MAX)
        OPPOSITE_ECHO = value("opposite_echo", OPPOSITE_ECHO, OPPOSITE_ECHO_MIN, OPPOSITE_ECHO_MAX)
        ANIMATION_SPEED_PER_COVERAGE = value(
            "animation_speed_per_coverage",
            ANIMATION_SPEED_PER_COVERAGE,
            ANIMATION_SPEED_PER_COVERAGE_MIN,
            ANIMATION_SPEED_PER_COVERAGE_MAX,
        )

        # Keep the minimum from exceeding the cap.
        if MINIMUM_BRIGHTNESS > MAXIMUM_BRIGHTNESS:
            MINIMUM_BRIGHTNESS = MAXIMUM_BRIGHTNESS


def saved_settings_payload():
    settings = get_runtime_settings()
    return {key: settings[key] for key in FACTORY_DEFAULTS}


def save_runtime_settings():
    payload = saved_settings_payload()
    atomic_write_json(SAVED_SETTINGS_PATH, payload)
    return payload


def load_saved_settings():
    try:
        with open(SAVED_SETTINGS_PATH, "r") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False

    apply_settings_dict(data)
    return True


def initialize_saved_settings():
    """Load the saved preset, or create it from the known-good defaults once."""
    if load_saved_settings():
        return "loaded"

    apply_settings_dict(FACTORY_DEFAULTS)
    try:
        save_runtime_settings()
        return "created defaults"
    except OSError as e:
        print(f"[TUNE] Could not create saved preset: {e}", flush=True)
        return "defaults in memory"


def send_wled_controls(settings=None):
    """Send the current effect values directly to the running wled.py process."""
    if settings is None:
        settings = get_runtime_settings()

    payload = {
        "wheel_follow_speed": settings["wheel_follow_speed"],
        "color_wheel_start": settings["color_wheel_start"],
        "color_wheel_travel": settings["color_wheel_travel"],
        "breathing_speed": settings["breathing_speed"],
        "shimmer_strength": settings["shimmer_strength"],
        "minimum_brightness": settings["minimum_brightness"],
        "maximum_brightness": settings["maximum_brightness"],
        "neighbor_echo": settings["neighbor_echo"],
        "opposite_echo": settings["opposite_echo"],
        "animation_speed_per_coverage": settings["animation_speed_per_coverage"],
    }

    try:
        wled_control_sock.sendto(
            json.dumps(payload).encode("utf-8"),
            (WLED_CONTROL_HOST, WLED_CONTROL_PORT),
        )
    except OSError as e:
        print(f"[TUNE] WLED control send error: {e}", flush=True)


def apply_coverage_multiplier(coverage):
    settings = get_runtime_settings()
    multiplier = settings["coverage_multiplier"]

    scaled = {}

    for side, value in coverage.items():
        scaled[side] = round(clamp(float(value) * multiplier, 0.0, 1.0), 4)

    return scaled


# ============================================================
# QUADRANTS / LETTERBOX / PREVIEW RESIZE
# ============================================================

def rotate_each_quadrant_180(frame):
    """
    Rotate each physical camera view 180 degrees while keeping the stitched
    quadrant layout in the same positions.

    This affects the browser preview, Hailo inference input, detection boxes,
    coverage math, and JSON output because it happens immediately after capture.
    """
    h, w = frame.shape[:2]
    mid_x = w // 2
    mid_y = h // 2

    rotated = frame.copy()

    rotated[0:mid_y, 0:mid_x] = cv2.rotate(
        frame[0:mid_y, 0:mid_x],
        cv2.ROTATE_180,
    )

    rotated[0:mid_y, mid_x:w] = cv2.rotate(
        frame[0:mid_y, mid_x:w],
        cv2.ROTATE_180,
    )

    rotated[mid_y:h, 0:mid_x] = cv2.rotate(
        frame[mid_y:h, 0:mid_x],
        cv2.ROTATE_180,
    )

    rotated[mid_y:h, mid_x:w] = cv2.rotate(
        frame[mid_y:h, mid_x:w],
        cv2.ROTATE_180,
    )

    return rotated


def get_quadrant_crops(frame):
    """
    Returns crops from the stitched Arducam frame.

    Full frame:
        [ top_left     ][ top_right    ]
        [ bottom_left  ][ bottom_right ]

    Each crop includes:
        quadrant name
        crop frame
        x offset in full frame
        y offset in full frame
    """
    h, w = frame.shape[:2]
    mid_x = w // 2
    mid_y = h // 2

    return [
        ("top_left", frame[0:mid_y, 0:mid_x], 0, 0),
        ("top_right", frame[0:mid_y, mid_x:w], mid_x, 0),
        ("bottom_left", frame[mid_y:h, 0:mid_x], 0, mid_y),
        ("bottom_right", frame[mid_y:h, mid_x:w], mid_x, mid_y),
    ]


def resize_preview_for_flask(frame):
    """
    Resize only the browser preview to reduce Flask/JPEG lag.
    This does not affect camera capture, Hailo inference, detection boxes, or coverage math.
    """
    if FLASK_PREVIEW_WIDTH is None:
        return frame

    h, w, _ = frame.shape

    if w <= FLASK_PREVIEW_WIDTH:
        return frame

    scale = FLASK_PREVIEW_WIDTH / w
    new_w = FLASK_PREVIEW_WIDTH
    new_h = int(h * scale)

    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


def letterbox_frame(frame, target_width, target_height, color=(114, 114, 114)):
    """
    Resize while preserving aspect ratio, then pad to target size.
    This avoids squashing the camera view into 640x640.
    """
    src_h, src_w = frame.shape[:2]

    scale = min(target_width / src_w, target_height / src_h)

    new_w = int(round(src_w * scale))
    new_h = int(round(src_h * scale))

    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    canvas = np.full(
        (target_height, target_width, 3),
        color,
        dtype=frame.dtype,
    )

    pad_x = (target_width - new_w) // 2
    pad_y = (target_height - new_h) // 2

    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized

    return canvas, scale, pad_x, pad_y


def unletterbox_box(box, original_width, original_height, scale, pad_x, pad_y):
    """
    Convert a box from Hailo/model input space back into source-frame space.
    Source-frame can be the full frame or a quadrant crop.
    """
    x1, y1, x2, y2, score = box

    x1 = (x1 - pad_x) / scale
    x2 = (x2 - pad_x) / scale
    y1 = (y1 - pad_y) / scale
    y2 = (y2 - pad_y) / scale

    x1 = max(0.0, min(float(original_width - 1), x1))
    x2 = max(0.0, min(float(original_width - 1), x2))
    y1 = max(0.0, min(float(original_height - 1), y1))
    y2 = max(0.0, min(float(original_height - 1), y2))

    if x2 <= x1 or y2 <= y1:
        return None

    return (x1, y1, x2, y2, score)


# ============================================================
# COVERAGE / BOX MATH
# ============================================================

def calculate_coverage_from_camera_boxes(boxes_camera, frame_width, frame_height):
    """
    Coverage is calculated in original full camera-frame space.

    For each person:
        - find box center
        - assign to quadrant
        - convert quadrant to front/back/left/right
        - add normalized box area
        - clamp each side to 1.0
    """

    coverage = {side: 0.0 for side in SIDES}
    assignments = []

    quadrant_width = frame_width / 2
    quadrant_height = frame_height / 2
    quadrant_area = quadrant_width * quadrant_height

    for x1, y1, x2, y2, score in boxes_camera:
        box_w = max(0.0, x2 - x1)
        box_h = max(0.0, y2 - y1)

        if box_w <= 0 or box_h <= 0:
            assignments.append("unknown")
            continue

        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        quadrant = quadrant_from_center(cx, cy, frame_width, frame_height)
        side = side_from_quadrant(quadrant)

        if side not in coverage:
            assignments.append("unknown")
            continue

        value = (box_w * box_h) / quadrant_area
        coverage[side] += value
        assignments.append(side)

    for side in coverage:
        coverage[side] = round(min(1.0, max(0.0, coverage[side])), 4)

    return coverage, assignments


def camera_box_to_preview_box(box, preview_width, preview_height, source_width, source_height):
    x1, y1, x2, y2, score = box

    scale_x = preview_width / source_width
    scale_y = preview_height / source_height

    px1 = int(x1 * scale_x)
    py1 = int(y1 * scale_y)
    px2 = int(x2 * scale_x)
    py2 = int(y2 * scale_y)

    px1 = max(0, min(preview_width - 1, px1))
    py1 = max(0, min(preview_height - 1, py1))
    px2 = max(0, min(preview_width - 1, px2))
    py2 = max(0, min(preview_height - 1, py2))

    return px1, py1, px2, py2


# ============================================================
# DRAWING
# ============================================================

def draw_guides(frame, coverage):
    h, w, _ = frame.shape
    mid_x = w // 2
    mid_y = h // 2

    cv2.line(frame, (mid_x, 0), (mid_x, h), COLOR_WHITE, 2)
    cv2.line(frame, (0, mid_y), (w, mid_y), COLOR_WHITE, 2)

    positions = side_label_positions(w, h)

    for side, (x, y) in positions.items():
        value = coverage.get(side, 0.0)

        cv2.putText(
            frame,
            f"{side}: {value:.3f}",
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            COLOR_YELLOW,
            3,
        )

    return frame


def draw_boxes(frame, boxes_camera, assignments, source_width, source_height):
    h, w, _ = frame.shape

    for i, box in enumerate(boxes_camera):
        x1, y1, x2, y2 = camera_box_to_preview_box(
            box,
            preview_width=w,
            preview_height=h,
            source_width=source_width,
            source_height=source_height,
        )

        score = box[4]
        side = assignments[i] if i < len(assignments) else "unknown"

        cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_WHITE, 2)

        label = f"{side} {score:.2f}"

        cv2.putText(
            frame,
            label,
            (x1, max(28, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            COLOR_WHITE,
            2,
        )

    return frame


def draw_coverage_meters(frame, coverage):
    h, w, _ = frame.shape

    bar_width = 300
    bar_height = 24
    x = 30
    y_start = h - 150
    gap = 35

    for i, side in enumerate(SIDES):
        value = coverage.get(side, 0.0)
        y = y_start + i * gap

        cv2.putText(
            frame,
            f"{side}: {value:.3f}",
            (x, y - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            COLOR_WHITE,
            2,
        )

        cv2.rectangle(
            frame,
            (x + 130, y - bar_height),
            (x + 130 + bar_width, y),
            COLOR_GRAY,
            -1,
        )

        fill_width = int(bar_width * value)

        cv2.rectangle(
            frame,
            (x + 130, y - bar_height),
            (x + 130 + fill_width, y),
            COLOR_YELLOW,
            -1,
        )

    return frame


def encode_preview_frame(frame):
    success, encoded = cv2.imencode(
        ".jpg",
        frame,
        [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY],
    )

    if not success:
        return None

    return encoded.tobytes()


# ============================================================
# HAILO DETECTOR
# ============================================================

class HailoYOLODetector:
    def __init__(self, hef_path):
        self.hef_path = hef_path
        self.hef = HEF(self.hef_path)
        self.target = VDevice()

        configure_params = ConfigureParams.create_from_hef(
            self.hef,
            interface=HailoStreamInterface.PCIe,
        )

        self.network_group = self.target.configure(self.hef, configure_params)[0]
        self.network_group_params = self.network_group.create_params()

        self.input_vstream_info = self.hef.get_input_vstream_infos()[0]
        self.output_vstream_infos = self.hef.get_output_vstream_infos()

        self.input_name = self.input_vstream_info.name
        self.input_shape = self.input_vstream_info.shape

        self.input_height, self.input_width = self._get_input_hw(self.input_shape)

        self.input_vstreams_params = InputVStreamParams.make(
            self.network_group,
            format_type=FormatType.UINT8,
        )

        self.output_vstreams_params = OutputVStreamParams.make(
            self.network_group,
            format_type=FormatType.FLOAT32,
        )

        self.infer_context = None
        self.infer_pipeline = None
        self.activation_context = None

        print(f"[HAILO] HEF: {self.hef_path}", flush=True)
        print(f"[HAILO] input: {self.input_name}, shape={self.input_shape}", flush=True)
        print("[HAILO] outputs:", flush=True)

        for info in self.output_vstream_infos:
            print(f"        {info.name}, shape={info.shape}", flush=True)

    def _get_input_hw(self, shape):
        shape = tuple(shape)

        if len(shape) == 3:
            if shape[-1] in [1, 3]:
                return shape[0], shape[1]

            if shape[0] in [1, 3]:
                return shape[1], shape[2]

        if len(shape) == 4:
            if shape[-1] in [1, 3]:
                return shape[1], shape[2]

            if shape[1] in [1, 3]:
                return shape[2], shape[3]

        raise ValueError(f"Unsupported input shape: {shape}")

    def open(self):
        self.infer_context = InferVStreams(
            self.network_group,
            self.input_vstreams_params,
            self.output_vstreams_params,
        )

        self.infer_pipeline = self.infer_context.__enter__()

        self.activation_context = self.network_group.activate(self.network_group_params)
        self.activation_context.__enter__()

    def close(self):
        if self.activation_context is not None:
            self.activation_context.__exit__(None, None, None)
            self.activation_context = None

        if self.infer_context is not None:
            self.infer_context.__exit__(None, None, None)
            self.infer_context = None

    def infer(self, frame_rgb):
        """
        Returns boxes in the SOURCE FRAME coordinates:
            x1, y1, x2, y2, score

        The source frame can be:
            - full stitched camera frame
            - one quadrant crop

        Letterbox keeps aspect ratio before Hailo input.
        """

        t0 = now()

        original_h, original_w, _ = frame_rgb.shape

        model_frame = apply_model_color_mode(frame_rgb)

        if USE_LETTERBOX_FOR_HAILO:
            resized, scale, pad_x, pad_y = letterbox_frame(
                model_frame,
                self.input_width,
                self.input_height,
            )
        else:
            resized = cv2.resize(
                model_frame,
                (self.input_width, self.input_height),
                interpolation=cv2.INTER_LINEAR,
            )
            scale = None
            pad_x = 0
            pad_y = 0

        input_data = np.expand_dims(resized, axis=0).astype(np.uint8)

        t1 = now()

        results = self.infer_pipeline.infer({
            self.input_name: input_data
        })

        t2 = now()

        boxes_model = self._parse_results_to_model_space(results)

        boxes_source = []

        if USE_LETTERBOX_FOR_HAILO:
            for box in boxes_model:
                converted = unletterbox_box(
                    box,
                    original_width=original_w,
                    original_height=original_h,
                    scale=scale,
                    pad_x=pad_x,
                    pad_y=pad_y,
                )

                if converted is not None:
                    boxes_source.append(converted)
        else:
            scale_x = original_w / self.input_width
            scale_y = original_h / self.input_height

            for x1, y1, x2, y2, score in boxes_model:
                boxes_source.append((
                    x1 * scale_x,
                    y1 * scale_y,
                    x2 * scale_x,
                    y2 * scale_y,
                    score,
                ))

        t3 = now()

        return boxes_source, {
            "preprocess_ms": (t1 - t0) * 1000.0,
            "hailo_ms": (t2 - t1) * 1000.0,
            "post_ms": (t3 - t2) * 1000.0,
        }

    def _row_to_box(self, row):
        if len(row) < 5:
            return None

        if NMS_COORD_ORDER == "xyxy":
            x1, y1, x2, y2, score = row[:5]
        else:
            y1, x1, y2, x2, score = row[:5]

        score = float(score)

        threshold = get_runtime_settings()["confidence_threshold"]

        if score < threshold:
            return None

        x1 = float(x1)
        y1 = float(y1)
        x2 = float(x2)
        y2 = float(y2)

        if x2 <= x1 or y2 <= y1:
            return None

        # Normalized output.
        if max(x1, y1, x2, y2) <= 1.5:
            x1 *= self.input_width
            x2 *= self.input_width
            y1 *= self.input_height
            y2 *= self.input_height

        x1 = max(0.0, min(float(self.input_width - 1), x1))
        y1 = max(0.0, min(float(self.input_height - 1), y1))
        x2 = max(0.0, min(float(self.input_width - 1), x2))
        y2 = max(0.0, min(float(self.input_height - 1), y2))

        return (x1, y1, x2, y2, score)

    def _rows_from_person_output(self, person_output):
        try:
            arr = np.asarray(person_output, dtype=np.float32)
        except Exception:
            rows = []

            for item in person_output:
                try:
                    row = np.asarray(item, dtype=np.float32).flatten()
                    if row.size >= 5:
                        rows.append(row)
                except Exception:
                    continue

            return rows

        if arr.ndim == 1 and arr.size >= 5:
            return [arr]

        if arr.ndim == 2:
            # Shape [5, 100] -> rows [100, 5]
            if arr.shape[0] == 5 and arr.shape[1] != 5:
                return arr.T

            # Shape [100, 5]
            if arr.shape[1] >= 5:
                return arr

        return []

    def _parse_results_to_model_space(self, results):
        boxes = []

        for output_name, output in results.items():
            if not hasattr(self, "_printed_output_debug"):
                print(f"[HAILO DEBUG] output name: {output_name}", flush=True)
                print(f"[HAILO DEBUG] python type: {type(output)}", flush=True)

                try:
                    print(f"[HAILO DEBUG] len(output): {len(output)}", flush=True)
                except Exception:
                    pass

                self._printed_output_debug = True

            # Common Hailo NMS nested list:
            # output[0] -> 80 classes
            # output[0][0] -> person detections
            if isinstance(output, list):
                if len(output) == 0:
                    continue

                if len(output) == 1 and isinstance(output[0], (list, tuple)):
                    class_outputs = output[0]
                else:
                    class_outputs = output

                if PERSON_CLASS_ID >= len(class_outputs):
                    continue

                rows = self._rows_from_person_output(class_outputs[PERSON_CLASS_ID])

                for row in rows:
                    box = self._row_to_box(row)
                    if box is not None:
                        boxes.append(box)

                return boxes

            arr = np.asarray(output)

            if arr.ndim >= 1 and arr.shape[0] == 1:
                arr = arr[0]

            # Your HEF reports output shape: [80, 5, 100]
            if arr.ndim == 3 and arr.shape[0] >= 80 and arr.shape[1] == 5:
                rows = arr[PERSON_CLASS_ID].T

                for row in rows:
                    box = self._row_to_box(row)
                    if box is not None:
                        boxes.append(box)

                return boxes

            # Alternate shape: [80, 100, 5]
            if arr.ndim == 3 and arr.shape[0] >= 80 and arr.shape[-1] >= 5:
                rows = arr[PERSON_CLASS_ID]

                for row in rows:
                    box = self._row_to_box(row)
                    if box is not None:
                        boxes.append(box)

                return boxes

            print(f"[HAILO WARNING] Unhandled output shape: {arr.shape}", flush=True)

        return boxes


# ============================================================
# THREADS
# ============================================================

def capture_loop():
    global latest_camera_frame, latest_camera_frame_id
    global camera_tuning_version

    picam2 = Picamera2(CAMERA_NUM)

    config = picam2.create_video_configuration(
        main={
            "size": CAPTURE_SIZE,
            "format": "RGB888",
        },
        controls={
            "FrameRate": CAMERA_FPS,
            "AwbEnable": True,
        },
    )

    picam2.configure(config)

    # Ask Picamera2 for the real limits for this IMX708/configuration.
    try:
        exp_min, exp_max, _ = picam2.camera_controls["ExposureTime"]
        gain_min, gain_max, _ = picam2.camera_controls["AnalogueGain"]
        with camera_tuning_lock:
            camera_control_limits["exposure_min"] = max(CAMERA_EXPOSURE_FALLBACK_MIN, int(exp_min))
            # Keep manual exposure within one 10fps frame so tuning cannot silently tank FPS.
            camera_control_limits["exposure_max"] = min(int(exp_max), int(1000000 / CAMERA_FPS))
            camera_control_limits["gain_min"] = float(gain_min)
            camera_control_limits["gain_max"] = float(gain_max)

        # Re-clamp any saved values now that the real sensor limits are known.
        apply_camera_tuning_dict(get_camera_tuning())
    except Exception as e:
        print(f"[CAMERA] Could not read dynamic control limits: {e}", flush=True)

    picam2.start()

    time.sleep(1.0)

    print("[CAMERA] started Picamera2 RGB888", flush=True)

    last_camera_tuning_version = -1

    try:
        while not stop_event.is_set():
            t0 = now()

            with camera_tuning_lock:
                tuning_version = camera_tuning_version
                tuning = dict(camera_tuning)

            if tuning_version != last_camera_tuning_version:
                try:
                    picam2.set_controls(camera_controls_from_tuning(tuning))
                    last_camera_tuning_version = tuning_version
                except Exception as e:
                    print(f"[CAMERA] live control error: {e}", flush=True)

            frame = picam2.capture_array()
            frame = rotate_each_quadrant_180(frame)

            t1 = now()

            with camera_lock:
                latest_camera_frame = frame
                latest_camera_frame_id += 1

            stats["capture_ms"] = (t1 - t0) * 1000.0
            stats["capture_fps"] = update_rate(capture_times, t1)

    finally:
        picam2.stop()


def inference_loop():
    global latest_boxes_camera, latest_coverage

    hef_path = find_hef_path()
    detector = HailoYOLODetector(hef_path)
    detector.open()

    last_processed_id = -1

    print("[INFER] Hailo YOLO thread started", flush=True)
    print(f"[INFER] mode={INFERENCE_MODE}", flush=True)

    try:
        while not stop_event.is_set():
            with camera_lock:
                frame = None if latest_camera_frame is None else latest_camera_frame.copy()
                frame_id = latest_camera_frame_id

            if frame is None or frame_id == last_processed_id:
                time.sleep(0.002)
                continue

            last_processed_id = frame_id

            frame_h, frame_w = frame.shape[:2]

            total_pre_ms = 0.0
            total_hailo_ms = 0.0
            total_post_ms = 0.0

            boxes_camera = []

            if INFERENCE_MODE == "quadrants":
                for quadrant_name, crop, offset_x, offset_y in get_quadrant_crops(frame):
                    boxes_crop, infer_stats = detector.infer(crop)

                    total_pre_ms += infer_stats["preprocess_ms"]
                    total_hailo_ms += infer_stats["hailo_ms"]
                    total_post_ms += infer_stats["post_ms"]

                    for x1, y1, x2, y2, score in boxes_crop:
                        boxes_camera.append((
                            x1 + offset_x,
                            y1 + offset_y,
                            x2 + offset_x,
                            y2 + offset_y,
                            score,
                        ))

            else:
                boxes_camera, infer_stats = detector.infer(frame)

                total_pre_ms = infer_stats["preprocess_ms"]
                total_hailo_ms = infer_stats["hailo_ms"]
                total_post_ms = infer_stats["post_ms"]

            raw_coverage, assignments = calculate_coverage_from_camera_boxes(
                boxes_camera,
                frame_w,
                frame_h,
            )

            coverage = apply_coverage_multiplier(raw_coverage)

            try:
                atomic_write_json(
                    OUTPUT_JSON,
                    {
                        "front": coverage.get("front", 0.0),
                        "back": coverage.get("back", 0.0),
                        "left": coverage.get("left", 0.0),
                        "right": coverage.get("right", 0.0),
                        "person_count": len(boxes_camera),
                        "confidence_threshold": get_runtime_settings()["confidence_threshold"],
                        "coverage_multiplier": get_runtime_settings()["coverage_multiplier"],
                        "timestamp": time.time(),
                    },
                )
            except Exception as e:
                print(f"[JSON] write error: {e}", flush=True)

            t_done = now()

            with result_lock:
                latest_boxes_camera = list(zip(boxes_camera, assignments))
                latest_coverage = coverage

            stats["preprocess_ms"] = total_pre_ms
            stats["hailo_ms"] = total_hailo_ms
            stats["post_ms"] = total_post_ms
            stats["inference_fps"] = update_rate(inference_times, t_done)
            stats["people"] = len(boxes_camera)

    finally:
        detector.close()


def display_loop():
    global latest_jpeg, latest_jpeg_id

    print("[DISPLAY] preview thread started", flush=True)

    last_frame_time = 0.0

    while not stop_event.is_set():
        frame_start = now()

        if frame_start - last_frame_time < (1.0 / PREVIEW_FPS):
            time.sleep(0.002)
            continue

        last_frame_time = frame_start

        with camera_lock:
            frame_camera = None if latest_camera_frame is None else latest_camera_frame.copy()

        if frame_camera is None:
            time.sleep(0.01)
            continue

        with result_lock:
            boxed = latest_boxes_camera.copy()
            coverage = latest_coverage.copy()

        t0 = now()

        source_h, source_w = frame_camera.shape[:2]

        # This is the real camera preview path, independent from YOLO preprocessing.
        # Color behavior remains the same as the working version.
        frame_preview = apply_preview_color_mode(frame_camera)

        # Resize only the browser preview to reduce Flask/JPEG lag.
        # Do not move this above apply_preview_color_mode.
        frame_preview = resize_preview_for_flask(frame_preview)

        boxes_only = [item[0] for item in boxed]
        assignments = [item[1] for item in boxed]

        if DRAW_GUIDES:
            frame_preview = draw_guides(frame_preview, coverage)

        if DRAW_BOXES:
            frame_preview = draw_boxes(
                frame_preview,
                boxes_only,
                assignments,
                source_w,
                source_h,
            )

        if DRAW_METERS:
            frame_preview = draw_coverage_meters(frame_preview, coverage)

        t1 = now()

        jpeg = encode_preview_frame(frame_preview)

        t2 = now()

        if jpeg is not None:
            with jpeg_lock:
                latest_jpeg = jpeg
                latest_jpeg_id += 1

        stats["draw_ms"] = (t1 - t0) * 1000.0
        stats["encode_ms"] = (t2 - t1) * 1000.0
        stats["preview_fps"] = update_rate(preview_times, t2)


def console_debug_loop():
    last_print = 0.0

    while not stop_event.is_set():
        t = time.time()

        if t - last_print < 1.0:
            time.sleep(0.05)
            continue

        last_print = t

        with settings_lock:
            color_mode = PREVIEW_COLOR_MODE

        with result_lock:
            cov = latest_coverage.copy()

        runtime = get_runtime_settings()

        print(
            "[PIPE] "
            f"mode={INFERENCE_MODE} | "
            f"cap={stats['capture_fps']:.1f}fps/{stats['capture_ms']:.1f}ms | "
            f"inf={stats['inference_fps']:.1f}fps "
            f"pre={stats['preprocess_ms']:.1f}ms "
            f"hailo={stats['hailo_ms']:.1f}ms "
            f"post={stats['post_ms']:.1f}ms | "
            f"prev={stats['preview_fps']:.1f}fps "
            f"draw={stats['draw_ms']:.1f}ms "
            f"jpg={stats['encode_ms']:.1f}ms | "
            f"people={stats['people']} | "
            f"front={cov.get('front', 0.0):.3f} "
            f"back={cov.get('back', 0.0):.3f} "
            f"left={cov.get('left', 0.0):.3f} "
            f"right={cov.get('right', 0.0):.3f} | "
            f"conf={runtime['confidence_threshold']:.2f} "
            f"mult={runtime['coverage_multiplier']:.2f} | "
            f"preview_color={color_mode}",
            flush=True,
        )

        # Effect settings are sent only when the browser changes them.
        # Do NOT periodically re-send cached values here; that would overwrite
        # direct/live WLED tuning changes.


# ============================================================
# FLASK
# ============================================================

@app.route("/")
def index():
    settings = get_runtime_settings()
    camera_settings = get_camera_tuning()
    camera_limits = get_camera_control_limits()

    if not settings["debug_tuning_panel"]:
        return render_template_string(
            """
            <!doctype html>
            <html><head><style>
                html,body{background:#000;margin:0;padding:0;overflow:hidden}
                img{width:100vw;height:100vh;object-fit:contain;display:block;background:#000}
            </style></head><body><img src="/stream"></body></html>
            """
        )

    return render_template_string(
        """
        <!doctype html>
        <html>
        <head>
            <title>Plasticola Live Tuning</title>
            <style>
                * { box-sizing: border-box; }
                html, body {
                    background:#000; color:#eee; margin:0; padding:0;
                    width:100%; height:100%; overflow:hidden;
                    font-family:Arial,Helvetica,sans-serif;
                }
                .page { width:100vw; height:100vh; display:flex; background:#000; }
                .preview {
                    flex:1 1 auto; min-width:0; height:100vh;
                    display:flex; align-items:center; justify-content:center;
                    background:#000; overflow:hidden;
                }
                .preview img { width:100%; height:100%; object-fit:contain; display:block; }
                .panel {
                    flex:0 0 400px; height:100vh; overflow-y:auto;
                    background:#101010; border-left:1px solid #333; padding:18px;
                }
                h1 { font-size:20px; margin:0 0 10px 0; }
                h2 {
                    font-size:13px; letter-spacing:.08em; text-transform:uppercase;
                    color:#ffd84d; border-bottom:1px solid #333;
                    padding-bottom:7px; margin:24px 0 10px 0;
                }
                .note, .description { color:#aaa; font-size:12px; line-height:1.35; }
                .note { margin-bottom:12px; }
                .control { margin:16px 0 20px 0; }
                label {
                    display:flex; justify-content:space-between; align-items:baseline;
                    gap:12px; font-weight:bold; margin-bottom:4px;
                }
                .value {
                    flex:0 0 auto; font-family:monospace; color:#ffd84d;
                    font-weight:normal; white-space:nowrap;
                }
                input[type=range] { width:100%; margin-top:8px; }
                input[type=text], input[type=password] {
                    width:100%; margin-top:6px; padding:9px; border:1px solid #444;
                    background:#181818; color:#eee; border-radius:2px;
                }
                .toggle-line { display:flex; align-items:center; gap:9px; margin:12px 0; }
                .toggle-line input { width:auto; }
                .compact-actions { display:grid; grid-template-columns:1fr 1fr; gap:8px; margin:10px 0; }
                .subpanel { border:1px solid #333; padding:12px; margin-top:10px; background:#0c0c0c; }
                .hidden { display:none; }
                .range-labels {
                    display:flex; justify-content:space-between; gap:10px;
                    font-size:11px; color:#777; margin-top:2px;
                }
                .button-row { display:grid; grid-template-columns:1fr 1fr; gap:8px; margin:12px 0; }
                button {
                    width:100%; padding:10px 12px; border:1px solid #555;
                    background:#222; color:#eee; cursor:pointer; font-weight:bold;
                }
                button:hover { background:#303030; }
                button.primary { background:#3a3314; border-color:#7d6d24; color:#ffe36b; }
                button.secondary { color:#ccc; }
                .save-message {
                    min-height:18px; margin:7px 0 3px 0; color:#aaa;
                    font-size:12px; text-align:center;
                }
                .bottom-actions { margin-top:24px; padding-top:14px; border-top:1px solid #333; }
                @media (max-width: 800px) {
                    .page { display:block; height:auto; }
                    .preview { height:42vh; }
                    .panel { width:100%; height:58vh; border-left:0; border-top:1px solid #333; }
                }
            </style>
        </head>
        <body>
            <div class="page">
                <main class="preview"><img src="/stream" alt="Camera preview"></main>
                <aside class="panel">
                    <h1>Plasticola Live Tuning</h1>
                    <div class="note">Move anything freely. Changes are live, but only <b>Save Settings</b> makes them survive a reboot.</div>
                    <button class="secondary" onclick="window.open('/stream', '_blank')">Open Fullscreen Camera Stream</button>

                    <h2>Camera Settings</h2>

                    <div class="control">
                        <label>Detection Confidence <span class="value" id="confidenceValue"></span></label>
                        <div class="description">How sure the model must be before counting a person.</div>
                        <input id="confidence" type="range" min="{{ confidence_min }}" max="{{ confidence_max }}" step="0.01" value="{{ confidence_threshold }}">
                        <div class="range-labels"><span>more detections</span><span>stricter</span></div>
                    </div>

                    <div class="control">
                        <label>Presence Sensitivity <span class="value" id="multiplierValue"></span></label>
                        <div class="description">How strongly detected coverage affects the sculpture.</div>
                        <input id="multiplier" type="range" min="{{ multiplier_min }}" max="{{ multiplier_max }}" step="0.05" value="{{ coverage_multiplier }}">
                        <div class="range-labels"><span>calmer</span><span>more sensitive</span></div>
                    </div>

                    <h2>Camera Vision</h2>
                    <div class="description">Optional live image tuning. Leave manual mode off for normal automatic exposure.</div>

                    <div class="toggle-line">
                        <input id="cameraManual" type="checkbox" {% if camera_manual %}checked{% endif %}>
                        <label for="cameraManual" style="display:block;margin:0">Manual exposure + gain</label>
                    </div>

                    <div id="cameraAutoControls">
                        <div class="control">
                            <label>Auto Exposure Bias <span class="value" id="cameraEvValue"></span></label>
                            <div class="description">Small brightness correction while automatic exposure stays enabled.</div>
                            <input id="cameraEv" type="range" min="{{ camera_ev_min }}" max="{{ camera_ev_max }}" step="0.1" value="{{ camera_exposure_value }}">
                        </div>
                    </div>

                    <div id="cameraManualControls" class="hidden">
                        <div class="control">
                            <label>Exposure Time <span class="value" id="cameraExposureValue"></span></label>
                            <div class="description">Longer sees more in darkness; shorter reduces glare and motion blur.</div>
                            <input id="cameraExposure" type="range" min="{{ camera_exposure_min }}" max="{{ camera_exposure_max }}" step="100" value="{{ camera_exposure_us }}">
                        </div>

                        <div class="control">
                            <label>Sensor Gain <span class="value" id="cameraGainValue"></span></label>
                            <div class="description">Raises low-light sensitivity, but high gain also raises noise.</div>
                            <input id="cameraGain" type="range" min="{{ camera_gain_min }}" max="{{ camera_gain_max }}" step="0.1" value="{{ camera_analogue_gain }}">
                        </div>
                    </div>

                    <div class="control">
                        <label>Contrast <span class="value" id="cameraContrastValue"></span></label>
                        <div class="description">Useful for hazy or low-contrast scenes. 1.0 is neutral.</div>
                        <input id="cameraContrast" type="range" min="{{ camera_contrast_min }}" max="{{ camera_contrast_max }}" step="0.05" value="{{ camera_contrast }}">
                    </div>

                    <div class="compact-actions">
                        <button class="secondary" id="cameraSaveButton">Save Camera</button>
                        <button class="secondary" id="cameraRevertButton">Revert Camera</button>
                    </div>
                    <button class="secondary" id="cameraDefaultsButton">Restore Original Auto Camera</button>
                    <div class="save-message" id="cameraMessage"></div>

                    <h2>Effect Settings</h2>

                    <div class="control">
                        <label>Color Response Speed <span class="value" id="wheelFollowValue"></span></label>
                        <div class="description">How quickly the colors catch up when coverage changes.</div>
                        <input id="wheelFollow" type="range" min="{{ wheel_follow_min }}" max="{{ wheel_follow_max }}" step="0.005" value="{{ wheel_follow_speed }}">
                        <div class="range-labels"><span>slow / floaty</span><span>fast / responsive</span></div>
                    </div>

                    <div class="control">
                        <label>Color Start Position <span class="value" id="wheelStartValue"></span></label>
                        <div class="description">Where the existing color progression begins.</div>
                        <input id="wheelStart" type="range" min="{{ wheel_start_min }}" max="{{ wheel_start_max }}" step="0.01" value="{{ color_wheel_start }}">
                    </div>

                    <div class="control">
                        <label>Color Range <span class="value" id="wheelTravelValue"></span></label>
                        <div class="description">How much of the color progression is used from low to high presence.</div>
                        <input id="wheelTravel" type="range" min="{{ wheel_travel_min }}" max="{{ wheel_travel_max }}" step="0.01" value="{{ color_wheel_travel }}">
                        <div class="range-labels"><span>less movement</span><span>more movement</span></div>
                    </div>

                    <div class="control">
                        <label>Breathing Speed <span class="value" id="breathingSpeedValue"></span></label>
                        <div class="description">Speed multiplier for the existing breathing/shimmer wave.</div>
                        <input id="breathingSpeed" type="range" min="{{ breathing_speed_min }}" max="{{ breathing_speed_max }}" step="0.05" value="{{ breathing_speed }}">
                    </div>

                    <div class="control">
                        <label>Breathing Strength <span class="value" id="shimmerValue"></span></label>
                        <div class="description">How strongly the breathing effect changes LED brightness.</div>
                        <input id="shimmer" type="range" min="{{ shimmer_min }}" max="{{ shimmer_max }}" step="0.01" value="{{ shimmer_strength }}">
                    </div>

                    <div class="control">
                        <label>Minimum Brightness <span class="value" id="minimumBrightnessValue"></span></label>
                        <div class="description">Lowest brightness reached during the breathing effect.</div>
                        <input id="minimumBrightness" type="range" min="{{ minimum_brightness_min }}" max="{{ minimum_brightness_max }}" step="0.01" value="{{ minimum_brightness }}">
                    </div>

                    <div class="control">
                        <label>Maximum Brightness <span class="value" id="maximumBrightnessValue"></span></label>
                        <div class="description">Caps the final brightness sent to the LEDs.</div>
                        <input id="maximumBrightness" type="range" min="{{ maximum_brightness_min }}" max="{{ maximum_brightness_max }}" step="0.01" value="{{ maximum_brightness }}">
                    </div>

                    <div class="control">
                        <label>Neighbor Influence <span class="value" id="neighborEchoValue"></span></label>
                        <div class="description">How strongly nearby sides react to the dominant side.</div>
                        <input id="neighborEcho" type="range" min="{{ neighbor_echo_min }}" max="{{ neighbor_echo_max }}" step="0.01" value="{{ neighbor_echo }}">
                    </div>

                    <div class="control">
                        <label>Opposite Influence <span class="value" id="oppositeEchoValue"></span></label>
                        <div class="description">How strongly the opposite side reacts to the dominant side.</div>
                        <input id="oppositeEcho" type="range" min="{{ opposite_echo_min }}" max="{{ opposite_echo_max }}" step="0.01" value="{{ opposite_echo }}">
                    </div>

                    <h2>Coverage Response</h2>

                    <div class="control">
                        <label>Animation Speed per Coverage <span class="value" id="coverageSpeedValue"></span></label>
                        <div class="description">How much the existing animation speeds up as coverage increases. Zero keeps the original motion.</div>
                        <input id="coverageSpeed" type="range" min="{{ coverage_speed_min }}" max="{{ coverage_speed_max }}" step="0.05" value="{{ animation_speed_per_coverage }}">
                        <div class="range-labels"><span>original speed</span><span>stronger ramp</span></div>
                    </div>

                    <h2>Network</h2>
                    <button class="secondary" id="wifiToggleButton">Connect to Wi-Fi</button>
                    <div id="wifiPanel" class="subpanel hidden">
                        <div class="description" id="wifiSavedStatus">Checking saved network...</div>

                        <div class="control">
                            <label>Network name (SSID)</label>
                            <input id="wifiSsid" type="text" autocomplete="off" placeholder="Example: home Wi-Fi or SSU-SECURE">
                        </div>
                        <div class="control">
                            <label>Wi-Fi password</label>
                            <input id="wifiPassword" type="password" autocomplete="new-password" placeholder="For normal personal Wi-Fi">
                        </div>
                        <div class="control">
                            <label>Enterprise username <span class="description">optional</span></label>
                            <input id="wifiEnterpriseUser" type="text" autocomplete="username" placeholder="SSU Seawolf ID">
                        </div>
                        <div class="control">
                            <label>Enterprise password <span class="description">optional</span></label>
                            <input id="wifiEnterprisePassword" type="password" autocomplete="new-password" placeholder="SSU password">
                        </div>

                        <div class="description">For SSU-SECURE, fill the enterprise username/password. A saved network can be re-used later with the fields left blank.</div>
                        <button class="primary" id="wifiConnectButton" style="margin-top:12px">Connect to the Internet</button>
                        <button class="secondary" id="wifiForgetButton" style="margin-top:8px">Forget Saved Wi-Fi</button>
                        <div class="save-message" id="wifiMessage"></div>
                    </div>

                    <div class="bottom-actions">
                        <button class="primary" id="saveButton">Save Settings</button>
                        <div class="button-row">
                            <button class="secondary" id="revertButton">Revert to Saved</button>
                            <button class="secondary" id="defaultsButton">Restore Defaults</button>
                        </div>
                        <div class="save-message" id="saveMessage"></div>
                        <button class="secondary" onclick="window.open('/stream', '_blank')">Open Fullscreen Camera Stream</button>
                    </div>
                </aside>
            </div>

            <script>
                const controls = {
                    confidence_threshold: {
                        input: document.getElementById("confidence"), value: document.getElementById("confidenceValue"),
                        format: v => `${Math.round(v * 100)}% confidence`
                    },
                    coverage_multiplier: {
                        input: document.getElementById("multiplier"), value: document.getElementById("multiplierValue"),
                        format: v => `${v.toFixed(2)}x`
                    },
                    wheel_follow_speed: {
                        input: document.getElementById("wheelFollow"), value: document.getElementById("wheelFollowValue"),
                        format: v => `${(v * 100).toFixed(1)}% response`
                    },
                    color_wheel_start: {
                        input: document.getElementById("wheelStart"), value: document.getElementById("wheelStartValue"),
                        format: v => `${Math.round(v * 100)}% position`
                    },
                    color_wheel_travel: {
                        input: document.getElementById("wheelTravel"), value: document.getElementById("wheelTravelValue"),
                        format: v => `${v.toFixed(2)}x range`
                    },
                    breathing_speed: {
                        input: document.getElementById("breathingSpeed"), value: document.getElementById("breathingSpeedValue"),
                        format: v => `${v.toFixed(2)}x speed`
                    },
                    shimmer_strength: {
                        input: document.getElementById("shimmer"), value: document.getElementById("shimmerValue"),
                        format: v => `${Math.round(v * 100)}%`
                    },
                    minimum_brightness: {
                        input: document.getElementById("minimumBrightness"), value: document.getElementById("minimumBrightnessValue"),
                        format: v => `${Math.round(v * 100)}% brightness`
                    },
                    maximum_brightness: {
                        input: document.getElementById("maximumBrightness"), value: document.getElementById("maximumBrightnessValue"),
                        format: v => `${Math.round(v * 100)}% brightness`
                    },
                    neighbor_echo: {
                        input: document.getElementById("neighborEcho"), value: document.getElementById("neighborEchoValue"),
                        format: v => `${Math.round(v * 100)}% influence`
                    },
                    opposite_echo: {
                        input: document.getElementById("oppositeEcho"), value: document.getElementById("oppositeEchoValue"),
                        format: v => `${Math.round(v * 100)}% influence`
                    },
                    animation_speed_per_coverage: {
                        input: document.getElementById("coverageSpeed"), value: document.getElementById("coverageSpeedValue"),
                        format: v => `+${Math.round(v * 100)}% at full coverage`
                    }
                };

                const cameraManual = document.getElementById("cameraManual");
                const cameraExposure = document.getElementById("cameraExposure");
                const cameraGain = document.getElementById("cameraGain");
                const cameraEv = document.getElementById("cameraEv");
                const cameraContrast = document.getElementById("cameraContrast");
                const cameraExposureValue = document.getElementById("cameraExposureValue");
                const cameraGainValue = document.getElementById("cameraGainValue");
                const cameraEvValue = document.getElementById("cameraEvValue");
                const cameraContrastValue = document.getElementById("cameraContrastValue");
                const cameraManualControls = document.getElementById("cameraManualControls");
                const cameraAutoControls = document.getElementById("cameraAutoControls");
                const cameraMessage = document.getElementById("cameraMessage");
                let cameraPendingTimer = null;

                function showCameraMessage(text) {
                    cameraMessage.textContent = text;
                    setTimeout(() => { if (cameraMessage.textContent === text) cameraMessage.textContent = ""; }, 3500);
                }

                function updateCameraLabels() {
                    cameraManualControls.classList.toggle("hidden", !cameraManual.checked);
                    cameraAutoControls.classList.toggle("hidden", cameraManual.checked);
                    cameraExposureValue.textContent = `${(Number(cameraExposure.value) / 1000).toFixed(1)} ms`;
                    cameraGainValue.textContent = `${Number(cameraGain.value).toFixed(1)}x`;
                    cameraEvValue.textContent = `${Number(cameraEv.value) >= 0 ? "+" : ""}${Number(cameraEv.value).toFixed(1)} EV`;
                    cameraContrastValue.textContent = `${Number(cameraContrast.value).toFixed(2)}x`;
                }

                function cameraPayload() {
                    return {
                        manual: cameraManual.checked,
                        exposure_us: Number(cameraExposure.value),
                        analogue_gain: Number(cameraGain.value),
                        exposure_value: Number(cameraEv.value),
                        contrast: Number(cameraContrast.value)
                    };
                }

                function applyCameraSettings(data) {
                    if ("manual" in data) cameraManual.checked = Boolean(data.manual);
                    if ("exposure_us" in data) cameraExposure.value = data.exposure_us;
                    if ("analogue_gain" in data) cameraGain.value = data.analogue_gain;
                    if ("exposure_value" in data) cameraEv.value = data.exposure_value;
                    if ("contrast" in data) cameraContrast.value = data.contrast;
                    updateCameraLabels();
                }

                async function sendCameraSettings() {
                    updateCameraLabels();
                    const response = await fetch("/api/camera", {
                        method:"POST",
                        headers:{"Content-Type":"application/json"},
                        body:JSON.stringify(cameraPayload())
                    });
                    const data = await response.json();
                    if (!response.ok || data.ok === false) throw new Error(data.error || `HTTP ${response.status}`);
                    applyCameraSettings(data.settings || data);
                    return data;
                }

                function queueCameraSettings() {
                    updateCameraLabels();
                    if (cameraPendingTimer !== null) clearTimeout(cameraPendingTimer);
                    cameraPendingTimer = setTimeout(async () => {
                        try { await sendCameraSettings(); }
                        catch (err) { showCameraMessage("Camera update failed: " + err); }
                    }, 75);
                }

                async function cameraAction(url) {
                    const response = await fetch(url, {method:"POST"});
                    const data = await response.json();
                    if (!response.ok || data.ok === false) throw new Error(data.error || `HTTP ${response.status}`);
                    applyCameraSettings(data.settings || data);
                    return data;
                }

                document.getElementById("cameraSaveButton").addEventListener("click", async () => {
                    try {
                        await sendCameraSettings();
                        await cameraAction("/api/camera/save");
                        showCameraMessage("Camera settings saved.");
                    } catch (err) { showCameraMessage("Camera save failed: " + err); }
                });

                document.getElementById("cameraRevertButton").addEventListener("click", async () => {
                    try {
                        await cameraAction("/api/camera/load");
                        showCameraMessage("Camera reverted to saved settings.");
                    } catch (err) { showCameraMessage("Camera revert failed: " + err); }
                });

                document.getElementById("cameraDefaultsButton").addEventListener("click", async () => {
                    try {
                        await cameraAction("/api/camera/defaults");
                        showCameraMessage("Original automatic camera restored live.");
                    } catch (err) { showCameraMessage("Camera reset failed: " + err); }
                });

                [cameraManual, cameraExposure, cameraGain, cameraEv, cameraContrast].forEach(item => {
                    item.addEventListener("input", queueCameraSettings);
                    item.addEventListener("change", queueCameraSettings);
                });

                const wifiPanel = document.getElementById("wifiPanel");
                const wifiMessage = document.getElementById("wifiMessage");
                const wifiSavedStatus = document.getElementById("wifiSavedStatus");

                function showWifiMessage(text) {
                    wifiMessage.textContent = text;
                }

                async function refreshWifiStatus() {
                    try {
                        const response = await fetch("/api/wifi");
                        const data = await response.json();
                        if (!response.ok || data.ok === false) throw new Error(data.error || `HTTP ${response.status}`);
                        if (data.saved) {
                            wifiSavedStatus.textContent = `Saved network: ${data.ssid}${data.enterprise ? " (enterprise)" : ""}`;
                        } else {
                            wifiSavedStatus.textContent = "No saved Wi-Fi network.";
                        }
                    } catch (err) {
                        wifiSavedStatus.textContent = "Wi-Fi setup unavailable: " + err;
                    }
                }

                document.getElementById("wifiToggleButton").addEventListener("click", () => {
                    wifiPanel.classList.toggle("hidden");
                    if (!wifiPanel.classList.contains("hidden")) refreshWifiStatus();
                });

                document.getElementById("wifiConnectButton").addEventListener("click", async () => {
                    const payload = {
                        ssid: document.getElementById("wifiSsid").value.trim(),
                        password: document.getElementById("wifiPassword").value,
                        enterprise_username: document.getElementById("wifiEnterpriseUser").value.trim(),
                        enterprise_password: document.getElementById("wifiEnterprisePassword").value
                    };
                    try {
                        showWifiMessage("Preparing Wi-Fi switch...");
                        const response = await fetch("/api/wifi/connect", {
                            method:"POST",
                            headers:{"Content-Type":"application/json"},
                            body:JSON.stringify(payload)
                        });
                        const data = await response.json();
                        if (!response.ok || data.ok === false) throw new Error(data.error || `HTTP ${response.status}`);
                        showWifiMessage("Switching Wi-Fi now. This page will disconnect; reboot Plasticola to return to its normal hotspot.");
                    } catch (err) {
                        showWifiMessage("Wi-Fi failed: " + err);
                    }
                });

                document.getElementById("wifiForgetButton").addEventListener("click", async () => {
                    if (!confirm("Forget the saved Wi-Fi credentials?")) return;
                    try {
                        const response = await fetch("/api/wifi/forget", {method:"POST"});
                        const data = await response.json();
                        if (!response.ok || data.ok === false) throw new Error(data.error || `HTTP ${response.status}`);
                        showWifiMessage("Saved Wi-Fi forgotten.");
                        refreshWifiStatus();
                    } catch (err) {
                        showWifiMessage("Forget failed: " + err);
                    }
                });

                const saveMessage = document.getElementById("saveMessage");
                let pendingTimer = null;
                let messageTimer = null;

                function showMessage(text) {
                    saveMessage.textContent = text;
                    if (messageTimer !== null) clearTimeout(messageTimer);
                    messageTimer = setTimeout(() => { saveMessage.textContent = ""; }, 3500);
                }

                function updateLabels() {
                    for (const item of Object.values(controls)) {
                        const v = Number(item.input.value);
                        item.value.textContent = item.format(v);
                    }
                }

                function makePayload() {
                    const payload = {};
                    for (const [key, item] of Object.entries(controls)) {
                        payload[key] = Number(item.input.value);
                    }
                    return payload;
                }

                function applyServerSettings(data) {
                    for (const [key, item] of Object.entries(controls)) {
                        if (key in data) item.input.value = data[key];
                    }
                    updateLabels();
                }

                async function sendSettings() {
                    updateLabels();
                    const response = await fetch("/api/settings", {
                        method:"POST",
                        headers:{"Content-Type":"application/json"},
                        body:JSON.stringify(makePayload())
                    });
                    if (!response.ok) throw new Error(`HTTP ${response.status}`);
                    const data = await response.json();
                    applyServerSettings(data);
                    return data;
                }

                function queueSendSettings() {
                    updateLabels();
                    if (pendingTimer !== null) clearTimeout(pendingTimer);
                    pendingTimer = setTimeout(async () => {
                        try { await sendSettings(); }
                        catch (err) { showMessage("Live update failed: " + err); }
                    }, 50);
                }

                async function postAction(url) {
                    if (pendingTimer !== null) {
                        clearTimeout(pendingTimer);
                        pendingTimer = null;
                    }
                    const response = await fetch(url, {method:"POST"});
                    if (!response.ok) throw new Error(`HTTP ${response.status}`);
                    const data = await response.json();
                    applyServerSettings(data.settings || data);
                    return data;
                }

                document.getElementById("saveButton").addEventListener("click", async () => {
                    try {
                        await sendSettings();
                        await postAction("/api/settings/save");
                        showMessage("Saved. These settings will load after reboot.");
                    } catch (err) {
                        showMessage("Save failed: " + err);
                    }
                });

                document.getElementById("revertButton").addEventListener("click", async () => {
                    try {
                        await postAction("/api/settings/load");
                        showMessage("Reverted to your last saved settings.");
                    } catch (err) {
                        showMessage("Revert failed: " + err);
                    }
                });

                document.getElementById("defaultsButton").addEventListener("click", async () => {
                    if (!confirm("Restore the known-good defaults? This will not overwrite your saved preset unless you press Save Settings.")) return;
                    try {
                        await postAction("/api/settings/defaults");
                        showMessage("Defaults restored live. Press Save Settings to keep them.");
                    } catch (err) {
                        showMessage("Restore failed: " + err);
                    }
                });

                for (const item of Object.values(controls)) {
                    item.input.addEventListener("input", queueSendSettings);
                }

                updateLabels();
                updateCameraLabels();
            </script>
        </body>
        </html>
        """,
        confidence_threshold=settings["confidence_threshold"],
        coverage_multiplier=settings["coverage_multiplier"],
        confidence_min=CONFIDENCE_MIN,
        confidence_max=CONFIDENCE_MAX,
        multiplier_min=COVERAGE_MULTIPLIER_MIN,
        multiplier_max=COVERAGE_MULTIPLIER_MAX,
        wheel_follow_speed=settings["wheel_follow_speed"],
        wheel_follow_min=WHEEL_FOLLOW_SPEED_MIN,
        wheel_follow_max=WHEEL_FOLLOW_SPEED_MAX,
        color_wheel_start=settings["color_wheel_start"],
        wheel_start_min=COLOR_WHEEL_START_MIN,
        wheel_start_max=COLOR_WHEEL_START_MAX,
        color_wheel_travel=settings["color_wheel_travel"],
        wheel_travel_min=COLOR_WHEEL_TRAVEL_MIN,
        wheel_travel_max=COLOR_WHEEL_TRAVEL_MAX,
        breathing_speed=settings["breathing_speed"],
        breathing_speed_min=BREATHING_SPEED_MIN,
        breathing_speed_max=BREATHING_SPEED_MAX,
        shimmer_strength=settings["shimmer_strength"],
        shimmer_min=SHIMMER_STRENGTH_MIN,
        shimmer_max=SHIMMER_STRENGTH_MAX,
        minimum_brightness=settings["minimum_brightness"],
        minimum_brightness_min=MINIMUM_BRIGHTNESS_MIN,
        minimum_brightness_max=MINIMUM_BRIGHTNESS_MAX,
        maximum_brightness=settings["maximum_brightness"],
        maximum_brightness_min=MAXIMUM_BRIGHTNESS_MIN,
        maximum_brightness_max=MAXIMUM_BRIGHTNESS_MAX,
        neighbor_echo=settings["neighbor_echo"],
        neighbor_echo_min=NEIGHBOR_ECHO_MIN,
        neighbor_echo_max=NEIGHBOR_ECHO_MAX,
        opposite_echo=settings["opposite_echo"],
        opposite_echo_min=OPPOSITE_ECHO_MIN,
        opposite_echo_max=OPPOSITE_ECHO_MAX,
        animation_speed_per_coverage=settings["animation_speed_per_coverage"],
        coverage_speed_min=ANIMATION_SPEED_PER_COVERAGE_MIN,
        coverage_speed_max=ANIMATION_SPEED_PER_COVERAGE_MAX,
        camera_manual=camera_settings["manual"],
        camera_exposure_us=camera_settings["exposure_us"],
        camera_analogue_gain=camera_settings["analogue_gain"],
        camera_exposure_value=camera_settings["exposure_value"],
        camera_contrast=camera_settings["contrast"],
        camera_exposure_min=camera_limits["exposure_min"],
        camera_exposure_max=camera_limits["exposure_max"],
        camera_gain_min=camera_limits["gain_min"],
        camera_gain_max=camera_limits["gain_max"],
        camera_ev_min=CAMERA_EXPOSURE_VALUE_MIN,
        camera_ev_max=CAMERA_EXPOSURE_VALUE_MAX,
        camera_contrast_min=CAMERA_CONTRAST_MIN,
        camera_contrast_max=CAMERA_CONTRAST_MAX,
    )

@app.route("/api/settings", methods=["GET", "POST"])
def api_settings():
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        apply_settings_dict(data)
        settings = get_runtime_settings()
        send_wled_controls(settings)
        return jsonify(settings)

    return jsonify(get_runtime_settings())


@app.route("/api/settings/save", methods=["POST"])
def api_save_settings():
    try:
        saved = save_runtime_settings()
    except OSError as e:
        return jsonify({"ok": False, "error": str(e)}), 500
    return jsonify({"ok": True, "settings": saved})


@app.route("/api/settings/load", methods=["POST"])
def api_load_settings():
    if not load_saved_settings():
        return jsonify({"ok": False, "error": "No saved preset found."}), 404
    settings = get_runtime_settings()
    send_wled_controls(settings)
    return jsonify({"ok": True, "settings": settings})


@app.route("/api/settings/defaults", methods=["POST"])
def api_default_settings():
    apply_settings_dict(FACTORY_DEFAULTS)
    settings = get_runtime_settings()
    send_wled_controls(settings)
    return jsonify({"ok": True, "settings": settings})

@app.route("/api/camera", methods=["GET", "POST"])
def api_camera_settings():
    if request.method == "POST":
        settings = apply_camera_tuning_dict(request.get_json(silent=True) or {})
        return jsonify({"ok": True, "settings": settings})
    return jsonify({"ok": True, "settings": get_camera_tuning(), "limits": get_camera_control_limits()})


@app.route("/api/camera/save", methods=["POST"])
def api_camera_save():
    try:
        saved = save_camera_tuning()
    except OSError as e:
        return jsonify({"ok": False, "error": str(e)}), 500
    return jsonify({"ok": True, "settings": saved})


@app.route("/api/camera/load", methods=["POST"])
def api_camera_load():
    if not load_camera_tuning():
        return jsonify({"ok": False, "error": "No saved camera preset found."}), 404
    return jsonify({"ok": True, "settings": get_camera_tuning()})


@app.route("/api/camera/defaults", methods=["POST"])
def api_camera_defaults():
    return jsonify({"ok": True, "settings": reset_camera_tuning()})


@app.route("/api/wifi", methods=["GET"])
def api_wifi_status():
    result = run_wifi_helper("status")
    return jsonify(result), (200 if result.get("ok") else 500)


@app.route("/api/wifi/connect", methods=["POST"])
def api_wifi_connect():
    data = request.get_json(silent=True) or {}

    # Non-empty SSID means save/replace the single remembered profile first.
    if str(data.get("ssid", "")).strip():
        saved = run_wifi_helper("save", data, timeout=20)
        if not saved.get("ok"):
            return jsonify(saved), 400
    else:
        status = run_wifi_helper("status")
        if not status.get("ok") or not status.get("saved"):
            return jsonify({"ok": False, "error": "Enter a network name or save a network first."}), 400

    threading.Thread(target=delayed_wifi_connect, daemon=True).start()
    return jsonify({"ok": True, "message": "Wi-Fi switch scheduled."})


@app.route("/api/wifi/forget", methods=["POST"])
def api_wifi_forget():
    result = run_wifi_helper("forget")
    return jsonify(result), (200 if result.get("ok") else 500)


@app.route("/stream")
def stream():
    def generate_frames():
        last_sent_id = -1

        while not stop_event.is_set():
            with jpeg_lock:
                frame = latest_jpeg
                frame_id = latest_jpeg_id

            if frame is None or frame_id == last_sent_id:
                time.sleep(0.005)
                continue

            last_sent_id = frame_id

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" +
                frame +
                b"\r\n"
            )

    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/color/<mode>")
def set_color(mode):
    global PREVIEW_COLOR_MODE

    if mode not in ["normal", "swap_rb", "gray"]:
        mode = "normal"

    with settings_lock:
        PREVIEW_COLOR_MODE = mode

    print(f"[COLOR] PREVIEW_COLOR_MODE={mode}", flush=True)

    return redirect("/")


def flask_loop():
    app.run(
        host="0.0.0.0",
        port=1234,
        threaded=True,
        use_reloader=False,
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    preset_state = initialize_saved_settings()
    camera_preset_loaded = load_camera_tuning()
    print("[START] Quad Arducam + Hailo YOLOv8m preview pipeline", flush=True)
    print(f"[TUNE] saved preset: {preset_state} ({SAVED_SETTINGS_PATH})", flush=True)
    print(f"[CAMERA] saved vision preset loaded: {camera_preset_loaded}", flush=True)
    print("[COLOR] Preview is real camera frame, not YOLO input.", flush=True)
    print("[COLOR] Default PREVIEW_COLOR_MODE=normal, matching the working preview script.", flush=True)
    print("[COLOR] If blue/wrong, use /color/swap_rb or /color/normal live.", flush=True)
    print("[ACCURACY] Hailo input uses letterbox:", USE_LETTERBOX_FOR_HAILO, flush=True)
    print("[INFER] mode:", INFERENCE_MODE, flush=True)
    print("[PERF] Flask preview width:", FLASK_PREVIEW_WIDTH, "JPEG quality:", JPEG_QUALITY, flush=True)
    print("[MAP] Quadrants:", QUADRANT_TO_SIDE, flush=True)
    print("[TUNE] DEBUG_TUNING_PANEL:", DEBUG_TUNING_PANEL, flush=True)
    print("[TUNE] confidence:", CONFIDENCE_THRESHOLD, "coverage multiplier:", COVERAGE_MULTIPLIER, flush=True)
    print("[FLASK] http://PI_IP:1234", flush=True)
    print("[FLASK] raw stream only: http://PI_IP:1234/stream", flush=True)

    capture_thread = threading.Thread(target=capture_loop, daemon=True)
    inference_thread = threading.Thread(target=inference_loop, daemon=True)
    display_thread = threading.Thread(target=display_loop, daemon=True)
    debug_thread = threading.Thread(target=console_debug_loop, daemon=True)
    flask_thread = threading.Thread(target=flask_loop, daemon=True)

    capture_thread.start()
    inference_thread.start()
    display_thread.start()
    debug_thread.start()
    flask_thread.start()

    try:
        while True:
            time.sleep(1.0)

    except KeyboardInterrupt:
        print("\n[STOP] stopping...", flush=True)
        stop_event.set()
        time.sleep(1.0)
        print("[STOP] exited", flush=True)