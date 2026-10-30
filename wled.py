import socket
import time
import json
import os
import colorsys
import math

# ================================
# CONFIGURATION
# ================================

# WLED Device Network Settings
WLED_IP = "192.168.1.101"     # IP address of your WLED controller (change if needed)
WLED_PORT = 4048              # Default WLED DDP (Direct Datagram Protocol) port

# Local live-tuning control from camera.py (same Raspberry Pi only).
CONTROL_HOST = "127.0.0.1"
CONTROL_PORT = 9876

# Same persistent preset written by camera.py. This is read once at startup only.
# Live changes still arrive over UDP and are never polled from disk.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SAVED_SETTINGS_PATH = os.path.join(SCRIPT_DIR, "plasticola_saved_tuning.json")

# Frame Rate Control
FPS = 20                      # How often frames are SENT (frame sending speed, NOT animation speed)

# LED Strip Layout and Mapping
STRIP_ORDER = ["left", "back", "right", "front"]  # Order of strips in your sculpture
STRIP_INDEX = {k: i for i, k in enumerate(STRIP_ORDER)}  # Quick index lookup for breathing/wiggle effects

# Number of LEDs per Strip
LEDS_PER_STRIP_MAP = {
    "left": 240,
    "back": 480,
    "right": 240,
    "front": 480,
}

# Presence Influence (from camera detection)
COVERAGE_MULTIPLIER = 1       # Amplifies presence detection effect
USE_CURVED_COVERAGE = True    # Apply easing curve to presence (for natural motion)

# Gradient Scroll Behavior
SCROLL_SMOOTHING = 0.133      # Live: Wheel Follow Speed
COLOR_WHEEL_START = 0.0       # Live: where current wheel progression begins
COLOR_WHEEL_TRAVEL = 1.0      # Live: how far current wheel progression travels

# Breathing Shimmer Settings
BASE_BRIGHTNESS = 0.2         # Live: Minimum Brightness
MAX_BRIGHTNESS = 1.0          # Live: cap on final brightness
BREATH_AMPLITUDE = 0.7        # Live: Shimmer Strength
GAMMA = 2.2                   # Gamma correction for breathing curve

# Breathing Speed Settings
MIN_BREATH_SPEED = 0.35       # Breathing speed at low presence
MAX_BREATH_SPEED = 0.50       # Breathing speed at high presence
BREATH_SPEED_MULTIPLIER = 1.0 # Live: Breathing Speed slider

# Additional speed ramp driven by coverage.
# 0.0 preserves the original animation exactly.
# 1.0 means up to 2x motion speed at full coverage.
ANIMATION_SPEED_PER_COVERAGE = 0.0

# Defaults preserve the existing subtractive influence behavior:
# neighbor drop 0.1 -> echo 0.90, opposite drop 0.2 -> echo 0.80.
NEIGHBOR_ECHO = 0.90
OPPOSITE_ECHO = 0.80

# Side Influence Settings
DOMINANCE_RELATIONS = {
    "front": {"adjacent": "back", "neighbors": ["left", "right"]},
    "back": {"adjacent": "front", "neighbors": ["left", "right"]},
    "left": {"adjacent": "right", "neighbors": ["front", "back"]},
    "right": {"adjacent": "left", "neighbors": ["front", "back"]},
}
# Defines how presence on one side echoes into adjacent sides for a natural feeling sculpture.

# ================================
# COLORWHEEL (HSV-based gradient)
# ================================

def generate_color_wheel(steps=720):
    """Generates a smooth HSV color wheel mapped into GRB format."""
    wheel = []
    hue_offset = 0.66
    for h in range(steps):
        base_hue = (h / steps + hue_offset) % 1.0
        r, g, b = colorsys.hsv_to_rgb(base_hue, 1.0, 1.0)
        wheel.append([int(g * 255), int(r * 255), int(b * 255)])  # GRB
    return wheel

# ================================
# HELPERS
# ================================

def ease_in_out_quad(x):
    """Applies easing for smoother transitions (used for breathing and presence curves)."""
    return 2 * x * x if x < 0.5 else -1 + (4 - 2 * x) * x

def apply_coverage_curve(x):
    """Applies optional easing to camera coverage values."""
    if not USE_CURVED_COVERAGE:
        return x
    return ease_in_out_quad(x)

def get_gradient(wheel, offset, strip_name=None, t=0.0):
    """Generates a section of the color wheel for the gradient, including small breathing wiggles."""
    base_count = 240
    wiggle = math.sin(t + STRIP_INDEX[strip_name]) * 0.5 if strip_name else 0
    start = int(offset + wiggle)
    end = min(start + base_count, len(wheel))
    gradient = wheel[start:end]
    if len(gradient) < base_count:
        gradient += [gradient[-1]] * (base_count - len(gradient))

    count = LEDS_PER_STRIP_MAP[strip_name]
    if count != base_count:
        # Stretch or shrink gradient to fit strip length
        scaled = []
        for i in range(count):
            pos = i * (len(gradient) - 1) / (count - 1)
            low = int(pos)
            high = min(low + 1, len(gradient) - 1)
            interp = pos - low
            color = [
                int(gradient[low][j] + (gradient[high][j] - gradient[low][j]) * interp)
                for j in range(3)
            ]
            scaled.append(color)
        gradient = scaled

    return gradient

def blend_gradients(prev, curr, factor):
    """Smoothly blends between two gradients frame-to-frame."""
    return [
        [
            int(p[0] + (c[0] - p[0]) * factor),
            int(p[1] + (c[1] - p[1]) * factor),
            int(p[2] + (c[2] - p[2]) * factor),
        ]
        for p, c in zip(prev, curr)
    ]

def clamp(value, low, high):
    return max(low, min(high, value))


def apply_effect_settings(data):
    """Apply effect values to the existing animation variables."""
    global SCROLL_SMOOTHING, COLOR_WHEEL_START, COLOR_WHEEL_TRAVEL
    global BREATH_SPEED_MULTIPLIER, BREATH_AMPLITUDE
    global BASE_BRIGHTNESS, MAX_BRIGHTNESS
    global NEIGHBOR_ECHO, OPPOSITE_ECHO
    global ANIMATION_SPEED_PER_COVERAGE

    if not isinstance(data, dict):
        return False

    try:
        if "wheel_follow_speed" in data:
            SCROLL_SMOOTHING = clamp(float(data["wheel_follow_speed"]), 0.02, 0.40)
        if "color_wheel_start" in data:
            COLOR_WHEEL_START = clamp(float(data["color_wheel_start"]), 0.0, 1.0)
        if "color_wheel_travel" in data:
            COLOR_WHEEL_TRAVEL = clamp(float(data["color_wheel_travel"]), 0.0, 2.0)
        if "breathing_speed" in data:
            BREATH_SPEED_MULTIPLIER = clamp(float(data["breathing_speed"]), 0.25, 3.0)
        if "shimmer_strength" in data:
            BREATH_AMPLITUDE = clamp(float(data["shimmer_strength"]), 0.0, 1.0)
        if "minimum_brightness" in data:
            BASE_BRIGHTNESS = clamp(float(data["minimum_brightness"]), 0.0, 1.0)
        if "maximum_brightness" in data:
            MAX_BRIGHTNESS = clamp(float(data["maximum_brightness"]), 0.05, 1.0)
        if "neighbor_echo" in data:
            NEIGHBOR_ECHO = clamp(float(data["neighbor_echo"]), 0.0, 1.0)
        if "opposite_echo" in data:
            OPPOSITE_ECHO = clamp(float(data["opposite_echo"]), 0.0, 1.0)
        if "animation_speed_per_coverage" in data:
            ANIMATION_SPEED_PER_COVERAGE = clamp(float(data["animation_speed_per_coverage"]), 0.0, 10.0)
    except (TypeError, ValueError):
        return False

    if BASE_BRIGHTNESS > MAX_BRIGHTNESS:
        BASE_BRIGHTNESS = MAX_BRIGHTNESS

    return True


def load_saved_effect_settings():
    """Load the last saved preset once at WLED startup."""
    try:
        with open(SAVED_SETTINGS_PATH, "r") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False

    return apply_effect_settings(data)


def apply_live_control_messages():
    """Drain localhost UDP slider updates and apply them directly to animation variables."""
    while True:
        try:
            packet, _ = control_sock.recvfrom(4096)
        except BlockingIOError:
            break
        except OSError as e:
            print(f" Live control receive error: {e}")
            break

        try:
            data = json.loads(packet.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue

        apply_effect_settings(data)

def get_coverage():
    """Reads camera coverage from coverage.json."""
    try:
        with open("coverage.json", "r") as f:
            raw = json.load(f)
            return {k: apply_coverage_curve(min(1.0, float(raw.get(k, 0.0)) * COVERAGE_MULTIPLIER)) for k in STRIP_ORDER}
    except Exception:
        return {k: 0.0 for k in STRIP_ORDER}

def send_ddp_packet(strip_name, led_data):
    """Sends one strip's worth of LED data over UDP to WLED."""
    index = STRIP_INDEX[strip_name]
    offset = sum(LEDS_PER_STRIP_MAP[k] for k in STRIP_ORDER[:index]) * 3
    payload_len = len(led_data)
    header = bytearray([
        0x41, 0x01, 0x00, 0x00,
        (offset >> 24) & 0xFF, (offset >> 16) & 0xFF,
        (offset >> 8) & 0xFF, offset & 0xFF,
        (payload_len >> 8) & 0xFF, payload_len & 0xFF
    ])
    try:
        sock.sendto(header + bytearray(led_data), (WLED_IP, WLED_PORT))
    except OSError as e:
        print(f" WLED send error: {e}")
        time.sleep(1)

# ================================
# MAIN LOOP
# ================================

# Setup
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

control_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
control_sock.bind((CONTROL_HOST, CONTROL_PORT))
control_sock.setblocking(False)
print(f" Live tuning listening on udp://{CONTROL_HOST}:{CONTROL_PORT}")
if load_saved_effect_settings():
    print(f" Loaded saved tuning preset: {SAVED_SETTINGS_PATH}")
else:
    print(" No saved tuning preset yet; using built-in defaults.")
wheel = generate_color_wheel()
max_offset = len(wheel) - 240
scroll_offsets = {k: 0.0 for k in STRIP_ORDER}
previous_gradients = {k: [[0, 0, 0]] * LEDS_PER_STRIP_MAP[k] for k in STRIP_ORDER}
coverage = {k: 0.0 for k in STRIP_ORDER}
phase_accumulator = {k: 0.0 for k in STRIP_ORDER}
frame = 0
last_time = time.time()

# Animation Loop
while True:
    apply_live_control_messages()

    t_now = time.time()
    dt = t_now - last_time
    last_time = t_now

    # --- Read current presence/coverage
    raw_coverage = get_coverage()
    visual_coverage = raw_coverage.copy()

    dominant_strip = max(raw_coverage, key=raw_coverage.get)
    dominant_value = raw_coverage[dominant_strip]

    # --- Influence neighboring strips for smooth behavior
    for strip in STRIP_ORDER:
        if strip == dominant_strip:
            continue
        relation = DOMINANCE_RELATIONS[dominant_strip]
        influence = None
        if strip == relation["adjacent"]:
            influence = max(0.0, dominant_value - (1.0 - OPPOSITE_ECHO))
        elif strip in relation["neighbors"]:
            influence = max(0.0, dominant_value - (1.0 - NEIGHBOR_ECHO))
        if influence is not None and raw_coverage[strip] < influence:
            visual_coverage[strip] = influence

        echo = 0.05 * math.sin(2 * math.pi * (t_now + STRIP_INDEX[strip]))
        visual_coverage[strip] = max(0.0, min(1.0, visual_coverage[strip] + echo))

    # --- Animate each strip
    led_data_per_strip = {}

    for strip in STRIP_ORDER:
        count = LEDS_PER_STRIP_MAP[strip]
        prev_cov = coverage.get(strip, 0.0)
        target_cov = visual_coverage.get(strip, prev_cov)
        cov = prev_cov + (target_cov - prev_cov) * SCROLL_SMOOTHING
        coverage[strip] = cov

        # Coverage can now add speed to the existing motion without changing the
        # coverage value or the original response curve itself. At 0.0 this is
        # exactly the old behavior; at 1.0 full coverage doubles motion speed.
        coverage_motion_multiplier = 1.0 + (cov * ANIMATION_SPEED_PER_COVERAGE)
        dynamic_follow_speed = min(1.0, SCROLL_SMOOTHING * coverage_motion_multiplier)

        start_offset = COLOR_WHEEL_START * max_offset
        travel_offset = cov * max_offset * COLOR_WHEEL_TRAVEL
        scroll_offset = start_offset + travel_offset
        scroll_offsets[strip] += (scroll_offset - scroll_offsets[strip]) * (dynamic_follow_speed * dt * 30.0)
        scroll_offsets[strip] = max(0, min(scroll_offsets[strip], max_offset))
        target_gradient = get_gradient(wheel, scroll_offsets[strip], strip_name=strip, t=t_now)

        blended = blend_gradients(previous_gradients[strip], target_gradient, dynamic_follow_speed)
        previous_gradients[strip] = blended

        # --- Breathing shimmer calculation
        wavelength = 120
        wave_oscillation = 2.0
        wave_motion = math.sin(t_now * 0.5 + STRIP_INDEX[strip]) * wave_oscillation
        speed_factor = ease_in_out_quad(cov)
        breath_speed = (
            (MIN_BREATH_SPEED + (MAX_BREATH_SPEED - MIN_BREATH_SPEED) * speed_factor)
            * BREATH_SPEED_MULTIPLIER
            * coverage_motion_multiplier
        )
        phase_accumulator[strip] += breath_speed * dt

        led_data = []
        for i, color in enumerate(blended):
            shifted_index = i + wave_motion
            phase = (phase_accumulator[strip] + shifted_index / wavelength) * math.pi
            local_wave = (math.sin(phase) + 1) / 2
            eased_wave = ease_in_out_quad(local_wave)
            local_brightness = BASE_BRIGHTNESS + BREATH_AMPLITUDE * pow(eased_wave, GAMMA)
            local_brightness = min(MAX_BRIGHTNESS, local_brightness)
            scaled_color = [
                min(255, max(0, int(c * local_brightness)))
                for c in color
            ]
            led_data.extend(scaled_color)

        # --- Reverse LED data if needed (in case you wanna flip the indexes around)
        reversed_led_data = []
        for i in range(count):
            reversed_led_data.extend(led_data[-(i + 1) * 3: -i * 3 if i != 0 else None])

        led_data_per_strip[strip] = reversed_led_data

    # --- Send full frame to WLED
    for strip in STRIP_ORDER:
        send_ddp_packet(strip, led_data_per_strip[strip])

    # --- Debug output
    os.system('cls' if os.name == 'nt' else 'clear')
    print(f" Frame: {frame}")
    print(f" Dominant: {dominant_strip} ({dominant_value:.2f})")
    print(
        f" Live: follow={SCROLL_SMOOTHING:.3f} start={COLOR_WHEEL_START:.2f} "
        f"travel={COLOR_WHEEL_TRAVEL:.2f} breath={BREATH_SPEED_MULTIPLIER:.2f} "
        f"shimmer={BREATH_AMPLITUDE:.2f} min={BASE_BRIGHTNESS:.2f} max={MAX_BRIGHTNESS:.2f} "
        f"neighbor={NEIGHBOR_ECHO:.2f} opposite={OPPOSITE_ECHO:.2f} "
        f"coverage_speed=+{ANIMATION_SPEED_PER_COVERAGE * 100:.0f}%"
    )
    for k in STRIP_ORDER:
        print(f"{k:<6} → Raw: {raw_coverage[k]:.2f} | Infl: {visual_coverage[k]:.2f} | Smoothed: {coverage[k]:.2f} | Offset: {int(scroll_offsets[k])}")
    print("=" * 60)

    frame += 1

    # --- Frame Rate Control (sleep to maintain FPS)
    elapsed = time.time() - t_now
    sleep_time = max(0, (1.0 / FPS) - elapsed)
    time.sleep(sleep_time)
