import io
import subprocess
from threading import Condition
from flask import Flask, Response, request, jsonify, render_template
from picamera2 import Picamera2
from picamera2.encoders import MJPEGEncoder
from picamera2.outputs import FileOutput

from detector import start_detectors, get_current_letter, get_camera_info


app = Flask(__name__)


class StreamingOutput(io.BufferedIOBase):
    def __init__(self):
        self.frame = None
        self.condition = Condition()
        self.raw_frame = None
        self.frame_id = 0

    def write(self, buffer):
        if buffer.startswith(b"\xff\xd8"):
            with self.condition:
                self.raw_frame = buffer
                self.frame_id += 1
                self.condition.notify_all()
        return len(buffer)


def start_camera(camera_number):
    output = StreamingOutput()

    try:
        camera = Picamera2(camera_num=camera_number)
        camera.configure(
            camera.create_video_configuration(
                main={
                    "size": (640, 360),
                    "format": "RGB888"
                }
            )
        )
        camera.start_recording(MJPEGEncoder(bitrate=4_000_000), FileOutput(output))
        print(f"Camera {camera_number} started")
        return camera, output

    except Exception as error:
        print(f"Camera {camera_number} unavailable: {error}")
        return None, output


camera0, output0 = start_camera(0)
camera1, output1 = start_camera(1)
start_detectors(output0, output1)


def generate_frames(output):
    while True:
        with output.condition:
            output.condition.wait()
            frame = output.frame

        if frame is not None:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + frame
                + b"\r\n"
            )


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed/0")
def video_feed_0():
    if camera0 is None:
        return "CAM0 is not available", 503

    return Response(
        generate_frames(output0),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/video_feed/1")
def video_feed_1():
    if camera1 is None:
        return "CAM1 is not available", 503

    return Response(
        generate_frames(output1),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )

@app.route("/power/<action>", methods=["POST"])
def power_control(action):
    if action not in ("poweroff", "reboot"):
        return "Invalid action", 400

    if request.headers.get("X-Pi-Control") != "1":
        return "Request denied", 403

    result = subprocess.run(
        [
            "/usr/bin/sudo", "-n",
            "/usr/bin/systemctl", "--no-block", action
        ],
        capture_output=True,
        text=True,
        timeout=10
    )

    if result.returncode != 0:
        app.logger.error(result.stderr)
        return "Power command failed", 500

    return "Shutting down..." if action == "poweroff" else "Rebooting..."


@app.route("/led-state")
def led_state():
    return jsonify(state=get_current_letter())

@app.route("/camera-info")
def camera_info():
    return jsonify(get_camera_info())

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, threaded=True)