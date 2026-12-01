import io
from threading import Condition
from flask import Flask, Response
from picamera2 import Picamera2
from picamera2.encoders import MJPEGEncoder
from picamera2.outputs import FileOutput

from detector import start_detectors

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
                    "size": (960, 540),
                    "format": "RGB888"
                }
            )
        )
        camera.start_recording(MJPEGEncoder(), FileOutput(output))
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
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Humanimal Cameras</title>

        <style>
            * {
                box-sizing: border-box;
            }

            html {
                height: 100%;
            }

            body {
                margin: 0;
                height: 100vh;
                height: 100dvh;
                overflow: hidden;
                padding: 8px;
                background: #111;
                color: white;
                font-family: Arial, sans-serif;

                display: grid;
                grid-template-columns: minmax(0, 2fr) minmax(0, 1fr);
                grid-template-rows: minmax(0, 1fr);
                gap: 8px;
            }

            .camera-area {
                min-width: 0;
                min-height: 0;
                display: grid;
                grid-template-rows: repeat(2, minmax(0, 1fr));
                gap: 8px;
            }

            .camera-box {
                position: relative;
                min-width: 0;
                min-height: 0;
                overflow: hidden;
                background: #222;
                border: 2px solid #444;
                border-radius: 8px;
            }

            .camera-box img {
                position: absolute;
                inset: 0;
                width: 100%;
                height: 100%;
                object-fit: cover;
            }

            .camera-label {
                position: absolute;
                top: 8px;
                left: 8px;
                z-index: 2;
                background: rgba(0, 0, 0, 0.7);
                padding: 6px 10px;
                border-radius: 5px;
            }

            .blank-area {
                min-width: 0;
                min-height: 0;
                border: 2px dashed #555;
                border-radius: 8px;
                display: flex;
                justify-content: center;
                align-items: center;
                text-align: center;
                color: #777;
                padding: 12px;
            }
        </style>
    </head>

    <body>
        <div class="camera-area">

            <div class="camera-box">
                <div class="camera-label">CAM0</div>
                <img src="/video_feed/0">
            </div>

            <div class="camera-box">
                <div class="camera-label">CAM1</div>
                <img src="/video_feed/1">
            </div>

        </div>

        <div class="blank-area">
            Space reserved for your other features
        </div>
    </body>
    </html>
    """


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


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, threaded=True)