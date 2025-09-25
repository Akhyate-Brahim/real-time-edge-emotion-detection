import os
from flask import Flask, Response, jsonify
from dotenv import load_dotenv

from .video.streamer import VideoStreamer


def create_app() -> Flask:
    load_dotenv()

    app = Flask(__name__)

    model_path = os.getenv("MODEL_PATH")
    providers = [p.strip() for p in os.getenv("EXECUTION_PROVIDERS", "CPUExecutionProvider").split(",")]
    camera_index = int(os.getenv("CAMERA_INDEX", "0"))

    streamer = VideoStreamer(model_path=model_path, providers=providers, camera_index=camera_index)

    @app.get("/")
    def index():
        return jsonify({
            "status": "ok",
            "model_loaded": streamer.model.loaded,
            "providers": streamer.model.providers,
        })

    @app.get("/video_feed")
    def video_feed():
        return Response(streamer.frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

    return app
