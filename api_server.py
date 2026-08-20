"""
VisionAid X — Web API Server

This is a small local web server that lets the browser-based UI
(the React app) talk to our REAL Python AI backend (YOLO, EasyOCR,
Ollama) instead of using fake/mock responses.

How it fits together:
    React web app (browser)
        |  (sends a request like "detect this")
    api_server.py  <-- THIS FILE (a local web server)
        |  (calls the real functions)
    main_v3.py  (YOLO, EasyOCR, Ollama — the actual AI)

Run:
    python api_server.py

Then the web UI (running separately via `npm run dev`) will be able
to reach this server at http://localhost:5000
"""

from flask import Flask, jsonify, request
from flask_cors import CORS

# Reuse everything we already built and tested in main_v3.py —
# we are NOT rewriting the AI logic, just calling it from a web server
# instead of a voice-command loop.
from main_v3 import (
    capture_frame,
    run_ocr,
    run_safety_and_spatial_detection,
    run_vlm,
    VisionMemory,
)
from ultralytics import YOLO
import easyocr


app = Flask(__name__)
CORS(app)  # allows the browser (different port) to call this server

print("Loading YOLOv8 model...")
yolo_model = YOLO("yolov8n.pt")

print("Loading EasyOCR...")
ocr_reader = easyocr.Reader(["en"], gpu=False)

# Memory persists as long as this server keeps running
memory_manager = VisionMemory()

print("VisionAid X API server ready.")


@app.route("/api/detect", methods=["GET"])
def api_detect():
    if not capture_frame("captured_scene.jpg"):
        return jsonify({"text": "Failed to capture image from camera.", "urgent": False}), 500

    message, urgent = run_safety_and_spatial_detection(
        yolo_model, memory_manager, "captured_scene.jpg"
    )
    return jsonify({"text": message, "urgent": urgent})


@app.route("/api/ocr", methods=["GET"])
def api_ocr():
    if not capture_frame("captured_scene.jpg"):
        return jsonify({"text": "Failed to capture image from camera."}), 500

    text_out = run_ocr(ocr_reader, "captured_scene.jpg")
    return jsonify({"text": f"The text says: {text_out}"})


@app.route("/api/describe", methods=["GET"])
def api_describe():
    if not capture_frame("captured_scene.jpg"):
        return jsonify({"text": "Failed to capture image from camera."}), 500

    desc_out = run_vlm("captured_scene.jpg")
    return jsonify({"text": desc_out})


@app.route("/api/find", methods=["GET"])
def api_find():
    # The web UI sends the item name as a query parameter, e.g.
    # /api/find?item=phone
    item = request.args.get("item", "").strip()
    if not item:
        return jsonify({"text": "Please specify an item to search for."}), 400

    result = memory_manager.recall(item)
    return jsonify({"text": result})


if __name__ == "__main__":
    # host="0.0.0.0" so it's reachable, port 5000 is the default we'll
    # point the web UI at
    app.run(host="0.0.0.0", port=5000, debug=False)
