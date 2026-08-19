"""
VisionAid X — FastAPI Backend (main_v3.py)
"""

import re
import time
import base64
import threading

import cv2
import numpy as np
import easyocr
import ollama
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from ultralytics import YOLO


app = FastAPI(title="VisionAid X Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

print("Loading YOLOv8 model...")
yolo_model = YOLO("yolov8n.pt")

print("Loading EasyOCR...")
ocr_reader = easyocr.Reader(["en"], gpu=False)

OLLAMA_MODEL = "moondream:latest"

memory: dict[str, str] = {}

# Only one request to Ollama at a time. Running two VLM calls
# concurrently (e.g. background hazard-scan + a manual button press)
# was causing "connection forcibly closed" errors on Windows.
ollama_lock = threading.Lock()


class ImagePayload(BaseModel):
    image_base64: str
    lang: str = "en"


class FindPayload(BaseModel):
    item: str


def decode_base64_image(image_base64: str):
    encoded_data = image_base64.split(",")[-1]
    nparr = np.frombuffer(base64.b64decode(encoded_data), np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Could not decode image data.")
    return frame


def get_spatial_info(box, img_width, img_height):
    x1, y1, x2, y2 = box
    box_width = x2 - x1
    box_height = y2 - y1
    center_x = (x1 + x2) / 2

    if center_x < img_width / 3:
        position = "on your left"
    elif center_x > (2 * img_width) / 3:
        position = "on your right"
    else:
        position = "in front of you"

    box_area_ratio = (box_width * box_height) / (img_width * img_height)
    if box_area_ratio > 0.15:
        distance = "very close"
    elif box_area_ratio > 0.03:
        distance = "nearby"
    else:
        distance = "at a distance"

    return position, distance


def evaluate_safety_risk(label, distance, position):
    high_risk = ["car", "truck", "bus", "motorbike", "bicycle", "fire hydrant", "stop sign"]
    medium_risk = ["chair", "couch", "bed", "dining table", "door", "stairs", "person"]

    if label in high_risk and distance in ["very close", "nearby"]:
        return "HIGH", f"DANGER! Moving {label} {distance} {position}. Move away immediately!"
    elif label in medium_risk and position == "in front of you" and distance == "very close":
        return "MEDIUM", f"Caution! {label} very close in front of you. Watch your step."
    return "LOW", None


def lang_instruction(lang: str) -> str:
    if lang == "hi":
        return " Respond ONLY in Hindi (Devanagari script), not English."
    return ""


def call_ollama_safely(messages, max_attempts=3):
    """Runs an Ollama chat request with a lock (no concurrent calls)
    and retries with a short delay if the connection drops."""
    last_error = None
    for attempt in range(max_attempts):
        try:
            with ollama_lock:
                response = ollama.chat(model=OLLAMA_MODEL, messages=messages)
            return response["message"]["content"].strip()
        except Exception as e:
            last_error = e
            print(f"Ollama error (attempt {attempt + 1}/{max_attempts}): {e}")
            time.sleep(1.5)
    raise HTTPException(status_code=500, detail=f"Ollama failed after {max_attempts} attempts: {last_error}")


@app.get("/")
def read_root():
    return {"status": "VisionAid X API is running successfully!"}


@app.post("/api/detect")
def detect_objects(payload: ImagePayload):
    try:
        frame = decode_base64_image(payload.image_base64)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Bad image data: {e}")

    img_height, img_width = frame.shape[:2]
    results = yolo_model(frame, conf=0.25, verbose=False)

    descriptions = []
    highest_risk_warning = None
    is_urgent = False

    for r in results:
        for box in r.boxes:
            class_id = int(box.cls[0])
            label = yolo_model.names[class_id]
            coords = box.xyxy[0].tolist()

            position, distance = get_spatial_info(coords, img_width, img_height)
            desc_str = f"{distance} {position}"
            descriptions.append(f"{label} {desc_str}")
            memory[label] = desc_str

            risk_level, warning_msg = evaluate_safety_risk(label, distance, position)
            if risk_level == "HIGH":
                highest_risk_warning = warning_msg
                is_urgent = True
                break
            elif risk_level == "MEDIUM" and not highest_risk_warning:
                highest_risk_warning = warning_msg
        if is_urgent:
            break

    if highest_risk_warning:
        return {"text": highest_risk_warning, "urgent": is_urgent}
    if not descriptions:
        return {"text": "No clear objects or obstacles detected nearby.", "urgent": False}
    return {"text": "I see " + ", and ".join(descriptions) + ".", "urgent": False}


@app.post("/api/ocr")
def read_text(payload: ImagePayload):
    try:
        frame = decode_base64_image(payload.image_base64)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Bad image data: {e}")

    results = ocr_reader.readtext(frame)
    valid_words = [
        text.strip()
        for (bbox, text, conf) in results
        if conf > 0.5 and len(text.strip()) > 1 and not text.strip().isdigit()
    ]

    if not valid_words:
        return {"text": "No clear text detected in front of the camera."}

    raw_sentence = " ".join(valid_words)
    clean_text = re.sub(r"[^\w\s,.?!\'-]", "", raw_sentence)
    clean_text = re.sub(r"\s+", " ", clean_text).strip()
    return {"text": f"The text says: {clean_text}"}


@app.post("/api/describe")
def describe_scene(payload: ImagePayload):
    clean_base64 = payload.image_base64.split(",")[-1]
    prompt = (
        "Describe what you see in this image concisely for a visually "
        "impaired user. Mention key objects and spatial arrangement."
        + lang_instruction(payload.lang)
    )
    messages = [{"role": "user", "content": prompt, "images": [clean_base64]}]
    text = call_ollama_safely(messages)
    return {"text": text}


@app.post("/api/hazard_scan")
def hazard_scan(payload: ImagePayload):
    clean_base64 = payload.image_base64.split(",")[-1]
    prompt = (
        "You are a walking safety guide for a blind person using a "
        "chest-mounted camera. Look at the path ahead and warn about any "
        "hazards: stairs or steps, holes, uneven or muddy ground, curbs, "
        "obstacles, or low-hanging objects. Reply in ONE short, urgent "
        "sentence. If the path looks clear and safe, reply with exactly: "
        "Path is clear." + lang_instruction(payload.lang)
    )
    messages = [{"role": "user", "content": prompt, "images": [clean_base64]}]
    text = call_ollama_safely(messages)
    return {"text": text}


@app.post("/api/currency")
def currency_scan(payload: ImagePayload):
    clean_base64 = payload.image_base64.split(",")[-1]
    prompt = (
        "Look very closely at this image. If there is any Indian currency "
        "banknote or coin visible, identify its denomination (for example "
        "10, 20, 50, 100, 200, 500 rupees). Reply with ONLY the "
        "denomination, like '500 rupee note'. If you are not confident or "
        "no currency is visible, reply with exactly: No currency detected."
        + lang_instruction(payload.lang)
    )
    messages = [{"role": "user", "content": prompt, "images": [clean_base64]}]
    text = call_ollama_safely(messages)
    return {"text": text}


@app.post("/api/find")
def find_item(payload: FindPayload):
    query = payload.item.lower().strip()
    if not query:
        raise HTTPException(status_code=400, detail="Please specify an item to search for.")

    for obj, desc in memory.items():
        if query in obj or obj in query:
            return {"text": f"Your {obj} was last seen {desc}."}
    return {"text": f"I haven't seen any {query} recently."}


@app.get("/api/memory")
def view_memory():
    return {"memory": memory}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
