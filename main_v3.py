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
from deep_translator import MyMemoryTranslator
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
yolo_model = YOLO("yolov8m.pt")

print("Loading EasyOCR...")
ocr_reader = easyocr.Reader(["en"], gpu=False)

OLLAMA_MODEL = "moondream:latest"

memory: dict[str, str] = {}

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


def translate_to_hindi(text: str) -> str:
    try:
        return MyMemoryTranslator(source="en-GB", target="hi-IN").translate(text)
    except Exception as e:
        print(f"Translation error: {e}")
        return text


def maybe_translate(text: str, lang: str) -> str:
    if lang == "hi":
        return translate_to_hindi(text)
    return text


def call_ollama_safely(messages, max_attempts=3):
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
        return {"text": maybe_translate(highest_risk_warning, payload.lang), "urgent": is_urgent}
    if not descriptions:
        text = "No clear objects or obstacles detected nearby."
        return {"text": maybe_translate(text, payload.lang), "urgent": False}
    text = "I see " + ", and ".join(descriptions) + "."
    return {"text": maybe_translate(text, payload.lang), "urgent": False}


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
        text = "No clear text detected in front of the camera."
        return {"text": maybe_translate(text, payload.lang)}

    raw_sentence = " ".join(valid_words)
    clean_text = re.sub(r"[^\w\s,.?!\'-]", "", raw_sentence)
    clean_text = re.sub(r"\s+", " ", clean_text).strip()
    text = f"The text says: {clean_text}"
    return {"text": maybe_translate(text, payload.lang)}


@app.post("/api/describe")
def describe_scene(payload: ImagePayload):
    clean_base64 = payload.image_base64.split(",")[-1]
    prompt = (
        "Describe what you see in this image in 3 full sentences for a visually "
        "impaired user. Say what is on the left, in the middle and on the right, with colors."
    )
    messages = [{"role": "user", "content": prompt, "images": [clean_base64]}]
    text = call_ollama_safely(messages)
    return {"text": maybe_translate(text, payload.lang)}


@app.post("/api/hazard_scan")
def hazard_scan(payload: ImagePayload):
    clean_base64 = payload.image_base64.split(",")[-1]
    prompt = (
        "You are a mobility safety assistant for a blind pedestrian. "
        "Examine the ground and path directly ahead VERY carefully. "
        "Look specifically for: staircases, steps (going up or down), "
        "curbs, potholes, uneven pavement, wet or muddy patches, or any "
        "sudden change in floor level. Even a single step counts as a "
        "hazard. If you see ANY of these, respond with a short warning "
        "like 'Steps ahead, be careful' or 'Uneven ground, walk slowly'. "
        "Only if the ground is completely flat and smooth with nothing "
        "unusual, respond with exactly: Path is clear."
    )
    messages = [{"role": "user", "content": prompt, "images": [clean_base64]}]
    text = call_ollama_safely(messages)

    is_clear = text.strip().lower() == "path is clear."
    translated = maybe_translate(text, payload.lang)
    return {"text": translated, "is_clear": is_clear}


@app.post("/api/currency")
def currency_scan(payload: ImagePayload):
    try:
        frame = decode_base64_image(payload.image_base64)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Bad image data: {e}")

    results = ocr_reader.readtext(frame, allowlist="0123456789", mag_ratio=2)

    known_denominations = ["10", "20", "50", "100", "200", "500", "2000"]
    found = []
    for bbox, text, conf in results:
        cleaned = text.strip().replace(",", "")
        if conf > 0.05 and (m := __import__("re").fullmatch(r"\D{0,3}([27](?=[125]00))?(500|200|100|50|20|10)\D{0,3}", cleaned)):
            found.append(m.group(2))

    if not found:
        text = "No currency note detected clearly. Read: " + " | ".join(t for _, t, c in results)
        return {"text": maybe_translate(text, payload.lang)}

    amount = found[0]
    text = f"This looks like a {amount} rupee note."
    return {"text": maybe_translate(text, payload.lang)}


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








@app.post("/api/sos")
def sos_call():
    import os, requests
    sid = os.environ["TWILIO_SID"]
    r = requests.post(f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Calls.json",
        auth=(sid, os.environ["TWILIO_TOKEN"]),
        data={"To": os.environ["SOS_TO"], "From": os.environ["TWILIO_FROM"],
              "Url": "https://webhooks.twilio.com/v1/Voice/Template/voice_text_to_speech"},
        timeout=15)
    print(r.status_code, r.text)
    return {"ok": r.ok}

