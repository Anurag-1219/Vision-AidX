# Vision-AidX

An assistive vision prototype that sees through a camera, speaks what is there, and remembers where it last saw things.

**[Live Demo](https://anurag-1219.github.io/Vision-AidX/)** (lite browser version: object detection, English text reading, find item, voice commands)

## Features (full version)

- Object detection with position (YOLOv8)
- Text reading (EasyOCR)
- "Find my item" memory: where an object was last seen
- Scene description with a local vision model through Ollama (experimental)
- English and Hindi output
- Voice commands
- Voice-triggered SOS call with an 8 second cancel window (Twilio)
- Dockerized backend with a GitHub Actions build and health check

## Tech stack

Python, FastAPI, YOLOv8, OpenCV, EasyOCR, Ollama, Twilio, HTML/JavaScript, Docker. The live demo uses TensorFlow.js and Tesseract.js.

## Run locally

Backend (Python 3.11):

```bash
pip install -r requirements.txt
uvicorn main_v3:app --host 127.0.0.1 --port 8080
```

Frontend, in a second terminal:

```bash
cd simple
python -m http.server 5500 --bind 127.0.0.1
```

Open http://127.0.0.1:5500 and allow camera and microphone access.

Scene description also needs Ollama: `ollama pull moondream`

## SOS setup

Set these environment variables before starting the backend. Never commit them.

```
TWILIO_SID
TWILIO_TOKEN
TWILIO_FROM
SOS_TO
```

## Docker

```bash
docker build -t vision-aidx .
docker run -p 8080:8080 vision-aidx
```

## Limitations

- This is a prototype. Do not rely on it for safety or navigation.
- Hindi translation and browser voice recognition need internet.
- The SOS endpoint has no authentication, so do not expose the backend publicly.
- A Twilio trial account plays Twilio's sample message, not a custom one.
- Currency recognition is not reliable yet.

## Future work

Trained currency classifier, persistent memory, conversational follow-up questions, and a mobile app.
