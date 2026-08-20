@echo off
echo Starting VisionAid X Backend...
start "VisionAid X Backend" cmd /k "cd /d D:\Vision-AidX && venv311\Scripts\activate && uvicorn main_v3:app --host 127.0.0.1 --port 8080 --reload"

timeout /t 5

echo Starting VisionAid X Frontend...
start "VisionAid X Frontend" cmd /k "cd /d D:\Vision-AidX && npm run dev"

echo Both servers starting. Check the two new windows.
pause