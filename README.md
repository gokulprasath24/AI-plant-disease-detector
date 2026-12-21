# PlantCare AI

A responsive dark botanical-themed plant health screening website. The frontend is published with GitHub Pages; the Python API is a separate service.

## Live website (frontend)
Enable GitHub Pages in **Settings → Pages** and choose **Deploy from a branch**, branch **main**, folder **/(root)**. The site will be available at:

https://gokulprasath24.github.io/AI-plant-disease-detector/

## Run the AI backend locally
Requires Python 3.10 or 3.11.

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app:app --reload
```

Open http://127.0.0.1:8000. The API accepts JPG/JPEG/PNG/WEBP images and MP4/MOV/AVI videos (up to 50 MB); video analysis samples up to five frames.

## Enable predictions
The app intentionally does not invent predictions. Add these files to the backend folder:
- `model.keras` — a trained TensorFlow/Keras image classifier.
- `class_names.json` — JSON array of labels in exactly the same order as the model output classes.

See `class_names.example.json` for the expected label-file format. The current preprocessing resizes images to 224×224 and scales pixels to 0–1; adapt it if your model uses different preprocessing.

## Important limitations
- GitHub Pages hosts static files only. It cannot run FastAPI, TensorFlow, or OpenCV. Image/video analysis works only when the backend is separately deployed and the frontend's API URL is configured for that deployment.
- The included starter does not contain a trained model, so predictions are not enabled yet.
- Predictions are screening suggestions, not confirmed diagnoses. A softmax confidence score is not proof of correctness. Validate with real field photos and add an unknown/low-confidence path before real-world use.
- Treatment guidance is intentionally general. Confirm crop-specific and region-specific actions with a qualified local agricultural extension officer; do not choose pesticides or doses based only on an AI result.
- Before public deployment, add HTTPS, upload scanning, rate limits, privacy/retention controls, and suitable hosting.

## Project structure
```text
index.html
static/
  index.html
  styles.css
  app.js
app.py
requirements.txt
class_names.example.json
```
