from pathlib import Path
import json
import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
import io

BASE = Path(__file__).parent
MODEL_PATH = BASE / "model.keras"
LABELS_PATH = BASE / "class_names.json"
app = FastAPI(title="PlantCare AI")
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")

model = None
class_names = []
try:
    import tensorflow as tf
    if MODEL_PATH.exists() and LABELS_PATH.exists():
        model = tf.keras.models.load_model(MODEL_PATH)
        class_names = json.loads(LABELS_PATH.read_text())
except Exception as exc:
    print("AI model not loaded:", exc)

GUIDES = {
    "healthy": {
        "summary": "No disease was confidently identified in the submitted sample.",
        "actions": ["Continue regular monitoring.", "Water at the soil level and avoid prolonged leaf wetness.", "Keep tools clean and provide suitable spacing and airflow."]
    },
    "default": {
        "summary": "This is an AI prediction, not a confirmed diagnosis. Similar symptoms can have different causes.",
        "actions": ["Isolate visibly affected plants where practical and avoid handling healthy plants immediately afterward.", "Remove fallen or severely affected plant material using clean tools; dispose of it according to local guidance.", "Avoid overhead watering and improve airflow where appropriate.", "Check the crop, symptoms, and local conditions with a qualified agricultural extension officer before choosing any treatment."]
    }
}

def advice_for(label):
    if "healthy" in label.lower():
        return GUIDES["healthy"]
    return GUIDES["default"]

def predict_array(arr):
    if model is None or not class_names:
        raise HTTPException(status_code=503, detail="AI model is not installed yet. Add model.keras and class_names.json as described in README.")
    img = Image.fromarray(arr).convert("RGB").resize((224, 224))
    x = np.asarray(img, dtype=np.float32) / 255.0
    pred = model.predict(np.expand_dims(x, 0), verbose=0)[0]
    idx = int(np.argmax(pred))
    return {"disease": class_names[idx], "confidence": round(float(pred[idx]) * 100, 1)}

@app.get("/", response_class=HTMLResponse)
def home():
    return (BASE / "static" / "index.html").read_text()

@app.get("/api/status")
def status():
    return {"model_ready": model is not None, "message": "Model ready" if model is not None else "Model files not installed"}

@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)):
    name = (file.filename or "").lower()
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(data) > 50 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File is larger than 50 MB.")
    results = []
    if name.endswith((".jpg", ".jpeg", ".png", ".webp")):
        try:
            arr = np.array(Image.open(io.BytesIO(data)).convert("RGB"))
        except Exception:
            raise HTTPException(status_code=400, detail="Could not read this image.")
        results.append(predict_array(arr))
    elif name.endswith((".mp4", ".mov", ".avi", ".mkv")):
        temp = BASE / "_upload_video"
        temp.write_bytes(data)
        cap = cv2.VideoCapture(str(temp))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if not cap.isOpened() or total == 0:
            cap.release()
            temp.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="Could not read this video.")
        positions = np.linspace(0, max(total - 1, 0), min(5, total), dtype=int)
        for pos in positions:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(pos))
            ok, frame = cap.read()
            if ok:
                results.append(predict_array(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        cap.release()
        temp.unlink(missing_ok=True)
        if not results:
            raise HTTPException(status_code=400, detail="No readable frames found in the video.")
    else:
        raise HTTPException(status_code=415, detail="Upload a JPG, PNG, WEBP image or MP4, MOV, AVI video.")
    labels = [r["disease"] for r in results]
    chosen = max(set(labels), key=labels.count)
    matching = [r["confidence"] for r in results if r["disease"] == chosen]
    return {
        "disease": chosen,
        "confidence": round(sum(matching) / len(matching), 1),
        "frames_analyzed": len(results),
        "frame_results": results,
        "guidance": advice_for(chosen),
        "disclaimer": "AI screening only. Not a confirmed diagnosis or a substitute for local agricultural advice."
    }
