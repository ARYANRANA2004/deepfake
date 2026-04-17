from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
import shutil
import os
import torch
import torch.nn.functional as F
import numpy as np

from modeling import load_model
from processor_deepfake import DeepFakeProcessor

app = FastAPI()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = load_model().to(device)
processor = DeepFakeProcessor()

app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/", response_class=HTMLResponse)
def serve_home():
    with open("static/index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    temp_path = f"temp_{file.filename}"

    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    inputs = processor(video_path=temp_path)
    frames = inputs["pixel_values"].to(device)

    with torch.no_grad():
        _, outputs = model(frames)
        probs = F.softmax(outputs, dim=1).cpu().numpy()[0]

    fake_prob = float(probs[0]) * 100
    real_prob = float(probs[1]) * 100

    os.remove(temp_path)

    return {
        "prediction": "REAL" if real_prob > fake_prob else "FAKE",
        "fake_probability": round(fake_prob, 2),
        "real_probability": round(real_prob, 2)
    }
