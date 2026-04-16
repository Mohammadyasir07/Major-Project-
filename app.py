from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import shutil, os

from audio_processor import load_audio
from feature_extractor import extract_features
from voice_classifier import predict
from health_analyzer import analyze_health

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs("temp", exist_ok=True)

@app.post("/predict")
async def predict_audio(file: UploadFile = File(...)):
    file_path = f"temp/{file.filename}"

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        audio, sr = load_audio(file_path)
        features = extract_features(audio, sr)

        prediction, confidence = predict(features)
        health = analyze_health(prediction, confidence)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        if os.path.exists(file_path):
            os.remove(file_path)

    return {
        "prediction": prediction,
        "confidence": round(confidence, 2),
        "risk_level": health["risk_level"],
        "advice": health["advice"]
    }