import os
import numpy as np
from tensorflow.keras.models import load_model

MODEL_PATH = os.path.join("model", "voice_model.h5")
model = None

def get_model():
    global model
    if model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model file not found: {MODEL_PATH}. Run train_model.py to generate it."
            )
        model = load_model(MODEL_PATH)
    return model


def predict(features):
    model = get_model()
    features = features.reshape(1, -1)
    pred = model.predict(features)

    classes = ["Healthy", "Stress"]
    return classes[np.argmax(pred)], float(np.max(pred)) * 100