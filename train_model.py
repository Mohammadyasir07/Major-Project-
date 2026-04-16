import os
import numpy as np
from audio_processor import load_audio
from feature_extractor import extract_features
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

DATASET = "data"

if not os.path.isdir(DATASET):
    os.makedirs(os.path.join(DATASET, "healthy"), exist_ok=True)
    os.makedirs(os.path.join(DATASET, "stress"), exist_ok=True)
    raise FileNotFoundError(
        f"Dataset directory not found: {DATASET}.\n"
        f"Created skeleton folders:\n"
        f"  {DATASET}/healthy\n"
        f"  {DATASET}/stress\n"
        "Add audio files into these folders and rerun train_model.py."
    )

X, y = [], []

labels = {"healthy": 0, "stress": 1}

for label in labels:
    folder = os.path.join(DATASET, label)
    if not os.path.isdir(folder):
        raise FileNotFoundError(
            f"Label folder not found: {folder}.\n"
            f"Create '{folder}' and add audio files for the '{label}' class."
        )

    files = [file for file in os.listdir(folder) if os.path.isfile(os.path.join(folder, file))]
    if not files:
        raise FileNotFoundError(
            f"No audio files found in {folder}.\n"
            "Add .wav files to train the model."
        )

    for file in files:
        path = os.path.join(folder, file)

        audio, sr = load_audio(path)
        features = extract_features(audio, sr)

        X.append(features)
        y.append(labels[label])

X = np.array(X)
y = np.array(y)

model = Sequential([
    Dense(128, activation='relu', input_shape=(40,)),
    Dense(64, activation='relu'),
    Dense(2, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.fit(X, y, epochs=20)

os.makedirs("model", exist_ok=True)
model.save("model/voice_model.h5")

print("Model trained successfully")