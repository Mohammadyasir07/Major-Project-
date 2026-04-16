# Voice Health AI System

## Features
- Real-time voice detection
- ML-based classification
- Health analysis (risk + advice)

## Setup

pip install -r requirements.txt

## Train model
1. Create the dataset folders:
   - `data/healthy`
   - `data/stress`
2. Add audio files to each folder.
3. Run:
   `python train_model.py`

## Run server
uvicorn app:app --reload

## Run frontend
Open index.html

## Notes
- Use Chrome browser
- Allow microphone
- Use .wav audio