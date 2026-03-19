import numpy as np
import torch
import cv2
from PIL import Image
from transformers import ViTImageProcessor, ViTForImageClassification
from fastapi import FastAPI, UploadFile
from fastapi.middleware.cors import CORSMiddleware
# import ollama
# import os
# from dotenv import load_dotenv

# -------------------------
# Labels. Total of 14 unique crops: Apple, Blueberry, Cherry, Corn, Grape, Orange, Peach, Bell Pepper, Potato, Raspberry, Soybean, Squash, Strawberry, Tomato
# -------------------------
PLANT_VILLAGE_LABELS = {
    0: "Apple: Scab", 1: "Apple: Black rot", 2: "Apple: Cedar apple rust", 3: "Apple: healthy",
    4: "Blueberry: healthy", 5: "Cherry: healthy", 6: "Cherry: Powdery mildew",
    7: "Corn: Cercospora leaf spot (Gray leaf spot)", 8: "Corn: Common rust",
    9: "Corn: Northern Leaf Blight", 10: "Corn: healthy",
    11: "Grape: Black rot", 12: "Grape: Esca (Black Measles)", 13: "Grape: Leaf blight (Isariopsis)", 14: "Grape: healthy",
    15: "Orange: Haunglongbing (Citrus greening)", 16: "Peach: Bacterial spot", 17: "Peach: healthy",
    18: "Pepper, bell: Bacterial spot", 19: "Pepper, bell: healthy",
    20: "Potato: Early blight", 21: "Potato: Late blight", 22: "Potato: healthy",
    23: "Raspberry: healthy", 24: "Soybean: healthy", 25: "Squash: Powdery mildew",
    26: "Strawberry: Leaf scorch", 27: "Strawberry: healthy",
    28: "Tomato: Bacterial spot", 29: "Tomato: Early blight", 30: "Tomato: Late blight",
    31: "Tomato: Leaf Mold", 32: "Tomato: Septoria leaf spot",
    33: "Tomato: Spider mites (Two-spotted spider mite)",
    34: "Tomato: Target Spot", 35: "Tomato: Yellow Leaf Curl Virus",
    36: "Tomato: Mosaic virus", 37: "Tomato: healthy"
}


# -------------------------
# Image preprocessing, a sub-function be used within get_plant_prediction
# -------------------------
def auto_crop_leaf(image_bytes):
    
    # convert raw bytes to numpy array
    file_bytes = np.frombuffer(image_bytes, np.uint8)

    # decode image using OpenCV (finalize into an image array from a numpy array)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if img is None:
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)

    margin = 20
    crop = img[
        max(0, y - margin): y + h + margin,
        max(0, x - margin): x + w + margin
    ]

    mask_crop = mask[
        max(0, y - margin): y + h + margin,
        max(0, x - margin): x + w + margin
    ]

    black_bg = cv2.bitwise_and(crop, crop, mask=mask_crop)
    
    return Image.fromarray(cv2.cvtColor(black_bg, cv2.COLOR_BGR2RGB))



MODEL_ID = "ahmed792002/vit-plant-classification"
# processor = ViTImageProcessor.from_pretrained(MODEL_ID)
# model = ViTForImageClassification.from_pretrained(MODEL_ID)
# model.config.id2label = PLANT_VILLAGE_LABELS

processor = None
model = None

def load_model():
    global processor, model
    if model is None:
        processor = ViTImageProcessor.from_pretrained(MODEL_ID)
        model = ViTForImageClassification.from_pretrained(MODEL_ID)
        model.config.id2label = PLANT_VILLAGE_LABELS
        model.eval()



# -------------------------
# Prediction
# -------------------------
def get_plant_prediction(image_bytes):
    image = auto_crop_leaf(image_bytes)
    
    inputs = processor(images=image, return_tensors="pt")

    with torch.no_grad():
        logits = model(**inputs).logits

    probs = torch.nn.functional.softmax(logits, dim=-1)
    pred_idx = probs.argmax(-1).item()

    pred_label = model.config.id2label[pred_idx]
    confidence = probs[0, pred_idx].item()

    return pred_label, confidence


# -------------------------
# Run Options (farmer simulation or random selection)
# ------------------------- 
def predict_image():
    # Simulate farmer uploading an image that they took
    image_path = 'C:/Users/TESTUSER/Desktop/CO-OP/M2M Tech/RnD/Crop Disease Treatment PDFs and Images/Farmer Images/0 - Apple Scab/10_31_2023.JPG'

    with open(image_path, "rb") as f:
        image_bytes = f.read()

    pred_label, confidence = get_plant_prediction(image_bytes)


    print(f"IMAGE:      {image_path}")
    print(f"CONFIDENCE: {confidence:.2%}")
    # Image.open(image_path).show()

    print(f"PREDICTED:  {pred_label}")
    return pred_label



app = FastAPI()

# origins = [
#     "http://localhost:8080",
# ]

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Health check
@app.get("/")
def root():
    return {"status": "ok"}


# Localhost: uvicorn example_model_PlantVillage_Dataset:app --reload
# Railway command: uvicorn example_model_PlantVillage_Dataset:app --host 0.0.0.0 --port $PORT
@app.post("/predict")
async def predict(file: UploadFile):
    load_model()
    image_bytes = await file.read()
    pred_label, confidence = get_plant_prediction(image_bytes)


    return {
        "disease": pred_label,
        "confidence": confidence
    }





# predict_image()