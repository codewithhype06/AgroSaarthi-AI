# FILE: routes.py
# PATH: AgroSaarthi_AI/backend_api/app/routes.py
# PURPOSE: FastAPI routes for crop disease prediction and AI Agronomist

import io
import os
from pathlib import Path
import numpy as np
from PIL import Image
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from app.firebase_db import save_disease_outbreak
from app.rag_chatbot import get_agronomist_response

try:
    import tensorflow as tf
except ImportError:
    tf = None

router = APIRouter()

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.environ.get("MODEL_PATH", BASE_DIR / "agrosaarthi.tflite"))

# Standard 38 classes (verify order matches your training label encoder)
CLASS_NAMES = [
    "Apple - Apple Scab",
    "Apple - Black Rot",
    "Apple - Cedar Apple Rust",
    "Apple - Healthy",
    "Blueberry - Healthy",
    "Cherry (including sour) - Powdery Mildew",
    "Cherry (including sour) - Healthy",
    "Corn (maize) - Cercospora Leaf Spot Gray Leaf Spot",
    "Corn (maize) - Common Rust",
    "Corn (maize) - Northern Leaf Blight",
    "Corn (maize) - Healthy",
    "Grape - Black Rot",
    "Grape - Esca (Black Measles)",
    "Grape - Leaf Blight (Isariopsis Leaf Spot)",
    "Grape - Healthy",
    "Orange - Haunglongbing (Citrus Greening)",
    "Peach - Bacterial Spot",
    "Peach - Healthy",
    "Pepper, bell - Bacterial Spot",
    "Pepper, bell - Healthy",
    "Potato - Early Blight",
    "Potato - Late Blight",
    "Potato - Healthy",
    "Raspberry - Healthy",
    "Soybean - Healthy",
    "Squash - Powdery Mildew",
    "Strawberry - Leaf Scorch",
    "Strawberry - Healthy",
    "Tomato - Bacterial Spot",
    "Tomato - Early Blight",
    "Tomato - Late Blight",
    "Tomato - Leaf Mold",
    "Tomato - Septoria Leaf Spot",
    "Tomato - Spider Mites Two-spotted Spider Mite",
    "Tomato - Target Spot",
    "Tomato - Tomato Yellow Leaf Curl Virus",
    "Tomato - Tomato Mosaic Virus",
    "Tomato - Healthy",
]

_interpreter = None


def get_interpreter():
    global _interpreter
    if _interpreter is not None:
        return _interpreter

    if tf is None:
        raise RuntimeError("TensorFlow is not installed in the current environment.")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found at: {MODEL_PATH}")

    interpreter = tf.lite.Interpreter(model_path=str(MODEL_PATH))
    interpreter.allocate_tensors()
    _interpreter = interpreter
    return _interpreter


def preprocess_image(image_bytes: bytes, target_size=(224, 224)) -> np.ndarray:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize(target_size)
    arr = np.asarray(img, dtype=np.float32)

    # Change to (arr / 255.0) if your model expects [0, 1] instead of [0, 255]
    arr = np.expand_dims(arr, axis=0)
    return arr


def get_risk_level(disease_name: str, confidence: float) -> str:
    lower = disease_name.lower()
    if "healthy" in lower:
        return "Low"
    if confidence >= 80.0:
        return "High"
    if confidence >= 50.0:
        return "Medium"
    return "Low"


class AgronomistRequest(BaseModel):
    disease_name: str
    user_query: str


@router.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_exists": MODEL_PATH.exists(),
        "classes_count": len(CLASS_NAMES),
    }


@router.post("/predict-disease")
async def predict_disease(
    file: UploadFile = File(...),
    latitude: float = Form(0.0),
    longitude: float = Form(0.0),
):
    try:
        image_bytes = await file.read()
        if not image_bytes:
            raise HTTPException(status_code=400, detail="Empty image file uploaded.")

        interpreter = get_interpreter()
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        height = int(input_details[0]["shape"][1])
        width = int(input_details[0]["shape"][2])
        input_dtype = input_details[0]["dtype"]

        input_data = preprocess_image(image_bytes, target_size=(width, height))
        if input_dtype == np.uint8:
            input_data = np.clip(input_data, 0, 255).astype(np.uint8)
        else:
            input_data = input_data.astype(input_dtype)

        interpreter.set_tensor(input_details[0]["index"], input_data)
        interpreter.invoke()

        output_data = interpreter.get_tensor(output_details[0]["index"])[0]

        # Apply softmax if model outputs raw logits instead of probabilities
        probs = output_data.astype(np.float32)
        if np.min(probs) < 0.0 or np.max(probs) > 1.0 or not np.isclose(np.sum(probs), 1.0, atol=1e-2):
            exp_probs = np.exp(probs - np.max(probs))
            probs = exp_probs / np.sum(exp_probs)

        top_idx = int(np.argmax(probs))
        confidence_raw = round(float(probs[top_idx]) * 100.0, 2)
        confidence_score = f"{confidence_raw}%"

        if 0 <= top_idx < len(CLASS_NAMES):
            prediction = CLASS_NAMES[top_idx]
        else:
            prediction = f"Class_{top_idx}"

        risk_level = get_risk_level(prediction, confidence_raw)
        db_log = save_disease_outbreak(
            disease_name=prediction,
            lat=latitude,
            lon=longitude,
            risk_level=risk_level,
        )

        return {
            "status": "success",
            "filename": file.filename or "uploaded_leaf.jpg",
            "prediction": prediction,
            "confidence_score": confidence_score,
            "confidence_raw": confidence_raw,
            "risk_level": risk_level,
            "database_log": db_log,
            "message": "Prediction via local TFLite engine.",
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@router.post("/ask-agronomist")
def ask_agronomist(payload: AgronomistRequest):
    reply = get_agronomist_response(
        disease_name=payload.disease_name,
        user_query=payload.user_query,
    )
    return {
        "status": "success",
        "bot_response": reply,
    }