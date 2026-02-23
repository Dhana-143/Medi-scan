import os
import io
import numpy as np
import tensorflow as tf
from PIL import Image
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO

# CRITICAL FIX: Added missing import for Brain/Chest models
from tensorflow.keras.preprocessing.image import img_to_array

app = FastAPI()

# Enable CORS for React frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ml_models = {}

@app.on_event("startup")
async def load_models():
    model_folder = "Model"
    try:
        # Using .h5 files as seen in your Model folder
        ml_models["brain"] = tf.keras.models.load_model(os.path.join(model_folder, 'BRAIN.h5'))
        ml_models["chest"] = tf.keras.models.load_model(os.path.join(model_folder, 'CHEST.h5'))
        ml_models["bone"] = YOLO(os.path.join(model_folder, 'bone.pt'))
        print("✅ ALL MODELS LOADED SUCCESSFULLY")
    except Exception as e:
        print(f"❌ ERROR LOADING MODELS: {e}")

@app.post("/predict")
async def predict(file: UploadFile = File(...), scan_type: str = Form(...)):
    # Clinical findings mapping for each department
    department_findings = {
        "brain": ["Healthy / No Tumor", "Brain Tumor Detected"],
        "chest": ["Healthy / Clear Lungs", "Pneumonia Detected"],
        "bone": ["Healthy / No Fracture", "Bone Fracture Detected"]
    }

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        
        # Logic for YOLO Bone Model
        if scan_type == "bone":
            results = ml_models["bone"](image)
            boxes = results[0].boxes.data.tolist() 
            top_conf = max([box[4] for box in boxes]) if boxes else 0
            is_abnormal = len(boxes) > 0
            
            return {
                "type": "bone",
                "prediction": "Abnormal" if is_abnormal else "Normal",
                "condition": department_findings["bone"][1] if is_abnormal else department_findings["bone"][0],
                "confidence": f"{top_conf * 100:.2f}%",
                "boxes": boxes
            }

        # Logic for TensorFlow Brain/Chest Models
        else:
            model = ml_models.get(scan_type)
            if not model:
                raise HTTPException(status_code=400, detail="Model not loaded")

            # Preprocessing using the newly imported img_to_array
            img_resized = image.resize((224, 224)) 
            img_array = img_to_array(img_resized)
            img_array = np.expand_dims(img_array, axis=0) / 255.0
            
            preds = model.predict(img_array)
            
            # STABILITY FIX: Prevent 'list index out of range' error
            if len(preds) > 0:
                result_index = int(np.argmax(preds[0]))
                confidence = float(np.max(preds[0]))
                is_abnormal = result_index != 0
                finding_text = department_findings.get(scan_type, ["Normal", "Abnormal"])[result_index]
            else:
                is_abnormal = False
                finding_text = "Inconclusive result"
                confidence = 0.0

            return {
                "type": scan_type,
                "prediction": "Abnormal" if is_abnormal else "Normal",
                "condition": finding_text,
                "confidence": f"{confidence * 100:.2f}%",
                "boxes": []
            }

    except Exception as e:
        print(f"Prediction Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# --- NEW RECOVERY COMPARISON ENDPOINT ---
@app.post("/compare")
async def compare_scans(before: UploadFile = File(...), after: UploadFile = File(...)):
    try:
        # Re-using the predict logic for both scans to maintain consistency
        # We assume 'bone' type for fracture recovery, but this can be adapted
        res_before = await predict(before, "bone")
        res_after = await predict(after, "bone")
        
        conf_before = float(res_before["confidence"].replace('%', ''))
        conf_after = float(res_after["confidence"].replace('%', ''))

        # Analysis logic for recovery status
        if res_before["prediction"] == "Abnormal" and res_after["prediction"] == "Normal":
            status = "Significant Recovery Detected"
            details = "The fracture/abnormality identified in the initial scan is no longer detected by the ML model."
        elif res_after["prediction"] == "Abnormal" and conf_after < conf_before:
            status = "Partial Healing / Improvement"
            details = f"Abnormality still present, but model confidence has dropped from {conf_before}% to {conf_after}%, suggesting healing."
        elif res_before["prediction"] == "Normal" and res_after["prediction"] == "Normal":
            status = "Consistently Healthy"
            details = "Both scans appear healthy with no detectable abnormalities."
        else:
            status = "Condition Stable / No Change"
            details = "No significant visual improvement detected between the two scans."

        return {"status": status, "details": details}

    except Exception as e:
        print(f"Comparison Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    # Terminal confirmed Port 8000 is your active port
    uvicorn.run(app, host="127.0.0.1", port=8000)