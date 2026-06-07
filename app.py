import json
import numpy as np
from PIL import Image
import io
import tensorflow as tf

from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# -------------------------------
# Load class indices
# -------------------------------
with open("class_indices.json", "r") as f:
    class_indices = json.load(f)

# Convert keys from string to int
class_indices = {int(k): v for k, v in class_indices.items()}

# -------------------------------
# Load TFLite model
# -------------------------------
interpreter = tf.lite.Interpreter(model_path="plant_disease_model.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# -------------------------------
# Image preprocessing
# -------------------------------
def preprocess_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((224, 224))
    img = np.array(img, dtype=np.float32) / 255.0
    img = np.expand_dims(img, axis=0)
    return img

# -------------------------------
# Routes
# -------------------------------
@app.route("/", methods=["GET"])
def home():
    return {"status": "Plant Disease API running (TFLite)"}

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    image_bytes = request.files["file"].read()
    image = preprocess_image(image_bytes)

    interpreter.set_tensor(input_details[0]["index"], image)
    interpreter.invoke()
    preds = interpreter.get_tensor(output_details[0]["index"])[0]

    idx = int(np.argmax(preds))
    confidence = float(preds[idx])

    return jsonify({
        "disease": class_indices[idx],
        "confidence": confidence
    })

# -------------------------------
# Run
# -------------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
