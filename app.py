from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from werkzeug.utils import secure_filename
import cv2
import numpy as np
import os

app = Flask(__name__)

# Load the trained model
model = load_model("model/model.keras", compile=False)

# Upload folder
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    # Get uploaded file
    file = request.files["image"]

    # Save uploaded image safely
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    # Read and preprocess image
    img = cv2.imread(filepath)

    if img is None:
        return "Error: Unable to read image."

    img = cv2.resize(img, (224, 224))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    # Predict
    prediction = model.predict(img, verbose=0)

    probability = float(prediction[0][0])

    if probability > 0.5:
        result = "Tumor Detected"
        confidence = probability * 100
        print("Prediction:", prediction, flush=True)
        print("Confidence:", confidence, flush=True)

    else:
        result = "No Tumor Detected"
        confidence = (1 - probability) * 100
        print("Prediction:", prediction, flush=True)
        print("Confidence:", confidence, flush=True)

    confidence = round(confidence, 2)

    print("Prediction:", prediction, flush=True)
    print("Confidence:", confidence, flush=True)

    return render_template(
        "result.html",
        prediction=result,
        confidence=confidence,
        image=filepath
    )


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)