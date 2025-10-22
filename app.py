from flask import Flask, render_template, request
from tensorflow.keras.applications.efficientnet import preprocess_input

import tensorflow as tf
import numpy as np
from PIL import Image
import os

app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

model = tf.keras.models.load_model("tomato_disease_effnet_finetuned_final.keras")

class_names = [
    "Bacterial spot disease",
    "Early Blight disease",
    "Late Blight disease",
    "Leaf Mold disease",
    "Septoria leaf spot disease",
    "Tomato Spider mites disease",
    "Tomato Target Spot disease",
    "Yellow Leaf Curl Virus disease",
    "Mosaic Virus disease",
    "Your crop is healthy"
]

IMG_SIZE = (224, 224)

def prepare_image(image_path):
    img = Image.open(image_path).convert("RGB")
    img = img.resize((224,224))
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    return img_array

@app.route("/", methods=["GET", "POST"])
def index():
    prediction_text = None
    if request.method == "POST":
        file = request.files.get("file")
        if not file or file.filename == "":
            prediction_text = "No file selected"
        else:
            print("File received:", file.filename)
            file_path = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(file_path)
            print("File saved to:", file_path) 
            img_array = prepare_image(file_path)
            predictions = model.predict(img_array)
            predicted_class = class_names[np.argmax(predictions)]
            prediction_text = f"{predicted_class}"

    return render_template("index.html", prediction=prediction_text)

if __name__ == "__main__":
    app.run(debug=True)