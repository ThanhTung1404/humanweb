import gradio as gr
import tensorflow as tf
import numpy as np
from PIL import Image

MODEL_PATH = "human_classifier.keras"
IMG_SIZE = 224

print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH, compile=False)
print("Model loaded")

def predict(img):
    if img is None:
        return "No image", 0.0

    img = img.resize((IMG_SIZE, IMG_SIZE))
    x = np.array(img).astype("float32") / 255.0
    x = np.expand_dims(x, 0)

    y = model.predict(x, verbose=0)[0][0]

    label = "HUMAN" if y >= 0.5 else "NOT HUMAN"
    conf = float(y if y >= 0.5 else 1 - y)

    return label, conf

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs=[
        gr.Text(label="Result"),
        gr.Slider(0,1,label="Confidence")
    ],
    title="Human / Not Human Detector"
)

demo.launch(server_name="0.0.0.0", server_port=7860)
