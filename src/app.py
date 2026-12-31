import json
import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from tensorflow import keras


@st.cache_resource
def load():
    model = keras.models.load_model("models/best_model.keras")
    with open("models/model_metadata.json") as f:
        return model, json.load(f)


st.title("Smoking Activity Image Classifier")
st.caption("Classifies visible activity in a picture. It does not tell whether a person is a smoker.")

file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
if file:
    model, meta = load()
    img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    st.image(img)
    x = np.array(img.resize(tuple(meta["image_size"]), Image.NEAREST), dtype="float32")[None]
    p = float(model.predict(x, verbose=0)[0][0])
    label = meta["class_names"][int(p >= meta["threshold"])]
    st.subheader(f"Prediction: {label}")
    st.write(f"Model score: {max(p, 1 - p):.1%}")
