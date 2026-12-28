import json
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from src.image_analysis import analyze
from src.compression import compress

st.set_page_config(page_title="VeriLens AI", layout="wide")
st.title("VeriLens AI")
st.write("Inspect image quality and JPEG compression. No authenticity prediction yet.")
file = st.file_uploader("Select an image", type=["jpg","jpeg","png","webp"])
if not file:
    st.stop()
try:
    with Image.open(file) as photo:
        if photo.width * photo.height > 12000000:
            st.error("Choose a photo up to 12 megapixels.")
            st.stop()
        image = np.array(ImageOps.exif_transpose(photo).convert("RGB"))
except (OSError, ValueError, Image.DecompressionBombError):
    st.error("Could not decode this image.")
    st.stop()
gray, info = analyze(image)
info.update(filename=file.name, KiB=file.size/1024)
overview, channels, lab = st.tabs(["Overview", "Colour channels", "JPEG lab"])
with overview:
    a,b = st.columns(2)
    a.image(image, caption="Original")
    b.image(gray, caption="Grayscale")
    st.json(info)
with channels:
    hist = {}
    for i, col in enumerate(st.columns(3)):
        channel = image[:,:,i]
        name = ["Red","Green","Blue"][i]
        col.image(channel, caption=name + " intensity")
        hist[name] = np.bincount(channel.ravel(), minlength=256)
    st.line_chart(pd.DataFrame(hist))
with lab:
    quality = st.slider("JPEG quality", 10, 100, 70)
    preview, metrics = compress(image, quality)
    a,b = st.columns(2)
    a.image(image, caption="Original")
    b.image(preview, caption="Recompressed")
    st.json(metrics)
    rows = [compress(image, q)[1] for q in [95,80,60,40,20]]
    st.dataframe(rows)
    st.line_chart(pd.DataFrame(rows).set_index("quality")["KiB"])
info.update(selected=metrics, compression=rows)
st.download_button("Download report", json.dumps(info, indent=2), "analysis.json")
