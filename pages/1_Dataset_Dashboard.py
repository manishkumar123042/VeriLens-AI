import pandas as pd
import streamlit as st
from pathlib import Path

st.title("CIFAKE dataset")
path = Path("data/dataset_index.csv")
if not path.exists():
    st.info("Run the downloader and dataset loader from the README.")
    st.stop()
df = pd.read_csv(path)
counts = pd.crosstab(df.split, df.category)
st.metric("Indexed images", len(df))
st.dataframe(counts)
st.bar_chart(counts)
st.bar_chart(df.category.value_counts())
expected = {("train","REAL"):50000, ("train","FAKE"):50000,
            ("test","REAL"):10000, ("test","FAKE"):10000}
if df.groupby(["split","category"]).size().to_dict() != expected:
    st.warning("Counts differ from the full CIFAKE release.")
st.download_button("Export counts", counts.to_csv(), "summary.csv")
category = st.selectbox("Training samples", ["REAL","FAKE"])
samples = df[(df.split=="train") & (df.category==category)]
n = st.slider("Sample count",4,20,8,4)
st.button("Shuffle")
cols = st.columns(4)
for i, path in enumerate(samples.sample(min(n,len(samples))).image_path):
    try:
        cols[i%4].image(path)
    except Exception:
        cols[i%4].warning("Unreadable sample")
st.dataframe(df.drop(columns="image_path").head(50))
