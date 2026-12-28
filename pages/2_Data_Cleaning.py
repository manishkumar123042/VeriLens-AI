from pathlib import Path
import pandas as pd
import streamlit as st

st.title("Data cleaning")
path = Path("reports/cleaning_report.csv")
if not path.exists():
    st.code("python src/data_cleaning.py")
    st.stop()
df = pd.read_csv(path)
good = df[df.status=="Valid"]
bad = df[df.status!="Valid"].drop(columns="image_path")
st.metric("Retained", f"{len(good):,} of {len(df):,} ({len(good)/len(df):.1%})")
counts = df.status.value_counts()
st.table(counts)
st.bar_chart(pd.DataFrame({"Before":df.category.value_counts(),"After":good.category.value_counts()}).fillna(0))
if set(good.split) != {"train","test"} or good.image_hash.duplicated().any():
    st.error("Check missing splits or repeated pixels.")
else:
    st.success("Both splits present. No exact RGB duplicates remain.")
if len(bad):
    reason = st.selectbox("Exclusions", bad.status.unique())
    st.dataframe(bad[bad.status==reason].head(100))
st.dataframe(good.drop(columns="image_path").head(50))
st.download_button("Summary", counts.to_csv(), "summary.csv")
st.download_button("Excluded rows", bad.to_csv(index=False), "excluded.csv")
