from pathlib import Path
import hashlib
import pandas as pd
from PIL import Image
from tqdm import tqdm

def inspect(row):
    if pd.isna(row.image_path) or not Path(row.image_path).is_file():
        return "Missing file", None
    if row.split not in ("train","test"):
        return "Invalid split", None
    if (row.category, row.label) not in [("REAL",0), ("FAKE",1)]:
        return "Invalid label", None
    try:
        with Image.open(row.image_path) as image:
            if image.size != (32,32):
                return "Invalid resolution", None
            pixels = image.convert("RGB").tobytes()
            return "Valid", hashlib.sha256(pixels).hexdigest()
    except (OSError, ValueError, Image.DecompressionBombError):
        return "Unreadable", None

def clean(df):
    df = df.copy()
    df["label"] = pd.to_numeric(df.label, errors="coerce")
    checks = [inspect(row) for row in tqdm(df.itertuples(), total=len(df))]
    df["status"], df["image_hash"] = zip(*checks)
    valid = df[df.status == "Valid"]
    repeated = valid[valid.image_hash.duplicated(keep=False)]
    for _, group in repeated.groupby("image_hash"):
        if group.label.nunique() > 1:
            df.loc[group.index, "status"] = "Conflicting labels"
        elif group.split.nunique() > 1:
            train = group[group.split == "train"]
            test = group[group.split == "test"]
            df.loc[train.index, "status"] = "Data leakage"
            df.loc[test.index[1:], "status"] = "Duplicate"
        else:
            df.loc[group.index[1:], "status"] = "Duplicate"
    return df

if __name__ == "__main__":
    report = clean(pd.read_csv("data/dataset_index.csv"))
    Path("reports").mkdir(exist_ok=True)
    Path("data/processed").mkdir(exist_ok=True)
    report.to_csv("reports/cleaning_report.csv", index=False)
    report[report.status == "Valid"].to_csv("data/processed/clean_dataset.csv", index=False)
    report[report.status != "Valid"].to_csv("reports/rejected_images.csv", index=False)
    print(report.status.value_counts())
