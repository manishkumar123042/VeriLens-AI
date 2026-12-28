from pathlib import Path
import pandas as pd

def load(root):
    rows = []
    for split in ["train", "test"]:
        for label, category in enumerate(["REAL","FAKE"]):
            for path in sorted((root/split/category).iterdir()):
                if path.is_file() and path.suffix.lower() in [".jpg",".jpeg",".png",".webp"]:
                    rows.append(dict(image_path=str(path.resolve()), file_name=path.name,
                                     category=category, label=label, split=split))
    if not rows:
        raise ValueError("No images found")
    return pd.DataFrame(rows)

if __name__ == "__main__":
    root = Path(Path("data/dataset_path.txt").read_text(encoding="utf8").strip())
    df = load(root)
    print(pd.crosstab(df.split, df.category))
    df.to_csv("data/dataset_index.csv", index=False)
