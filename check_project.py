from pathlib import Path
import tempfile, os, runpy
import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest
from src.image_analysis import analyze
from src.compression import compress
from src.prediction_analyzer import classify_score

root = Path.cwd()
with tempfile.TemporaryDirectory() as tmp:
    try:
        os.chdir(tmp)
        for i, split in enumerate(["train","test"]):
            for j, category in enumerate(["REAL","FAKE"]):
                folder = Path("data")/split/category
                folder.mkdir(parents=True)
                Image.new("RGB",(32,32),(i*100,j*100,0)).save(folder/"ok.png")
        real = Path("data/train/REAL")
        Image.new("RGB",(32,32),(100,0,0)).save(real/"overlap.png")
        Image.new("RGB",(32,32)).save(real/"copy.png")
        (real/"broken.jpg").write_bytes(b"bad")
        for category in ["REAL","FAKE"]:
            Image.new("RGB",(32,32),"blue").save(real.parent/category/"conflict.png")
        Path("data/dataset_path.txt").write_text(str(Path("data").resolve()))
        for name in ["dataset_loader","data_cleaning"]:
            result = runpy.run_path(str(root/"src"/(name+".py")),run_name="__main__")
        assert result["report"].status.value_counts().to_dict()=={
            "Valid":4,"Conflicting labels":2,"Data leakage":1,"Duplicate":1,"Unreadable":1}
        rgb = np.zeros((32,32,3),dtype=np.uint8)
        assert analyze(rgb)[1]["brightness"] == 0
        assert compress(rgb,70)[1]["MSE"] <= 4
        assert classify_score(.5) == "Inconclusive"
        for file in [root/"app.py", *sorted((root/"pages").glob("*.py"))]:
            app = AppTest.from_file(str(file)).run(timeout=20)
            assert not app.exception, file
            print("Passed", file.name)
    finally:
        os.chdir(root)
