from pathlib import Path
import kagglehub

folder = kagglehub.dataset_download("birdy654/cifake-real-and-ai-generated-synthetic-images")
Path("data").mkdir(exist_ok=True)
Path("data/dataset_path.txt").write_text(folder, encoding="utf8")
print(folder)
