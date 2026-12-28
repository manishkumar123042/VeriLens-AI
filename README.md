# VeriLens AI

Computer vision project. Inspect photos and prepare CIFAKE for experiments. No trained detector or authenticity claims.

## Windows PowerShell

Open the folder containing app.py in VS Code. Run all commands from this folder.

    py -3.11 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt
    python environment_check.py
    python check_project.py
    python src/prediction_analyzer.py
    python -m streamlit run app.py

The check uses temporary synthetic fixtures. The score exercise uses illustrative thresholds only. Try a local photo in the JPEG lab. Compare the file sizes and error metrics at quality 20 and 95. A blank PSNR means identical pixels.

## Dataset

Stop Streamlit with Ctrl+C or open another activated terminal. Review the [CIFAKE terms](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) before downloading. Kaggle may request authentication.

    python src/download_dataset.py
    python src/dataset_loader.py
    python src/data_cleaning.py
    python -m streamlit run app.py

The dashboard reads data/dataset_index.csv. The cleaning page reads reports/cleaning_report.csv. Review exclusions in reports/rejected_images.csv before using data/processed/clean_dataset.csv. Regenerate the index and report if files move. Never publish local paths or the dataset. Keep test data reserved and split validation from training before augmentation.
.
