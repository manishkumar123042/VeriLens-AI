# VeriLens AI

Steps 01–05 of a beginner computer vision project. Inspect photos and prepare CIFAKE for experiments. No trained detector or authenticity claims.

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

## Interview guide

- Why measure MSE? It averages squared pixel errors between the original and decoded JPEG. PSNR expresses the relationship in decibels. Neither establishes authenticity.
- Why float32? Subtracting unsigned bytes can wrap around. Convert before subtraction.
- Why hash RGB bytes? Identical decoded 32 × 32 images can have different filenames or metadata. Recompression and cropping can evade this exact match.
- How is leakage handled? Keep one test copy and exclude matching training copies. Exclude all conflicting labels for review. Record every exclusion without deleting images.
- Why check another dataset? A classifier can learn source or compression differences. Compare held-out performance across generators before claiming generalization.
- What remains? Train and evaluate the CNN, then test robustness, uncertainty, Grad-CAM and separate facial video models.
