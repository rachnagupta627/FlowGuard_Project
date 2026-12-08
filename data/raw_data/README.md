# Raw Dataset (`CICIDS-2017`)

The full raw CSV (`CICIDS_2017_raw.csv`, ~823 MB) exceeds GitHub's 100 MB per-file size limit, so it is excluded from Git tracking.

## How to Get the Full Dataset
- Source: Hugging Face dataset [`bvk/CICIDS-2017`](https://huggingface.co/datasets/bvk/CICIDS-2017) (`monday.csv` through `friday.csv`).
- Running `notebook/02_data_cleaning.ipynb` downloads the weekday files and generates `data/processed/CICIDS_2017_cleaned.csv`.
- To run the Streamlit dashboard (`streamlit run app.py`) or notebooks `05`–`08`, no extra download is needed — the ready-to-use 50,000-row sample files are already included in `data/processed/`.
