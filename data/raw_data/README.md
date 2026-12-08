# Raw Dataset (`CICIDS-2017`)

* **`CICIDS_2017_raw_sample.csv`** (~16 MB, 40,000 stratified rows × 89 columns) is included directly in this repository for quick inspection and testing.
* The full raw CSV (`CICIDS_2017_raw.csv`, ~823 MB, 2,099,971 rows) exceeds GitHub's 100 MB per-file size limit and is excluded via `.gitignore`.

## How to Get the Full Dataset
- Source: Hugging Face dataset [`bvk/CICIDS-2017`](https://huggingface.co/datasets/bvk/CICIDS-2017) (`monday.csv` through `friday.csv`).
- Running `notebook/02_data_cleaning.ipynb` downloads the weekday files and generates `data/processed/CICIDS_2017_cleaned.csv`.
- To run the Streamlit dashboard (`streamlit run app.py`) or notebooks `05`–`08`, no extra download is needed — the ready-to-use 50,000-row sample files are already included in `data/processed/`.
