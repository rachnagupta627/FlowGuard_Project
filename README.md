# FlowGuard — Network Traffic Profiling & Anomaly Detection

FlowGuard is a machine learning project built on the **CICIDS-2017** network intrusion dataset. It cleans and explores over 2 million network flows, groups similar traffic patterns, detects unusual activity with DBSCAN and Isolation Forest, searches for similar flows, and lets you test individual flows live inside a Streamlit dashboard.

---

## Project Structure

```text
FlowGuard_Project/
├── app.py                  # Interactive Streamlit dashboard + Live Flow Predictor
├── README.md               # Project overview and setup guide
├── requirements.txt        # Python libraries needed to run the project
├── .gitignore              # Keeps large CSV data, local symlinks, and cache out of Git
├── data/
│   ├── raw_data/           # Original CICIDS-2017 raw CSV
│   └── processed/          # Cleaned dataset, scaled features, and 50k dashboard sample
├── models/
│   ├── flowguard_feature_config.pkl
│   ├── flowguard_scaler.pkl
│   ├── flowguard_kmeans.pkl
│   ├── flowguard_isolation_forest.pkl
│   └── flowguard_nearest_neighbors.pkl
├── notebook/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_eda.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_clustering.ipynb
│   ├── 06_anomaly_detection.ipynb
│   ├── 07_similarity_search.ipynb
│   └── 08_model_evaluation.ipynb
└── reports/                # Saved model comparison and evaluation CSVs
```

---

## Workflow Summary

1. **Data Understanding (`01`):** Inspected 2,099,971 raw network flows and 89 columns for missing values, duplicates, and traffic labels.
2. **Data Cleaning (`02`):** Removed duplicate records and added the `Day` column from weekday CICIDS-2017 files, resulting in 2,096,808 cleaned rows.
3. **Exploratory Data Analysis (`03`):** Visualized normal vs. attack traffic, day-wise trends, flow durations, packet lengths, protocols, and feature correlations.
4. **Feature Engineering (`04`):** Selected 28 key features, one-hot encoded `Protocol` (31 final features), applied safe `clip(lower=0)` + `log1p` transform, scaled with `StandardScaler`, and saved a 50,000-row stratified sample.
5. **Clustering (`05`):** Compared KMeans (Silhouette Score: `0.5216`) and Hierarchical Clustering (`0.5189`), and saved the trained KMeans model.
6. **Anomaly Detection (`06`):** Evaluated DBSCAN (tuned `eps` from `1.0` to `2.5`, best F1: `0.1035`) and trained an **Isolation Forest** on all 50,000 flows (F1: `0.2166`, more than 2× Tuned DBSCAN), saving it for live prediction.
7. **Similarity Search (`07`):** Found the top 5 most similar flows using Cosine Similarity and Nearest Neighbors (both methods agreed on all 5 matches) and saved the Nearest Neighbors model.
8. **Model Evaluation (`08`):** Combined all clustering and anomaly detection scores into `reports/final_model_evaluation.csv`.

---

## How to Run the Dashboard

1. Install the required Python packages:

   ```bash
   pip install -r requirements.txt
   ```

2. Start the Streamlit app:

   ```bash
   streamlit run app.py
   ```

3. Open the local URL shown in your terminal (usually `http://localhost:8501`).
