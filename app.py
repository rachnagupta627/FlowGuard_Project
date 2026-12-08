from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# Page setup
st.set_page_config(
    page_title="FlowGuard Dashboard",
    page_icon="🛡️",
    layout="wide",
)

# Project folders
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"


@st.cache_data
def load_csv(file_path: str) -> pd.DataFrame:
    """Load a CSV file once and cache it so switching pages stays fast."""
    return pd.read_csv(file_path)


@st.cache_resource
def load_models() -> dict:
    """Load saved preprocessing tools and trained ML models once."""
    files = {
        "config": MODELS_DIR / "flowguard_feature_config.pkl",
        "scaler": MODELS_DIR / "flowguard_scaler.pkl",
        "kmeans": MODELS_DIR / "flowguard_kmeans.pkl",
        "isolation_forest": MODELS_DIR / "flowguard_isolation_forest.pkl",
        "nearest_neighbors": MODELS_DIR / "flowguard_nearest_neighbors.pkl",
    }
    loaded = {}
    for name, path in files.items():
        if path.exists():
            loaded[name] = joblib.load(path)
    return loaded


def prepare_single_flow(raw_row: dict, config: dict, scaler) -> pd.DataFrame:
    """Apply the exact same feature pipeline used in Notebook 04 to one flow."""
    encoded_features = config["encoded_features"]
    numeric_features = config["numeric_features"]

    # Start with all 31 expected feature columns set to 0.0
    row_data = {col: 0.0 for col in encoded_features}

    # Fill numeric values
    for col in numeric_features:
        row_data[col] = float(raw_row.get(col, 0.0))

    # One-hot encode Protocol (0, 1, 6, 17)
    protocol_col = f"Protocol_{int(raw_row.get('Protocol', 6))}"
    if protocol_col in row_data:
        row_data[protocol_col] = 1.0

    flow_df = pd.DataFrame([row_data])[encoded_features]

    # Same log1p transform (clipped at 0 for safety) and StandardScaler
    flow_df[numeric_features] = np.log1p(flow_df[numeric_features].clip(lower=0))
    flow_df[numeric_features] = scaler.transform(flow_df[numeric_features])
    return flow_df


# Sidebar styling
st.markdown(
    """
    <style>
    [data-testid="stSidebar"] {
        background-color: #0B1F3A;
    }
    [data-testid="stSidebar"] * {
        color: white;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Sidebar navigation
with st.sidebar:
    st.title("🛡️ FlowGuard")
    st.caption("Network Traffic Analytics")
    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Data Overview",
            "EDA",
            "Clustering",
            "Anomaly Detection",
            "Similarity Search",
            "Live Predictor",
            "Dashboard",
            "About",
        ],
    )

# Main header
st.title("🛡️ FlowGuard Dashboard")
st.subheader("Network Traffic Profiling & Anomaly Detection")
st.divider()


# ---------------------------------------------------------
# 1. Overview Page
# ---------------------------------------------------------
if page == "Overview":
    st.header("Project Overview")
    st.write(
        "FlowGuard analyzes network traffic from the CICIDS-2017 dataset to group "
        "similar traffic patterns, flag unusual network flows, search for similar "
        "connections, and test live traffic flows with saved ML models."
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Dataset", "CICIDS-2017")
    col2.metric("Raw Network Flows", "2,099,971")
    col3.metric("Dataset Columns", "89")
    col4.metric("ML Notebooks", "8")

    st.success("FlowGuard Dashboard is running successfully!")

    st.subheader("Project Workflow")
    st.markdown(
        """
        1. **Data Understanding & Cleaning:** Check raw records, remove duplicates, and add day labels.
        2. **Exploratory Data Analysis (EDA):** Explore traffic types, flow durations, packet lengths, and correlations.
        3. **Feature Engineering:** Select key numeric features, encode protocols, apply log transform, and scale values.
        4. **Clustering:** Group network flows using KMeans and Hierarchical Clustering.
        5. **Anomaly Detection:** Flag unusual traffic using DBSCAN (with EPS tuning) and Isolation Forest.
        6. **Similarity Search:** Find the closest matching network flows with Cosine Similarity and Nearest Neighbors.
        7. **Live Predictor & Model Evaluation:** Test individual flows live and compare all models in one summary.
        """
    )


# ---------------------------------------------------------
# 2. Data Overview Page
# ---------------------------------------------------------
elif page == "Data Overview":
    st.header("📊 Data Overview")

    sample_path = DATA_DIR / "CICIDS_2017_dashboard_sample.csv"
    full_path = DATA_DIR / "CICIDS_2017_cleaned.csv"

    use_full = (
        st.checkbox(
            "Load full 2.09M-row CSV (slower, uses ~1.5 GB RAM)",
            value=False,
        )
        if full_path.exists()
        else False
    )

    active_path = full_path if (use_full or not sample_path.exists()) else sample_path

    if active_path.exists():
        with st.spinner("Loading dataset..."):
            df = load_csv(str(active_path))

        if not use_full and sample_path.exists():
            st.caption(
                "Showing fast 50,000-row sample. Check the box above to load all 2,096,808 rows."
            )

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Network Flows", f"{len(df):,}")
        col2.metric("Total Columns", df.shape[1])
        col3.metric("Missing Values", f"{int(df.isnull().sum().sum()):,}")

        st.subheader("Dataset Preview (First 100 Rows)")
        st.dataframe(df.head(100), width="stretch")

        st.subheader("Column Data Types")
        st.bar_chart(df.dtypes.astype(str).value_counts())

        st.subheader("Network Traffic Distribution")
        if "Label" in df.columns:
            traffic_counts = df["Label"].value_counts()
            st.bar_chart(traffic_counts)

            st.subheader("Traffic Category Summary")
            summary_df = traffic_counts.reset_index()
            summary_df.columns = ["Traffic Label", "Count"]
            st.dataframe(summary_df, width="stretch")
        else:
            st.warning("Label column not found in dataset.")
    else:
        st.error("Cleaned dataset files not found in data/processed/.")


# ---------------------------------------------------------
# 3. EDA Page
# ---------------------------------------------------------
elif page == "EDA":
    st.header("📈 Exploratory Data Analysis")

    sample_path = DATA_DIR / "CICIDS_2017_dashboard_sample.csv"
    full_path = DATA_DIR / "CICIDS_2017_cleaned.csv"

    use_full = (
        st.checkbox(
            "Use full 2.09M-row dataset for statistics (slower)",
            value=False,
        )
        if full_path.exists()
        else False
    )

    active_path = full_path if (use_full or not sample_path.exists()) else sample_path

    if not active_path.exists():
        st.error(f"Dataset not found at: {active_path}")
    else:
        with st.spinner("Loading dataset for analysis..."):
            df_eda = load_csv(str(active_path))

        if not use_full and sample_path.exists():
            st.caption("Using the fast 50,000-row sample for instant charts and statistics.")

        numeric_columns = df_eda.select_dtypes(
            include=["int64", "float64"]
        ).columns.tolist()

        selected_feature = st.selectbox(
            "Select Network Traffic Feature",
            numeric_columns,
        )

        st.subheader("Feature Distribution")
        plot_sample = df_eda.sample(n=min(10000, len(df_eda)), random_state=42)
        fig = px.histogram(
            plot_sample,
            x=selected_feature,
            nbins=50,
            title=f"Distribution of {selected_feature} (10,000 Flow Sample)",
        )
        st.plotly_chart(fig, width="stretch")

        st.subheader("Feature Statistics")
        st.dataframe(
            df_eda[selected_feature].describe().to_frame(),
            width="stretch",
        )

        # Correlation heatmap (skip IP and port identifier columns)
        st.subheader("Feature Correlation Heatmap")
        excluded_columns = ["Src IP dec", "Dst IP dec", "Src Port", "Dst Port"]
        correlation_features = [
            col for col in numeric_columns if col not in excluded_columns
        ]

        selected_features = st.multiselect(
            "Select Features for Correlation",
            correlation_features,
            default=correlation_features[:8],
        )

        if len(selected_features) >= 2:
            corr_matrix = df_eda[selected_features].corr()
            fig_corr = px.imshow(
                corr_matrix,
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Network Traffic Feature Correlation",
            )
            st.plotly_chart(fig_corr, width="stretch")
        else:
            st.info("Please select at least two features to plot the heatmap.")


# ---------------------------------------------------------
# 4. Clustering Page
# ---------------------------------------------------------
elif page == "Clustering":
    st.header("🧩 Clustering Analysis")
    st.write("Comparison of clustering algorithms on CICIDS-2017 network traffic.")

    comparison_path = REPORTS_DIR / "clustering_model_comparison.csv"
    hierarchical_path = REPORTS_DIR / "hierarchical_cluster_results.csv"

    if comparison_path.exists():
        clustering_df = load_csv(str(comparison_path))

        st.subheader("Clustering Model Comparison")
        st.dataframe(clustering_df, width="stretch")

        numeric_cols = clustering_df.select_dtypes(include="number").columns.tolist()
        if numeric_cols:
            metric = st.selectbox("Select Metric", numeric_cols)

            fig = px.bar(
                clustering_df,
                x="Model",
                y=metric,
                color="Model",
                text_auto=".4f",
                title=f"Clustering Model Comparison — {metric}",
            )
            fig.update_layout(
                xaxis_title="Clustering Model",
                yaxis_title=metric,
                showlegend=False,
            )
            st.plotly_chart(fig, width="stretch")
    else:
        st.error("Clustering comparison CSV file not found.")

    if hierarchical_path.exists():
        hier_df = load_csv(str(hierarchical_path))

        st.subheader("Hierarchical Cluster Distribution")
        cluster_counts = hier_df["Cluster"].value_counts().sort_index().reset_index()
        cluster_counts.columns = ["Cluster", "Flow Count"]

        fig_hier = px.bar(
            cluster_counts,
            x="Cluster",
            y="Flow Count",
            text_auto=True,
            title="Number of Flows per Hierarchical Cluster (2,000 Flow Sample)",
        )
        st.plotly_chart(fig_hier, width="stretch")


# ---------------------------------------------------------
# 5. Anomaly Detection Page
# ---------------------------------------------------------
elif page == "Anomaly Detection":
    st.header("🚨 Anomaly Detection")
    st.write("DBSCAN and Isolation Forest anomaly analysis on CICIDS-2017 traffic.")

    anomaly_path = REPORTS_DIR / "dbscan_anomaly_results.csv"
    evaluation_path = REPORTS_DIR / "dbscan_evaluation.csv"
    tuning_path = REPORTS_DIR / "dbscan_parameter_tuning.csv"
    iso_path = REPORTS_DIR / "isolation_forest_evaluation.csv"

    if anomaly_path.exists():
        anomaly_df = load_csv(str(anomaly_path))

        st.subheader("DBSCAN Anomaly Detection Results (First 100 Rows)")
        st.dataframe(anomaly_df.head(100), width="stretch")

        detected_anomalies = int(anomaly_df["Predicted_Anomaly"].sum())
        normal_flows = int((~anomaly_df["Predicted_Anomaly"]).sum())

        col1, col2, col3 = st.columns(3)
        col1.metric("DBSCAN Analyzed Records", f"{len(anomaly_df):,}")
        col2.metric("Detected Anomalies", f"{detected_anomalies:,}")
        col3.metric("Normal Flows", f"{normal_flows:,}")

        st.subheader("DBSCAN Anomaly Distribution")
        anomaly_counts = (
            anomaly_df["Predicted_Anomaly"]
            .value_counts()
            .rename(index={True: "Anomaly", False: "Normal"})
        )
        fig_anomaly = px.pie(
            names=anomaly_counts.index,
            values=anomaly_counts.values,
            hole=0.45,
            title="Normal vs Anomalous Network Traffic (DBSCAN)",
        )
        st.plotly_chart(fig_anomaly, width="stretch")
    else:
        st.error("DBSCAN anomaly results file not found.")

    if evaluation_path.exists():
        evaluation_df = load_csv(str(evaluation_path))
        st.subheader("Original DBSCAN Evaluation")
        st.dataframe(evaluation_df, width="stretch")

    if tuning_path.exists():
        tuning_df = load_csv(str(tuning_path))

        st.subheader("DBSCAN Parameter Tuning (EPS Comparison)")
        st.dataframe(tuning_df, width="stretch")

        fig_tuning = px.line(
            tuning_df,
            x="EPS",
            y=["Precision", "Recall", "F1_Score"],
            markers=True,
            title="DBSCAN Metrics Across Different EPS Values",
        )
        fig_tuning.update_layout(yaxis_title="Score", xaxis_title="EPS")
        st.plotly_chart(fig_tuning, width="stretch")

    if iso_path.exists():
        iso_df = load_csv(str(iso_path))
        st.subheader("Isolation Forest Evaluation (Full 50,000-Row Sample)")
        st.dataframe(iso_df, width="stretch")

        if evaluation_path.exists() and tuning_path.exists():
            orig_row = load_csv(str(evaluation_path)).iloc[0]
            best_tuned = load_csv(str(tuning_path))
            best_tuned = best_tuned.loc[best_tuned["F1_Score"].idxmax()]
            iso_row = iso_df.iloc[0]

            compare_df = pd.DataFrame(
                [
                    {
                        "Model": "Original DBSCAN",
                        "Precision": orig_row["Precision"],
                        "Recall": orig_row["Recall"],
                        "F1_Score": orig_row["F1_Score"],
                    },
                    {
                        "Model": "Tuned DBSCAN",
                        "Precision": best_tuned["Precision"],
                        "Recall": best_tuned["Recall"],
                        "F1_Score": best_tuned["F1_Score"],
                    },
                    {
                        "Model": "Isolation Forest",
                        "Precision": iso_row["Precision"],
                        "Recall": iso_row["Recall"],
                        "F1_Score": iso_row["F1_Score"],
                    },
                ]
            )
            melted = compare_df.melt(
                id_vars="Model",
                value_vars=["Precision", "Recall", "F1_Score"],
                var_name="Metric",
                value_name="Score",
            )
            fig_comp = px.bar(
                melted,
                x="Metric",
                y="Score",
                color="Model",
                barmode="group",
                text_auto=".4f",
                title="DBSCAN vs Isolation Forest Performance",
            )
            fig_comp.update_layout(yaxis_range=[0, 0.35])
            st.plotly_chart(fig_comp, width="stretch")


# ---------------------------------------------------------
# 6. Similarity Search Page
# ---------------------------------------------------------
elif page == "Similarity Search":
    st.header("🔎 Similarity Search")
    st.write("Find network traffic flows that closely match a query flow.")

    cosine_path = REPORTS_DIR / "cosine_similarity_results.csv"
    neighbors_path = REPORTS_DIR / "nearest_neighbors_results.csv"
    comparison_path = REPORTS_DIR / "similarity_comparison.csv"

    cosine_df = load_csv(str(cosine_path)) if cosine_path.exists() else None
    neighbors_df = load_csv(str(neighbors_path)) if neighbors_path.exists() else None

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Cosine Similarity Results")
        if cosine_df is not None:
            st.dataframe(cosine_df, width="stretch")
            fig_cosine = px.bar(
                cosine_df,
                x=cosine_df["Flow_Index"].astype(str),
                y="Similarity_Score",
                text_auto=".4f",
                labels={"x": "Flow Index", "Similarity_Score": "Cosine Similarity"},
                title="Top Similar Flows (Cosine Similarity)",
            )
            st.plotly_chart(fig_cosine, width="stretch")
        else:
            st.warning("Cosine similarity results file not found.")

    with col2:
        st.subheader("Nearest Neighbors Results")
        if neighbors_df is not None:
            st.dataframe(neighbors_df, width="stretch")
            fig_neighbors = px.bar(
                neighbors_df,
                x=neighbors_df["Flow_Index"].astype(str),
                y="Euclidean_Distance",
                text_auto=".4f",
                labels={"x": "Flow Index", "Euclidean_Distance": "Euclidean Distance"},
                title="Closest Flows (Euclidean Distance)",
            )
            st.plotly_chart(fig_neighbors, width="stretch")
        else:
            st.warning("Nearest neighbors results file not found.")

    if comparison_path.exists():
        comparison_df = load_csv(str(comparison_path))

        st.subheader("Side-by-Side Method Comparison")
        st.dataframe(comparison_df, width="stretch")
        st.metric("Saved Matched Flows", len(comparison_df))

        st.download_button(
            label="Download Similarity Comparison CSV",
            data=comparison_df.to_csv(index=False),
            file_name="flowguard_similarity_comparison.csv",
            mime="text/csv",
        )


# ---------------------------------------------------------
# 7. Live Predictor Page (Uses Saved Models)
# ---------------------------------------------------------
elif page == "Live Predictor":
    st.header("🧪 Live Flow Predictor")
    st.write(
        "Pick a real sample flow (or adjust its values) to run live clustering, "
        "anomaly detection, and similarity search using the saved models in `models/`."
    )

    models = load_models()
    required = ["config", "scaler", "kmeans", "isolation_forest", "nearest_neighbors"]
    missing = [name for name in required if name not in models]

    if missing:
        st.error(f"Missing saved model files: {', '.join(missing)}")
    else:
        sample_path = DATA_DIR / "CICIDS_2017_dashboard_sample.csv"
        sample_df = load_csv(str(sample_path)) if sample_path.exists() else None

        # Pre-fill from a real flow row so users can test quickly
        base_values = {}
        actual_label = "Custom Input"
        if sample_df is not None:
            row_idx = st.number_input(
                "Pick a sample flow row to pre-fill (0 to 49,999)",
                min_value=0,
                max_value=len(sample_df) - 1,
                value=0,
                step=1,
            )
            chosen_row = sample_df.iloc[int(row_idx)]
            actual_label = str(chosen_row.get("Label", "Unknown"))
            st.info(f"Pre-filled from sample row #{int(row_idx)} (Actual Label: **{actual_label}**)")
            for col in models["config"]["selected_features"]:
                base_values[col] = float(chosen_row.get(col, 0.0))

        st.subheader("Adjust Key Network Flow Values")
        c1, c2, c3 = st.columns(3)

        flow_input = dict(base_values)
        flow_input["Flow Duration"] = c1.number_input(
            "Flow Duration", min_value=0.0, value=float(base_values.get("Flow Duration", 1000.0))
        )
        flow_input["Total Fwd Packet"] = c2.number_input(
            "Total Fwd Packet", min_value=0.0, value=float(base_values.get("Total Fwd Packet", 5.0))
        )
        flow_input["Total Bwd packets"] = c3.number_input(
            "Total Bwd packets", min_value=0.0, value=float(base_values.get("Total Bwd packets", 5.0))
        )
        flow_input["Packet Length Mean"] = c1.number_input(
            "Packet Length Mean", min_value=0.0, value=float(base_values.get("Packet Length Mean", 100.0))
        )
        flow_input["Flow Bytes/s"] = c2.number_input(
            "Flow Bytes/s", min_value=0.0, value=float(base_values.get("Flow Bytes/s", 500.0))
        )
        flow_input["Flow Packets/s"] = c3.number_input(
            "Flow Packets/s", min_value=0.0, value=float(base_values.get("Flow Packets/s", 10.0))
        )

        protocol_options = [0, 1, 6, 17]
        default_proto = int(base_values.get("Protocol", 6))
        if default_proto not in protocol_options:
            default_proto = 6
        flow_input["Protocol"] = c1.selectbox(
            "Protocol (6=TCP, 17=UDP, 1=ICMP, 0=Other)",
            protocol_options,
            index=protocol_options.index(default_proto),
        )
        flow_input["SYN Flag Count"] = c2.number_input(
            "SYN Flag Count", min_value=0.0, value=float(base_values.get("SYN Flag Count", 0.0))
        )
        flow_input["ACK Flag Count"] = c3.number_input(
            "ACK Flag Count", min_value=0.0, value=float(base_values.get("ACK Flag Count", 1.0))
        )

        # Prepare and run predictions
        prepared_flow = prepare_single_flow(
            flow_input, models["config"], models["scaler"]
        )

        cluster_id = int(models["kmeans"].predict(prepared_flow)[0])
        iso_pred = int(models["isolation_forest"].predict(prepared_flow)[0])
        iso_score = float(models["isolation_forest"].decision_function(prepared_flow)[0])
        status_text = "Potential Anomaly" if iso_pred == -1 else "Normal Traffic"

        st.subheader("Prediction Results")
        r1, r2, r3 = st.columns(3)
        r1.metric("Assigned Cluster (KMeans)", f"Cluster {cluster_id}")
        r2.metric("Anomaly Check (Isolation Forest)", status_text)
        r3.metric("Normality Score", f"{iso_score:.4f}")

        if iso_pred == -1:
            st.warning("Isolation Forest flagged this flow as unusual compared to typical traffic.")
        else:
            st.success("Isolation Forest considers this flow consistent with normal traffic.")

        # Nearest similar flows
        distances, indices = models["nearest_neighbors"].kneighbors(prepared_flow, n_neighbors=5)
        neighbors_table = pd.DataFrame(
            {
                "Similar_Flow_Index": indices[0],
                "Euclidean_Distance": distances[0],
            }
        )
        st.subheader("Top 5 Closest Flows (Nearest Neighbors)")
        st.dataframe(neighbors_table, width="stretch")


# ---------------------------------------------------------
# 8. Dashboard Page (Final Model Summary)
# ---------------------------------------------------------
elif page == "Dashboard":
    st.header("📊 Interactive Analytics Dashboard")
    st.write("Final comparison of clustering and anomaly detection models.")

    final_eval_path = REPORTS_DIR / "final_model_evaluation.csv"

    if not final_eval_path.exists():
        st.warning("Final model evaluation report not found.")
    else:
        final_df = load_csv(str(final_eval_path))

        clustering_only = final_df.dropna(subset=["Silhouette_Score"])
        anomaly_only = final_df.dropna(subset=["F1_Score"])

        col1, col2, col3 = st.columns(3)
        if not clustering_only.empty:
            best_cluster = clustering_only.loc[
                clustering_only["Silhouette_Score"].idxmax()
            ]
            col1.metric(
                "Best Clustering Model",
                best_cluster["Model"],
                f"Silhouette: {best_cluster['Silhouette_Score']:.4f}",
            )
        if not anomaly_only.empty:
            best_anom = anomaly_only.loc[anomaly_only["F1_Score"].idxmax()]
            col2.metric(
                "Best Anomaly Model",
                best_anom["Model"],
                f"F1: {best_anom['F1_Score']:.4f}",
            )
            col3.metric(
                "Highest Anomaly Precision",
                f"{anomaly_only['Precision'].max():.4f}",
            )

        st.subheader("Final Model Evaluation Table")
        st.dataframe(final_df, width="stretch")

        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            if not clustering_only.empty:
                fig_sil = px.bar(
                    clustering_only,
                    x="Model",
                    y="Silhouette_Score",
                    color="Model",
                    text_auto=".4f",
                    title="Clustering Models — Silhouette Score",
                )
                fig_sil.update_layout(showlegend=False, yaxis_range=[0, 1])
                st.plotly_chart(fig_sil, width="stretch")

        with chart_col2:
            if not anomaly_only.empty:
                anom_melted = anomaly_only.melt(
                    id_vars="Model",
                    value_vars=["Precision", "Recall", "F1_Score"],
                    var_name="Metric",
                    value_name="Score",
                )
                fig_anom = px.bar(
                    anom_melted,
                    x="Metric",
                    y="Score",
                    color="Model",
                    barmode="group",
                    text_auto=".4f",
                    title="Anomaly Models — DBSCAN vs Isolation Forest",
                )
                fig_anom.update_layout(yaxis_range=[0, 0.35])
                st.plotly_chart(fig_anom, width="stretch")


# ---------------------------------------------------------
# 9. About Page
# ---------------------------------------------------------
elif page == "About":
    st.header("About FlowGuard")
    st.write(
        "FlowGuard is a machine learning project built to understand network "
        "traffic, group similar connection behaviors, and spot suspicious "
        "activity on the CICIDS-2017 dataset."
    )
    st.subheader("Tools Used")
    st.markdown(
        """
        - **Python & Pandas** for data cleaning and preparation
        - **Scikit-learn** for scaling, KMeans, Hierarchical Clustering, DBSCAN, Isolation Forest, and Nearest Neighbors
        - **Matplotlib, Seaborn & Plotly** for visualizations
        - **Streamlit** for this interactive dashboard and live predictor
        """
    )
