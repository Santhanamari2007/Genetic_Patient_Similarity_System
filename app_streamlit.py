import streamlit as st
import pandas as pd
from pathlib import Path
import plotly.express as px
import plotly.graph_objects as go
DATA_FILE = Path(__file__).parent / "data" / "genetic_dataset.csv"

if DATA_FILE.exists():
    df = pd.read_csv(DATA_FILE)
    st.success("Sample genetic dataset loaded successfully!")
    st.write("Dataset Preview")
    st.dataframe(df.head())
else:
    st.error("CSV file not found. Check the data folder.")
    st.stop()
from src.clustering import run_analysis, get_candidate_features

st.set_page_config(page_title="Patient Similarity Dashboard", page_icon="🧬", layout="wide")
st.title("🧬 Patient Similarity Dashboard")
st.caption("Explore patient similarity patterns using Ward hierarchical clustering and K-Means.")

DEFAULT_FILE = Path("data/genetic_dataset.csv")
uploaded = st.sidebar.file_uploader("Upload your genetic/clinical CSV", type=["csv"])
if uploaded is not None:
    df = pd.read_csv(uploaded)
    data_label = uploaded.name
elif DEFAULT_FILE.exists():
    df = pd.read_csv(DEFAULT_FILE)
    data_label = str(DEFAULT_FILE)
else:
    st.error("Dataset not found. Upload a CSV or add data/genetic_dataset.csv.")
    st.stop()

st.sidebar.success(f"Loaded: {data_label}")
st.sidebar.write(f"Rows: {len(df):,} | Columns: {len(df.columns)}")
st.sidebar.header("Analysis settings")

candidates = get_candidate_features(df)
if not candidates:
    st.error("No usable numeric or categorical feature columns were found.")
    st.stop()

selected = st.sidebar.multiselect(
    "Select features",
    options=candidates,
    default=candidates[:min(8, len(candidates))],
    help="Choose genetic and clinical columns. Avoid patient names, IDs, and outcome labels."
)
if not selected:
    st.warning("Select at least one feature.")
    st.stop()

max_k = max(2, min(10, len(df) - 1))
k = st.sidebar.selectbox("Number of Groups", list(range(2, max_k + 1)), index=min(1, max_k - 2))
if st.sidebar.button("Generate Groups", type="primary"):
    st.session_state["analysis_result"] = run_analysis(
        df, n_clusters=k, selected_features=selected
    )
    st.session_state["analysis_k"] = k
    st.session_state["analysis_features"] = selected

if "analysis_result" not in st.session_state:
    st.info("Choose features and the number of groups, then click **Generate Groups**.")
    st.subheader("Dataset preview")
    st.dataframe(df.head(10), use_container_width=True)
    st.stop()

result = st.session_state["analysis_result"]
st.subheader("Dendrogram")
st.plotly_chart(result["dendrogram"], use_container_width=True)

m1, m2, m3, m4 = st.columns(4)
metrics = result["metrics"]
m1.metric("Patients analyzed", result["n_samples"])
m2.metric("Hierarchical silhouette", metrics.get("hierarchical_silhouette", "N/A"))
m3.metric("Calinski–Harabasz", metrics.get("calinski_harabasz", "N/A"))
m4.metric("Davies–Bouldin", metrics.get("davies_bouldin", "N/A"))

st.subheader("Group Information")
summary = pd.DataFrame(result["group_summary"])
st.dataframe(summary, use_container_width=True, hide_index=True)

assignments = pd.DataFrame(result["assignments"])
left, right = st.columns(2)
with left:
    st.subheader("Group sizes")
    fig = px.bar(summary, x="group", y="patient_count", color="group",
                 labels={"patient_count": "Patients", "group": "Group"})
    st.plotly_chart(fig, use_container_width=True)
with right:
    st.subheader("K-Means vs Hierarchical")
    comparison = result["comparison"]
    compare_df = pd.DataFrame({
        "Algorithm": ["Hierarchical (Ward)", "K-Means"],
        "Silhouette": [comparison.get("hierarchical_silhouette"), comparison.get("kmeans_silhouette")]
    })
    st.plotly_chart(px.bar(compare_df, x="Algorithm", y="Silhouette", color="Algorithm"),
                    use_container_width=True)
    st.caption(
        f"Adjusted Rand Index between assignments: "
        f"{comparison.get('adjusted_rand_index', 'N/A')} | "
        f"Normalized Mutual Information: {comparison.get('normalized_mutual_info', 'N/A')}"
    )

st.subheader("Patient group assignments")
st.dataframe(assignments, use_container_width=True, hide_index=True)
csv = assignments.to_csv(index=False).encode("utf-8")
st.download_button("Download group assignments (CSV)", csv, "patient_group_assignments.csv", "text/csv")

st.subheader("How to interpret the groups")
st.markdown(
    "- Patients in the same group are relatively similar across the selected, preprocessed features.\n"
    "- Ward's method merges groups to minimize the increase in within-group variance.\n"
    "- K-Means partitions observations around centroids; it may produce different groups because its objective and optimization differ.\n"
    "- These are exploratory statistical patterns, **not medical diagnoses or evidence of causation**."
)
