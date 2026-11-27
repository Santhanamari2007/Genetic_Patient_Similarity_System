import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (
    silhouette_score, calinski_harabasz_score, davies_bouldin_score,
    adjusted_rand_score, normalized_mutual_info_score
)
import plotly.figure_factory as ff
from .preprocessing import preprocess_data, get_candidate_features

def _safe_metric(func, X, labels):
    try:
        if len(set(labels)) < 2 or len(set(labels)) >= len(labels):
            return None
        return round(float(func(X, labels)), 4)
    except Exception:
        return None

def run_analysis(df, n_clusters=3, selected_features=None, max_dendrogram_samples=150):
    X, original_indices, feature_names, _ = preprocess_data(df, selected_features)
    n = X.shape[0]
    k = int(n_clusters)
    if k < 2 or k >= n:
        raise ValueError(f"Number of groups must be between 2 and {n-1}.")
    # Ward linkage is Euclidean-distance based.
    Z = linkage(X, method="ward", metric="euclidean")
    hierarchical = AgglomerativeClustering(n_clusters=k, linkage="ward")
    h_labels = hierarchical.fit_predict(X)
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km_labels = km.fit_predict(X)

    h_sil = _safe_metric(silhouette_score, X, h_labels)
    km_sil = _safe_metric(silhouette_score, X, km_labels)
    metrics = {
        "hierarchical_silhouette": h_sil,
        "calinski_harabasz": _safe_metric(calinski_harabasz_score, X, h_labels),
        "davies_bouldin": _safe_metric(davies_bouldin_score, X, h_labels)
    }

    # Limit dendrogram rendering for large datasets while preserving all clustering rows.
    if n > max_dendrogram_samples:
        from scipy.cluster.hierarchy import leaves_list
        order = leaves_list(Z)[:max_dendrogram_samples]
        # Build a readable dendrogram on a deterministic sample for visualization only.
        sample = X[np.linspace(0, n - 1, max_dendrogram_samples, dtype=int)]
        Z_plot = linkage(sample, method="ward")
        labels_plot = [f"Patient {i+1}" for i in range(len(sample))]
        fig = ff.create_dendrogram(sample, linkagefun=lambda _: Z_plot, labels=labels_plot)
    else:
        labels_plot = [f"Patient {i+1}" for i in range(n)]
        fig = ff.create_dendrogram(X, linkagefun=lambda _: Z, labels=labels_plot)
    fig.update_layout(
        title="Ward hierarchical clustering dendrogram",
        xaxis_title="Patients (leaf order)",
        yaxis_title="Ward linkage distance",
        height=560,
        margin=dict(l=30, r=20, t=60, b=80)
    )

    output = df.copy().reset_index(drop=True)
    output["hierarchical_group"] = h_labels + 1
    output["kmeans_group"] = km_labels + 1
    group_summary = []
    for group in sorted(np.unique(h_labels)):
        mask = h_labels == group
        group_summary.append({
            "group": f"Group {group + 1}",
            "patient_count": int(mask.sum()),
            "percentage": round(float(mask.mean() * 100), 1),
            "description": "Patients sharing patterns across the selected features"
        })

    return {
        "n_samples": int(n),
        "n_clusters": k,
        "selected_features": feature_names,
        "metrics": metrics,
        "comparison": {
            "hierarchical_silhouette": h_sil,
            "kmeans_silhouette": km_sil,
            "adjusted_rand_index": round(float(adjusted_rand_score(h_labels, km_labels)), 4),
            "normalized_mutual_info": round(float(normalized_mutual_info_score(h_labels, km_labels)), 4)
        },
        "group_summary": group_summary,
        "assignments": output.to_dict(orient="records"),
        "dendrogram": fig
    }
