# Genetic Patient Similarity Analysis System

A learning/research project that explores patient similarity using **Ward's Hierarchical Agglomerative Clustering**, with a K-Means comparison, Flask JSON APIs, and a Streamlit dashboard.

> **Important:** This project is for educational and exploratory research only. Clusters are not diagnoses, treatment recommendations, or evidence of genetic causation. Use appropriately de-identified data and follow your institution's privacy and ethics requirements.

## 1. Open in VS Code

1. Extract `Genetic_Patient_Similarity_System.zip`.
2. Open the extracted folder in VS Code: **File → Open Folder**.
3. Open the VS Code terminal in that folder.

## 2. Create and activate a virtual environment (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

## 3. Install libraries

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 4. Add the Kaggle dataset

Download the CSV from:
https://www.kaggle.com/datasets/aibuzz/predict-the-genetic-disorders-datasetof-genomes/data

Place the downloaded CSV in the `data` folder and name it:

`genetic_dataset.csv`

A small synthetic demo CSV is already included, so you can test the application immediately. Replace it with the Kaggle CSV for your actual analysis.

## 5. Start the Streamlit dashboard

```powershell
python -m streamlit run app_streamlit.py
```

Open the Local URL printed in the terminal (usually http://localhost:8501).

In the sidebar:
- Upload your CSV or use `data/genetic_dataset.csv`.
- Select numeric and categorical features.
- Choose the number of groups.
- Click **Generate Groups**.
- Explore the dendrogram, group counts, metrics, and patient assignments.

## 6. Start the Flask API

Open a second terminal, activate `.venv`, then run:

```powershell
python app.py
```

API base URL: `http://127.0.0.1:5000`

### Health check

`GET http://127.0.0.1:5000/api/health`

### Analyze records

`POST http://127.0.0.1:5000/api/analyze`

Example JSON body:

```json
{
  "records": [
    {"age": 34, "gene_marker_a": 1.2, "symptom_group": "mild"},
    {"age": 51, "gene_marker_a": 2.4, "symptom_group": "moderate"},
    {"age": 29, "gene_marker_a": 0.8, "symptom_group": "mild"}
  ],
  "n_clusters": 2,
  "selected_features": ["age", "gene_marker_a", "symptom_group"]
}
```

`POST /api/groups` returns only group summaries and assignments. Send a JSON object with a non-empty `records` array, optional `n_clusters`, and optional `selected_features`.

## 7. Methodology

1. **Preprocessing:** median imputation for numeric columns; most-frequent imputation for categorical columns.
2. **Encoding:** one-hot encoding for categorical variables.
3. **Scaling:** standardization of numeric variables.
4. **Hierarchical clustering:** SciPy Ward linkage and scikit-learn AgglomerativeClustering.
5. **Dendrogram:** visualizes successive merges and their linkage distances.
6. **Metrics:** silhouette score, Calinski–Harabasz score, and Davies–Bouldin score.
7. **Comparison:** K-Means is run on the exact same preprocessed feature matrix and cluster count. Adjusted Rand Index and Normalized Mutual Information compare the two assignments.

## 8. Why K-Means and Hierarchical clustering may differ

Ward hierarchical clustering builds a nested tree by repeatedly merging the pair of clusters that produces the smallest increase in within-cluster sum of squares. K-Means iteratively assigns observations to centroids and minimizes within-cluster squared distances. Their search procedures, initialization behavior, and structural constraints differ, so the partitions can differ even with identical standardized features and the same number of clusters.

## Notes

- The included demo CSV is synthetic and is not real patient data.
- Feature selection is a research decision. Avoid IDs, names, and target/outcome columns to reduce leakage.
- The dendrogram is down-sampled for display when datasets are large; clustering and metrics still use all rows.
- Some metrics may show `N/A` when a valid score cannot be computed for the resulting labels.
