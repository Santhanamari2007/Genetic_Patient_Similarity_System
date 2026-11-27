import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

ID_HINTS = ("id", "patient", "name", "record", "index")
TARGET_HINTS = ("target", "label", "class", "diagnosis", "disorder", "disease", "status")

def get_candidate_features(df):
    """Return usable numeric/categorical columns, excluding likely IDs and outcome labels."""
    candidates = []
    for col in df.columns:
        low = str(col).strip().lower()
        if any(h in low for h in ID_HINTS + TARGET_HINTS):
            continue
        if df[col].nunique(dropna=True) <= 1:
            continue
        if df[col].dtype == "object" or pd.api.types.is_numeric_dtype(df[col]):
            candidates.append(col)
    if not candidates:
        candidates = [c for c in df.columns if df[c].nunique(dropna=True) > 1]
    return candidates

def preprocess_data(df, selected_features=None):
    if df is None or df.empty:
        raise ValueError("The uploaded dataset is empty.")
    selected = selected_features or get_candidate_features(df)
    selected = [c for c in selected if c in df.columns]
    if not selected:
        raise ValueError("Select at least one valid feature column.")

    X = df[selected].copy()
    # Drop columns that are entirely missing or constant.
    X = X.dropna(axis=1, how="all")
    X = X.loc[:, X.nunique(dropna=True) > 1]
    if X.shape[1] == 0:
        raise ValueError("Selected features contain no usable variation.")

    numeric_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    transformers = []
    if numeric_cols:
        numeric_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        transformers.append(("numeric", numeric_pipe, numeric_cols))
    if categorical_cols:
        categorical_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ])
        transformers.append(("categorical", categorical_pipe, categorical_cols))

    processor = ColumnTransformer(transformers, remainder="drop")
    matrix = processor.fit_transform(X)
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape[0] < 3:
        raise ValueError("At least three patient rows are required for clustering.")
    if not np.isfinite(matrix).all():
        raise ValueError("Preprocessing produced non-finite values. Check the dataset.")
    return matrix, X.index.tolist(), list(X.columns), processor
