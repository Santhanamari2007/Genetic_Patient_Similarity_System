from flask import Flask, request, jsonify
import pandas as pd
from src.clustering import run_analysis

app = Flask(__name__)

@app.get("/api/health")
def health():
    return jsonify({"status": "ok", "message": "Genetic Patient Similarity API is running"})

@app.post("/api/analyze")
def analyze():
    payload = request.get_json(silent=True) or {}
    records = payload.get("records")
    if not isinstance(records, list) or not records:
        return jsonify({"error": "Send JSON containing a non-empty 'records' array."}), 400
    try:
        df = pd.DataFrame(records)
        result = run_analysis(
            df,
            n_clusters=int(payload.get("n_clusters", 3)),
            selected_features=payload.get("selected_features"),
            max_dendrogram_samples=int(payload.get("max_dendrogram_samples", 150))
        )
        result["dendrogram_json"] = result["dendrogram"].to_json()
        result.pop("dendrogram", None)
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

@app.post("/api/groups")
def groups():
    payload = request.get_json(silent=True) or {}
    records = payload.get("records")
    if not isinstance(records, list) or not records:
        return jsonify({"error": "Send JSON containing a non-empty 'records' array."}), 400
    try:
        df = pd.DataFrame(records)
        result = run_analysis(
            df,
            n_clusters=int(payload.get("n_clusters", 3)),
            selected_features=payload.get("selected_features")
        )
        return jsonify({
            "n_clusters": result["n_clusters"],
            "group_summary": result["group_summary"],
            "assignments": result["assignments"]
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
