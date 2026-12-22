import argparse
import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=str, required=True)
    parser.add_argument("--n-clusters", type=int, default=2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(args.data_path)
    X = df.drop(columns=["Target"], errors="ignore")

    model = KMeans(
        n_clusters=args.n_clusters,
        random_state=args.random_state,
        n_init=20
    )

    labels = model.fit_predict(X)

    metrics = {
        "silhouette_score": float(silhouette_score(X, labels)),
        "davies_bouldin_index": float(davies_bouldin_score(X, labels)),
        "calinski_harabasz_score": float(
            calinski_harabasz_score(X, labels)
        ),
        "inertia": float(model.inertia_),
    }

    output_dir = Path("artifacts")
    output_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, output_dir / "kmeans_model.joblib")

    result = df.copy()
    result["Cluster"] = labels
    result.to_csv(output_dir / "hasil_clustering.csv", index=False)

    with open(output_dir / "metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)

    mlflow.log_param("algorithm", "KMeans")
    mlflow.log_param("n_clusters", args.n_clusters)
    mlflow.log_param("random_state", args.random_state)
    mlflow.log_param("n_init", 20)

    mlflow.log_metrics(metrics)

    mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="kmeans_model"
    )

    mlflow.log_artifacts(str(output_dir), artifact_path="outputs")

    print("\nTRAINING CI BERHASIL")
    print("Jumlah data:", len(df))
    print("Jumlah fitur:", X.shape[1])
    print("\nDistribusi cluster:")
    print(result["Cluster"].value_counts().sort_index())
    print("\nMetrik evaluasi:")
    print(json.dumps(metrics, indent=4))
    print("\nArtefak tersimpan di:", output_dir.resolve())


if __name__ == "__main__":
    main()
