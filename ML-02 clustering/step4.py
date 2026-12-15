# evaluation.py
# Step 4: Evaluate clustering result (adapted for unlabeled 32-channel EEG data)
#   Internal metrics (no ground-truth label needed):
#       - Silhouette score       (higher is better, -1 to 1)
#       - Davies-Bouldin index   (lower is better)
#       - Calinski-Harabasz      (higher is better)
#   External metrics (optional, runs only if a ground-truth column is available):
#       - Adjusted Rand Index (ARI)
#       - Normalized Mutual Information (NMI)
#       - Purity
# Input : results/eeg_features.csv, results/cluster_result.csv
# Output: results/evaluation.csv
#         (plus crosstab_*.csv if a ground-truth label column exists)

import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)

OUT_DIR = "results"
LABEL_COL = "label"  # เปลี่ยนชื่อได้หากมีคอลัมน์ label จริงในอนาคต


def purity_score(true_label, cluster):
    table = pd.crosstab(cluster, true_label)
    return float(table.max(axis=1).sum() / table.values.sum())


def evaluate_internal(X, cluster, name):
    return {
        "model": name,
        "n_clusters": int(len(set(cluster))),
        "silhouette": float(silhouette_score(X, cluster)),
        "davies_bouldin": float(davies_bouldin_score(X, cluster)),
        "calinski_harabasz": float(calinski_harabasz_score(X, cluster)),
    }


def evaluate_external(X, true_label, cluster, name):
    row = evaluate_internal(X, cluster, name)
    row.update({
        "ARI": float(adjusted_rand_score(true_label, cluster)),
        "NMI": float(normalized_mutual_info_score(true_label, cluster)),
        "purity": purity_score(true_label, cluster),
    })
    return row


if __name__ == "__main__":
    features = pd.read_csv(os.path.join(OUT_DIR, "eeg_features.csv"))
    result = pd.read_csv(os.path.join(OUT_DIR, "cluster_result.csv"))

    meta_cols = [c for c in ["file", "label", "channel", "n_samples", "mean"] if c in features.columns]
    feature_cols = [c for c in features.columns if c not in meta_cols]
    X = StandardScaler().fit_transform(features[feature_cols])

    has_true_label = LABEL_COL in result.columns and result[LABEL_COL].notna().all()

    scores = []
    if has_true_label:
        label_5 = result[LABEL_COL]
        label_2 = result[LABEL_COL].apply(lambda x: "seizure" if x == "E" else "non-seizure")

        scores.append(evaluate_external(X, label_5, result["cluster_k5"], "KMeans k=5 vs A-E"))
        scores.append(evaluate_external(X, label_2, result["cluster_k2"], "KMeans k=2 vs seizure/non-seizure"))

        ct5 = pd.crosstab(label_5, result["cluster_k5"])
        ct2 = pd.crosstab(label_2, result["cluster_k2"])
        ct5.to_csv(os.path.join(OUT_DIR, "crosstab_k5.csv"))
        ct2.to_csv(os.path.join(OUT_DIR, "crosstab_k2.csv"))
        print("\n=== True label vs Cluster (k=5) ===")
        print(ct5)
        print("\n=== Seizure vs Cluster (k=2) ===")
        print(ct2)
    else:
        print(f"ไม่พบคอลัมน์เฉลย '{LABEL_COL}' ใน cluster_result.csv -> คำนวณเฉพาะ Internal metrics")
        scores.append(evaluate_internal(X, result["cluster_k5"], "KMeans k=5"))
        scores.append(evaluate_internal(X, result["cluster_k2"], "KMeans k=2"))

    scores_df = pd.DataFrame(scores).round(4)
    eval_path = os.path.join(OUT_DIR, "evaluation.csv")
    scores_df.to_csv(eval_path, index=False)

    print("\n=== Evaluation ===")
    print(scores_df.to_string(index=False))
    print("\nSaved ->", eval_path)