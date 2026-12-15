# tune_kmean.py
# Step 6: Fine-tune K-Means by changing its parameters (adapted for unlabeled 32-channel EEG data)
#
# Experiment 1 - Grid search
#   n_clusters : 2, 3, 4, 5, 6
#   init       : k-means++, random
#   n_init     : 1, 10, 20
#   max_iter   : 10, 100, 300
#   algorithm  : lloyd, elkan
#   scaler     : standard, minmax, robust
#
# Experiment 2 - Stability test
#   run the same setting with 10 different random seeds
#   to see how much init and n_init change the result
#
# Input : results/eeg_features.csv, results/cluster_result.csv
# Output: results/tuning_result.csv
#         results/tuning_best_per_k.csv
#         results/tuning_stability.csv
#         results/cluster_result_tuned.csv
#         (plus tuning_top10_ari.csv & crosstab_tuned.csv if ground-truth label exists)

import os
import time
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)

OUT_DIR = "results"
RANDOM_STATE = 42
LABEL_COL = "label"

K_LIST = [2, 3, 4, 5, 6]
INIT_LIST = ["k-means++", "random"]
N_INIT_LIST = [1, 10, 20]
MAX_ITER_LIST = [10, 100, 300]
ALGORITHM_LIST = ["lloyd", "elkan"]
SCALER_LIST = ["standard", "minmax", "robust"]


def purity_score(true_label, cluster):
    table = pd.crosstab(cluster, true_label)
    return float(table.max(axis=1).sum() / table.values.sum())


def get_scaler(name):
    if name == "standard":
        return StandardScaler()
    if name == "minmax":
        return MinMaxScaler()
    return RobustScaler()


def run_one(X, k, init, n_init, max_iter, algorithm, seed, true_label=None):
    start = time.time()
    model = KMeans(
        n_clusters=k,
        init=init,
        n_init=n_init,
        max_iter=max_iter,
        algorithm=algorithm,
        random_state=seed,
    )
    cluster = model.fit_predict(X)
    used_time = time.time() - start

    row = {
        "inertia": float(model.inertia_),
        "n_iter": int(model.n_iter_),
        "time_sec": float(used_time),
        "silhouette": float(silhouette_score(X, cluster)),
        "davies_bouldin": float(davies_bouldin_score(X, cluster)),
        "calinski_harabasz": float(calinski_harabasz_score(X, cluster)),
    }

    if true_label is not None:
        label_2 = true_label.apply(lambda x: "seizure" if x == "E" else "non-seizure")
        row.update({
            "ARI_5class": float(adjusted_rand_score(true_label, cluster)),
            "NMI_5class": float(normalized_mutual_info_score(true_label, cluster)),
            "purity_5class": purity_score(true_label, cluster),
            "ARI_seizure": float(adjusted_rand_score(label_2, cluster)),
            "purity_seizure": purity_score(label_2, cluster),
        })

    return row, cluster


if __name__ == "__main__":
    df = pd.read_csv(os.path.join(OUT_DIR, "eeg_features.csv"))
    meta_cols = [c for c in ["file", "label", "channel", "n_samples", "mean"] if c in df.columns]
    feature_cols = [c for c in df.columns if c not in meta_cols]

    has_true_label = LABEL_COL in df.columns and df[LABEL_COL].notna().all()
    true_label = df[LABEL_COL] if has_true_label else None

    valid_k_list = [k for k in K_LIST if 2 <= k < len(df)]
    if not valid_k_list:
        raise ValueError("จำนวนแถวข้อมูลน้อยเกินไปสำหรับจัดกลุ่มแบบ k >= 2")

    # scale data once for each scaler
    X_scaled = {s: get_scaler(s).fit_transform(df[feature_cols]) for s in SCALER_LIST}

    # ---------- Experiment 1: grid search ----------
    print("=== Experiment 1: Grid search ===")
    rows = []
    total = (
        len(SCALER_LIST)
        * len(valid_k_list)
        * len(INIT_LIST)
        * len(N_INIT_LIST)
        * len(MAX_ITER_LIST)
        * len(ALGORITHM_LIST)
    )
    count = 0
    for scaler in SCALER_LIST:
        for k in valid_k_list:
            for init in INIT_LIST:
                for n_init in N_INIT_LIST:
                    for max_iter in MAX_ITER_LIST:
                        for algorithm in ALGORITHM_LIST:
                            score, _ = run_one(
                                X_scaled[scaler],
                                k,
                                init,
                                n_init,
                                max_iter,
                                algorithm,
                                RANDOM_STATE,
                                true_label=true_label,
                            )
                            row = {
                                "scaler": scaler,
                                "k": k,
                                "init": init,
                                "n_init": n_init,
                                "max_iter": max_iter,
                                "algorithm": algorithm,
                            }
                            row.update(score)
                            rows.append(row)
                            count += 1
        print(f"scaler {scaler} done ({count}/{total})")

    tuning = pd.DataFrame(rows).round(4)
    tuning.to_csv(os.path.join(OUT_DIR, "tuning_result.csv"), index=False)

    # best setting for each (scaler, k) by highest silhouette, tie-break by n_init & max_iter
    sorted_tuning = tuning.sort_values(["silhouette", "n_init", "max_iter"], ascending=False)
    best_per_k = sorted_tuning.drop_duplicates(["scaler", "k"]).sort_values(["scaler", "k"]).reset_index(drop=True)
    best_per_k.to_csv(os.path.join(OUT_DIR, "tuning_best_per_k.csv"), index=False)

    print("\nBest setting for each scaler and k (by silhouette):")
    show_cols = [
        "scaler",
        "k",
        "init",
        "n_init",
        "max_iter",
        "algorithm",
        "silhouette",
        "davies_bouldin",
        "calinski_harabasz",
    ]
    print(best_per_k[show_cols].to_string(index=False))

    if has_true_label and "ARI_5class" in tuning.columns:
        top_ari = tuning[tuning["k"] == 5].sort_values("ARI_5class", ascending=False).head(10)
        top_ari.to_csv(os.path.join(OUT_DIR, "tuning_top10_ari.csv"), index=False)

    # ---------- Experiment 2: stability with 10 seeds ----------
    target_k = 5 if 5 in valid_k_list else max(valid_k_list)
    print(f"\n=== Experiment 2: Stability (10 seeds, standard scaler, k={target_k}) ===")
    stab_rows = []
    for init in INIT_LIST:
        for n_init in N_INIT_LIST:
            for seed in range(10):
                score, _ = run_one(
                    X_scaled["standard"],
                    target_k,
                    init,
                    n_init,
                    300,
                    "lloyd",
                    seed,
                    true_label=true_label,
                )
                row = {"init": init, "n_init": n_init, "seed": seed}
                row.update(score)
                stab_rows.append(row)

    stability = pd.DataFrame(stab_rows).round(4)
    stability.to_csv(os.path.join(OUT_DIR, "tuning_stability.csv"), index=False)

    summary = stability.groupby(["init", "n_init"]).agg(
        inertia_mean=("inertia", "mean"),
        inertia_std=("inertia", "std"),
        silhouette_mean=("silhouette", "mean"),
        silhouette_std=("silhouette", "std"),
    ).round(4)
    print(summary)

    # ---------- Train the tuned model ----------
    tuned = best_per_k[(best_per_k["scaler"] == "standard") & (best_per_k["k"] == target_k)].iloc[0]
    print(
        f"\nTuned model (standard, k={target_k}): init = {tuned['init']}, "
        f"n_init = {tuned['n_init']}, max_iter = {tuned['max_iter']}, algorithm = {tuned['algorithm']}"
    )

    _, cluster = run_one(
        X_scaled["standard"],
        target_k,
        tuned["init"],
        int(tuned["n_init"]),
        int(tuned["max_iter"]),
        tuned["algorithm"],
        RANDOM_STATE,
        true_label=true_label,
    )

    base_path = os.path.join(OUT_DIR, "cluster_result.csv")
    if os.path.exists(base_path):
        base = pd.read_csv(base_path)
        keep_cols = [c for c in ["file", "label", "channel", "pc1", "pc2"] if c in base.columns]
        result = base[keep_cols].copy()
    else:
        id_cols = [c for c in ["file", "label", "channel"] if c in df.columns]
        result = df[id_cols].copy() if id_cols else pd.DataFrame(index=df.index)

    result["cluster_tuned"] = cluster
    result.to_csv(os.path.join(OUT_DIR, "cluster_result_tuned.csv"), index=False)

    if has_true_label and LABEL_COL in result.columns:
        ct = pd.crosstab(result[LABEL_COL], result["cluster_tuned"])
        ct.to_csv(os.path.join(OUT_DIR, "crosstab_tuned.csv"))
        print(ct)

    print("\nSaved -> results/tuning_result.csv, tuning_best_per_k.csv, tuning_stability.csv, cluster_result_tuned.csv")