# plot_result.py
# Step 5: Read available .csv results and plot figures (adapted for 32-channel EEG data)
# Input : results/*.csv
# Output: figures/*.png

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

OUT_DIR = "results"
FIG_DIR = "figures"
FS = 256.0  # ปรับให้ตรงกับ sampling rate (Hz) จริงของข้อมูลคุณ

COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown"]


def plot_raw_signal():
    raw_path = os.path.join(OUT_DIR, "eeg_raw.csv")
    if not os.path.exists(raw_path):
        return
    raw = pd.read_csv(raw_path)
    ch_cols = [c for c in raw.columns if c != "sample_index"]
    if not ch_cols:
        return

    sample_chs = ch_cols[: min(5, len(ch_cols))]
    time = np.arange(len(raw)) / FS

    fig, axes = plt.subplots(len(sample_chs), 1, figsize=(12, 2.2 * len(sample_chs)), sharex=True)
    if len(sample_chs) == 1:
        axes = [axes]

    for i, ch in enumerate(sample_chs):
        axes[i].plot(time, raw[ch].values, color=COLORS[i % len(COLORS)], linewidth=0.6)
        axes[i].set_title(f"Channel: {ch}", fontsize=10)
        axes[i].set_ylabel("Amplitude")
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "1_raw_signal.png"), dpi=150)
    plt.close()


def plot_feature_distribution():
    feat_path = os.path.join(OUT_DIR, "eeg_features.csv")
    if not os.path.exists(feat_path):
        return
    feat = pd.read_csv(feat_path)
    candidates = ["std", "line_length", "zero_cross", "log_delta", "log_alpha", "log_beta"]
    show = [c for c in candidates if c in feat.columns]
    if not show:
        return

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    for i, col in enumerate(show):
        axes[i].boxplot(feat[col].dropna(), tick_labels=[col])
        axes[i].set_title(col)
        axes[i].set_ylabel("Value")
    for j in range(len(show), len(axes)):
        axes[j].axis("off")

    plt.suptitle("Feature distribution across EEG channels")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "2_feature_boxplot.png"), dpi=150)
    plt.close()


def plot_elbow():
    elbow_path = os.path.join(OUT_DIR, "elbow_result.csv")
    if not os.path.exists(elbow_path):
        return
    elbow = pd.read_csv(elbow_path)

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(elbow["k"], elbow["inertia"], "o-", color="tab:blue", label="Inertia (WCSS)")
    ax1.set_xlabel("Number of clusters (k)")
    ax1.set_ylabel("Inertia (WCSS)", color="tab:blue")

    ax2 = ax1.twinx()
    ax2.plot(elbow["k"], elbow["silhouette"], "s--", color="tab:red", label="Silhouette")
    ax2.set_ylabel("Silhouette score", color="tab:red")

    plt.title("Elbow method and Silhouette score")
    fig.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "3_elbow.png"), dpi=150)
    plt.close()


def plot_cluster_pca():
    res_path = os.path.join(OUT_DIR, "cluster_result.csv")
    if not os.path.exists(res_path):
        return
    res = pd.read_csv(res_path)

    # k = 5
    if "cluster_k5" in res.columns:
        fig, ax = plt.subplots(figsize=(8, 6))
        for c in sorted(res["cluster_k5"].unique()):
            sub = res[res["cluster_k5"] == c]
            ax.scatter(sub["pc1"], sub["pc2"], s=45, color=COLORS[c % len(COLORS)], label=f"Cluster {c}")
            if "channel" in sub.columns:
                for _, row in sub.iterrows():
                    ax.annotate(str(row["channel"]), (row["pc1"], row["pc2"]), fontsize=7, alpha=0.8)
        ax.set_title("K-Means result in PCA space (k=5)")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "4_cluster_pca_k5.png"), dpi=150)
        plt.close()

    # k = 2
    if "cluster_k2" in res.columns:
        fig, ax = plt.subplots(figsize=(8, 6))
        for c in sorted(res["cluster_k2"].unique()):
            sub = res[res["cluster_k2"] == c]
            ax.scatter(sub["pc1"], sub["pc2"], s=45, color=COLORS[c % len(COLORS)], label=f"Cluster {c}")
            if "channel" in sub.columns:
                for _, row in sub.iterrows():
                    ax.annotate(str(row["channel"]), (row["pc1"], row["pc2"]), fontsize=7, alpha=0.8)
        ax.set_title("K-Means result in PCA space (k=2)")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "5_cluster_pca_k2.png"), dpi=150)
        plt.close()


def plot_crosstab(file_name, title, out_name):
    path = os.path.join(OUT_DIR, file_name)
    if not os.path.exists(path):
        return
    ct = pd.read_csv(path, index_col=0)

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(ct.values, cmap="Blues")
    ax.set_xticks(range(len(ct.columns)))
    ax.set_xticklabels(["Cluster " + str(c) for c in ct.columns])
    ax.set_yticks(range(len(ct.index)))
    ax.set_yticklabels(ct.index)
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            v = ct.values[i, j]
            color = "white" if v > ct.values.max() / 2 else "black"
            ax.text(j, i, str(v), ha="center", va="center", color=color)
    ax.set_xlabel("K-Means cluster")
    ax.set_ylabel("True label")
    ax.set_title(title)
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, out_name), dpi=150)
    plt.close()


def plot_evaluation():
    ev_path = os.path.join(OUT_DIR, "evaluation.csv")
    if not os.path.exists(ev_path):
        return
    ev = pd.read_csv(ev_path)
    candidates = ["silhouette", "ARI", "NMI", "purity"]
    metrics = [m for m in candidates if m in ev.columns]
    if not metrics:
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    width = 0.35
    x = np.arange(len(metrics))
    for i in range(len(ev)):
        values = ev.loc[i, metrics].values.astype(float)
        pos = x + i * width
        bars = ax.bar(pos, values, width, label=ev.loc[i, "model"])
        for b, v in zip(bars, values):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x + width / 2 if len(ev) > 1 else x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, max(1.05, float(ev[metrics].max().max()) * 1.15))
    ax.set_ylabel("Score")
    ax.set_title("Clustering evaluation")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "8_evaluation.png"), dpi=150)
    plt.close()


def plot_tuning_scaler_k():
    best_path = os.path.join(OUT_DIR, "tuning_best_per_k.csv")
    if not os.path.exists(best_path):
        return
    best = pd.read_csv(best_path)
    candidates = [
        ("silhouette", "Silhouette (no label)"),
        ("ARI_5class", "ARI vs Set A-E"),
        ("purity_seizure", "Purity seizure vs non-seizure"),
    ]
    available = [(col, title) for col, title in candidates if col in best.columns]
    if not available:
        return

    fig, axes = plt.subplots(1, len(available), figsize=(5.5 * len(available), 4.5))
    if len(available) == 1:
        axes = [axes]

    for i, (m, title) in enumerate(available):
        for j, scaler in enumerate(["standard", "minmax", "robust"]):
            sub = best[best["scaler"] == scaler]
            if not sub.empty:
                axes[i].plot(sub["k"], sub[m], "o-", color=COLORS[j], label=scaler)
        axes[i].set_title(title)
        axes[i].set_xlabel("k")
        axes[i].set_xticks(sorted(best["k"].unique()))
        axes[i].legend()

    plt.suptitle("Tuning: effect of scaler and k (best setting of each)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "9_tuning_scaler_k.png"), dpi=150)
    plt.close()


def plot_tuning_params():
    tune_path = os.path.join(OUT_DIR, "tuning_result.csv")
    if not os.path.exists(tune_path):
        return
    t = pd.read_csv(tune_path)
    target_k = 5 if 5 in t["k"].unique() else int(sorted(t["k"].unique())[-1])
    t = t[(t["scaler"] == "standard") & (t["k"] == target_k)]
    if t.empty:
        return

    params = ["init", "n_init", "max_iter", "algorithm"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for i, p in enumerate(params):
        mean_score = t.groupby(p)[["inertia", "silhouette"]].mean()
        names = [str(v) for v in mean_score.index]

        axes[0, i].bar(names, mean_score["inertia"], color="tab:blue")
        axes[0, i].set_ylim(mean_score["inertia"].min() * 0.97, mean_score["inertia"].max() * 1.01)
        axes[0, i].set_title(f"{p} -> inertia (lower better)")

        axes[1, i].bar(names, mean_score["silhouette"], color="tab:red")
        axes[1, i].set_ylim(mean_score["silhouette"].min() * 0.97, mean_score["silhouette"].max() * 1.01)
        axes[1, i].set_title(f"{p} -> silhouette (higher better)")

    plt.suptitle(f"Tuning: average effect of each parameter (standard scaler, k={target_k})")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "10_tuning_params.png"), dpi=150)
    plt.close()


def plot_tuning_stability():
    st_path = os.path.join(OUT_DIR, "tuning_stability.csv")
    if not os.path.exists(st_path):
        return
    st = pd.read_csv(st_path)
    groups = []
    names = []
    for init in ["k-means++", "random"]:
        for n_init in [1, 10, 20]:
            sub = st[(st["init"] == init) & (st["n_init"] == n_init)]
            if not sub.empty:
                groups.append(sub)
                names.append(f"{init}\nn_init={n_init}")
    if not groups:
        return

    has_ari = "ARI_5class" in st.columns
    ncols = 2 if has_ari else 1
    fig, axes = plt.subplots(1, ncols, figsize=(7.5 * ncols, 5))
    if ncols == 1:
        axes = [axes]

    axes[0].boxplot([g["inertia"] for g in groups], tick_labels=names)
    axes[0].set_title("Inertia over 10 random seeds (lower better)")

    if has_ari:
        axes[1].boxplot([g["ARI_5class"] for g in groups], tick_labels=names)
        axes[1].set_title("ARI vs Set A-E over 10 random seeds")

    plt.suptitle("Tuning: stability of init and n_init (standard scaler)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "11_tuning_stability.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)

    plot_raw_signal()
    plot_feature_distribution()
    plot_elbow()
    plot_cluster_pca()
    plot_crosstab("crosstab_k5.csv", "True label vs Cluster (k=5)", "6_crosstab_k5.png")
    plot_crosstab("crosstab_k2.csv", "Seizure vs Cluster (k=2)", "7_crosstab_k2.png")
    plot_evaluation()

    # figures from tune_kmean.py (only if those result files exist)
    if os.path.exists(os.path.join(OUT_DIR, "tuning_result.csv")):
        plot_tuning_scaler_k()
        plot_tuning_params()
        plot_tuning_stability()
        plot_crosstab("crosstab_tuned.csv", "True label vs Cluster (tuned k=5)", "12_crosstab_tuned.png")

    print("Saved available figures in folder:", FIG_DIR)