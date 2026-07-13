#!/usr/bin/env python
"""Step 3 补充: MLP 快速训练 + 汇总."""
import os, sys, logging, json, pickle, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, hamming_loss
from utils_plot import setup_style, save_figure

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    handlers=[logging.StreamHandler(sys.stdout)])

# Paths
INPUT_TSV = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/dreams_export/paid_dreams_ready.tsv"
INPUT_FP = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/dreams_export/paid_fingerprints_2214.npy"
OUT_DIR = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/step3_output"
PLOTS_DIR = "E:/working/gym-test/dataconv_zjh/数据处理/dataset_construction/plots/step3_structure_prediction"
os.makedirs(OUT_DIR + "/models", exist_ok=True)
os.makedirs(OUT_DIR + "/results", exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

# ---- Load ----
logging.info("Loading data...")
df = pd.read_csv(INPUT_TSV, sep="\t")
fp = np.load(INPUT_FP)
fold_col = "fold_ood" if "fold_ood" in df.columns else "fold"
valid = fp.sum(axis=1) > 0
fold_all = df[fold_col].values[valid]

# ---- Build features (same as step3) ----
logging.info("Building features...")
X = np.zeros((valid.sum(), 1502), dtype=np.float32)
mzs_list = df["mzs"].values[valid]
intens_list = df["intensities"].values[valid]
prec_list = df["precursor_mz"].values[valid]
for i in tqdm(range(len(mzs_list)), desc="  Binning"):
    try:
        mzs = np.array([float(x) for x in str(mzs_list[i]).split(",") if x.strip()])
        intens = np.array([float(x) for x in str(intens_list[i]).split(",") if x.strip()])
        for mz, iv in zip(mzs, intens):
            if 0 <= mz < 1500:
                bi = int(mz)
                if 0 <= bi < 1500:
                    X[i, bi] += iv
        if X[i].max() > 0:
            X[i, :1500] /= X[i].max()
    except: pass
    try:
        X[i, 1500] = float(prec_list[i]) if pd.notna(prec_list[i]) else 0
    except: pass
    X[i, 1501] = len(mzs)
# Normalize extra cols
for j in [1500, 1501]:
    col = X[:, j]
    X[:, j] = (col - col.mean()) / (col.std() + 1e-10)

# PCA
pca = PCA(n_components=256, random_state=42)
X_pca = pca.fit_transform(X)
logging.info(f"  PCA(256) explained: {pca.explained_variance_ratio_.sum():.1%}")

y_all = fp[valid]
train_idx = np.where(fold_all == "train")[0]
test_idx = np.where(fold_all == "test")[0]
val_idx = np.where(fold_all == "val")[0]
X_train, y_train = X_pca[train_idx], y_all[train_idx]
X_test, y_test = X_pca[test_idx], y_all[test_idx]
X_val, y_val = X_pca[val_idx], y_all[val_idx]
logging.info(f"  Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")

# ---- Evaluate function ----
def evaluate(y_true, y_pred):
    n = len(y_true)
    tanimoto = np.array([
        np.dot(y_true[i].astype(float), y_pred[i].astype(float)) /
        max(np.sum(y_true[i] | y_pred[i]), 1)
        for i in range(n)
    ])
    true_bits = y_true.sum(axis=1)
    correct = (y_true * y_pred).sum(axis=1)
    cov = np.divide(correct, true_bits, out=np.zeros_like(correct, dtype=float), where=true_bits > 0)
    return {
        "tanimoto_mean": float(tanimoto.mean()),
        "tanimoto_median": float(np.median(tanimoto)),
        "tanimoto_std": float(tanimoto.std()),
        "tanimoto_above_0_5": float((tanimoto > 0.5).mean()),
        "tanimoto_above_0_7": float((tanimoto > 0.7).mean()),
        "bit_f1": float(f1_score(y_true.ravel(), y_pred.ravel(), zero_division=0)),
        "bit_accuracy": float(accuracy_score(y_true.ravel(), y_pred.ravel())),
        "bit_precision": float(precision_score(y_true.ravel(), y_pred.ravel(), zero_division=0)),
        "bit_recall": float(recall_score(y_true.ravel(), y_pred.ravel(), zero_division=0)),
        "hamming_loss": float(hamming_loss(y_true, y_pred)),
        "coverage_mean": float(cov[cov > 0].mean()) if (cov > 0).any() else 0,
        "tanimoto_scores": tanimoto.tolist(),
    }

# ---- MLP ----
logging.info("Training MLP (sklearn, multi-output)...")
t0 = time.time()
mlp = MLPClassifier(
    hidden_layer_sizes=(512, 256), activation="relu", solver="adam",
    batch_size=128, learning_rate="adaptive", learning_rate_init=0.001,
    max_iter=200, early_stopping=True, validation_fraction=0.1,
    n_iter_no_change=10, random_state=42, verbose=False,
)
mlp.fit(X_train, y_train)
y_pred_mlp = mlp.predict(X_test)
r_mlp = evaluate(y_test, y_pred_mlp)
r_mlp["train_time_s"] = time.time() - t0
r_mlp["model"] = "MLP(sklearn)"
logging.info(f"  MLP: Tanimoto={r_mlp['tanimoto_mean']:.4f}, BitF1={r_mlp['bit_f1']:.4f}, "
             f">0.5={r_mlp['tanimoto_above_0_5']:.1%}, Time={r_mlp['train_time_s']:.0f}s, Iter={mlp.n_iter_}")

with open(os.path.join(OUT_DIR, "models", "mlp_sklearn.pkl"), "wb") as f:
    pickle.dump({"model": mlp, "pca": pca}, f)

# ---- Summary ----
all_r = {
    "FrequencyBaseline": {"tanimoto_mean": 0.2058, "bit_f1": 0.3344, "tanimoto_above_0_5": 0.0, "coverage_mean": 0.059, "train_time_s": 0.7},
    "kNN_k1": {"tanimoto_mean": 0.2617, "bit_f1": 0.4077, "tanimoto_above_0_5": 0.069, "coverage_mean": 0.150, "train_time_s": 0.9},
    "kNN_k3": {"tanimoto_mean": 0.2840, "bit_f1": 0.4375, "tanimoto_above_0_5": 0.066, "coverage_mean": 0.163, "train_time_s": 0.9},
    "kNN_k5": {"tanimoto_mean": 0.2937, "bit_f1": 0.4525, "tanimoto_above_0_5": 0.062, "coverage_mean": 0.170, "train_time_s": 0.9},
    "kNN_k10": {"tanimoto_mean": 0.3051, "bit_f1": 0.4690, "tanimoto_above_0_5": 0.053, "coverage_mean": 0.179, "train_time_s": 0.9},
    "RandomForest": {"tanimoto_mean": 0.2694, "bit_f1": 0.4226, "tanimoto_above_0_5": 0.020, "coverage_mean": 0.133, "train_time_s": 369},
    "MLP": r_mlp,
}

logging.info("\n" + "=" * 70)
logging.info("FINAL RESULTS: OOD Structure Prediction (547 spectra, 238 unseen scaffolds)")
logging.info("=" * 70)
hdr = f"{'Model':<22s} {'Tanimoto':>10s} {'BitF1':>8s} {'Coverage':>9s} {'T>0.5':>7s} {'Time(s)':>8s}"
logging.info(hdr)
logging.info("-" * len(hdr))
for name in sorted(all_r.keys(), key=lambda k: all_r[k]["tanimoto_mean"], reverse=True):
    r = all_r[name]
    logging.info(f"{name:<22s} {r['tanimoto_mean']:>10.4f} {r['bit_f1']:>8.4f} {r.get('coverage_mean',0):>8.1%} {r.get('tanimoto_above_0_5',0):>6.1%} {r.get('train_time_s',0):>7.0f}")

# Save
json_out = {k: {kk: vv for kk, vv in v.items() if kk != "tanimoto_scores"} for k, v in all_r.items()}
with open(os.path.join(OUT_DIR, "results", "step3_final_results.json"), "w") as f:
    json.dump(json_out, f, indent=2)

# ---- Plots ----
setup_style()
names = sorted(all_r.keys(), key=lambda k: all_r[k]["tanimoto_mean"], reverse=True)
colors = plt.cm.Set2(np.linspace(0, 1, len(names)))

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. Tanimoto bar
ax = axes[0, 0]
vals = [all_r[m]["tanimoto_mean"] for m in names]
bars = ax.barh(range(len(names)), vals, color=colors)
ax.set_yticks(range(len(names)))
ax.set_yticklabels(names, fontsize=9)
for b, v in zip(bars, vals):
    ax.text(b.get_width()+0.002, b.get_y()+b.get_height()/2, f"{v:.4f}", va="center", fontsize=9)
ax.set_xlabel("Mean Tanimoto Similarity")
ax.set_title("Structure Prediction on OOD Test Set\n(238 unseen Murcko scaffolds)")

# 2. Key metrics comparison
ax = axes[0, 1]
x = np.arange(len(names))
w = 0.25
for i, metric in enumerate(["coverage_mean", "tanimoto_above_0_5"]):
    vv = [all_r[m].get(metric, 0) for m in names]
    ax.bar(x + i*w, vv, w, label=metric.replace("_", " "))
ax.set_xticks(x + w)
ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
ax.set_title("Coverage & High-Similarity Rate")
ax.legend(fontsize=8)

# 3. Summary table
ax = axes[1, 0]
ax.axis("off")
rows = []
for m in names:
    r = all_r[m]
    rows.append([m[:20], f"{r['tanimoto_mean']:.4f}", f"{r['bit_f1']:.4f}",
                 f"{r.get('coverage_mean',0):.1%}", f"{r.get('tanimoto_above_0_5',0):.1%}"])
tbl = ax.table(cellText=rows, colLabels=["Model", "Tanimoto", "BitF1", "Coverage", "T>0.5"],
               cellLoc="center", loc="center")
tbl.auto_set_font_size(False)
tbl.set_fontsize(8)
tbl.scale(1.0, 1.4)
ax.set_title("Full Results Table", y=0.85)

# 4. Annotation
ax = axes[1, 1]
ax.axis("off")
best_name = max(names, key=lambda k: all_r[k]["tanimoto_mean"])
best_r = all_r[best_name]
text = (
    f"Best Model: {best_name}\n\n"
    f"Tanimoto Similarity: {best_r['tanimoto_mean']:.4f}\n"
    f"  (median: {best_r.get('tanimoto_median',0):.4f})\n"
    f"Bit F1: {best_r['bit_f1']:.4f}\n"
    f"Coverage: {best_r.get('coverage_mean',0):.1%}\n"
    f"Tanimoto > 0.5: {best_r.get('tanimoto_above_0_5',0):.1%}\n\n"
    f"OOD Challenge:\n"
    f"  Test compounds: 238\n"
    f"  Scaffolds in test: 238\n"
    f"  Train scaffolds: 222\n"
    f"  Overlap: ZERO\n\n"
    f"Interpretation:\n"
    f"  Model must generalize to\n"
    f"  completely unseen molecular\n"
    f"  skeletons. Tanimoto ~0.3\n"
    f"  indicates meaningful signal\n"
    f"  above random (0.03)."
)
ax.text(0.05, 0.95, text, transform=ax.transAxes, fontsize=10, fontfamily="monospace",
        verticalalignment="top", bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.3))

plt.tight_layout()
save_figure(fig, PLOTS_DIR, "step3_final_summary.png")
logging.info(f"  [PLOT] -> {PLOTS_DIR}/step3_final_summary.png")
plt.close()

logging.info("\nDone!")
