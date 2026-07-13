#!/usr/bin/env python
# coding: utf-8
"""
Step 3: 结构解析挑战 — Spectrum → Molecular Fingerprint Prediction (优化版)

任务:
    从质谱图预测分子 2214 维指纹, 在 OOD 测试集上评估泛化能力

模型 (全部使用 sklearn 原生 multi-output 支持, 无需 per-bit 训练):
    1. Bit-Frequency Baseline     (预测训练集中最常见的 bit)
    2. kNN-Spectrum               (谱图余弦相似度 → 最近邻平均指纹)
    3. RandomForest Multi-Output  (单模型, sklearn 原生 multi-output)
    4. XGBoost Multi-Output       (MultiOutputClassifier 包装)
    5. MLP Classifier             (sklearn MLPClassifier, GPU-free)

评估指标 (OOD Test Set):
    - Tanimoto Similarity (主要指标)
    - Exact Match Ratio
    - Per-Bit Accuracy / Precision / Recall / F1
    - Coverage (true bits recovered)

运行方式:
    python step3_structure_prediction.py
"""

import os, sys, logging, json, pickle, time, warnings
from typing import Dict, Optional
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    hamming_loss, jaccard_score,
)
import xgboost as xgb

from utils_plot import setup_style, save_figure

warnings.filterwarnings("ignore")

# ============================================================
# 配置
# ============================================================

INPUT_TSV = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/dreams_export/paid_dreams_ready.tsv"
INPUT_FP_NPY = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/dreams_export/paid_fingerprints_2214.npy"
INPUT_METADATA = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/step6_output/final_dataset_metadata.csv"

OUTPUT_DIR = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/step3_output"
MODELS_DIR = os.path.join(OUTPUT_DIR, "models")
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")
NEW_PLOTS_DIR = "E:/working/gym-test/dataconv_zjh/数据处理/dataset_construction/plots/step3_structure_prediction"
RESULTS_JSON = os.path.join(RESULTS_DIR, "step3_results.json")

RANDOM_SEED = 42
N_JOBS = -1

# 谱图分箱
MZ_MIN, MZ_MAX, MZ_BIN_SIZE = 0, 1500, 1
N_BINS = int((MZ_MAX - MZ_MIN) / MZ_BIN_SIZE)

# RF 参数
RF_N_ESTIMATORS = 150
RF_MAX_DEPTH = 20

# XGBoost 参数
XGB_N_ESTIMATORS = 100
XGB_MAX_DEPTH = 8

# MLP 参数
MLP_HIDDEN = (512, 256)
MLP_MAX_ITER = 200

# ============================================================
# 日志
# ============================================================

def setup_logging():
    for d in [OUTPUT_DIR, MODELS_DIR, RESULTS_DIR, NEW_PLOTS_DIR]:
        os.makedirs(d, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(os.path.join(OUTPUT_DIR, "step3.log"), encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )

# ============================================================
# 谱图分箱
# ============================================================

def bin_spectrum_vectorized(mzs_list, intens_list, n_bins=N_BINS, mz_min=MZ_MIN, mz_max=MZ_MAX, bin_size=MZ_BIN_SIZE):
    """向量化谱图分箱 (返回 (n_spectra, n_bins))."""
    X = np.zeros((len(mzs_list), n_bins), dtype=np.float32)
    for i in tqdm(range(len(mzs_list)), desc="  Binning spectra"):
        try:
            mzs = np.array([float(x) for x in str(mzs_list[i]).split(",") if x.strip()])
            intens = np.array([float(x) for x in str(intens_list[i]).split(",") if x.strip()])
            for mz, intens_val in zip(mzs, intens):
                if mz_min <= mz < mz_max:
                    bin_idx = int((mz - mz_min) / bin_size)
                    if 0 <= bin_idx < n_bins:
                        X[i, bin_idx] += intens_val
            # Normalize per spectrum
            row_max = X[i].max()
            if row_max > 0:
                X[i] /= row_max
        except Exception:
            pass
    return X

# ============================================================
# 评估
# ============================================================

def tanimoto_similarity_batch(fp1, fp2):
    """批量 Tanimoto (Jaccard) 相似度."""
    intersection = np.dot(fp1.astype(np.float32), fp2.T.astype(np.float32))
    fp1_sum = fp1.sum(axis=1, keepdims=True)
    fp2_sum = fp2.sum(axis=1, keepdims=True).T
    union = fp1_sum + fp2_sum - intersection
    union = np.maximum(union, 1e-10)
    return intersection / union

def evaluate(y_true, y_pred):
    """全面评估指纹预测."""
    n_samples, n_bits = y_true.shape

    # Tanimoto per sample
    tanimoto_scores = np.array([
        tanimoto_similarity_batch(y_true[i:i+1], y_pred[i:i+1])[0, 0]
        for i in range(n_samples)
    ])

    exact_match = (y_true == y_pred).all(axis=1).mean()
    ham = hamming_loss(y_true, y_pred)
    acc = accuracy_score(y_true.ravel(), y_pred.ravel())
    prec = precision_score(y_true.ravel(), y_pred.ravel(), zero_division=0)
    rec = recall_score(y_true.ravel(), y_pred.ravel(), zero_division=0)
    f1 = f1_score(y_true.ravel(), y_pred.ravel(), zero_division=0)

    # Coverage
    true_bits = y_true.sum(axis=1)
    correct_bits = (y_true * y_pred).sum(axis=1)
    coverage = np.divide(correct_bits, true_bits, out=np.full_like(correct_bits, np.nan, dtype=float), where=true_bits > 0)
    coverage_vals = coverage[~np.isnan(coverage)]

    # Per-sample F1
    sample_f1 = np.array([f1_score(y_true[i], y_pred[i], zero_division=0) for i in range(n_samples)])

    return {
        "n_samples": n_samples,
        "n_bits": n_bits,
        "tanimoto_mean": float(tanimoto_scores.mean()),
        "tanimoto_median": float(np.median(tanimoto_scores)),
        "tanimoto_std": float(tanimoto_scores.std()),
        "tanimoto_min": float(tanimoto_scores.min()),
        "tanimoto_max": float(tanimoto_scores.max()),
        "tanimoto_above_0_5": float((tanimoto_scores > 0.5).mean()),
        "tanimoto_above_0_7": float((tanimoto_scores > 0.7).mean()),
        "exact_match_ratio": float(exact_match),
        "bit_accuracy": float(acc),
        "bit_precision": float(prec),
        "bit_recall": float(rec),
        "bit_f1": float(f1),
        "hamming_loss": float(ham),
        "sample_f1_mean": float(sample_f1.mean()),
        "coverage_mean": float(coverage_vals.mean()) if len(coverage_vals) > 0 else 0.0,
        "coverage_median": float(np.median(coverage_vals)) if len(coverage_vals) > 0 else 0.0,
        "tanimoto_scores": tanimoto_scores.tolist(),
    }

# ============================================================
# 模型
# ============================================================

class FrequencyBaseline:
    def fit(self, y_train):
        self.bit_freq_ = y_train.mean(axis=0).astype(np.float32)
    def predict(self, n_samples, threshold=0.5):
        pred = (self.bit_freq_ >= threshold).astype(np.uint8)
        return np.tile(pred, (n_samples, 1))

class KNNSpectrumPredictor:
    def __init__(self, k=5, threshold=0.5):
        self.k, self.threshold = k, threshold
    def fit(self, X, y):
        self.X_, self.y_ = X.astype(np.float32), y.astype(np.float32)
        self.X_norm_ = self.X_ / (np.linalg.norm(self.X_, axis=1, keepdims=True) + 1e-10)
    def predict(self, X):
        X_norm = X.astype(np.float32) / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-10)
        sim = np.dot(X_norm, self.X_norm_.T)
        y_pred = np.zeros((len(X), self.y_.shape[1]), dtype=np.float32)
        for i in tqdm(range(len(X)), desc="  kNN predict", leave=False):
            top_k = np.argsort(sim[i])[-self.k:]
            y_pred[i] = self.y_[top_k].mean(axis=0)
        return (y_pred >= self.threshold).astype(np.uint8)

# ============================================================
# 主实验
# ============================================================

def main():
    setup_logging()
    logging.info("=" * 70)
    logging.info("Step 3: Structure Prediction — OOD Test Set Evaluation")
    logging.info("=" * 70)

    # ---- 加载数据 ----
    logging.info("[1/5] Loading data...")
    df = pd.read_csv(INPUT_TSV, sep="\t")
    fp = np.load(INPUT_FP_NPY)
    fold_col = "fold_ood" if "fold_ood" in df.columns else "fold"
    logging.info(f"  TSV: {len(df)} rows, FP: {fp.shape}")

    # 过滤零指纹
    valid = fp.sum(axis=1) > 0
    X_raw_mzs = df["mzs"].values[valid]
    X_raw_intens = df["intensities"].values[valid]
    y_all = fp[valid]
    fold_all = df[fold_col].values[valid]

    train_idx = np.where(fold_all == "train")[0]
    val_idx = np.where(fold_all == "val")[0]
    test_idx = np.where(fold_all == "test")[0]
    logging.info(f"  Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")

    # ---- 构建特征 ----
    logging.info("[2/5] Building binned spectrum features (1500-dim)...")
    X_binned = bin_spectrum_vectorized(X_raw_mzs, X_raw_intens)

    # 添加前体 m/z 和峰数特征
    extra = np.zeros((len(X_binned), 2), dtype=np.float32)
    dfv = df[valid].reset_index(drop=True)
    for i in range(len(dfv)):
        try:
            extra[i, 0] = float(dfv.iloc[i].get("precursor_mz", 0)) if pd.notna(dfv.iloc[i].get("precursor_mz")) else 0
            extra[i, 1] = len([x for x in str(dfv.iloc[i].get("mzs", "")).split(",") if x.strip()])
        except:
            pass
    extra = (extra - extra.mean(axis=0)) / (extra.std(axis=0) + 1e-10)
    X_all = np.concatenate([X_binned, extra], axis=1)
    logging.info(f"  Feature shape: {X_all.shape}")

    # 降维: PCA to 256 for faster kNN/RF training
    from sklearn.decomposition import PCA
    pca = PCA(n_components=256, random_state=RANDOM_SEED)
    X_pca = pca.fit_transform(X_all)
    explained = pca.explained_variance_ratio_.sum()
    logging.info(f"  PCA(256) explained variance: {explained:.1%}")

    X_train, y_train = X_pca[train_idx], y_all[train_idx]
    X_val, y_val = X_pca[val_idx], y_all[val_idx]
    X_test, y_test = X_pca[test_idx], y_all[test_idx]

    all_results = {}

    # ================================================================
    # Model 1: Frequency Baseline
    # ================================================================
    logging.info("\n[3/5] Model: Bit-Frequency Baseline")
    t0 = time.time()
    freq_bl = FrequencyBaseline()
    freq_bl.fit(y_train)
    y_pred_freq = freq_bl.predict(len(y_test))
    r = evaluate(y_test, y_pred_freq)
    r["train_time_s"] = time.time() - t0
    r["model"] = "FrequencyBaseline"
    all_results["FrequencyBaseline"] = r
    logging.info(f"  Tanimoto={r['tanimoto_mean']:.4f}, BitF1={r['bit_f1']:.4f}")

    # ================================================================
    # Model 2: kNN-Spectrum
    # ================================================================
    logging.info("\n[3/5] Model: kNN-Spectrum Similarity")
    for k_val in [1, 3, 5, 10]:
        t0 = time.time()
        knn = KNNSpectrumPredictor(k=k_val)
        knn.fit(X_train, y_train)
        y_pred_knn = knn.predict(X_test)
        r = evaluate(y_test, y_pred_knn)
        r["train_time_s"] = time.time() - t0
        r["model"] = f"kNN_k{k_val}"
        all_results[f"kNN_k{k_val}"] = r
        logging.info(f"  k={k_val}: Tanimoto={r['tanimoto_mean']:.4f}, "
                     f"BitF1={r['bit_f1']:.4f}, >0.5={r['tanimoto_above_0_5']:.1%}, Time={r['train_time_s']:.1f}s")

    # ================================================================
    # Model 3: RandomForest Multi-Output (sklearn native)
    # ================================================================
    logging.info("\n[3/5] Model: RandomForest (multi-output, native)")
    t0 = time.time()
    rf = RandomForestClassifier(
        n_estimators=RF_N_ESTIMATORS,
        max_depth=RF_MAX_DEPTH,
        n_jobs=N_JOBS,
        random_state=RANDOM_SEED,
        verbose=0,
    )
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    r = evaluate(y_test, y_pred_rf)
    r["train_time_s"] = time.time() - t0
    r["model"] = "RandomForest"
    all_results["RandomForest"] = r
    logging.info(f"  Tanimoto={r['tanimoto_mean']:.4f}, BitF1={r['bit_f1']:.4f}, "
                 f">0.5={r['tanimoto_above_0_5']:.1%}, Time={r['train_time_s']:.0f}s")

    # Save RF
    with open(os.path.join(MODELS_DIR, "random_forest.pkl"), "wb") as f:
        pickle.dump({"model": rf, "pca": pca}, f)

    # ================================================================
    # Model 4: XGBoost Regressor (native multi-output regression on binary labels + threshold)
    # ================================================================
    logging.info("\n[3/5] Model: XGBoost (native multi-output regressor)")
    t0 = time.time()
    xgb_reg = xgb.XGBRegressor(
        n_estimators=100,
        max_depth=8,
        learning_rate=0.1,
        random_state=RANDOM_SEED,
        verbosity=0,
        n_jobs=N_JOBS,
        tree_method="hist",  # faster
    )
    xgb_reg.fit(X_train, y_train.astype(np.float32))
    y_pred_xgb_prob = xgb_reg.predict(X_test)
    y_pred_xgb = (y_pred_xgb_prob >= 0.5).astype(np.uint8)
    r = evaluate(y_test, y_pred_xgb)
    r["train_time_s"] = time.time() - t0
    r["model"] = "XGBoost"
    all_results["XGBoost"] = r
    logging.info(f"  Tanimoto={r['tanimoto_mean']:.4f}, BitF1={r['bit_f1']:.4f}, "
                 f">0.5={r['tanimoto_above_0_5']:.1%}, Time={r['train_time_s']:.0f}s")
    with open(os.path.join(MODELS_DIR, "xgboost.pkl"), "wb") as f:
        pickle.dump({"model": xgb_reg, "pca": pca}, f)

    # ================================================================
    # Model 5: MLP (sklearn)
    # ================================================================
    logging.info("\n[3/5] Model: MLP Neural Network (sklearn)")
    t0 = time.time()
    mlp = MLPClassifier(
        hidden_layer_sizes=MLP_HIDDEN,
        activation="relu",
        solver="adam",
        alpha=0.0001,
        batch_size=128,
        learning_rate="adaptive",
        learning_rate_init=0.001,
        max_iter=MLP_MAX_ITER,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=10,
        random_state=RANDOM_SEED,
        verbose=False,
    )
    mlp.fit(X_train, y_train)
    y_pred_mlp = mlp.predict(X_test)
    r = evaluate(y_test, y_pred_mlp)
    r["train_time_s"] = time.time() - t0
    r["model"] = "MLP"
    r["mlp_n_iter"] = mlp.n_iter_
    all_results["MLP"] = r
    logging.info(f"  Tanimoto={r['tanimoto_mean']:.4f}, BitF1={r['bit_f1']:.4f}, "
                 f">0.5={r['tanimoto_above_0_5']:.1%}, "
                 f"Time={r['train_time_s']:.0f}s, Iter={mlp.n_iter_}")

    # Save MLP
    with open(os.path.join(MODELS_DIR, "mlp.pkl"), "wb") as f:
        pickle.dump({"model": mlp, "pca": pca}, f)

    # ================================================================
    # 保存结果 & 可视化
    # ================================================================
    logging.info("\n[4/5] Saving results...")
    json_results = {}
    for k, v in all_results.items():
        json_results[k] = {kk: vv for kk, vv in v.items() if kk != "tanimoto_scores"}
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(json_results, f, indent=2, ensure_ascii=False)

    logging.info("\n[5/5] Generating plots...")
    plot_all(all_results)

    # ---- 最终摘要 ----
    logging.info("\n" + "=" * 70)
    logging.info("FINAL RESULTS: OOD Structure Prediction (unseen scaffolds)")
    logging.info("=" * 70)
    header = f"{'Model':<25s} {'Tanimoto':>10s} {'BitF1':>8s} {'Coverage':>9s} {'T>0.5':>7s} {'T>0.7':>7s} {'Time(s)':>8s}"
    logging.info(header)
    logging.info("-" * len(header))
    for name in sorted(all_results.keys()):
        r = all_results[name]
        logging.info(f"{name:<25s} {r.get('tanimoto_mean', 0):>10.4f} {r.get('bit_f1', 0):>8.4f} "
                     f"{r.get('coverage_mean', 0):>8.1%} {r.get('tanimoto_above_0_5', 0):>6.1%} "
                     f"{r.get('tanimoto_above_0_7', 0):>6.1%} {r.get('train_time_s', 0):>7.0f}")

    # Best model highlight
    best = max(all_results.keys(), key=lambda k: all_results[k].get("tanimoto_mean", 0))
    best_r = all_results[best]
    logging.info(f"\nBest: {best} (Tanimoto={best_r['tanimoto_mean']:.4f})")
    logging.info("=" * 70)


# ============================================================
# 可视化
# ============================================================

def plot_all(results: Dict):
    setup_style()
    model_names = sorted([k for k in results if "tanimoto_mean" in results[k]])
    colors = plt.cm.Set2(np.linspace(0, 1, len(model_names)))

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # 1. Tanimoto bar chart
    ax = axes[0, 0]
    vals = [results[m]["tanimoto_mean"] for m in model_names]
    bars = ax.barh(range(len(model_names)), vals, color=colors)
    ax.set_yticks(range(len(model_names)))
    ax.set_yticklabels(model_names, fontsize=8)
    ax.set_xlabel("Mean Tanimoto Similarity")
    ax.set_title("Tanimoto Similarity on OOD Test Set (unseen scaffolds)")
    for bar, val in zip(bars, vals):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2, f"{val:.4f}", va="center")

    # 2. Bit-level metrics
    ax = axes[0, 1]
    x = np.arange(len(model_names))
    w = 0.25
    for i, metric in enumerate(["bit_precision", "bit_recall", "bit_f1"]):
        vv = [results[m].get(metric, 0) for m in model_names]
        ax.bar(x + i*w, vv, w, label=metric.replace("bit_", ""))
    ax.set_xticks(x + w)
    ax.set_xticklabels(model_names, rotation=30, ha="right", fontsize=7)
    ax.set_ylabel("Score")
    ax.set_title("Per-Bit Classification Metrics")
    ax.legend(fontsize=7)

    # 3. Coverage vs Tanimoto
    ax = axes[0, 2]
    for i, m in enumerate(model_names):
        ax.scatter(results[m].get("coverage_mean", 0), results[m]["tanimoto_mean"],
                  color=colors[i], s=80, label=m, edgecolors="black", linewidth=0.5)
    ax.set_xlabel("Coverage (true bits recovered)")
    ax.set_ylabel("Mean Tanimoto")
    ax.set_title("Coverage vs Tanimoto")
    ax.legend(fontsize=6, loc="lower right")
    ax.grid(True, alpha=0.3)

    # 4. Tanimoto > threshold rates
    ax = axes[1, 0]
    for i, thresh in enumerate([0.3, 0.5, 0.7]):
        key = f"tanimoto_above_{str(thresh).replace('.', '_')}"
        vv = [results[m].get(key, 0) for m in model_names]
        ax.bar(x + i*w, vv, w, label=f"Tanimoto > {thresh}")
    ax.set_xticks(x + w)
    ax.set_xticklabels(model_names, rotation=30, ha="right", fontsize=7)
    ax.set_ylabel("Fraction of test samples")
    ax.set_title("Fraction Exceeding Tanimoto Threshold")
    ax.legend(fontsize=7)

    # 5. Hamming Loss
    ax = axes[1, 1]
    vv = [results[m].get("hamming_loss", 0) for m in model_names]
    ax.bar(model_names, vv, color=colors)
    ax.set_xticklabels(model_names, rotation=30, ha="right", fontsize=7)
    ax.set_ylabel("Hamming Loss")
    ax.set_title("Hamming Loss (lower is better)")

    # 6. Summary table
    ax = axes[1, 2]
    ax.axis("off")
    rows = []
    for m in model_names:
        r = results[m]
        rows.append([m[:22], f"{r.get('tanimoto_mean', 0):.4f}", f"{r.get('bit_f1', 0):.4f}",
                     f"{r.get('coverage_mean', 0):.1%}", f"{r.get('tanimoto_above_0_5', 0):.1%}"])
    tbl = ax.table(cellText=rows, colLabels=["Model", "Tanimoto", "F1", "Coverage", ">0.5"],
                   cellLoc="center", loc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7)
    tbl.scale(1.0, 1.3)
    ax.set_title("Summary Table")

    plt.tight_layout()
    save_figure(fig, NEW_PLOTS_DIR, "step3_all_models.png")
    logging.info(f"  [PLOT] All models -> {NEW_PLOTS_DIR}/step3_all_models.png")
    plt.close()

    # ---- Best model distribution ----
    best = max(model_names, key=lambda k: results[k]["tanimoto_mean"])
    br = results[best]
    fig2, ax2 = plt.subplots(figsize=(10, 5))
    scores = br.get("tanimoto_scores", [])
    if scores:
        ax2.hist(scores, bins=30, alpha=0.7, color="#4472C4", edgecolor="black")
        ax2.axvline(br["tanimoto_mean"], color="red", linestyle="--", linewidth=2,
                    label=f"Mean={br['tanimoto_mean']:.4f}, Median={br['tanimoto_median']:.4f}")
        ax2.axvline(0.5, color="green", linestyle=":", linewidth=1.5, label="Tanimoto=0.5")
        ax2.set_xlabel("Tanimoto Similarity")
        ax2.set_ylabel("Count")
        ax2.set_title(f"Best Model: {best} — Tanimoto Distribution on OOD Test ({br['n_samples']} spectra)")
        ax2.legend()
    plt.tight_layout()
    save_figure(fig2, NEW_PLOTS_DIR, "step3_best_model_dist.png")
    logging.info(f"  [PLOT] Best model dist -> {NEW_PLOTS_DIR}/step3_best_model_dist.png")
    plt.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logging.critical(f"Step 3 failed: {e}", exc_info=True)
        raise
