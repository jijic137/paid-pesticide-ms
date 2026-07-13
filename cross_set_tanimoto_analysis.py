#!/usr/bin/env python
# coding: utf-8
"""
Cross-set ECFP4 Tanimoto 相似度分析

分析原始 InChIKey-stratified split (8:1:1) 中 train set 与 test set 之间的
结构类似物泄漏程度。用于审稿意见 #3 回复。

方法:
    1. 对每个 test compound, 计算其 ECFP4 指纹与所有 train compounds 的最大 Tanimoto 相似度
    2. 报告 median max-Tanimoto [X] 和超过 0.7 的比例 [Y]%

输入: final_dataset.tsv (含 fold 列的原始 split)
输出:
    - 控制台打印统计数据
    - plots/cross_set_tanimoto/cross_set_tanimoto_distribution.png

运行方式:
    python cross_set_tanimoto_analysis.py
"""

import os
import sys
import warnings
import logging
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

import rdkit
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit import DataStructs

from utils_plot import setup_style, save_figure

warnings.filterwarnings("ignore")
rdkit.RDLogger.logger().setLevel(rdkit.RDLogger.CRITICAL)

# ============================================================
# 配置区
# ============================================================

INPUT_TSV = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/step5_output/final_dataset.tsv"
PLOTS_DIR = "E:/working/gym-test/dataconv_zjh/数据处理/dataset_construction/plots/cross_set_tanimoto"

# ECFP4 参数 (与 step6 一致)
ECFP_RADIUS = 2
ECFP_NBITS = 2048

# Tanimoto 阈值
TANIMOTO_THRESHOLD = 0.7

# ============================================================
# 日志配置
# ============================================================

def setup_logging():
    os.makedirs(PLOTS_DIR, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

# ============================================================
# 核心逻辑
# ============================================================

def load_split_smiles(tsv_path: str):
    """加载原始 split, 按 InChIKey-14 去重, 返回 train/test 的 SMILES 列表."""
    logging.info(f"加载数据: {tsv_path}")
    df = pd.read_csv(tsv_path, sep="\t")

    logging.info(f"  总记录数: {len(df)}")
    logging.info(f"  列: {list(df.columns)}")

    # 筛选 fold
    train_df = df[df["fold"] == "train"].copy()
    test_df = df[df["fold"] == "test"].copy()
    logging.info(f"  Train: {len(train_df)} spectra, Test: {len(test_df)} spectra")

    def get_unique_smiles(sub_df, label):
        """按 InChIKey-14 分组取唯一 SMILES."""
        # 提取 InChIKey-14 (连接层)
        sub_df = sub_df.copy()
        sub_df["ik14"] = sub_df["inchikey"].apply(
            lambda x: str(x)[:14] if pd.notna(x) else None
        )
        # 每个 compound 取第一个有效 SMILES
        ik_smiles = {}
        for _, row in sub_df.iterrows():
            ik = row["ik14"]
            smi = row.get("smiles", None)
            if ik and ik not in ik_smiles and pd.notna(smi) and smi != "":
                ik_smiles[ik] = str(smi)

        logging.info(f"  {label}: {len(sub_df)} spectra -> {len(ik_smiles)} unique InChIKey-14")
        return ik_smiles

    train_ik_smiles = get_unique_smiles(train_df, "Train")
    test_ik_smiles = get_unique_smiles(test_df, "Test")

    return train_ik_smiles, test_ik_smiles


def smiles_to_ecfp4(smiles: str):
    """将 SMILES 转为 ECFP4 指纹 (rdkit DataStructs.ExplicitBitVect)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(mol, ECFP_RADIUS, nBits=ECFP_NBITS)


def compute_cross_set_tanimoto(train_smiles: dict, test_smiles: dict):
    """计算 test 集每个 compound 在 train 集中的最大 Tanimoto 相似度."""
    # 生成 train 指纹
    logging.info("生成 train 集 ECFP4 指纹...")
    train_fps = {}
    for ik, smi in tqdm(train_smiles.items(), desc="  Train fingerprints"):
        fp = smiles_to_ecfp4(smi)
        if fp is not None:
            train_fps[ik] = fp

    logging.info(f"  有效 train 指纹: {len(train_fps)}/{len(train_smiles)}")

    # 生成 test 指纹
    logging.info("生成 test 集 ECFP4 指纹...")
    test_fps = {}
    for ik, smi in tqdm(test_smiles.items(), desc="  Test fingerprints"):
        fp = smiles_to_ecfp4(smi)
        if fp is not None:
            test_fps[ik] = fp

    logging.info(f"  有效 test 指纹: {len(test_fps)}/{len(test_smiles)}")

    # 将 train 指纹转为列表以便批量计算
    train_ik_list = list(train_fps.keys())
    train_fp_list = list(train_fps.values())

    # 对每个 test compound, 找 train 中的最大 Tanimoto
    logging.info(f"计算 cross-set Tanimoto ({len(test_fps)} test × {len(train_fps)} train)...")
    max_tanimotos = {}
    for test_ik, test_fp in tqdm(test_fps.items(), desc="  Cross-set similarity"):
        max_sim = 0.0
        best_train_ik = None
        for train_ik, train_fp in zip(train_ik_list, train_fp_list):
            sim = DataStructs.TanimotoSimilarity(test_fp, train_fp)
            if sim > max_sim:
                max_sim = sim
                best_train_ik = train_ik
        max_tanimotos[test_ik] = {"max_tanimoto": max_sim, "best_train_ik": best_train_ik}

    return max_tanimotos


def compute_statistics(max_tanimotos: dict):
    """计算并打印统计摘要 (全量 + 排除立体异构体)."""
    all_items = list(max_tanimotos.items())
    values_all = np.array([v["max_tanimoto"] for v in max_tanimotos.values()])

    # 区分: Tanimoto == 1.0 且 test_ik == best_train_ik 的是立体异构体 (同一 InChIKey-14)
    stereo_pairs = []
    non_stereo_pairs = []
    for test_ik, info in all_items:
        if info["max_tanimoto"] == 1.0 and test_ik == info["best_train_ik"]:
            stereo_pairs.append((test_ik, info))
        else:
            non_stereo_pairs.append((test_ik, info))

    values_non_stereo = np.array([info["max_tanimoto"] for _, info in non_stereo_pairs])
    n_stereo = len(stereo_pairs)
    n_non_stereo = len(non_stereo_pairs)

    def print_stats(label, values, n_total):
        median = np.median(values)
        mean = np.mean(values)
        pct_07 = np.mean(values > TANIMOTO_THRESHOLD) * 100
        pct_08 = np.mean(values > 0.8) * 100
        pct_09 = np.mean(values > 0.9) * 100
        n_07 = np.sum(values > TANIMOTO_THRESHOLD)

        logging.info(f"")
        logging.info(f"  --- {label} (n={n_total}) ---")
        logging.info(f"  Median max Tanimoto:  {median:.4f}")
        logging.info(f"  Mean max Tanimoto:    {mean:.4f}")
        logging.info(f"  Max Tanimoto > 0.7:   {n_07}/{n_total} ({pct_07:.1f}%)")
        logging.info(f"  Max Tanimoto > 0.8:   {np.sum(values > 0.8)}/{n_total} ({pct_08:.1f}%)")
        logging.info(f"  Max Tanimoto > 0.9:   {np.sum(values > 0.9)}/{n_total} ({pct_09:.1f}%)")
        logging.info(f"  Min/Max:              {values.min():.4f} / {values.max():.4f}")
        return median, pct_07

    logging.info("")
    logging.info("=" * 60)
    logging.info("Cross-set ECFP4 Tanimoto 相似度分析结果")
    logging.info("=" * 60)
    logging.info(f"  Test compounds (total): {len(values_all)}")

    # 1. 全量
    med_all, pct_all = print_stats("全量 (含立体异构体)", values_all, len(values_all))

    # 2. 排除立体异构体
    logging.info(f"")
    logging.info(f"  其中立体异构体对 (same InChIKey-14, Tanimoto=1.0): {n_stereo} 对")
    logging.info(f"  (ECFP4 不编码立体化学, 这 {n_stereo} 对本质是同连接骨架的不同立体构型)")
    med_clean, pct_clean = print_stats("排除立体异构体后", values_non_stereo, n_non_stereo)

    logging.info("")
    logging.info("=" * 60)

    # 论文占位符
    print(f"\n>>> 论文 [X] (全量 median) = {med_all:.4f}")
    print(f">>> 论文 [Y]% (全量 >0.7) = {pct_all:.1f}%")
    print(f">>> 排除立体异构体后 median = {med_clean:.4f}")
    print(f">>> 排除立体异构体后 >0.7   = {pct_clean:.1f}%\n")

    # 打印 top 10
    sorted_items = sorted(max_tanimotos.items(), key=lambda x: x[1]["max_tanimoto"], reverse=True)
    logging.info("Top 10 最相似的 train-test 化合物对:")
    for i, (test_ik, info) in enumerate(sorted_items[:10]):
        same_ik = "(same IK-14, stereoisomer)" if test_ik == info["best_train_ik"] else ""
        logging.info(f"  {i+1}. Test {test_ik} <-> Train {info['best_train_ik']}: {info['max_tanimoto']:.4f} {same_ik}")

    return values_all


def plot_distribution(values: np.ndarray):
    """绘制 max Tanimoto 分布直方图."""
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 1. 直方图
    ax = axes[0]
    ax.hist(values, bins=50, color="#4472C4", alpha=0.8, edgecolor="white", linewidth=0.5)
    ax.axvline(x=np.median(values), color="#ED7D31", linestyle="--", linewidth=2,
               label=f"Median = {np.median(values):.3f}")
    ax.axvline(x=TANIMOTO_THRESHOLD, color="#A5A5A5", linestyle=":", linewidth=2,
               label=f"Threshold = {TANIMOTO_THRESHOLD}")
    ax.set_xlabel("Max ECFP4 Tanimoto (test compound → train set)")
    ax.set_ylabel("Number of test compounds")
    ax.set_title("Cross-set Tanimoto Distribution\n(Original InChIKey-stratified Split)")
    ax.legend()

    # 2. 累计分布
    ax = axes[1]
    sorted_values = np.sort(values)
    cumulative = np.arange(1, len(sorted_values) + 1) / len(sorted_values)
    ax.plot(sorted_values, cumulative, color="#4472C4", linewidth=2)
    ax.axvline(x=np.median(values), color="#ED7D31", linestyle="--", linewidth=2,
               label=f"Median = {np.median(values):.3f}")
    ax.axvline(x=TANIMOTO_THRESHOLD, color="#A5A5A5", linestyle=":", linewidth=2,
               label=f"Threshold = {TANIMOTO_THRESHOLD}")
    ax.axhline(y=0.5, color="#70AD47", linestyle="--", alpha=0.3)
    ax.set_xlabel("Max ECFP4 Tanimoto (test compound → train set)")
    ax.set_ylabel("Cumulative fraction of test compounds")
    ax.set_title("Cumulative Distribution of Cross-set Max Tanimoto")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_figure(fig, PLOTS_DIR, "cross_set_tanimoto_distribution.png")
    logging.info(f"  [PLOT] -> {PLOTS_DIR}/cross_set_tanimoto_distribution.png")
    plt.close(fig)


# ============================================================
# 主程序
# ============================================================

def main():
    setup_logging()
    logging.info("=" * 60)
    logging.info("Cross-set ECFP4 Tanimoto 相似度分析")
    logging.info("=" * 60)

    # 1. 加载数据
    train_smiles, test_smiles = load_split_smiles(INPUT_TSV)

    # 2. 计算 cross-set Tanimoto
    max_tanimotos = compute_cross_set_tanimoto(train_smiles, test_smiles)

    # 3. 统计摘要
    values = compute_statistics(max_tanimotos)

    # 4. 可视化
    plot_distribution(values)

    logging.info("\n分析完成!")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logging.critical(f"分析失败: {e}", exc_info=True)
        raise
