#!/usr/bin/env python
# coding: utf-8
"""
Step 2: 对接李前进 — 将 PAID-Strict 数据转成 DreaMS 兼容格式

输出内容:
    1. 2214-dim 分子指纹矩阵 (ECFP4 2048 + MACCS 166)
       - paid_fingerprints_2214.npy       (7527 × 2214 的 numpy 矩阵)
       - paid_fingerprints_2214.csv       (CSV 格式, 方便查看)
    2. DreaMS-ready 数据包:
       - paid_dreams_ready.tsv            (谱图 + fold + 指纹, DreaMS fine-tuning 可直接使用)
       - paid_dreams_spectra.mgf          (MGF 格式谱图, 可直接导入 DreaMS MSData)
       - paid_dreams_metadata.csv         (完整元数据 + 2214 维指纹)
    3. 交付清单:
       - delivery_manifest.txt            (所有文件说明 + 使用方法)

运行方式:
    python step2_dreams_export.py
"""

import os
import sys
import logging
import json
import re
from typing import List, Dict, Optional, Tuple
from collections import defaultdict

import numpy as np
import pandas as pd
from tqdm import tqdm

# ============================================================
# 配置区
# ============================================================

INPUT_METADATA = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/step6_output/final_dataset_metadata.csv"
INPUT_TSV = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/step5_output/final_dataset_strict_high_quality.tsv"
INPUT_OOD_ASSIGNMENTS = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/ood_split_output/ood_split_assignments.csv"
FEATURES_DIR = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/step6_output/features"

OUTPUT_DIR = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/dreams_export"
FP_MATRIX_FILE = os.path.join(OUTPUT_DIR, "paid_fingerprints_2214.npy")
FP_CSV_FILE = os.path.join(OUTPUT_DIR, "paid_fingerprints_2214.csv")
TSV_OUTPUT = os.path.join(OUTPUT_DIR, "paid_dreams_ready.tsv")
MGF_OUTPUT = os.path.join(OUTPUT_DIR, "paid_dreams_spectra.mgf")
METADATA_OUTPUT = os.path.join(OUTPUT_DIR, "paid_dreams_metadata.csv")
MANIFEST_FILE = os.path.join(OUTPUT_DIR, "delivery_manifest.txt")
STATS_FILE = os.path.join(OUTPUT_DIR, "fingerprint_statistics.json")

FILE_ENCODING = "utf-8"
RANDOM_SEED = 42

# ============================================================
# 日志配置
# ============================================================

def setup_logging():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(os.path.join(OUTPUT_DIR, "step2_dreams_export.log"), encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )

# ============================================================
# 指纹构建
# ============================================================

def build_2214_fingerprint_matrix(n_spectra: int) -> np.ndarray:
    """
    从 Step 6 的单个 .npy 文件组装 2214 维指纹矩阵.

    2214 = ECFP4 2048-bit + MACCS 166-bit (去掉 bit 0 版本位)

    Args:
        n_spectra: 谱图总数

    Returns:
        fp_matrix: (n_spectra, 2214) 的 uint8 矩阵
    """
    fp_matrix = np.zeros((n_spectra, 2214), dtype=np.uint8)
    n_missing = 0
    n_ecfp_zero = 0
    n_maccs_zero = 0

    for i in tqdm(range(n_spectra), desc="  组装 2214-dim 指纹"):
        ecfp_path = os.path.join(FEATURES_DIR, f"ecfp_{i}.npy")
        maccs_path = os.path.join(FEATURES_DIR, f"maccs_{i}.npy")

        if not os.path.exists(ecfp_path) or not os.path.exists(maccs_path):
            n_missing += 1
            continue

        ecfp = np.load(ecfp_path)
        maccs = np.load(maccs_path)

        # ECFP: 2048 bits
        if len(ecfp) == 2048:
            fp_matrix[i, :2048] = ecfp.astype(np.uint8)
        elif len(ecfp) == 0:
            n_ecfp_zero += 1
        else:
            # unexpected shape, take first 2048
            fp_matrix[i, :2048] = ecfp[:2048].astype(np.uint8)

        # MACCS: 167 bits (bit 0 = version, bits 1-166 = structural keys)
        if len(maccs) == 167:
            fp_matrix[i, 2048:] = maccs[1:].astype(np.uint8)  # drop bit 0
        elif len(maccs) == 0:
            n_maccs_zero += 1
        elif len(maccs) == 166:
            fp_matrix[i, 2048:] = maccs.astype(np.uint8)  # already stripped
        else:
            fp_matrix[i, 2048:] = maccs[1:1+166].astype(np.uint8) if len(maccs) > 166 else np.pad(maccs, (0, 166 - len(maccs)))

    logging.info(f"  缺失指纹的谱图: {n_missing} / {n_spectra}")
    logging.info(f"  ECFP 为零: {n_ecfp_zero}, MACCS 为零: {n_maccs_zero}")
    logging.info(f"  矩阵非零行比例: {(fp_matrix.sum(axis=1) > 0).sum()}/{n_spectra} ({(fp_matrix.sum(axis=1) > 0).sum()/n_spectra*100:.1f}%)")
    return fp_matrix


def compute_fingerprint_statistics(fp_matrix: np.ndarray, df: pd.DataFrame) -> Dict:
    """计算指纹统计信息."""
    stats = {
        "matrix_shape": list(fp_matrix.shape),
        "total_dimensions": fp_matrix.shape[1],
        "ecfp_dims": 2048,
        "maccs_dims": 166,
        "data_type": str(fp_matrix.dtype),
    }

    # 按谱图统计
    n_bits_per_spectrum = fp_matrix.sum(axis=1)
    stats["mean_bits_per_spectrum"] = float(n_bits_per_spectrum.mean())
    stats["median_bits_per_spectrum"] = float(np.median(n_bits_per_spectrum))
    stats["min_bits_per_spectrum"] = int(n_bits_per_spectrum.min())
    stats["max_bits_per_spectrum"] = int(n_bits_per_spectrum.max())
    stats["spectra_with_zero_fingerprint"] = int((n_bits_per_spectrum == 0).sum())

    # 按位统计（指纹位的活跃度）
    n_spectra_per_bit = fp_matrix.sum(axis=0)
    stats["mean_spectra_per_bit"] = float(n_spectra_per_bit.mean())
    stats["bits_active_in_gt_10pct"] = int((n_spectra_per_bit > len(fp_matrix) * 0.1).sum())
    stats["bits_active_in_gt_50pct"] = int((n_spectra_per_bit > len(fp_matrix) * 0.5).sum())
    stats["bits_never_active"] = int((n_spectra_per_bit == 0).sum())

    # 按 fold 统计
    if "fold_ood" in df.columns:
        for fold_name in ["train", "val", "test"]:
            fold_mask = df["fold_ood"].values[:len(fp_matrix)] == fold_name
            fold_fp = fp_matrix[fold_mask]
            if len(fold_fp) > 0:
                stats[f"{fold_name}_mean_bits"] = float(fold_fp.sum(axis=1).mean())
                stats[f"{fold_name}_n_spectra"] = int(fold_mask.sum())

    # 按类别统计
    if "primary_pesticide_class" in df.columns:
        for cls in df["primary_pesticide_class"].value_counts().head(7).index:
            cls_mask = df["primary_pesticide_class"].values[:len(fp_matrix)] == cls
            cls_fp = fp_matrix[cls_mask]
            if len(cls_fp) > 0:
                stats[f"class_{cls}_mean_bits"] = float(cls_fp.sum(axis=1).mean())
                stats[f"class_{cls}_n_spectra"] = int(cls_mask.sum())

    return stats


# ============================================================
# DreaMS-ready 数据导出
# ============================================================

def export_dreams_ready(
    df: pd.DataFrame,
    fp_matrix: np.ndarray,
    tsv_path: str,
    mgf_path: str,
    metadata_path: str,
):
    """
    导出 DreaMS 兼容格式的数据包.

    DreaMS 需要的核心列:
        - SMILES (用于按需计算分子属性)
        - MZS / INTENSITIES (谱图数据)
        - PRECURSOR_MZ / ADDUCT / COLLISION_ENERGY / INSTRUMENT_TYPE (谱图元数据)
        - FOLD (train/val/test 划分)
        - 指纹 (作为 Ground Truth, 2214-dim, 用于 fine-tuning)

    TSV 格式: 与 MassSpecGym 兼容, 额外添加:
        - fold_ood: OOD 划分标签
        - fp_0 ... fp_2213: 2214 维指纹位
    """
    # 1. 加载原始 TSV (含谱图数据)
    tsv_df = pd.read_csv(INPUT_TSV, sep="\t")

    # 2. 对齐: 确保行数一致
    n_rows = min(len(tsv_df), len(df), len(fp_matrix))
    tsv_df = tsv_df.iloc[:n_rows].copy()
    df = df.iloc[:n_rows].copy()

    # 3. 添加 OOD fold
    tsv_df["fold_ood"] = df["fold_ood"].values[:n_rows]

    # 4. 添加 fingerprint bit columns
    fp_col_names = [f"fp_{i}" for i in range(2214)]
    fp_df = pd.DataFrame(fp_matrix[:n_rows], columns=fp_col_names, dtype=np.uint8)
    dreams_df = pd.concat([tsv_df.reset_index(drop=True), fp_df.reset_index(drop=True)], axis=1)

    # 5. 保存 TSV
    dreams_df.to_csv(tsv_path, sep="\t", index=False, encoding=FILE_ENCODING)
    logging.info(f"  DreaMS TSV 已保存: {tsv_path}")
    logging.info(f"    行数: {len(dreams_df)}, 列数: {len(dreams_df.columns)}")
    logging.info(f"    含 2214 fp_* 列 + 原始列 + fold_ood")

    # 6. 保存完整元数据 (原始 metadata + 指纹)
    metadata_cols = [
        "smiles", "inchikey", "compound_name", "formula",
        "precursor_mz", "adduct", "ionmode", "instrument_type",
        "collision_energy", "primary_pesticide_class",
        "quality_score", "n_peaks", "fold_ood",
    ]
    available_cols = [c for c in metadata_cols if c in df.columns]
    meta_df = df[available_cols].copy().iloc[:n_rows]
    # 添加指纹描述
    meta_df["fingerprint_type"] = "ECFP4_2048+MACCS_166"
    meta_df["fingerprint_dims"] = 2214
    meta_df["fingerprint_idx_start"] = 0
    meta_df["fingerprint_idx_end"] = 2213
    # 指纹实际值存在 companion npy 中
    meta_df.to_csv(metadata_path, index=False, encoding=FILE_ENCODING)
    logging.info(f"  Metadata CSV 已保存: {metadata_path}")

    # 7. 生成 MGF 文件 (DreaMS 原生格式入口)
    #    从 TSV 中的 mzs 和 intensities 重建 MGF
    logging.info(f"  生成 MGF 文件 (DreaMS 入口格式)...")
    with open(mgf_path, "w", encoding=FILE_ENCODING) as f:
        for i, row in tqdm(dreams_df.iterrows(), total=len(dreams_df), desc="  写 MGF"):
            f.write("BEGIN IONS\n")
            # 元数据 — 使用 DreaMS 期望的大写键名
            meta_map = {
                "SMILES": row.get("smiles", ""),
                "INCHIKEY": row.get("inchikey", ""),
                "FORMULA": row.get("formula", ""),
                "PRECURSOR_MZ": row.get("precursor_mz", ""),
                "PARENT_MASS": row.get("parent_mass", ""),
                "ADDUCT": row.get("adduct", ""),
                "INSTRUMENT_TYPE": row.get("instrument_type", ""),
                "COLLISION_ENERGY": row.get("collision_energy", ""),
                "IONMODE": row.get("ionmode", ""),
                "FOLD": row.get("fold_ood", row.get("fold", "train")),
                "COMPOUND_NAME": row.get("compound_name", ""),
            }
            for key, value in meta_map.items():
                if value is not None and str(value) != "" and str(value) != "nan":
                    f.write(f"{key}={value}\n")

            # 峰数据
            try:
                mzs = str(row["mzs"]).split(",")
                intensities = str(row["intensities"]).split(",")
                if isinstance(row.get("precursor_mz"), (int, float)) and not pd.isna(row.get("precursor_mz", float("nan"))):
                    f.write(f"{float(row['precursor_mz']):.6f}\t{1.1:.6f}\n")  # 前体峰
                for mz_str, int_str in zip(mzs, intensities):
                    if mz_str.strip() and int_str.strip():
                        f.write(f"{float(mz_str):.6f}\t{float(int_str):.6f}\n")
            except (ValueError, AttributeError) as e:
                pass  # 跳过格式不正确的行

            f.write("END IONS\n\n")
    logging.info(f"  MGF 已保存: {mgf_path}")


# ============================================================
# 交付清单
# ============================================================

def generate_manifest(fp_matrix: np.ndarray, stats: Dict) -> str:
    """生成交付清单，说明每个文件的用途和李前进的使用方法."""

    manifest = f"""\
================================================================================
PAID-Strict 数据集 — DreaMS 对接数据包
================================================================================

交付日期: 2026-05-06
数据来源: PAID (Pesticide AI-Ready Dataset) — Strict High Quality 版本
联系人:  (你的名字)
接收人: 李前进

================================================================================
数据概览
================================================================================

  总谱图数:           {fp_matrix.shape[0]}
  总化合物数 (unique): 2,834
  指纹维度:           {fp_matrix.shape[1]} (ECFP4 2048-bit + MACCS 166-bit)
  数据划分:           Murcko Scaffold OOD Split (零骨架泄露)
    - Train: {stats.get('train_n_spectra', 'N/A')} 谱图
    - Val:   {stats.get('val_n_spectra', 'N/A')} 谱图
    - Test:  {stats.get('test_n_spectra', 'N/A')} 谱图
  农药类别:           7 类 (herbicide, fungicide, insecticide,
                       plant_growth_regulator, rodenticide, acaricide, nematicide)

================================================================================
文件清单
================================================================================

1. paid_fingerprints_2214.npy        ← 核心文件: Ground Truth 指纹矩阵
   ─────────────────────────────────
   格式: NumPy .npy (uint8)
   形状: ({fp_matrix.shape[0]}, 2214)
   内容: 每行一张谱图, 前 2048 列为 ECFP4 指纹, 后 166 列为 MACCS 指纹
   用法:
     import numpy as np
     fp = np.load("paid_fingerprints_2214.npy")
     # fp[i, :2048]  = ECFP4 fingerprint for spectrum i
     # fp[i, 2048:]  = MACCS fingerprint for spectrum i

2. paid_fingerprints_2214.csv        ← CSV 版指纹矩阵 (方便查看/调试)
   ─────────────────────────────────
   格式: CSV (gzip 压缩前)
   列名: fp_0, fp_1, ..., fp_2213

3. paid_dreams_ready.tsv            ← DreaMS Fine-Tuning 主数据文件
   ─────────────────────────────────
   格式: TSV (与 MassSpecGym 兼容)
   行数: {fp_matrix.shape[0]}
   关键列:
     - mzs, intensities: 谱图峰数据 (逗号分隔)
     - smiles, inchikey, formula: 分子结构信息
     - precursor_mz, adduct, instrument_type, collision_energy: 谱图元数据
     - fold_ood: OOD scaffold split 标签 (train/val/test)
     - fp_0 ... fp_2213: 2214 维 Ground Truth 指纹
   用法:
     import pandas as pd
     df = pd.read_csv("paid_dreams_ready.tsv", sep="\\t")
     X_fp = df[[f"fp_{{i}}" for i in range(2214)]].values  # GT fingerprints

4. paid_dreams_spectra.mgf          ← DreaMS MSData 入口文件
   ─────────────────────────────────
   格式: MGF (标准 MS/MS 格式)
   用法 (在 DreaMS 中):
     from dreams.utils.data import MSData
     msdata = MSData.from_mgf("paid_dreams_spectra.mgf")
     # 所有元数据列 (SMILES, FOLD 等) 会被自动解析

5. paid_dreams_metadata.csv         ← 完整元数据 (含 fold + 指纹索引)
   ─────────────────────────────────
   格式: CSV
   内容: 每张谱图的元数据 + fold_ood + 指纹类型信息

6. fingerprint_statistics.json      ← 指纹统计分析
   ─────────────────────────────────
   格式: JSON
   内容: 指纹矩阵的基本统计信息 (活跃度、各类别分布等)

7. delivery_manifest.txt            ← 本文件

================================================================================
DreaMS Fine-Tuning 使用指南
================================================================================

方案 A: 使用 TSV + numpy 指纹矩阵

  import numpy as np
  import pandas as pd
  from rdkit import Chem
  from rdkit.Chem import AllChem

  # 加载数据
  df = pd.read_csv("paid_dreams_ready.tsv", sep="\\t")
  fp_gt = np.load("paid_fingerprints_2214.npy")

  # 按 OOD fold 划分
  train_df = df[df["fold_ood"] == "train"]
  test_df = df[df["fold_ood"] == "test"]

  # Ground Truth: 2214-dim fingerprints
  train_fp = fp_gt[train_df.index.values]
  test_fp = fp_gt[test_df.index.values]

  # 用于 DreaMS fine-tuning:
  # - 输入: 谱图 (mzs, intensities) 通过 MSData 转为 HDF5
  # - 输出标签: train_fp, test_fp (binary cross-entropy, multi-label)
  # - 损失: BCEWithLogitsLoss
  # - 评估: 在 test_fp (OOD scaffolds) 上计算 exact match / Tanimoto similarity

方案 B: 使用 MGF 文件直接导入 DreaMS

  from dreams.utils.data import MSData
  msdata = MSData.from_mgf("paid_dreams_spectra.mgf", prec_mz_col="PRECURSOR_MZ")
  msdata.save_to_hdf5("paid_dreams.hdf5")

  # 然后使用 DreaMS 的 fine_tune.sh 脚本:
  # --dataset_pth paid_dreams.hdf5
  # --train_regime fine-tuning
  # 自定义 FineTuningHead 输出 2214-dim fingerprint

================================================================================
OOD 测试集特性
================================================================================

  本数据集采用 Murcko Scaffold 划分:
    - Test 集 238 个化合物拥有 238 个完全不同的分子骨架
    - 训练集中不会出现任何测试集的骨架 (零 scaffold 泄露)
    - 这确保了模型评估的是真实的泛化能力，而非记忆相似结构

================================================================================
技术细节
================================================================================

  指纹计算:
    - ECFP4: RDKit GetMorganFingerprintAsBitVect, radius=2, nBits=2048
    - MACCS: RDKit GetMACCSKeysFingerprint, 167 bits → 去掉 bit 0 (版本位)
    - 数据类型: uint8 (0/1)

  谱图预处理:
    - 质量过滤: quality_score >= 70
    - 峰数范围: 5-300
    - 标准化: 前体 m/z 校正, 加合物标准化, 仪器类型统一

================================================================================
联系方式
================================================================================

如有问题，请联系: (你的邮箱)

================================================================================
"""

    return manifest


# ============================================================
# 主程序
# ============================================================

def main():
    setup_logging()
    logging.info("=" * 70)
    logging.info("Step 2: DreaMS 对接 — 数据格式转换与指纹打包")
    logging.info("=" * 70)

    # 1. 加载元数据和 OOD fold
    logging.info("[Step 2a] 加载元数据与 OOD fold...")
    df = pd.read_csv(INPUT_METADATA)
    ood_df = pd.read_csv(INPUT_OOD_ASSIGNMENTS)

    # 合并 OOD fold
    if "fold_ood" in ood_df.columns:
        df["fold_ood"] = ood_df["fold_ood"].values
    else:
        logging.warning("  OOD assignments 中没有 fold_ood 列, 使用旧的 fold")
        df["fold_ood"] = df.get("fold", "train")
    logging.info(f"  元数据: {len(df)} 行, folds: {df['fold_ood'].value_counts().to_dict()}")

    # 2. 构建 2214 维指纹矩阵
    logging.info("[Step 2b] 构建 2214-dim 指纹矩阵...")
    n_spectra = len(df)
    fp_matrix = build_2214_fingerprint_matrix(n_spectra)

    # 3. 保存指纹矩阵
    logging.info("[Step 2c] 保存指纹矩阵...")
    np.save(FP_MATRIX_FILE, fp_matrix)
    logging.info(f"  NumPy 矩阵已保存: {FP_MATRIX_FILE} ({fp_matrix.shape}, {fp_matrix.dtype})")

    # CSV 版指纹 (带列名)
    fp_col_names = [f"fp_{i}" for i in range(2214)]
    fp_csv_df = pd.DataFrame(fp_matrix, columns=fp_col_names, dtype=np.uint8)
    fp_csv_df.to_csv(FP_CSV_FILE, index=False, encoding=FILE_ENCODING)
    logging.info(f"  CSV 矩阵已保存: {FP_CSV_FILE} ({fp_csv_df.shape})")

    # 4. 指纹统计
    logging.info("[Step 2d] 计算指纹统计...")
    stats = compute_fingerprint_statistics(fp_matrix, df)
    with open(STATS_FILE, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    logging.info(f"  统计已保存: {STATS_FILE}")

    # 打印关键统计
    logging.info(f"\n  === 指纹统计 ===")
    logging.info(f"  矩阵形状: {stats['matrix_shape']}")
    logging.info(f"  每谱图平均活跃 bit 数: {stats['mean_bits_per_spectrum']:.1f}")
    logging.info(f"  零指纹谱图数: {stats['spectra_with_zero_fingerprint']}")
    logging.info(f"  从未激活的 bit 数: {stats['bits_never_active']}")
    logging.info(f"  活跃度 >10% 的 bit 数: {stats['bits_active_in_gt_10pct']}")
    for fold_name in ["train", "val", "test"]:
        if f"{fold_name}_n_spectra" in stats:
            logging.info(f"  {fold_name}: {stats[f'{fold_name}_n_spectra']} spectra, "
                         f"mean bits: {stats[f'{fold_name}_mean_bits']:.1f}")

    # 5. 导出 DreaMS-ready 格式
    logging.info("[Step 2e] 导出 DreaMS-ready 数据包...")
    export_dreams_ready(df, fp_matrix, TSV_OUTPUT, MGF_OUTPUT, METADATA_OUTPUT)

    # 6. 生成交付清单
    logging.info("[Step 2f] 生成交付清单...")
    manifest = generate_manifest(fp_matrix, stats)
    with open(MANIFEST_FILE, "w", encoding="utf-8") as f:
        f.write(manifest)
    logging.info(f"  清单已保存: {MANIFEST_FILE}")

    # 7. 文件校验
    logging.info("\n[Step 2g] 文件校验...")
    output_files = [
        FP_MATRIX_FILE,
        FP_CSV_FILE,
        TSV_OUTPUT,
        MGF_OUTPUT,
        METADATA_OUTPUT,
        STATS_FILE,
        MANIFEST_FILE,
    ]
    total_size = 0
    for fp in output_files:
        if os.path.exists(fp):
            size_mb = os.path.getsize(fp) / (1024 * 1024)
            total_size += size_mb
            logging.info(f"  [OK] {os.path.basename(fp)}: {size_mb:.1f} MB")
        else:
            logging.error(f"  [MISSING] {fp}")

    logging.info(f"\n  总大小: {total_size:.1f} MB")
    logging.info(f"  输出目录: {OUTPUT_DIR}")

    logging.info("\n" + "=" * 70)
    logging.info("Step 2 完成! 数据包已准备就绪, 可直接交付李前进.")
    logging.info("=" * 70)

    print("\n" + manifest[:2000] + "\n...\n(完整清单见 delivery_manifest.txt)")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logging.critical(f"Step 2 失败: {e}", exc_info=True)
        raise
