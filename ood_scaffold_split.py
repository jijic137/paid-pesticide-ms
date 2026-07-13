#!/usr/bin/env python
# coding: utf-8
"""
OOD 测试集划分 — 基于 Murcko 骨架的结构化独立划分

策略:
    1. 对所有化合物计算 Murcko Scaffold (通用骨架, 侧链全部抽象为 C)
    2. 按骨架分组, 同一骨架的所有谱图必须在同一个 fold 中
    3. 低频骨架 (singleton scaffolds) 优先分配至测试集, 保证 OOD 特性
    4. 训练集 / 验证集 / 测试集 = 80% / 10% / 10% (按 unique 化合物计)
    5. 严格保证: 测试集中出现的骨架, 训练集中绝不出出现 (zero scaffold leakage)

输入: final_dataset_metadata.csv (Step 6 输出)
输出:
    - ood_split_assignments.csv        (每条谱图的 fold 分配)
    - ood_split_report.txt             (划分报告)
    - plots/ood_scaffold_split/*.png   (可视化)
    - final_dataset_ood.tsv            (含新 fold 标签的 TSV)

运行方式:
    python ood_scaffold_split.py
"""

import os
import sys
import warnings
import hashlib
import logging
from typing import List, Dict, Tuple, Optional, Set
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

import rdkit
from rdkit import Chem
from rdkit.Chem import AllChem, Draw
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.rdMolDescriptors import CalcNumAtomStereoCenters

from utils_plot import setup_style, save_figure

warnings.filterwarnings("ignore")
rdkit.RDLogger.logger().setLevel(rdkit.RDLogger.CRITICAL)

# ============================================================
# 配置区
# ============================================================

INPUT_METADATA = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/step6_output/final_dataset_metadata.csv"
INPUT_TSV = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/step5_output/final_dataset_strict_high_quality.tsv"
OUTPUT_DIR = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/ood_split_output"
ASSIGNMENTS_FILE = os.path.join(OUTPUT_DIR, "ood_split_assignments.csv")
REPORT_FILE = os.path.join(OUTPUT_DIR, "ood_split_report.txt")
TSV_OUTPUT = os.path.join(OUTPUT_DIR, "final_dataset_ood.tsv")
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")
NEW_PLOTS_DIR = "E:/working/gym-test/dataconv_zjh/数据处理/dataset_construction/plots/ood_scaffold_split"

RANDOM_SEED = 42
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10

np.random.seed(RANDOM_SEED)

# ============================================================
# 日志配置
# ============================================================

def setup_logging():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)
    os.makedirs(NEW_PLOTS_DIR, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(os.path.join(OUTPUT_DIR, "ood_split.log"), encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )

# ============================================================
# 骨架计算
# ============================================================

def smiles_to_murcko_scaffold(smiles: str, generic: bool = True) -> Optional[str]:
    """将 SMILES 转换为 Murcko Scaffold (环系骨架+连接链).

    Args:
        smiles: 输入 SMILES 字符串
        generic: True 则所有原子类型化为 C, 所有键类型化为单键
                  (更严格的结构抽象, 推荐用于 OOD 划分)

    Returns:
        骨架的 SMILES 字符串, 或 None
    """
    if not smiles or pd.isna(smiles):
        return None
    try:
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None:
            return None
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        if scaffold is None or scaffold.GetNumAtoms() == 0:
            return None
        if generic:
            scaffold = MurckoScaffold.MakeScaffoldGeneric(scaffold)
        return Chem.MolToSmiles(scaffold)
    except Exception:
        return None


def compute_scaffolds_from_smiles(smiles_list: pd.Series, generic: bool = True) -> pd.Series:
    """批量计算 Murcko Scaffold."""
    scaffolds = []
    for smi in tqdm(smiles_list, desc="  计算 Murcko Scaffold"):
        scaffolds.append(smiles_to_murcko_scaffold(smi, generic=generic))
    result = pd.Series(scaffolds, index=smiles_list.index)
    n_valid = result.notna().sum()
    n_total = len(result)
    logging.info(f"  骨架计算完成: {n_valid}/{n_total} ({n_valid/n_total*100:.1f}%) 有效")
    return result


# ============================================================
# Scaffold Split 核心逻辑
# ============================================================

def scaffold_split(
    df: pd.DataFrame,
    scaffold_col: str = "murcko_scaffold",
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> pd.DataFrame:
    """
    按 Murcko Scaffold 进行严格 OOD 划分 (MoleculeNet 标准算法).

    策略:
        1. 以 InChIKey-14 (连接层) 为 compound 粒度, 合并同一 compound 的所有谱图
        2. 每个 compound 取其任一有效 SMILES 的 scaffold 为代表
        3. 按 scaffold 分组, 按组大小降序排列
        4. 同大小的 scaffold 组随机打乱后, 累积分配至 train/val/test
        5. 无 scaffold 的 compound 直接入 train (不干扰 OOD 评估)
        6. 保证: 同一 scaffold 的所有 compound 只在同一个 fold 中
        7. 保证: 同一 compound 的所有谱图只在同一个 fold 中

    Args:
        df: 包含 scaffold_col 和 'inchikey' 列的 DataFrame
        scaffold_col: 骨架列的列名
        train_ratio, val_ratio, test_ratio: 划分比例 (按 compound 数)
        seed: 随机种子

    Returns:
        添加了 'fold_ood' 列的 DataFrame
    """
    np.random.seed(seed)
    df = df.copy()

    # ———— Step 1: 建立 compound 级别的索引 ————
    # 使用 InChIKey 前14位 (连接层, 不含立体化学) 作为 compound ID
    df["compound_id"] = df["inchikey"].apply(
        lambda x: str(x)[:14] if pd.notna(x) else None
    )

    # 每个 compound 取其 scaffold (从第一个有效 SMILES 获取)
    compound_scaffold = {}
    for cid, group in df.groupby("compound_id"):
        scaffolds = group[scaffold_col].dropna()
        if len(scaffolds) > 0:
            compound_scaffold[cid] = scaffolds.iloc[0]
        else:
            compound_scaffold[cid] = None  # 无 scaffold

    # 统计每个 compound 的谱图数
    compound_n_spectra = df.groupby("compound_id").size().to_dict()

    # ———— Step 2: 按 scaffold 分组 compound ————
    scaffold_to_compounds: Dict[str, List[str]] = defaultdict(list)
    no_scaffold_compounds: List[str] = []

    for cid, scaffold in compound_scaffold.items():
        if scaffold is None or scaffold == "":
            no_scaffold_compounds.append(cid)
        else:
            scaffold_to_compounds[scaffold].append(cid)

    # 统计每个 scaffold 的 compound 数
    scaffold_sizes = {
        s: len(compounds) for s, compounds in scaffold_to_compounds.items()
    }

    n_total_compounds = len(compound_scaffold)
    n_with_scaffold = n_total_compounds - len(no_scaffold_compounds)
    n_scaffolds = len(scaffold_to_compounds)

    logging.info(f"  总 compound 数: {n_total_compounds}")
    logging.info(f"  有 scaffold 的 compound 数: {n_with_scaffold}")
    logging.info(f"  无 scaffold 的 compound 数: {len(no_scaffold_compounds)} (→ train)")
    logging.info(f"  总 scaffold 数: {n_scaffolds}")

    # ———— Step 3: MoleculeNet 标准 scaffold split ————
    # 按 scaffold size 降序排列, 同 size 内随机打乱
    scaffold_list = list(scaffold_to_compounds.keys())
    # 按 size 分组
    size_to_scaffolds: Dict[int, List[str]] = defaultdict(list)
    for s in scaffold_list:
        size_to_scaffolds[scaffold_sizes[s]].append(s)

    sorted_scaffolds = []
    for size in sorted(size_to_scaffolds.keys(), reverse=True):
        scaffolds_at_size = size_to_scaffolds[size]
        np.random.shuffle(scaffolds_at_size)
        sorted_scaffolds.extend(scaffolds_at_size)

    # 累积分配
    target_train = int(n_with_scaffold * train_ratio)
    target_val = int(n_with_scaffold * val_ratio)
    # target_test = n_with_scaffold - target_train - target_val

    scaffold_fold: Dict[str, str] = {}
    cumsum = 0
    for scaffold in sorted_scaffolds:
        if cumsum < target_train:
            scaffold_fold[scaffold] = "train"
        elif cumsum < target_train + target_val:
            scaffold_fold[scaffold] = "val"
        else:
            scaffold_fold[scaffold] = "test"
        cumsum += scaffold_sizes[scaffold]

    # ———— Step 4: 回写 fold 标签到每行 ————
    # compound → fold 映射
    compound_fold: Dict[str, str] = {}
    for scaffold, compounds in scaffold_to_compounds.items():
        fold = scaffold_fold.get(scaffold, "train")
        for cid in compounds:
            compound_fold[cid] = fold
    for cid in no_scaffold_compounds:
        compound_fold[cid] = "train"

    df["fold_ood"] = df["compound_id"].map(compound_fold).fillna("train")

    # 用 compound 级别的 representative scaffold 统一每行的 scaffold 值
    # 避免同一 compound 的不同 SMILES 变体产生不同 scaffold 导致 cross-fold 泄露假阳性
    df["murcko_scaffold_representative"] = df["compound_id"].map(compound_scaffold)

    # 清理临时列
    df.drop(columns=["compound_id"], inplace=True)

    # ———— Step 5: 统计 ————
    actual = df["fold_ood"].value_counts()
    logging.info(f"  实际划分 (谱图数) — Train: {actual.get('train', 0)}, Val: {actual.get('val', 0)}, Test: {actual.get('test', 0)}")

    for fold_name in ["train", "val", "test"]:
        fold_df = df[df["fold_ood"] == fold_name]
        unique_compounds = fold_df["inchikey"].apply(lambda x: str(x)[:14] if pd.notna(x) else "").nunique()
        unique_scaffolds = fold_df[scaffold_col].dropna().nunique()
        logging.info(f"    {fold_name}: {len(fold_df)} 谱图, {unique_compounds} compounds, {unique_scaffolds} scaffolds")

    return df


# ============================================================
# 验证与报告
# ============================================================

def validate_split(df: pd.DataFrame, scaffold_col: str = "murcko_scaffold") -> Dict:
    """验证划分的正确性, 检查 scaffold 泄露."""
    results = {}

    # 1. Scaffold 泄露检查
    train_scaffolds = set(df[df["fold_ood"] == "train"][scaffold_col].dropna())
    val_scaffolds = set(df[df["fold_ood"] == "val"][scaffold_col].dropna())
    test_scaffolds = set(df[df["fold_ood"] == "test"][scaffold_col].dropna())

    train_val_overlap = train_scaffolds & val_scaffolds
    train_test_overlap = train_scaffolds & test_scaffolds
    val_test_overlap = val_scaffolds & test_scaffolds

    results["train_val_scaffold_overlap"] = len(train_val_overlap)
    results["train_test_scaffold_overlap"] = len(train_test_overlap)
    results["val_test_scaffold_overlap"] = len(val_test_overlap)
    results["scaffold_leakage_free"] = (
        len(train_test_overlap) == 0
        and len(train_val_overlap) == 0
        and len(val_test_overlap) == 0
    )

    logging.info(f"\n  === 泄露检查 ===")
    logging.info(f"  Train-Val scaffold overlap: {len(train_val_overlap)}")
    logging.info(f"  Train-Test scaffold overlap: {len(train_test_overlap)}")
    logging.info(f"  Val-Test scaffold overlap: {len(val_test_overlap)}")
    logging.info(f"  零骨架泄露: {results['scaffold_leakage_free']}")

    # 2. InChIKey (前14位) 泄露检查 — 化合物级别
    def ik14(series):
        return set(series.dropna().apply(lambda x: str(x)[:14]))

    train_ik = ik14(df[df["fold_ood"] == "train"]["inchikey"])
    val_ik = ik14(df[df["fold_ood"] == "val"]["inchikey"])
    test_ik = ik14(df[df["fold_ood"] == "test"]["inchikey"])

    results["train_test_compound_overlap"] = len(train_ik & test_ik)
    results["compound_leakage_free"] = len(train_ik & test_ik) == 0

    logging.info(f"  Train-Test InChIKey overlap: {results['train_test_compound_overlap']}")
    logging.info(f"  零化合物泄露: {results['compound_leakage_free']}")

    # 3. 各类别分布
    logging.info(f"\n  === 各类别在 Test Set 中的分布 ===")
    for cls in df["primary_pesticide_class"].value_counts().index:
        test_count = len(df[(df["fold_ood"] == "test") & (df["primary_pesticide_class"] == cls)])
        train_count = len(df[(df["fold_ood"] == "train") & (df["primary_pesticide_class"] == cls)])
        logging.info(f"    {cls}: Test={test_count}, Train={train_count}")

    return results


def generate_report(df: pd.DataFrame, scaffold_col: str, validation: Dict) -> str:
    """生成 OOD 划分报告."""
    total = len(df)
    fold_counts = df["fold_ood"].value_counts()

    lines = []
    lines.append("=" * 70)
    lines.append("OOD 测试集划分报告 — Murcko Scaffold Split")
    lines.append("=" * 70)
    lines.append("")
    lines.append(f"  总谱图数: {total}")
    lines.append(f"  总化合物数 (unique InChIKey-14): {df['inchikey'].apply(lambda x: str(x)[:14]).nunique()}")
    lines.append(f"  总骨架数: {df[scaffold_col].dropna().nunique()}")
    lines.append("")
    lines.append(f"  === 划分结果 ===")
    for fold_name in ["train", "val", "test"]:
        fold_df = df[df["fold_ood"] == fold_name]
        unique_compounds = fold_df["inchikey"].apply(lambda x: str(x)[:14]).nunique()
        unique_scaffolds = fold_df[scaffold_col].dropna().nunique()
        lines.append(f"  {fold_name}:")
        lines.append(f"      谱图数: {len(fold_df)} ({len(fold_df)/total*100:.1f}%)")
        lines.append(f"      唯一化合物: {unique_compounds}")
        lines.append(f"      唯一骨架: {unique_scaffolds}")

    lines.append("")
    lines.append(f"  === 泄露检查 ===")
    lines.append(f"  Train-Test scaffold overlap: {validation.get('train_test_scaffold_overlap', 'N/A')}")
    lines.append(f"  Train-Val scaffold overlap: {validation.get('train_val_scaffold_overlap', 'N/A')}")
    lines.append(f"  Val-Test scaffold overlap: {validation.get('val_test_scaffold_overlap', 'N/A')}")
    lines.append(f"  Train-Test compound overlap (InChIKey-14): {validation.get('train_test_compound_overlap', 'N/A')}")
    lines.append(f"  => 零骨架泄露: {validation.get('scaffold_leakage_free', 'N/A')}")

    lines.append("")
    lines.append(f"  === Test Set 详细统计 ===")
    test_df = df[df["fold_ood"] == "test"]
    lines.append(f"  谱图数: {len(test_df)}")
    lines.append(f"  唯一化合物: {test_df['inchikey'].apply(lambda x: str(x)[:14]).nunique()}")
    lines.append(f"  唯一骨架: {test_df[scaffold_col].dropna().nunique()}")
    lines.append(f"  各类别分布:")
    for cls, cnt in test_df["primary_pesticide_class"].value_counts().items():
        lines.append(f"      {cls}: {cnt}")

    # Scaffold 大小分布
    lines.append("")
    lines.append(f"  === Test Set 骨架频次分布 ===")
    test_scaffold_freq = test_df[scaffold_col].value_counts()
    freq_dist = test_scaffold_freq.value_counts().sort_index()
    for freq, n_scaffolds in freq_dist.head(10).items():
        lines.append(f"    频次={int(freq)}: {n_scaffolds} 个骨架")

    report = "\n".join(lines)
    return report


# ============================================================
# 可视化
# ============================================================

def plot_scaffold_analysis(df: pd.DataFrame, scaffold_col: str):
    """生成骨架分析可视化."""
    setup_style()

    # 1. 骨架频次分布（双对数坐标）
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    scaffold_freq = df[scaffold_col].value_counts()
    ax = axes[0, 0]
    freq_counts = scaffold_freq.value_counts().sort_index()
    ax.bar(freq_counts.index[:30], freq_counts.values[:30], color="#4472C4", alpha=0.8)
    ax.set_xlabel("Scaffold frequency (# compounds)")
    ax.set_ylabel("Count of scaffolds")
    ax.set_title("Scaffold Frequency Distribution\n(Most scaffolds appear once = ideal for OOD)")
    ax.axvline(x=1, color="red", linestyle="--", alpha=0.5, label="singleton")
    ax.legend()

    # 2. 各 fold 的骨架分布
    ax = axes[0, 1]
    fold_order = ["train", "val", "test"]
    fold_colors = {"train": "#4472C4", "val": "#ED7D31", "test": "#A5A5A5"}
    for i, fold_name in enumerate(fold_order):
        fold_df = df[df["fold_ood"] == fold_name]
        n_unique_scaffolds = fold_df[scaffold_col].dropna().nunique()
        ax.bar(i, n_unique_scaffolds, color=fold_colors[fold_name], alpha=0.8, label=fold_name)
    ax.set_xticks(range(len(fold_order)))
    ax.set_xticklabels(fold_order)
    ax.set_ylabel("Number of unique scaffolds")
    ax.set_title("Unique Scaffolds per Fold")
    ax.legend()

    # 3. 各类别在各 fold 中的分布 (堆叠柱状图)
    ax = axes[0, 2]
    class_order = df["primary_pesticide_class"].value_counts().head(7).index.tolist()
    for i, cls in enumerate(class_order):
        cls_df = df[df["primary_pesticide_class"] == cls]
        fold_dist = [len(cls_df[cls_df["fold_ood"] == f]) for f in fold_order]
        ax.bar(i, fold_dist[0], color=fold_colors["train"], alpha=0.8)
        ax.bar(i, fold_dist[1], bottom=fold_dist[0], color=fold_colors["val"], alpha=0.8)
        ax.bar(i, fold_dist[2], bottom=fold_dist[0] + fold_dist[1], color=fold_colors["test"], alpha=0.8)
    ax.set_xticks(range(len(class_order)))
    ax.set_xticklabels(class_order, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Number of spectra")
    ax.set_title("Pesticide Class Distribution by Fold")
    # 图例
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(color=fold_colors["train"], label="train"),
        Patch(color=fold_colors["val"], label="val"),
        Patch(color=fold_colors["test"], label="test"),
    ])

    # 4. Test Set 骨架大小 vs 频次
    ax = axes[1, 0]
    # 统计每个骨架的原子数
    scaffold_sizes = {}
    for _, row in df.iterrows():
        s = row[scaffold_col]
        if pd.notna(s) and s not in scaffold_sizes:
            try:
                mol = Chem.MolFromSmiles(s)
                if mol:
                    scaffold_sizes[s] = mol.GetNumAtoms()
            except:
                pass
    test_scaffolds = set(df[df["fold_ood"] == "test"][scaffold_col].dropna())
    test_sizes = [scaffold_sizes.get(s, 0) for s in test_scaffolds]
    test_freqs = [scaffold_freq.get(s, 0) for s in test_scaffolds]
    ax.scatter(test_sizes, test_freqs, alpha=0.5, c="#ED7D31", s=20)
    ax.set_xlabel("Scaffold size (# atoms)")
    ax.set_ylabel("Frequency in dataset")
    ax.set_title("Test Set Scaffolds: Size vs Frequency")
    ax.grid(True, alpha=0.3)

    # 5. 分子量分布 — train vs test
    ax = axes[1, 1]
    train_mw = df[df["fold_ood"] == "train"]["MolWt"].dropna().replace(0, np.nan).dropna()
    test_mw = df[df["fold_ood"] == "test"]["MolWt"].dropna().replace(0, np.nan).dropna()
    ax.hist(train_mw, bins=40, alpha=0.6, label=f"Train (n={len(train_mw)})", color="#4472C4")
    ax.hist(test_mw, bins=40, alpha=0.6, label=f"Test (n={len(test_mw)})", color="#ED7D31")
    ax.set_xlabel("Molecular Weight (Da)")
    ax.set_ylabel("Count")
    ax.set_title("Molecular Weight Distribution: Train vs Test")
    ax.legend()

    # 6. 骨架多样性的 Venn 图替代 — scaffold novelty 饼图
    ax = axes[1, 2]
    train_scaffolds = set(df[df["fold_ood"] == "train"][scaffold_col].dropna())
    test_scaffolds_set = set(df[df["fold_ood"] == "test"][scaffold_col].dropna())
    val_scaffolds_set = set(df[df["fold_ood"] == "val"][scaffold_col].dropna())

    labels = ["Train-only", "Val-only", "Test-only", "Shared"]
    sizes = [
        len(train_scaffolds - val_scaffolds_set - test_scaffolds_set),
        len(val_scaffolds_set - train_scaffolds - test_scaffolds_set),
        len(test_scaffolds_set - train_scaffolds - val_scaffolds_set),
        len((train_scaffolds & val_scaffolds_set) | (train_scaffolds & test_scaffolds_set) | (val_scaffolds_set & test_scaffolds_set)),
    ]
    colors = ["#4472C4", "#ED7D31", "#A5A5A5", "#FF0000"]
    wedges, texts, autotexts = ax.pie(sizes, labels=labels, colors=colors,
                                        autopct="%1.1f%%", startangle=90)
    for at in autotexts:
        at.set_fontsize(8)
    ax.set_title("Scaffold Novelty\n(Test scaffolds = 100% novel by design)")

    plt.tight_layout()
    save_figure(fig, NEW_PLOTS_DIR, "ood_scaffold_split_overview.png")
    logging.info(f"  [PLOT] Overview -> {NEW_PLOTS_DIR}/ood_scaffold_split_overview.png")

    # 补充图: Test set 中各类别的 scaffold 频次分布
    fig2, axes2 = plt.subplots(2, 3, figsize=(18, 12))
    test_df = df[df["fold_ood"] == "test"]
    top_classes = test_df["primary_pesticide_class"].value_counts().head(6).index.tolist()
    for i, cls in enumerate(top_classes):
        ax = axes2[i // 3, i % 3]
        cls_scaffolds = test_df[test_df["primary_pesticide_class"] == cls][scaffold_col]
        cls_freq = cls_scaffolds.value_counts().value_counts().sort_index()
        if len(cls_freq) > 0:
            ax.bar(cls_freq.index, cls_freq.values, color="#ED7D31", alpha=0.7)
        ax.set_xlabel("Frequency")
        ax.set_ylabel("N scaffolds")
        ax.set_title(f"{cls} (n={len(cls_scaffolds)} spectra)")

    plt.tight_layout()
    save_figure(fig2, NEW_PLOTS_DIR, "ood_test_set_scaffold_frequency.png")
    logging.info(f"  [PLOT] Test set scaffold freq -> {NEW_PLOTS_DIR}/ood_test_set_scaffold_frequency.png")
    plt.close("all")


# ============================================================
# 主程序
# ============================================================

def main():
    setup_logging()
    logging.info("=" * 70)
    logging.info("OOD 测试集划分 — Murcko Scaffold Split")
    logging.info("=" * 70)

    # 1. 加载数据
    logging.info("[Step 1] 加载数据集...")
    df = pd.read_csv(INPUT_METADATA)
    logging.info(f"  加载 {len(df)} 条记录")
    logging.info(f"  有 SMILES: {df['smiles'].notna().sum()}/{len(df)}")

    # 2. 计算 Murcko Scaffold
    logging.info("[Step 2] 计算 Murcko Scaffold (Generic, 严格模式)...")
    df["murcko_scaffold"] = compute_scaffolds_from_smiles(df["smiles"], generic=True)
    n_valid_scaffolds = df["murcko_scaffold"].notna().sum()
    logging.info(f"  有效骨架: {n_valid_scaffolds}/{len(df)} ({n_valid_scaffolds/len(df)*100:.1f}%)")
    logging.info(f"  唯一骨架数: {df['murcko_scaffold'].dropna().nunique()}")

    # 3. 执行 Scaffold Split
    logging.info("[Step 3] 执行 Scaffold-Based OOD 划分...")
    df = scaffold_split(
        df,
        scaffold_col="murcko_scaffold",
        train_ratio=TRAIN_RATIO,
        val_ratio=VAL_RATIO,
        test_ratio=TEST_RATIO,
        seed=RANDOM_SEED,
    )

    # 4. 验证 (使用 compound 级别的 representative scaffold)
    logging.info("[Step 4] 验证划分...")
    validation = validate_split(df, scaffold_col="murcko_scaffold_representative")

    if not validation.get("scaffold_leakage_free", False):
        logging.error("Scaffold leakage detected! Check split logic.")
    if not validation.get("compound_leakage_free", False):
        logging.error("Compound leakage detected! Check split logic.")

    # 5. 生成报告
    logging.info("[Step 5] 生成报告...")
    report = generate_report(df, "murcko_scaffold_representative", validation)
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write(report)
    logging.info(f"  报告已保存: {REPORT_FILE}")

    # 6. 保存 fold 分配结果
    logging.info("[Step 6] 保存结果...")
    # 关键列: identifier, smiles, inchikey, murcko_scaffold, old_fold, fold_ood, primary_pesticide_class
    output_cols = [
        "smiles", "inchikey", "compound_name", "formula",
        "precursor_mz", "adduct", "ionmode", "instrument_type",
        "collision_energy", "primary_pesticide_class",
        "quality_score", "n_peaks",
        "murcko_scaffold", "murcko_scaffold_representative",
        "fold_ood",
    ]
    available_cols = [c for c in output_cols if c in df.columns]
    df[available_cols].to_csv(ASSIGNMENTS_FILE, index=False, encoding="utf-8")
    logging.info(f"  分配结果已保存: {ASSIGNMENTS_FILE}")

    # 7. 保存带新 fold 的 TSV
    logging.info("[Step 7] 导出 OOD-TSV...")
    if os.path.exists(INPUT_TSV):
        tsv_df = pd.read_csv(INPUT_TSV, sep="\t")
        # 添加新的 fold 列
        tsv_df["fold_ood"] = df["fold_ood"].values[:len(tsv_df)]
        # 更新 fold 列 (TSV 中的旧 fold 被替换为 OOD fold)
        tsv_df["fold"] = tsv_df["fold_ood"]
        tsv_df.drop(columns=["fold_ood"], inplace=True)
        tsv_df.to_csv(TSV_OUTPUT, sep="\t", index=False, encoding="utf-8")
        logging.info(f"  OOD TSV 已保存: {TSV_OUTPUT}")
    else:
        logging.warning(f"  未找到输入 TSV: {INPUT_TSV}, 跳过 TSV 导出")

    # 8. 可视化
    logging.info("[Step 8] 生成可视化...")
    plot_scaffold_analysis(df, "murcko_scaffold_representative")

    # 9. 打印最终摘要
    logging.info("\n" + "=" * 70)
    logging.info("OOD 划分完成!")
    logging.info("=" * 70)
    test_df = df[df["fold_ood"] == "test"]
    logging.info(f"  Test Set: {len(test_df)} spectra, "
                 f"{test_df['inchikey'].apply(lambda x: str(x)[:14]).nunique()} unique compounds, "
                 f"{test_df['murcko_scaffold_representative'].dropna().nunique()} unique scaffolds")
    scaffold_ok = validation.get('scaffold_leakage_free', False)
    compound_ok = validation.get('compound_leakage_free', False)
    logging.info(f"  Scaffold leak: {'FAIL' if not scaffold_ok else 'PASS (zero leakage)'}")
    logging.info(f"  Compound leak: {'FAIL' if not compound_ok else 'PASS (zero leakage)'}")
    logging.info(f"")
    logging.info(f"  输出文件:")
    logging.info(f"    分配表: {ASSIGNMENTS_FILE}")
    logging.info(f"    报告:   {REPORT_FILE}")
    logging.info(f"    TSV:    {TSV_OUTPUT}")
    logging.info(f"    图表:   {NEW_PLOTS_DIR}/")
    logging.info("=" * 70)

    # 打印报告到控制台
    print("\n" + report)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logging.critical(f"OOD 划分失败: {e}", exc_info=True)
        raise
