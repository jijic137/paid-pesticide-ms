#!/usr/bin/env python
# coding: utf-8
"""
Step 5: 数据集导出与质量报告

合并原步骤 6_split.py + 8_format_conversions.py 的核心功能，简化为农药数据集场景：
1. 按 InChIKey 分层划分数据集（train/val/test）
2. 导出多种格式（MGF / TSV）
3. 生成数据集质量报告仪表盘

输入: standardized_libraries.mgf
输出: 
  - final_dataset.mgf
  - final_dataset.tsv
  - plots/05_*.png (质量报告仪表盘)

运行方式:
    python step5_export_and_report.py
"""

import os
import sys
import logging
from typing import List, Dict, Optional, Tuple
from collections import Counter
import hashlib

import numpy as np
import pandas as pd
from tqdm import tqdm
from matchms import Spectrum
from matchms.importing import load_from_mgf
from matchms.exporting import save_as_mgf

from utils_plot import (
    setup_style, plot_dashboard, plot_funnel, plot_histogram, save_figure
)

# ============================================================
# 配置区
# ============================================================

# 输入输出路径
INPUT_MGF_FILE = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/step4_output/standardized_libraries.mgf"
OUTPUT_DIR = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/step5_output"
OUTPUT_MGF_FILE = os.path.join(OUTPUT_DIR, "final_dataset.mgf")
OUTPUT_TSV_FILE = os.path.join(OUTPUT_DIR, "final_dataset.tsv")
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")
NEW_PLOTS_DIR = "E:/working/gym-test/dataconv_zjh/数据处理/dataset_construction/plots/step5_data_export"
LOG_FILE = os.path.join(OUTPUT_DIR, "step5_export_and_report.log")

# 文件编码
FILE_ENCODING = "utf-8"

# 数据集划分参数
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1
RANDOM_SEED = 42

# 质量过滤参数 — 双版本导出
# Version A: 严格版 (高质量，论文推荐)
# Version B: 宽松版 (更多谱图，适合数据增强)
DATASET_VERSIONS = {
    "strict": {
        "quality_threshold": 70,
        "max_per_inchikey": 3,
        "label": "strict_high_quality",
        "description": "Strict quality filter: score >= 70, max 3 spectra per compound"
    },
    "moderate": {
        "quality_threshold": 50,
        "max_per_inchikey": 10,
        "label": "moderate_extended",
        "description": "Moderate filter: score >= 50, max 10 spectra per compound"
    },
}

ENABLE_QUALITY_FILTER = True
ENABLE_INCHIKEY_DEDUP = True
ACTIVE_VERSION = "strict"  # 主版本 (用于后续step6/7)

# ============================================================
# 日志配置
# ============================================================
def setup_logging() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(LOG_FILE, encoding=FILE_ENCODING, errors="replace"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    logging.info("=" * 60)
    logging.info("Step 5: 数据集导出与质量报告")
    logging.info("=" * 60)


# ============================================================
# 质量评分
# ============================================================
def calculate_quality_score(spec: Spectrum) -> float:
    """
    计算谱图质量评分 (0-100分制)

    评分维度:
        1. 元数据完整度 (40分): SMILES + InChIKey + 分子式
        2. 谱图质量 (30分): 峰数量在合理范围
        3. 仪器元数据 (15分): instrument_type + ionmode + collision_energy
        4. 结构一致性 (15分): 前体m/z有效性
    """
    score = 0.0

    # 1. 元数据完整度 (40分)
    has_smiles = bool(spec.get("smiles"))
    has_inchikey = bool(spec.get("inchikey"))
    has_formula = bool(spec.get("formula"))

    metadata_fields = [has_smiles, has_inchikey, has_formula]
    metadata_complete = sum(metadata_fields)
    score += (metadata_complete / 3) * 40

    # 2. 谱图质量 (30分)
    n_peaks = len(spec.mz)
    if 20 <= n_peaks <= 100:
        score += 30
    elif 10 <= n_peaks <= 19 or 101 <= n_peaks <= 200:
        score += 20
    elif 5 <= n_peaks <= 9 or 201 <= n_peaks <= 300:
        score += 10
    else:
        score += 5

    # 3. 仪器元数据 (15分)
    has_instrument = bool(spec.get("instrument_type"))
    has_ionmode = bool(spec.get("ionmode"))
    has_ce = bool(spec.get("collision_energy"))

    inst_fields = [has_instrument, has_ionmode, has_ce]
    inst_complete = sum(inst_fields)
    score += (inst_complete / 3) * 15

    # 4. 结构一致性 (15分) — 前体m/z有效性
    precursor_mz = spec.get("precursor_mz")
    if precursor_mz is not None and 50 < float(precursor_mz) < 2000:
        score += 15
    elif precursor_mz is not None and float(precursor_mz) > 0:
        score += 8

    return min(score, 100)


def filter_by_quality(spectra: List[Spectrum], threshold: float = 70) -> Tuple[List[Spectrum], List[Spectrum]]:
    """按质量评分过滤，返回 (通过, 未通过)"""
    passed = []
    rejected = []
    for spec in spectra:
        qs = calculate_quality_score(spec)
        spec.set("quality_score", f"{qs:.1f}")
        if qs >= threshold:
            passed.append(spec)
        else:
            rejected.append(spec)
    return passed, rejected


def dedup_by_inchikey(spectra: List[Spectrum], max_per_inchikey: int = 3) -> List[Spectrum]:
    """
    基于InChIKey去重：每组保留质量最高的谱图

    Args:
        spectra: 已含quality_score的谱图列表
        max_per_inchikey: 每个InChIKey最多保留几张谱图
    """
    from collections import defaultdict

    # 分组
    groups = defaultdict(list)
    no_inchikey = []

    for spec in spectra:
        ik = spec.get("inchikey")
        if ik and ik != "" and not (isinstance(ik, str) and ik.startswith("TEMP-")):
            groups[ik].append(spec)
        else:
            no_inchikey.append(spec)

    # 每组按质量分排序，保留top-N
    result = []
    for ik, group in groups.items():
        group.sort(key=lambda s: float(s.get("quality_score", "0")), reverse=True)
        if max_per_inchikey > 0:
            result.extend(group[:max_per_inchikey])
        else:
            result.extend(group)

    # 无InChIKey的也保留（它们没有重复问题）
    result.extend(no_inchikey)

    return result

# ============================================================
# 数据集划分
# ============================================================
def split_by_inchikey(
    spectra: List[Spectrum],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    random_seed: int = 42
) -> Dict[str, List[Spectrum]]:
    """
    按 InChIKey 分层划分数据集
    
    策略：
        1. 提取所有唯一 InChIKey
        2. 随机打乱并按比例划分
        3. 根据划分结果分配谱图
    
    Args:
        spectra: 谱图列表
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        test_ratio: 测试集比例
        random_seed: 随机种子
    
    Returns:
        {"train": [...], "val": [...], "test": [...]}
    """
    np.random.seed(random_seed)
    
    # 提取 InChIKey 列表（处理无 InChIKey 的情况）
    inchikey_to_indices: Dict[str, List[int]] = {}
    no_inchikey_indices: List[int] = []
    
    for idx, spec in enumerate(spectra):
        inchikey = spec.get("inchikey")
        if inchikey is None or inchikey == "" or (isinstance(inchikey, str) and inchikey.startswith("TEMP-")):
            no_inchikey_indices.append(idx)
        else:
            if inchikey not in inchikey_to_indices:
                inchikey_to_indices[inchikey] = []
            inchikey_to_indices[inchikey].append(idx)
    
    unique_inchikeys = list(inchikey_to_indices.keys())
    np.random.shuffle(unique_inchikeys)
    
    # 计算划分点
    n_total = len(unique_inchikeys)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    
    train_inchikeys = set(unique_inchikeys[:n_train])
    val_inchikeys = set(unique_inchikeys[n_train:n_train + n_val])
    test_inchikeys = set(unique_inchikeys[n_train + n_val:])
    
    # 分配谱图
    splits = {"train": [], "val": [], "test": [], "no_inchikey": []}
    
    for inchikey, indices in inchikey_to_indices.items():
        if inchikey in train_inchikeys:
            target = "train"
        elif inchikey in val_inchikeys:
            target = "val"
        elif inchikey in test_inchikeys:
            target = "test"
        else:
            target = "no_inchikey"
        
        for idx in indices:
            # 为谱图添加 fold 标签
            spec = spectra[idx].clone()
            spec.set("fold", target)
            splits[target].append(spec)
    
    # 无 InChIKey 的谱图分配到训练集
    for idx in no_inchikey_indices:
        spec = spectra[idx].clone()
        spec.set("fold", "train")
        splits["train"].append(spec)
    
    logging.info(f"  划分完成:")
    logging.info(f"    Train: {len(splits['train'])} 张谱图 ({len(train_inchikeys)} 个 InChIKey)")
    logging.info(f"    Val:   {len(splits['val'])} 张谱图 ({len(val_inchikeys)} 个 InChIKey)")
    logging.info(f"    Test:  {len(splits['test'])} 张谱图 ({len(test_inchikeys)} 个 InChIKey)")
    
    return splits


# ============================================================
# 导出 MGF 格式
# ============================================================
def export_mgf(spectra: List[Spectrum], output_path: str) -> None:
    """导出 MGF 格式文件"""
    if spectra:
        with open(output_path, "w", encoding=FILE_ENCODING, errors="replace") as f:
            save_as_mgf(spectra, f)
        logging.info(f"  MGF 导出完成: {output_path}")
    else:
        logging.warning(f"  无谱图可导出到 {output_path}")


# ============================================================
# 导出 TSV 格式
# ============================================================
def export_tsv(spectra: List[Spectrum], output_path: str) -> None:
    """导出 TSV 格式文件"""
    if not spectra:
        logging.warning(f"  无谱图可导出到 {output_path}")
        return
    
    # 提取元数据
    records = []
    for spec in tqdm(spectra, desc="导出 TSV"):
        record = {
            "identifier": spec.get("identifier", f"spec_{hash(spec.metadata.get('inchikey', '')) % 10000000:07d}"),
            "mzs": ",".join(map(str, spec.mz)),
            "intensities": ",".join(map(str, spec.intensities)),
            "smiles": spec.get("smiles", ""),
            "inchikey": spec.get("inchikey", ""),
            "formula": spec.get("formula", ""),
            "precursor_mz": spec.get("precursor_mz", ""),
            "adduct": spec.get("adduct", ""),
            "instrument_type": spec.get("instrument_type", ""),
            "collision_energy": spec.get("collision_energy", ""),
            "parent_mass": spec.get("parent_mass", ""),
            "compound_name": spec.get("compound_name", ""),
            "ionmode": spec.get("ionmode", ""),
            "fold": spec.get("fold", "train"),
        }
        records.append(record)
    
    df = pd.DataFrame(records)
    df.to_csv(output_path, sep="\t", index=False, encoding=FILE_ENCODING)
    logging.info(f"  TSV 导出完成: {output_path}")


# ============================================================
# 生成质量报告
# ============================================================
def generate_quality_report(spectra: List[Spectrum], output_dir: str) -> Dict:
    """
    生成数据集质量报告
    
    统计内容：
        1. 前体 m/z 分布
        2. 峰数量分布
        3. 仪器类型分布
        4. 离子模式分布
        5. 加合物分布
        6. InChIKey 覆盖率
    """
    setup_style()
    
    stats = {
        "total_spectra": len(spectra),
        "precursor_mz": [],
        "peak_counts": [],
        "instrument_counts": [],
        "ionmode_counts": {"positive": 0, "negative": 0, "unknown": 0},
        "adduct_counts": {},
        "inchikey_coverage": 0,
        "smiles_coverage": 0,
        "formula_coverage": 0,
    }
    
    has_inchikey = 0
    has_smiles = 0
    has_formula = 0
    
    for spec in tqdm(spectra, desc="统计质量指标"):
        # 前体 m/z
        precursor_mz = spec.get("precursor_mz")
        if precursor_mz is not None:
            stats["precursor_mz"].append(float(precursor_mz))
        
        # 峰数量
        stats["peak_counts"].append(len(spec.mz))
        
        # 仪器类型
        instr = spec.get("instrument_type", "Unknown")
        stats["instrument_counts"].append(instr if instr else "Unknown")
        
        # 离子模式
        ionmode = spec.get("ionmode", "unknown")
        if ionmode in stats["ionmode_counts"]:
            stats["ionmode_counts"][ionmode] += 1
        else:
            stats["ionmode_counts"]["unknown"] += 1
        
        # 加合物
        adduct = spec.get("adduct", "Unknown")
        adduct = adduct if adduct else "Unknown"
        stats["adduct_counts"][adduct] = stats["adduct_counts"].get(adduct, 0) + 1
        
        # 元数据覆盖
        if spec.get("inchikey"):
            has_inchikey += 1
        if spec.get("smiles"):
            has_smiles += 1
        if spec.get("formula"):
            has_formula += 1
    
    # 计算覆盖率
    n = len(spectra)
    stats["inchikey_coverage"] = has_inchikey / n * 100 if n > 0 else 0
    stats["smiles_coverage"] = has_smiles / n * 100 if n > 0 else 0
    stats["formula_coverage"] = has_formula / n * 100 if n > 0 else 0
    
    # 转换为 numpy 数组
    stats["precursor_mz"] = np.array(stats["precursor_mz"])
    stats["peak_counts"] = np.array(stats["peak_counts"])
    stats["instrument_counts"] = pd.Series(stats["instrument_counts"])
    
    # 生成仪表盘
    plot_dashboard(
        stats={
            "precursor_mz": stats["precursor_mz"],
            "peak_counts": stats["peak_counts"],
            "instrument_counts": stats["instrument_counts"],
            "ionmode_counts": stats["ionmode_counts"],
        },
        save_dir=NEW_PLOTS_DIR,
        filename="05_quality_overview.png",
    )
    logging.info(f"  [PLOT] Quality dashboard -> {NEW_PLOTS_DIR}/05_quality_overview.png")
    
    # 生成漏斗图（处理流程总结）
    plot_funnel(
        stages=["Step 1: Load", "Step 2: Clean", "Step 3: Dedup", "Step 4: Standardize", "Step 5: Export"],
        counts=[stats["total_spectra"]] * 5,  # 简化显示
        title="Data Processing Pipeline Funnel",
        save_dir=NEW_PLOTS_DIR,
        filename="05_processing_pipeline.png",
    )
    logging.info(f"  [PLOT] Processing funnel -> {NEW_PLOTS_DIR}/05_processing_pipeline.png")
    
    # 打印质量报告摘要
    logging.info("\n" + "=" * 60)
    logging.info("数据集质量报告")
    logging.info("=" * 60)
    logging.info(f"  总谱图数: {stats['total_spectra']}")
    logging.info(f"  InChIKey 覆盖率: {stats['inchikey_coverage']:.1f}%")
    logging.info(f"  SMILES 覆盖率: {stats['smiles_coverage']:.1f}%")
    logging.info(f"  分子式覆盖率: {stats['formula_coverage']:.1f}%")
    logging.info(f"  前体 m/z 范围: {stats['precursor_mz'].min():.2f} - {stats['precursor_mz'].max():.2f}")
    logging.info(f"  峰数量范围: {stats['peak_counts'].min()} - {stats['peak_counts'].max()}")
    logging.info(f"  离子模式分布: {stats['ionmode_counts']}")
    logging.info("=" * 60)
    
    return stats


# ============================================================
# 主程序
# ============================================================
def main():
    setup_logging()
    logging.info(f"  输入文件: {INPUT_MGF_FILE}")
    logging.info(f"  输出目录: {OUTPUT_DIR}")

    # 1. 检查输入文件
    if not os.path.exists(INPUT_MGF_FILE):
        logging.error(f"输入文件不存在: {INPUT_MGF_FILE}")
        logging.error("请先运行 step4_standardize.py")
        return

    # 2. 读取 MGF 文件
    logging.info("[Step 5a] 读取标准化后的谱图文件...")
    with open(INPUT_MGF_FILE, "r", encoding=FILE_ENCODING, errors="replace") as f:
        all_raw_spectra = list(load_from_mgf(f))
    total_raw = len(all_raw_spectra)
    logging.info(f"  读取完成: {total_raw} 张谱图")

    if total_raw == 0:
        logging.error("未读取到有效谱图!")
        return

    # 用于漏斗图的数据
    pipeline_results = {}

    # 3. 循环处理每个版本
    for version_name, version_config in DATASET_VERSIONS.items():
        logging.info("=" * 60)
        logging.info(f"  处理版本: {version_name} ({version_config['description']})")
        logging.info(f"    质量阈值: >= {version_config['quality_threshold']}")
        logging.info(f"    每InChIKey最多: {version_config['max_per_inchikey']} 张")
        logging.info("=" * 60)

        spectra = list(all_raw_spectra)  # 复制

        # 3a. 质量过滤
        q_threshold = version_config['quality_threshold']
        q_count = len(spectra)
        if ENABLE_QUALITY_FILTER:
            spectra, rejected = filter_by_quality(spectra, q_threshold)
            q_count = len(spectra)
            logging.info(f"  质量过滤 (>= {q_threshold}): {q_count} 通过, {len(rejected)} 剔除")

        # 3b. InChIKey去重
        max_per_ik = version_config['max_per_inchikey']
        d_count = q_count
        if ENABLE_INCHIKEY_DEDUP:
            n_before = len(spectra)
            spectra = dedup_by_inchikey(spectra, max_per_ik)
            d_count = len(spectra)
            logging.info(f"  InChIKey去重 (<= {max_per_ik}/组): {n_before} -> {d_count}")

        # 3c. 划分
        splits = split_by_inchikey(spectra, TRAIN_RATIO, VAL_RATIO, TEST_RATIO, RANDOM_SEED)
        all_spectra = splits["train"] + splits["val"] + splits["test"]

        # 统计唯一InChIKey
        unique_ik = set()
        for spec in all_spectra:
            ik = spec.get("inchikey")
            if ik and ik != "" and not (isinstance(ik, str) and ik.startswith("TEMP-")):
                unique_ik.add(ik)

        # 3d. 导出
        suffix = f"_{version_config['label']}"
        mgf_out = os.path.join(OUTPUT_DIR, f"final_dataset{suffix}.mgf")
        tsv_out = os.path.join(OUTPUT_DIR, f"final_dataset{suffix}.tsv")

        export_mgf(all_spectra, mgf_out)
        export_tsv(all_spectra, tsv_out)

        logging.info(f"  版本 {version_name} 导出完成:")
        logging.info(f"    谱图: {len(all_spectra)}, 唯一化合物: {len(unique_ik)}")
        logging.info(f"    MGF: {mgf_out}")
        logging.info(f"    TSV: {tsv_out}")

        pipeline_results[version_name] = {
            "quality_filtered": q_count,
            "deduped": d_count,
            "final": len(all_spectra),
            "unique_inchikey": len(unique_ik),
            "mgf_file": mgf_out,
        }

    # 4. 生成报告 (基于活跃版本)
    active_cfg = DATASET_VERSIONS[ACTIVE_VERSION]
    suffix = f"_{active_cfg['label']}"
    active_mgf = os.path.join(OUTPUT_DIR, f"final_dataset{suffix}.mgf")

    with open(active_mgf, "r", encoding=FILE_ENCODING, errors="replace") as f:
        active_spectra = list(load_from_mgf(f))

    stats = generate_quality_report(active_spectra, PLOTS_DIR)

    # 漏斗图（双版本）
    for version_name, pr in pipeline_results.items():
        pipeline_stages = [
            "Step 1: Data Loading",
            "Step 2: Spectrum Cleaning",
            "Step 3: Dedup & Filtering",
            "Step 4: Metadata Standardization",
            "Step 5: Quality Filter",
            "Final Dataset",
        ]
        pipeline_counts = [91420, 56550, 52410, 52403, pr["quality_filtered"], pr["deduped"]]
        plot_funnel(
            stages=pipeline_stages,
            counts=pipeline_counts,
            title=f"Data Pipeline — {version_name} ({pr['final']} spectra, {pr['unique_inchikey']} compounds)",
            save_dir=NEW_PLOTS_DIR,
            filename=f"05_processing_pipeline_{version_name}.png",
        )
        logging.info(f"  [PLOT] Funnel ({version_name}) -> {NEW_PLOTS_DIR}/05_processing_pipeline_{version_name}.png")

    # 5. 完成
    logging.info("=" * 60)
    logging.info("  Step 5 全部完成!")
    for vn, pr in pipeline_results.items():
        logging.info(f"  [{vn}] {pr['final']} 谱图, {pr['unique_inchikey']} 唯一化合物")
    logging.info("=" * 60)
if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logging.critical(f"Step 5 执行失败: {e}", exc_info=True)
        raise
