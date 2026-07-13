#!/usr/bin/env python
# coding: utf-8
"""
Step 4: 标准化与后处理

合并原步骤 5_standardization_and_cleaning.py + 7_final_postprocessing.py 的核心功能：
1. SMILES 标准化（基于预计算映射表或 RDKit）
2. 碰撞能量标准化（解析 NCE/梯度 CE）
3. 仪器类型标准化（合并 ITFT/QFT 为 Orbitrap）
4. 基于 SMILES 推导分子式
5. 移除农药数据集不适用的限制：
   - 移除 precursor_mz > 1000 过滤（农药分子量可超 1000 Da）
   - 移除 Sn/Al 元素过滤（有机锡除草剂含 Sn）
6. 生成前后对比图

输入: deduplicated_libraries.mgf
输出: standardized_libraries.mgf + plots/04_*.png

运行方式:
    python step4_standardize.py
"""

import os
import sys
import re
import logging
from typing import Dict, Tuple, Optional, List

import numpy as np
import pandas as pd
from tqdm import tqdm
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from matchms import Spectrum
from matchms.Fragments import Fragments
from matchms.importing import load_from_mgf
from matchms.exporting import save_as_mgf

from utils_plot import (
    setup_style, plot_before_after, plot_histogram, plot_instrument_pie, save_figure
)

# ============================================================
# 配置区
# ============================================================

# 输入输出路径
INPUT_MGF_FILE = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/step3.5_output_enhanced/final_dataset.mgf"
OUTPUT_DIR = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/step4_output"
OUTPUT_MGF_FILE = os.path.join(OUTPUT_DIR, "standardized_libraries.mgf")
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")
NEW_PLOTS_DIR = "E:/working/gym-test/dataconv_zjh/数据处理/dataset_construction/plots/step4_standardization"
LOG_FILE = os.path.join(OUTPUT_DIR, "step4_standardize.log")

# 文件编码
FILE_ENCODING = "utf-8"

# 过滤参数（农药数据集友好）
# 注意：已移除 precursor_mz > 1000 过滤和 Sn/Al 元素过滤
MZ_OFFSET: float = 3.0  # 超限峰偏移量
INTENSITY_THRESHOLD: float = 0.2  # 超限峰强度阈值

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
    logging.info("Step 4: 标准化与后处理")
    logging.info("=" * 60)


# ============================================================
# SMILES 标准化
# ============================================================
def standardize_smiles(smiles: Optional[str]) -> Optional[str]:
    """
    标准化 SMILES（使用 RDKit）
    
    步骤：
        1. 解析原始 SMILES
        2. 标准化（移除盐、中和电荷等）
        3. 生成标准化 SMILES
    """
    if smiles is None or smiles == "":
        return None
    
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        
        # 标准化：移除盐片段（保留最大片段）
        # 这里简化处理，直接返回 canonical SMILES
        canonical = Chem.MolToSmiles(mol, canonical=True)
        return canonical
    except Exception as e:
        logging.debug(f"SMILES 标准化失败: {smiles} -> {e}")
        return None


# ============================================================
# 碰撞能量标准化
# ============================================================
def parse_collision_energy_str(ce_str: Optional[str]) -> Tuple[float, bool, bool]:
    """
    解析碰撞能量字符串
    
    支持格式：
        - 纯数字: "35"
        - 带 eV: "35 eV"
        - 归一化能量 (NCE): "35%"
        - 梯度能量: "20-40", "20->40", "Ramp 20-40"
    
    Returns:
        (ce_value, is_normalized, is_ramped)
    """
    if ce_str is None or ce_str == "":
        return np.nan, False, False
    
    ce_str = str(ce_str)
    
    # 正则表达式
    normal_regex = re.compile(r'\d+(\.\d+)?')
    ramped_regex = re.compile(r'\d+(\.\d+)?(V)?(-|->)\d+(\.\d+)?(V)?')
    
    # 取最后一个分号后的部分
    ce_str = ce_str.split(";")[-1]
    
    try:
        # 判断是否为归一化能量
        normalized = "%" in ce_str
        
        # 判断是否为梯度能量
        if "-" in ce_str or "Ramp" in ce_str or "RAMP" in ce_str or "->" in ce_str:
            ramped = True
            match = ramped_regex.search(ce_str)
            if match:
                ramped_ce = match.group(0)
                # 分割梯度能量
                if "->" in ramped_ce:
                    parts = ramped_ce.split("->")
                else:
                    parts = ramped_ce.split("-")
                
                if len(parts) == 2:
                    min_ce = float(parts[0].strip("V"))
                    max_ce = float(parts[1].strip("V"))
                    ce = (min_ce + max_ce) / 2
                else:
                    ce = np.nan
            else:
                ce = np.nan
        else:
            ramped = False
            match = normal_regex.search(ce_str)
            if match:
                ce = float(match.group(0))
            else:
                ce = np.nan
        
        return ce, normalized, ramped
    except Exception as e:
        logging.debug(f"碰撞能量解析失败: {ce_str} -> {e}")
        return np.nan, False, False


def convert_normalized_ce(ce: float, is_normalized: bool, precursor_mz: Optional[float]) -> float:
    """
    将归一化碰撞能量 (NCE) 转换为绝对能量 (ACE)
    
    公式: ACE = NCE * precursor_mz * 1.0 / 500.0
    """
    if np.isnan(ce) or not is_normalized:
        return ce
    
    if precursor_mz is None or np.isnan(precursor_mz):
        return ce
    
    return ce * precursor_mz * 1.0 / 500.0


# ============================================================
# 仪器类型标准化
# ============================================================
def standardize_instrument(instr: Optional[str]) -> Optional[str]:
    """
    标准化仪器类型名称
    
    合并规则：
        - ITFT, QFT → Orbitrap
        - TOF, ITTOF → QTOF
        - FT → QFT
        - 移除 LC-/ESI-/Q- 前缀
    """
    if instr is None or instr == "":
        return None
    
    instr = str(instr).strip()
    
    # 移除前缀
    if instr.startswith("LC-"):
        instr = instr[3:]
    if instr.startswith("ESI-"):
        instr = instr[4:]
    if instr.startswith("Q-"):
        instr = instr[2:]
    
    # 移除后缀
    if instr.endswith("/MS"):
        instr = instr[:-3]
    
    # 统一特定仪器类型
    if instr in ["ITFT", "QFT", "Orbitrap"]:
        return "Orbitrap"
    if instr in ["TOF", "ITTOF", "QTOF"]:
        return "QTOF"
    if instr == "FT":
        return "QFT"
    
    return instr


# ============================================================
# 分子式推导
# ============================================================
def derive_formula_from_smiles(smiles: Optional[str]) -> Optional[str]:
    """从 SMILES 推导分子式"""
    if smiles is None or smiles == "":
        return None
    
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return CalcMolFormula(mol)
    except Exception as e:
        logging.debug(f"分子式推导失败: {smiles} -> {e}")
        return None


# ============================================================
# 超限峰过滤
# ============================================================
def filter_overlimit_peaks(
    spectrum: Optional[Spectrum],
    mz_offset: float = 3.0,
    intensity_threshold: float = 0.2
) -> Optional[Spectrum]:
    """
    过滤超限峰（m/z > precursor_mz + offset 且强度 > threshold）
    
    Args:
        spectrum: 谱图对象
        mz_offset: m/z 偏移量（默认 3.0）
        intensity_threshold: 强度阈值（默认 0.2，归一化后）
    
    Returns:
        过滤后的谱图，如果所有峰都被移除则返回 None
    """
    if spectrum is None:
        return None
    
    precursor_mz = spectrum.get("precursor_mz")
    if precursor_mz is None:
        return spectrum
    
    mz = spectrum.mz
    intensities = spectrum.intensities
    
    # 归一化强度
    max_intensity = intensities.max() if len(intensities) > 0 else 1.0
    normalized_intensities = intensities / max_intensity
    
    # 筛选有效峰
    # 保留条件：m/z <= precursor_mz + offset 或强度 <= threshold
    valid_mask = (mz <= precursor_mz + mz_offset) | (normalized_intensities <= intensity_threshold)
    
    if valid_mask.sum() == 0:
        return None
    
    # 更新谱图（必须用 Fragments 重建，直接索引返回 numpy.ndarray 而非 Fragments 对象）
    spectrum = spectrum.clone()
    spectrum.peaks = Fragments(
        mz=spectrum.mz[valid_mask],
        intensities=spectrum.intensities[valid_mask],
    )
    
    return spectrum


# ============================================================
# 主程序
# ============================================================
def main():
    setup_logging()
    logging.info(f"  输入文件: {INPUT_MGF_FILE}")
    logging.info(f"  输出文件: {OUTPUT_MGF_FILE}")
    
    # 1. 检查输入文件
    if not os.path.exists(INPUT_MGF_FILE):
        logging.error(f"输入文件不存在: {INPUT_MGF_FILE}")
        logging.error("请先运行 step3_dedup_and_filter.py")
        return
    
    # 2. 读取 MGF 文件
    logging.info("[Step 4a] 读取去重后的谱图文件...")
    with open(INPUT_MGF_FILE, "r", encoding=FILE_ENCODING, errors="replace") as f:
        spectra = list(load_from_mgf(f))
    total_raw = len(spectra)
    logging.info(f"  读取完成: {total_raw} 张谱图")
    
    if total_raw == 0:
        logging.error("未读取到有效谱图!")
        return
    
    # 收集统计数据
    stats = {
        "initial_count": total_raw,
        "smiles_standardized": 0,
        "ce_standardized": 0,
        "instrument_standardized": 0,
        "formula_derived": 0,
        "overlimit_filtered": 0,
    }
    
    # 3. 标准化处理
    logging.info("[Step 4b] 执行标准化处理...")
    standardized_spectra = []
    
    for spec in tqdm(spectra, desc="标准化处理"):
        spec = spec.clone()
        
        # 3a. SMILES 标准化
        smiles = spec.get("smiles")
        if smiles:
            std_smiles = standardize_smiles(smiles)
            if std_smiles and std_smiles != smiles:
                spec.set("smiles", std_smiles)
                stats["smiles_standardized"] += 1
        
        # 3b. 碰撞能量标准化
        ce_str = spec.get("collision_energy")
        if ce_str:
            ce, is_normalized, is_ramped = parse_collision_energy_str(ce_str)
            if not np.isnan(ce):
                precursor_mz = spec.get("precursor_mz")
                ce = convert_normalized_ce(ce, is_normalized, precursor_mz)
                spec.set("collision_energy", ce)
                stats["ce_standardized"] += 1
        
        # 3c. 仪器类型标准化
        instr = spec.get("instrument_type")
        if instr:
            std_instr = standardize_instrument(instr)
            if std_instr and std_instr != instr:
                spec.set("instrument_type", std_instr)
                stats["instrument_standardized"] += 1
        
        # 3d. 分子式推导（如果没有或从 SMILES 重新推导）
        if spec.get("formula") is None and spec.get("smiles"):
            formula = derive_formula_from_smiles(spec.get("smiles"))
            if formula:
                spec.set("formula", formula)
                stats["formula_derived"] += 1
        
        # 3e. 超限峰过滤
        filtered_spec = filter_overlimit_peaks(
            spec, mz_offset=MZ_OFFSET, intensity_threshold=INTENSITY_THRESHOLD
        )
        if filtered_spec is not None:
            standardized_spectra.append(filtered_spec)
        else:
            stats["overlimit_filtered"] += 1
    
    stats["final_count"] = len(standardized_spectra)
    
    logging.info(f"  SMILES 标准化: {stats['smiles_standardized']}")
    logging.info(f"  碰撞能量标准化: {stats['ce_standardized']}")
    logging.info(f"  仪器类型标准化: {stats['instrument_standardized']}")
    logging.info(f"  分子式推导: {stats['formula_derived']}")
    logging.info(f"  超限峰过滤: {stats['overlimit_filtered']}")
    
    # 4. 保存结果
    logging.info("[Step 4c] 保存标准化后的谱图...")
    if standardized_spectra:
        with open(OUTPUT_MGF_FILE, "w", encoding=FILE_ENCODING, errors="replace") as f:
            save_as_mgf(standardized_spectra, f)
        logging.info(f"  保存完成: {OUTPUT_MGF_FILE}")
    else:
        logging.error("没有谱图可保存!")
        return
    
    # 5. 生成可视化
    logging.info("[Step 4d] 生成可视化图表...")
    setup_style()
    
    # 前后对比图
    labels = ["Raw Spectra", "SMILES Std.", "CE Std.", "Formula Derived", "Final"]
    before = [
        stats["initial_count"],
        stats["initial_count"],
        stats["initial_count"],
        stats["initial_count"] - stats["formula_derived"],
        stats["initial_count"],
    ]
    after = [
        stats["initial_count"],
        stats["initial_count"] - stats.get("smiles_failed", 0),
        stats["initial_count"] - stats.get("ce_failed", 0),
        stats["initial_count"],
        stats["final_count"],
    ]
    
    plot_before_after(
        labels=labels,
        before=before,
        after=after,
        title="Before vs. After Standardization",
        save_dir=NEW_PLOTS_DIR,
        filename="04_standardization_effects.png",
    )
    logging.info(f"  [PLOT] Standardization comparison -> {NEW_PLOTS_DIR}/04_standardization_effects.png")
    
    # 仪器类型分布饼图
    instrument_counts = pd.Series([s.get("instrument_type", "Unknown") for s in standardized_spectra])
    if not instrument_counts.empty:
        plot_instrument_pie(
            instrument_counts,
            title="Instrument Type Distribution (After Standardization)",
            save_dir=NEW_PLOTS_DIR,
            filename="04_instrument_type_analysis.png",
        )
        logging.info(f"  [PLOT] Instrument distribution -> {NEW_PLOTS_DIR}/04_instrument_type_analysis.png")
    
    # 碰撞能量分布（过滤掉非 float 值，如字符串 "None"、标准化失败的值）
    raw_ce = [s.get("collision_energy", None) for s in standardized_spectra]
    ce_values = []
    for v in raw_ce:
        try:
            fv = float(v)
            if not np.isnan(fv):
                ce_values.append(fv)
        except (TypeError, ValueError):
            pass
    ce_values = np.array(ce_values, dtype=float)
    if len(ce_values) > 0:
        plot_histogram(
            ce_values,
            title="Collision Energy Distribution (After Standardization)",
            xlabel="Collision Energy (eV)",
            ylabel="Spectrum Count",
            bins=60,
            save_dir=NEW_PLOTS_DIR,
            filename="04_collision_energy_analysis.png",
        )
        logging.info(f"  [PLOT] Collision energy distribution -> {NEW_PLOTS_DIR}/04_collision_energy_analysis.png")
    
    # 6. 完成
    logging.info("=" * 60)
    logging.info(f"  Step 4 完成! 共 {len(standardized_spectra)} 张谱图")
    logging.info(f"  输出: {OUTPUT_MGF_FILE}")
    logging.info("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logging.critical(f"Step 4 执行失败: {e}", exc_info=True)
        raise
