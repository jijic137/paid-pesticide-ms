#!/usr/bin/env python
# coding: utf-8
"""
Step 1: 数据加载与合并

合并原步骤 1_Load_data_from_repositories.py + 3.5_generate_smiles_maps.py 的核心功能：
1. 从 GNPS 外部库下载完整的 MGF 参考库
2. 列出 GNPS MassIVE 农药相关实验数据集信息
3. 加载所有本地库文件（MGF / MSP）
4. 清理无效 charge 值
5. 合并为统一 MGF
6. 统计元数据完整性并生成热图

输入: GNPS 下载 + 本地库文件
输出: merged_libraries.mgf + plots/01_*.png

运行方式:
    python step1_load_and_merge.py
"""

import os
import sys
import time
import logging
from typing import List, Dict, Optional, Tuple
from collections import Counter

import numpy as np
import pandas as pd
from tqdm import tqdm
from matchms.importing import load_from_mgf, load_spectra
from matchms.exporting import save_as_mgf
from matchms import Spectrum
import matchms

from utils_plot import (
    setup_style, plot_metadata_heatmap, plot_source_counts,
    plot_funnel, save_figure,
)

# ============================================================
# 配置区（按需修改）
# ============================================================

# 原始库文件存储根目录
RAW_LIBRARY_FOLDER = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries"
# 输出目录（中间文件 + plots）
OUTPUT_DIR = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/step1_output"
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")
NEW_PLOTS_DIR = "E:/working/gym-test/dataconv_zjh/数据处理/dataset_construction/plots/step1_data_loading"
# 全局统一文件编码
FILE_ENCODING = "utf-8"
# 下载超时时间（秒）
DOWNLOAD_TIMEOUT = 300

# ============================================================
# GNPS 外部库 — 直接下载（MGF 格式）
# 注释掉不需要的库即可跳过下载
# ============================================================
GNPS_DIRECT_DOWNLOAD_FILES: Tuple[str, ...] = (
    # --- 农药库（核心数据源） ---
    "GNPS-COLLECTIONS-PESTICIDES-NEGATIVE.mgf",
    "GNPS-COLLECTIONS-PESTICIDES-POSITIVE.mgf",
    # --- 人类代谢组数据库 ---
    "HMDB.mgf",
    # --- Sigma 质谱代谢物库 ---
    "GNPS-MSMLS.mgf",
)

# ============================================================
# 本地已有库文件（不通过脚本下载，直接加载合并）
# 支持 .mgf / .msp 格式
# ============================================================
LOCAL_LIBRARY_FILES: Tuple[str, ...] = (
    "mzmine_4-7-27_orange_10ppb_280825.mgf",
    "mzmine_4-7-27_orange_200ppb_280825.mgf",
    "mzmine_4-7-27_orange_blank_280825.mgf",
    "mzmine_4-7-27_tomato_10ppb_280825.mgf",
    "mzmine_4-7-27_tomato_200ppb_280825.mgf",
    "mzmine_4-7-27_tomato_blank_280825.mgf",
    "spiked_standards.msp",
    "MSV000080604_specs_ms.mgf",
    "MSV000080605_specs_ms.mgf",
    "MSV000080616_specs_ms.mgf",
    "mzmine443_Tomato200_InclusionListA_15000A.mgf",
    # --- 初筛后的农药相关库 ---
    "pesticides_only_MoNA-export-LC-MS_Spectra.msp",
    "pesticides_only_MassBank_NIST.msp",
)

# 本地库文件来源映射（用于合并时标注文件来源）
# 注意：绘图时会将同一来源的多个文件合并显示
LOCAL_LIBRARY_SOURCES: Dict[str, str] = {
    # MassIVE MSV000099284 - 211 pesticide standards (Orbitrap IQ-X)
    # 合并为一个数据源显示
    "mzmine_4-7-27_orange_10ppb_280825.mgf": "MassIVE MSV000099284",
    "mzmine_4-7-27_orange_200ppb_280825.mgf": "MassIVE MSV000099284",
    "mzmine_4-7-27_orange_blank_280825.mgf": "MassIVE MSV000099284",
    "mzmine_4-7-27_tomato_10ppb_280825.mgf": "MassIVE MSV000099284",
    "mzmine_4-7-27_tomato_200ppb_280825.mgf": "MassIVE MSV000099284",
    "mzmine_4-7-27_tomato_blank_280825.mgf": "MassIVE MSV000099284",
    "spiked_standards.msp": "MassIVE MSV000099284",
    # 其他 MassIVE 数据集
    "MSV000080604_specs_ms.mgf": "MassIVE MSV000080604",
    "MSV000080605_specs_ms.mgf": "MassIVE MSV000080605",
    "MSV000080616_specs_ms.mgf": "MassIVE MSV000080616",
    "mzmine443_Tomato200_InclusionListA_15000A.mgf": "MassIVE Tomato200",
    # --- 初筛后的农药库 ---
    "pesticides_only_MoNA-export-LC-MS_Spectra.msp": "MoNA-screened",
    "pesticides_only_MassBank_NIST.msp": "MassBank-NIST-screened",
}

# GNPS MassIVE 数据集（仅列出下载链接，不自动下载）
GNPS_TASK_DATASETS = [
    ("54989df1a6f243c5a7bfcae944c73d26", "3D-Plant2Cells: 农药标准品 (Q Exactive, CC0)"),
    ("MSV000081457", "3D-Plant2Cells: 农药校准曲线 (Q Exactive)"),
    ("MSV000081454", "3D-Plant2Cells: 农药校准曲线 (TSQ QqQ)"),
    ("13e66f51afc04712bfce317bb74a3d37", "3D-Plant2Cells: 水果表面农药残留 (CC0)"),
    ("a8b81cf6d0c84f6bb4c533244af6b2a9", "空白番茄 spiked 211种农药 (CC0)"),
]

# ============================================================
# 日志配置
# ============================================================
def setup_logging() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)
    log_file = os.path.join(OUTPUT_DIR, "step1_load_and_merge.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8", errors="replace"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    logging.info("=" * 60)
    logging.info("Step 1: 数据加载与合并")
    logging.info("=" * 60)


# ============================================================
# 通用下载函数
# ============================================================
def download_file(url: str, save_path: str, description: str = "",
                  timeout: int = DOWNLOAD_TIMEOUT,
                  skip_existing: bool = True) -> bool:
    """下载文件（支持进度条、跳过已存在文件）。"""
    import requests
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    if skip_existing and os.path.isfile(save_path) and os.path.getsize(save_path) > 0:
        size_mb = os.path.getsize(save_path) / 1024 / 1024
        logging.info(f"  [SKIP] 已存在 -> {os.path.basename(save_path)} ({size_mb:.1f} MB)")
        return True

    try:
        response = requests.get(url, stream=True, timeout=timeout)
        response.raise_for_status()
        total_size = int(response.headers.get("content-length", 0))
        with open(save_path, "wb") as f, tqdm(
            desc=description or f"下载 {os.path.basename(save_path)}",
            total=total_size, unit="B", unit_scale=True, unit_divisor=1024,
        ) as pbar:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
        size_mb = os.path.getsize(save_path) / 1024 / 1024
        logging.info(f"  [OK] 下载完成 -> {os.path.basename(save_path)} ({size_mb:.1f} MB)")
        return True
    except Exception as e:
        logging.error(f"  [FAIL] 下载失败 -> {os.path.basename(save_path)}: {e}")
        if os.path.exists(save_path) and os.path.getsize(save_path) == 0:
            os.remove(save_path)
        return False


# ============================================================
# MSP 字段名标准化
# ============================================================
def normalize_msp_metadata(spectra: List[Spectrum]) -> List[Spectrum]:
    """
    标准化 MSP 文件的字段名（MassBank 格式 → matchms 标准格式）。
    
    主要处理：
    1. PrecursorMZ → precursor_mz
    2. InChIKey → inchikey
    3. 其他常见大写字段 → 小写
    
    特殊处理：
    - ExactMass: 仅在 parent_mass 不存在时转换为 parent_mass，避免冲突警告
    """
    # MassBank/MoNA 常见的大写字段名 → matchms 标准小写字段名
    FIELD_MAPPING = {
        "PRECURSORMZ": "precursor_mz",
        "PRECURSOR": "precursor_mz",  # 某些格式变体
        "INCHIKEY": "inchikey",
        "INCHI": "inchi",
        "SMILES": "smiles",
        "FORMULA": "formula",
        "IONMODE": "ionmode",
        "ION_MODE": "ionmode",
        "COLLISIONENERGY": "collision_energy",
        "COLLISION_ENERGY": "collision_energy",
        "INSTRUMENTTYPE": "instrument_type",
        "INSTRUMENT_TYPE": "instrument_type",
        "INSTRUMENT": "instrument",
        "COMPOUNDNAME": "compound_name",
        "COMPOUND_NAME": "compound_name",
        "NAME": "compound_name",
        "ADDUCT": "adduct",
        "CHARGE": "charge",
        "RETENTIONTIME": "retention_time",
        "RETENTION_TIME": "retention_time",
        "RT": "retention_time",
        # ExactMass 特殊处理，不直接映射
    }
    
    normalized = []
    for spec in spectra:
        if spec is None:
            continue
            
        old_meta = spec.metadata
        new_meta = {}
        
        for key, value in old_meta.items():
            key_upper = key.upper()
            
            # 特殊处理 ExactMass：仅在 parent_mass 不存在时才转换
            if key_upper == "EXACTMASS":
                if "parent_mass" not in old_meta and "parent_mass" not in new_meta:
                    new_meta["parent_mass"] = value
                # 否则跳过，避免冲突警告
                continue
            
            # 标准字段名映射
            if key_upper in FIELD_MAPPING:
                new_key = FIELD_MAPPING[key_upper]
                # 如果目标字段已存在，保留原始值（优先使用小写版本）
                if new_key not in new_meta:
                    new_meta[new_key] = value
            else:
                # 保持原字段（小写化以便后续处理）
                new_meta[key.lower()] = value
        
        # 重建 Spectrum
        normalized.append(Spectrum(
            mz=spec.mz, 
            intensities=spec.intensities, 
            metadata=new_meta
        ))
    
    return normalized


# ============================================================
# 通用加载函数
# ============================================================
def load_spectrum_file(file_path: str) -> List[Spectrum]:
    """加载 MGF/MSP 文件，返回 matchms Spectrum 列表。"""
    ext = os.path.splitext(file_path)[1].lower()
    try:
        if ext == ".mgf":
            with open(file_path, "r", encoding=FILE_ENCODING, errors="replace") as fh:
                spectra = list(load_from_mgf(fh))
            # MGF 通常不需要字段名标准化
            spectra = [s for s in spectra if s is not None]
        elif ext == ".msp":
            # MSP 文件需要字段名标准化（MassBank 格式 → matchms 格式）
            spectra = list(load_spectra(file_path, metadata_harmonization=False))
            spectra = normalize_msp_metadata([s for s in spectra if s is not None])
        else:
            logging.warning(f"    [SKIP] 不支持的格式: {ext}")
            return []
        return spectra
    except Exception as e:
        logging.error(f"    [FAIL] {os.path.basename(file_path)}: {e}")
        return []


# ============================================================
# Step 1a: 下载 GNPS 库
# ============================================================
def download_gnps_libraries() -> List[str]:
    """从 GNPS 外部库下载 MGF 文件，返回成功下载的文件名列表。"""
    logging.info("[1a] 下载 GNPS 外部库")
    downloaded = []
    gnps_base_url = "https://external.gnps2.org/gnpslibrary"
    for fname in GNPS_DIRECT_DOWNLOAD_FILES:
        url = f"{gnps_base_url}/{fname}"
        save_path = os.path.join(RAW_LIBRARY_FOLDER, fname)
        if download_file(url, save_path, description=f"GNPS: {fname}"):
            downloaded.append(fname)
    logging.info(f"  GNPS 下载完成: {len(downloaded)}/{len(GNPS_DIRECT_DOWNLOAD_FILES)}")
    return downloaded


# ============================================================
# Step 1b: 列出 MassIVE 数据集信息
# ============================================================
def list_massive_datasets() -> None:
    """列出 MassIVE 农药数据集的下载信息。"""
    logging.info("[1b] GNPS MassIVE 数据集信息")
    save_dir = os.path.join(RAW_LIBRARY_FOLDER, "gnps_tasks")
    os.makedirs(save_dir, exist_ok=True)

    for task_id, desc in GNPS_TASK_DATASETS:
        dataset_url = f"https://massive.ucsd.edu/ProteoSAFe/dataset.jsp?task={task_id}"
        files_url = f"https://massive.ucsd.edu/ProteoSAFe/dataset_files.jsp?task={task_id}"
        logging.info(f"  [{task_id}] {desc}")
        logging.info(f"    Dataset: {dataset_url}")
        logging.info(f"    Files:   {files_url}")

    info_path = os.path.join(save_dir, "MassIVE_download_links.txt")
    with open(info_path, "w", encoding=FILE_ENCODING) as f:
        f.write("MassIVE 农药数据集 — 下载链接清单\n")
        f.write(f"生成时间: {time.strftime('%Y-%m-%d %H:%M')}\n")
        f.write("=" * 70 + "\n\n")
        for task_id, desc in GNPS_TASK_DATASETS:
            dataset_url = f"https://massive.ucsd.edu/ProteoSAFe/dataset.jsp?task={task_id}"
            files_url = f"https://massive.ucsd.edu/ProteoSAFe/dataset_files.jsp?task={task_id}"
            f.write(f"[{task_id}] {desc}\n")
            f.write(f"  Dataset: {dataset_url}\n")
            f.write(f"  Files:   {files_url}\n\n")
    logging.info(f"  下载清单已保存: {info_path}")


# ============================================================
# Step 1c: 清理 charge 值
# ============================================================
def clean_charge(spectra: List[Spectrum]) -> List[Spectrum]:
    """清理无效的 charge 值（字符串 'None' → 移除）。"""
    cleaned = []
    for spec in spectra:
        metadata = spec.metadata
        if "charge" in metadata:
            charge = metadata["charge"]
            if isinstance(charge, str) and charge.lower() == "none":
                del metadata["charge"]
        cleaned.append(Spectrum(
            mz=spec.mz, intensities=spec.intensities, metadata=metadata
        ))
    return cleaned


# ============================================================
# Step 1d: 合并所有库 + 元数据统计
# ============================================================
def merge_and_analyze(downloaded_gnps: List[str]) -> List[Spectrum]:
    """合并所有数据源，统计元数据完整性，生成可视化图表。"""
    logging.info("[1d] 合并所有库文件")

    # 收集合并计划
    merge_plan: List[Tuple[str, str]] = []
    for fn in downloaded_gnps:
        merge_plan.append(("GNPS Library", fn))
    for fn in LOCAL_LIBRARY_FILES:
        source = LOCAL_LIBRARY_SOURCES.get(fn, "Local Library")
        merge_plan.append((source, fn))

    logging.info(f"  合并计划: {len(merge_plan)} 个文件")
    for i, (source, fname) in enumerate(merge_plan, 1):
        logging.info(f"    {i:2d}. [{source}] {fname}")

    # 执行合并 + 收集元数据
    merged_spectra: List[Spectrum] = []
    source_counts: Dict[str, int] = {}
    # 元数据字段追踪
    metadata_fields = [
        "smiles", "inchi", "inchikey", "precursor_mz", "adduct",
        "parent_mass", "formula", "instrument_type", "collision_energy",
        "compound_name", "ionmode", "charge",
    ]
    # 按数据源统计各字段的缺失情况
    field_presence: Dict[str, List[bool]] = {f: [] for f in metadata_fields}
    source_list: List[str] = []

    for idx, (source, fname) in enumerate(merge_plan, 1):
        # 尝试多个路径
        file_path = None
        possible_paths = [
            os.path.join(RAW_LIBRARY_FOLDER, fname),
            os.path.join(RAW_LIBRARY_FOLDER, "screened_libraries", fname),  # 初筛文件
        ]
        for path in possible_paths:
            if os.path.isfile(path):
                file_path = path
                break

        if not file_path:
            logging.warning(f"  [{idx}/{len(merge_plan)}] 文件不存在: {fname}")
            continue

        logging.info(f"  [{idx}/{len(merge_plan)}] 加载 [{source}]: {fname}")
        spectra = load_spectrum_file(file_path)
        spectra = clean_charge(spectra)
        merged_spectra.extend(spectra)

        source_counts[source] = source_counts.get(source, 0) + len(spectra)
        for spec in spectra:
            source_list.append(source)
            for field in metadata_fields:
                val = spec.get(field)
                field_presence[field].append(val is not None and val != "" and str(val).strip() != "")

        logging.info(f"    -> {len(spectra)} 张谱图 (累计: {len(merged_spectra)})")

    # ---- 保存合并结果 ----
    output_path = os.path.join(OUTPUT_DIR, "merged_libraries.mgf")
    if merged_spectra:
        with open(output_path, "w", encoding=FILE_ENCODING, errors="replace") as f:
            save_as_mgf(merged_spectra, f)
        logging.info(f"  合并完成: {len(merged_spectra)} 张谱图 -> {output_path}")
    else:
        logging.error("  未获取到任何有效谱图!")
        return merged_spectra

    # ---- 可视化 ----
    setup_style()

    # 图1: 各数据源谱图数量
    plot_source_counts(
        source_counts,
        title="Spectrum Count by Data Source",
        save_dir=NEW_PLOTS_DIR,
        filename="01_source_distribution.png",
    )
    logging.info(f"  [PLOT] Source counts -> {NEW_PLOTS_DIR}/01_source_distribution.png")

    # 图2: 元数据完整性热图
    presence_df = pd.DataFrame(field_presence)
    # 按数据源分组计算缺失率
    presence_df["source"] = source_list
    source_missing = presence_df.groupby("source")[metadata_fields].apply(lambda x: 1 - x.mean())
    # 只保留字段，不保留 source 列
    if not source_missing.empty:
        plot_metadata_heatmap(
            source_missing,
            title="Metadata Field Completeness by Source (Missing Rate %)",
            save_dir=NEW_PLOTS_DIR,
            filename="01_metadata_completeness.png",
            input_is_rate=True,
        )
        logging.info(f"  [PLOT] Metadata heatmap -> {NEW_PLOTS_DIR}/01_metadata_completeness.png")

    # 图3: 全局元数据统计摘要
    global_missing = presence_df[metadata_fields]
    missing_pct = (1 - global_missing.mean()) * 100
    logging.info("\n  全局元数据完整性:")
    for field in metadata_fields:
        pct = missing_pct[field]
        has = global_missing[field].sum()
        logging.info(f"    {field:25s}: {has:>8,} / {len(merged_spectra):>8,} ({100 - pct:.1f}%)")

    return merged_spectra


# ============================================================
# 主程序
# ============================================================
def main():
    setup_logging()
    logging.info(f"  Library folder: {RAW_LIBRARY_FOLDER}")
    logging.info(f"  Output dir:     {OUTPUT_DIR}")
    logging.info(f"  matchms version: {matchms.__version__}")
    logging.info(f"  GNPS libraries: {len(GNPS_DIRECT_DOWNLOAD_FILES)}")
    logging.info(f"  Local files:    {len(LOCAL_LIBRARY_FILES)}")

    # 1a. 下载 GNPS 库
    downloaded_gnps = download_gnps_libraries()

    # 1b. 列出 MassIVE 数据集
    list_massive_datasets()

    # 1c + 1d. 合并 + 分析
    merged_spectra = merge_and_analyze(downloaded_gnps)

    logging.info("=" * 60)
    logging.info(f"  Step 1 完成! 共 {len(merged_spectra)} 张谱图")
    logging.info(f"  输出: {os.path.join(OUTPUT_DIR, 'merged_libraries.mgf')}")
    logging.info("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logging.critical(f"Step 1 执行失败: {e}", exc_info=True)
        raise
