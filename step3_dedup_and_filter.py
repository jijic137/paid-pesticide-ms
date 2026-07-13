#!/usr/bin/env python
# coding: utf-8
"""
Step 3: 去重与质量过滤

合并原步骤 3_remove_duplicates_and_profiled_spectra.py 的核心功能：
1. 基于 InChIKey + CosineGreedy 相似度去重（保留无 InChIKey 的谱图）
2. 移除 Profile 类型谱图（基于 m/z 窗口内峰强度规则）
3. 过滤峰数量超过 300 的谱图
4. 生成分布图和漏斗图

输入: cleaned_libraries.mgf
输出: deduplicated_libraries.mgf + plots/03_*.png

运行方式:
    python step3_dedup_and_filter.py
"""

import os
import sys
import logging
from typing import List, Optional, Dict, Tuple
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from tqdm import tqdm
from matchms import Spectrum, calculate_scores
from matchms.importing import load_from_mgf
from matchms.exporting import save_as_mgf
from matchms.similarity import CosineGreedy

from utils_plot import (
    setup_style, plot_funnel, plot_histogram, plot_dashboard, save_figure
)

# ============================================================
# 配置区
# ============================================================

# 输入输出路径
INPUT_MGF_FILE = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/step2_output/cleaned_libraries.mgf"
OUTPUT_DIR = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/step3_output"
OUTPUT_MGF_FILE = os.path.join(OUTPUT_DIR, "deduplicated_libraries.mgf")
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")
NEW_PLOTS_DIR = "E:/working/gym-test/dataconv_zjh/数据处理/dataset_construction/plots/step3_deduplication"
LOG_FILE = os.path.join(OUTPUT_DIR, "step3_dedup_and_filter.log")

# 文件编码
FILE_ENCODING = "utf-8"

# 处理参数
MZ_WINDOW: float = 0.5  # Profile 检测的 m/z 窗口
MAX_PEAK_COUNT: int = 300  # 最大峰数量阈值
SIMILARITY_THRESHOLD: float = 1.0  # 去重相似度阈值（1.0 = 完全相同）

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
    logging.info("Step 3: 去重与质量过滤")
    logging.info("=" * 60)


# ============================================================
# Profile 检测辅助函数
# ============================================================
def _select_intensities_within_mz_window(
    intensities: np.ndarray, mz: np.ndarray, mz_span: float
) -> np.ndarray:
    """筛选最高峰 m/z 窗口内的峰强度"""
    base_peak_idx = intensities.argmax()
    within_mz_window = (mz > mz[base_peak_idx] - mz_span) & (mz < mz[base_peak_idx] + mz_span)
    return intensities[within_mz_window]


def _get_peak_intens_neighbourhood(intensities: np.ndarray) -> Tuple[int, int]:
    """计算最高峰周围强度 > max/2 的峰数量"""
    base_peak_idx = intensities.argmax()
    intensity_threshold = intensities[base_peak_idx] / 2
    
    # 生成阈值掩码（两端补 False）
    threshold_mask = np.concatenate([[False], intensities > intensity_threshold, [False]])
    
    # 计算左侧/右侧满足条件的峰数量
    nr_before = np.argmin(np.flip(threshold_mask[:base_peak_idx + 1]))
    nr_after = np.argmin(threshold_mask[base_peak_idx + 2:])
    return nr_before, nr_after


def _get_number_of_high_intensity_surrounding_peaks(
    intensities: np.ndarray, mz: np.ndarray, mz_window: float
) -> int:
    """计算最高峰周围高强度峰的总数"""
    # 筛选窗口内的强度
    intensities_in_window = _select_intensities_within_mz_window(intensities, mz, mz_window)
    
    # 计算前后高强度峰数量
    nr_before, nr_after = _get_peak_intens_neighbourhood(intensities_in_window)
    
    # 计算总数量
    return nr_after + nr_before + 1


# ============================================================
# 核心过滤函数
# ============================================================
def remove_profiled_spectra(
    spectrum: Optional[Spectrum], mz_window: float = 0.5
) -> Optional[Spectrum]:
    """
    移除 Profile 类型谱图（复刻 MZmine 算法）
    
    判断规则：
        1. 峰数量 < 3 → 保留
        2. 最高峰 ±m/z 窗口内，强度 > max/2 的峰数量 ≥ 3 → 判定为 Profile，移除
        3. 否则保留
    
    Args:
        spectrum: 待判断的谱图对象
        mz_window: m/z 窗口大小（默认 0.5）
    
    Returns:
        非 Profile 谱图对象；Profile 谱图返回 None
    """
    if spectrum is None:
        return None
    
    mz = spectrum.mz
    intensities = spectrum.intensities
    peak_count = len(mz)
    
    # 峰数量 < 3 → 保留
    if peak_count < 3:
        return spectrum
    
    # 计算高强度周围峰数量
    high_intensity_peak_count = _get_number_of_high_intensity_surrounding_peaks(
        intensities, mz, mz_window
    )
    
    # 高强度峰数量 ≥ 3 → 移除
    if high_intensity_peak_count >= 3:
        return None
    
    return spectrum


def filter_by_peak_count(
    spectrum: Optional[Spectrum], max_peak_count: int = 300
) -> Optional[Spectrum]:
    """过滤峰数量超过阈值的谱图"""
    if spectrum is None:
        return None
    if len(spectrum.mz) >= max_peak_count:
        return None
    return spectrum


# ============================================================
# 去重函数（基于 InChIKey + CosineGreedy 相似度）
# ============================================================
def remove_duplicate_spectra(
    spectra: List[Spectrum], similarity_threshold: float = 1.0
) -> Tuple[List[Spectrum], Dict[str, int]]:
    """
    基于 InChIKey + CosineGreedy 相似度移除重复谱图
    
    策略：
        1. 按 InChIKey 分组谱图
        2. 对每组内谱图计算 CosineGreedy 相似度
        3. 使用连通图算法识别完全相同的谱图组
        4. 对每个连通组选择质量最佳的谱图保留
        5. 无 InChIKey 的谱图不参与去重，直接保留
    
    Args:
        spectra: 待去重的谱图列表
        similarity_threshold: 相似度阈值（默认 1.0 = 完全相同）
    
    Returns:
        non_duplicate_spectra: 去重后的谱图列表
        stats: 去重统计信息
    """
    logging.info("开始基于 InChIKey + CosineGreedy 相似度去重...")
    
    # 步骤1：按 InChIKey 分组
    unique_inchikeys: Dict[str, List[int]] = {}
    no_inchikey_indices: List[int] = []
    
    for idx, spectrum in tqdm(enumerate(spectra), desc="按 InChIKey 分组", total=len(spectra)):
        inchikey = spectrum.get("inchikey")
        if inchikey is None or inchikey == "" or (isinstance(inchikey, str) and inchikey.startswith("TEMP-")):
            no_inchikey_indices.append(idx)
            continue
        if inchikey not in unique_inchikeys:
            unique_inchikeys[inchikey] = []
        unique_inchikeys[inchikey].append(idx)
    
    logging.info(f"  唯一 InChIKey: {len(unique_inchikeys)} 个")
    logging.info(f"  无 InChIKey 谱图: {len(no_inchikey_indices)} 张（将保留）")
    
    # 步骤2：组内去重
    non_duplicate_spectra: List[Spectrum] = []
    removed_count = 0
    
    for inchikey in tqdm(unique_inchikeys, desc="组内去重"):
        spectrum_indices = unique_inchikeys[inchikey]
        
        # 单个谱图，直接保留
        if len(spectrum_indices) == 1:
            non_duplicate_spectra.append(spectra[spectrum_indices[0]])
            continue
        
        # 多个谱图，计算相似度
        matching_spectra = [spectra[idx] for idx in spectrum_indices]
        
        try:
            scores = calculate_scores(
                references=matching_spectra,
                queries=matching_spectra,
                similarity_function=CosineGreedy()
            )
            scores_array = scores.to_array(name="CosineGreedy_score")
            
            # 使用连通图算法识别完全相同的谱图组
            adj_matrix = (scores_array >= similarity_threshold).astype(int)
            n_components, labels = sp.csgraph.connected_components(adj_matrix, directed=False)
            
            # 对每个连通组选择最佳谱图
            for group_id in range(n_components):
                group_indices = np.where(labels == group_id)[0]
                
                if len(group_indices) == 1:
                    # 单个谱图，直接保留
                    non_duplicate_spectra.append(matching_spectra[group_indices[0]])
                else:
                    # 多个相同谱图，选择质量最佳的
                    best_idx = _select_best_spectrum([matching_spectra[i] for i in group_indices])
                    non_duplicate_spectra.append(matching_spectra[best_idx])
                    removed_count += len(group_indices) - 1
        except Exception as e:
            # 相似度计算失败时，保留所有谱图
            logging.warning(f"  InChIKey {inchikey} 相似度计算失败: {e}，保留所有谱图")
            for idx in spectrum_indices:
                non_duplicate_spectra.append(spectra[idx])
    
    # 步骤3：加入无 InChIKey 的谱图
    for idx in no_inchikey_indices:
        non_duplicate_spectra.append(spectra[idx])
    
    stats = {
        "initial_count": len(spectra),
        "unique_inchikeys": len(unique_inchikeys),
        "no_inchikey_count": len(no_inchikey_indices),
        "removed_duplicates": removed_count,
        "final_count": len(non_duplicate_spectra),
    }
    
    logging.info(f"  去重完成: {stats['initial_count']} → {stats['final_count']} (移除 {removed_count})")
    
    return non_duplicate_spectra, stats


def _select_best_spectrum(spectra: List[Spectrum]) -> int:
    """
    从多个相同谱图中选择质量最佳的
    
    质量评分标准：
        - 峰数量适中（10-200）: +10 分
        - 有 InChIKey: +5 分
        - 有 SMILES: +3 分
        - 有化合物名称: +2 分
        - 有仪器类型: +2 分
        - 有碰撞能量: +2 分
    """
    quality_scores = []
    
    for s in spectra:
        score = 0
        
        # 峰数量适中
        peak_count = len(s.mz)
        if 10 <= peak_count <= 200:
            score += 10
        elif 5 <= peak_count < 300:
            score += 5
        
        # 元数据完整性
        score += 5 if s.get("inchikey") else 0
        score += 3 if s.get("smiles") else 0
        score += 2 if s.get("compound_name") else 0
        score += 2 if s.get("instrument_type") else 0
        score += 2 if s.get("collision_energy") else 0
        
        quality_scores.append(score)
    
    return int(np.argmax(quality_scores))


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
        logging.error("请先运行 step2_clean_spectra.py")
        return
    
    # 2. 读取 MGF 文件
    logging.info("[Step 3a] 读取清洗后的谱图文件...")
    with open(INPUT_MGF_FILE, "r", encoding=FILE_ENCODING, errors="replace") as f:
        spectra = list(load_from_mgf(f))
    total_raw = len(spectra)
    logging.info(f"  读取完成: {total_raw} 张谱图")
    
    if total_raw == 0:
        logging.error("未读取到有效谱图!")
        return
    
    # 收集统计数据
    stats = {"initial_count": total_raw}
    
    # 3. 去重
    logging.info("[Step 3b] 去除重复谱图...")
    spectra, dedup_stats = remove_duplicate_spectra(spectra, similarity_threshold=SIMILARITY_THRESHOLD)
    stats.update(dedup_stats)
    
    # 4. 移除 Profile 谱图
    logging.info("[Step 3c] 移除 Profile 类型谱图...")
    non_profile_spectra = []
    profile_removed = 0
    for spec in tqdm(spectra, desc="移除 Profile 谱图"):
        result = remove_profiled_spectra(spec, mz_window=MZ_WINDOW)
        if result is not None:
            non_profile_spectra.append(result)
        else:
            profile_removed += 1
    spectra = non_profile_spectra
    stats["profile_removed"] = profile_removed
    stats["after_profile"] = len(spectra)
    logging.info(f"  移除 Profile 谱图: {profile_removed} 张")
    
    # 5. 过滤峰数量
    logging.info("[Step 3d] 过滤峰数量超过 %d 的谱图...", MAX_PEAK_COUNT)
    filtered_spectra = []
    peak_filtered = 0
    for spec in tqdm(spectra, desc="过滤峰数量"):
        result = filter_by_peak_count(spec, max_peak_count=MAX_PEAK_COUNT)
        if result is not None:
            filtered_spectra.append(result)
        else:
            peak_filtered += 1
    spectra = filtered_spectra
    stats["peak_filtered"] = peak_filtered
    stats["final_count"] = len(spectra)
    logging.info(f"  过滤峰数量: {peak_filtered} 张")
    
    # 6. 保存结果
    logging.info("[Step 3e] 保存去重过滤后的谱图...")
    if spectra:
        with open(OUTPUT_MGF_FILE, "w", encoding=FILE_ENCODING, errors="replace") as f:
            save_as_mgf(spectra, f)
        logging.info(f"  保存完成: {OUTPUT_MGF_FILE}")
    else:
        logging.error("没有谱图可保存!")
        return
    
    # 7. 生成可视化
    logging.info("[Step 3f] 生成可视化图表...")
    setup_style()
    
    # 漏斗图
    stages = [
        "Raw Spectra",
        f"After Dedup (removed {stats.get('removed_duplicates', 0)})",
        f"After Profile Filter (removed {stats.get('profile_removed', 0)})",
        f"Final (filtered {stats.get('peak_filtered', 0)})",
    ]
    counts = [
        stats["initial_count"],
        stats.get("after_profile", stats["initial_count"]) + stats.get("profile_removed", 0),
        stats.get("after_profile", stats["final_count"] + stats.get("peak_filtered", 0)),
        stats["final_count"],
    ]
    
    plot_funnel(
        stages=stages,
        counts=counts,
        title="Deduplication and Filtering Funnel",
        save_dir=NEW_PLOTS_DIR,
        filename="03_duplicate_removal.png",
    )
    logging.info(f"  [PLOT] Dedup funnel -> {NEW_PLOTS_DIR}/03_duplicate_removal.png")
    
    # 峰数量分布图
    peak_counts = np.array([len(s.mz) for s in spectra])
    plot_histogram(
        peak_counts,
        title="Peak Count Distribution",
        xlabel="Peak Count",
        ylabel="Spectrum Count",
        bins=50,
        vline=MAX_PEAK_COUNT,
        vline_label=f"Threshold ({MAX_PEAK_COUNT})",
        save_dir=NEW_PLOTS_DIR,
        filename="03_peak_count_analysis.png",
    )
    logging.info(f"  [PLOT] Peak count distribution -> {NEW_PLOTS_DIR}/03_peak_count_analysis.png")
    
    # 前体 m/z 分布图
    precursor_mzs = np.array([s.get("precursor_mz", 0) for s in spectra if s.get("precursor_mz")])
    if len(precursor_mzs) > 0:
        plot_histogram(
            precursor_mzs,
            title="Precursor m/z Distribution",
            xlabel="Precursor m/z",
            ylabel="Spectrum Count",
            bins=50,
            save_dir=NEW_PLOTS_DIR,
            filename="03_mass_distribution.png",
        )
        logging.info(f"  [PLOT] Precursor m/z distribution -> {NEW_PLOTS_DIR}/03_mass_distribution.png")
    
    # 8. 完成
    logging.info("=" * 60)
    logging.info(f"  Step 3 完成! 共 {len(spectra)} 张谱图")
    logging.info(f"  输出: {OUTPUT_MGF_FILE}")
    logging.info("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logging.critical(f"Step 3 执行失败: {e}", exc_info=True)
        raise
