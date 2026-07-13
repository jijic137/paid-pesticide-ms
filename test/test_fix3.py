#!/usr/bin/env python3
"""测试空数组问题修复的脚本"""

import numpy as np

def test_extract_spectrum_features():
    """模拟 extract_spectrum_features 函数中的问题"""

    # 模拟数据：所有mz都低于某个值
    mz = np.array([50.0, 100.0, 150.0, 200.0])
    intensities = np.array([5.0, 10.0, 15.0, 20.0])

    print("原始数据:")
    print(f"mz: {mz}")
    print(f"intensities: {intensities}")
    print()

    # 测试场景：precursor_mz 非常低，导致 precursor_mz - 50 远小于最小mz值
    precursor_mz = 10.0
    threshold = precursor_mz - 50  # = -40

    print(f"测试场景: precursor_mz = {precursor_mz}")
    print(f"threshold = precursor_mz - 50 = {threshold}")
    print(f"所有mz值都大于threshold，所以precursor_window全为True")

    precursor_window = mz >= threshold
    peaks_in_window = intensities[precursor_window]
    n_peaks = np.sum(precursor_window)
    max_intensity = np.max(peaks_in_window) if len(peaks_in_window) > 0 else 0.0

    print(f"precursor_window: {precursor_window}")
    print(f"peaks_in_window: {peaks_in_window}")
    print(f"n_peaks_in_precursor_window: {n_peaks}")
    print(f"max_intensity_in_window: {max_intensity}")
    print()

    # 测试场景2：创建真正的空数组场景
    # 让 threshold 大于所有 mz 值
    threshold = 300.0
    print(f"测试场景2: threshold = {threshold} (大于所有mz值)")

    precursor_window = mz >= threshold
    peaks_in_window = intensities[precursor_window]
    n_peaks = np.sum(precursor_window)
    max_intensity = np.max(peaks_in_window) if len(peaks_in_window) > 0 else 0.0

    print(f"precursor_window: {precursor_window}")
    print(f"peaks_in_window: {peaks_in_window}")
    print(f"length of peaks_in_window: {len(peaks_in_window)}")
    print(f"n_peaks_in_precursor_window: {n_peaks}")
    print(f"max_intensity_in_window (with check): {max_intensity}")

if __name__ == "__main__":
    test_extract_spectrum_features()