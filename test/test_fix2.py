#!/usr/bin/env python3
"""测试空数组问题修复的脚本"""

import numpy as np

def test_extract_spectrum_features():
    """模拟 extract_spectrum_features 函数中的问题"""

    # 模拟更接近真实场景的数据
    mz = np.array([50.0, 100.0, 150.0, 200.0])
    intensities = np.array([5.0, 10.0, 15.0, 20.0])

    print("原始数据:")
    print(f"mz: {mz}")
    print(f"intensities: {intensities}")
    print()

    # 测试场景1：precursor_mz = 10 (precursor_mz - 50 = -40)
    precursor_mz = 10.0
    print(f"测试场景1: precursor_mz = {precursor_mz}")
    print(f"precursor_mz - 50 = {precursor_mz - 50}")

    precursor_window = mz >= (precursor_mz - 50)
    peaks_in_window = intensities[precursor_window]
    n_peaks = np.sum(precursor_window)
    max_intensity = np.max(peaks_in_window) if len(peaks_in_window) > 0 else 0.0

    print(f"precursor_window: {precursor_window}")
    print(f"peaks_in_window: {peaks_in_window}")
    print(f"n_peaks_in_precursor_window: {n_peaks}")
    print(f"max_intensity_in_window: {max_intensity}")
    print()

    # 测试场景2：precursor_mz = 60 (precursor_mz - 50 = 10)
    precursor_mz = 60.0
    print(f"测试场景2: precursor_mz = {precursor_mz}")
    print(f"precursor_mz - 50 = {precursor_mz - 50}")

    precursor_window = mz >= (precursor_mz - 50)
    peaks_in_window = intensities[precursor_window]
    n_peaks = np.sum(precursor_window)
    max_intensity = np.max(peaks_in_window) if len(peaks_in_window) > 0 else 0.0

    print(f"precursor_window: {precursor_window}")
    print(f"peaks_in_window: {peaks_in_window}")
    print(f"n_peaks_in_precursor_window: {n_peaks}")
    print(f"max_intensity_in_window: {max_intensity}")
    print()

    # 测试场景3：precursor_mz = 200 (precursor_mz - 50 = 150)
    precursor_mz = 200.0
    print(f"测试场景3: precursor_mz = {precursor_mz}")
    print(f"precursor_mz - 50 = {precursor_mz - 50}")

    precursor_window = mz >= (precursor_mz - 50)
    peaks_in_window = intensities[precursor_window]
    n_peaks = np.sum(precursor_window)
    max_intensity = np.max(peaks_in_window) if len(peaks_in_window) > 0 else 0.0

    print(f"precursor_window: {precursor_window}")
    print(f"peaks_in_window: {peaks_in_window}")
    print(f"n_peaks_in_precursor_window: {n_peaks}")
    print(f"max_intensity_in_window: {max_intensity}")

if __name__ == "__main__":
    test_extract_spectrum_features()