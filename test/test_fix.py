#!/usr/bin/env python3
"""测试空数组问题修复的脚本"""

import numpy as np

def test_extract_spectrum_features():
    """模拟 extract_spectrum_features 函数中的问题"""

    # 模拟数据
    mz = np.array([100, 200, 300, 400])
    intensities = np.array([10, 20, 30, 40])

    # 测试正常场景
    precursor_mz = 100

    print(f"\n测试 precursor_mz = {precursor_mz}")
    if precursor_mz:
        precursor_window = mz >= (precursor_mz - 50)
        peaks_in_window = intensities[precursor_window]
        n_peaks = np.sum(precursor_window)
        max_intensity = np.max(peaks_in_window) if len(peaks_in_window) > 0 else 0.0

        print(f"precursor_window: {precursor_window}")
        print(f"peaks_in_window: {peaks_in_window}")
        print(f"n_peaks_in_precursor_window: {n_peaks}")
        print(f"max_intensity_in_window: {max_intensity}")

    # 测试空数组场景
    precursor_mz = 30

    print(f"\n测试 precursor_mz = {precursor_mz} (会产生空数组)")
    if precursor_mz:
        precursor_window = mz >= (precursor_mz - 50)
        peaks_in_window = intensities[precursor_window]
        n_peaks = np.sum(precursor_window)
        max_intensity = np.max(peaks_in_window) if len(peaks_in_window) > 0 else 0.0

        print(f"precursor_window: {precursor_window}")
        print(f"peaks_in_window: {peaks_in_window}")
        print(f"n_peaks_in_precursor_window: {n_peaks}")
        print(f"max_intensity_in_window: {max_intensity}")

    # 测试原始错误场景
    precursor_mz = 0

    print(f"\n测试 precursor_mz = {precursor_mz} (precursor_mz - 50 = 0)")
    if precursor_mz:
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