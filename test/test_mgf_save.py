#!/usr/bin/env python3
"""测试MGF文件保存问题"""

import os
import sys
import logging
from matchms import Spectrum
from matchms.exporting import save_as_mgf

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_simple_spectrum():
    """创建一个简单的测试谱图"""
    from matchms import Spectrum
    import numpy as np

    mz = np.array([100.0, 200.0, 300.0])
    intensities = np.array([10.0, 50.0, 100.0])

    spectrum = Spectrum(mz=mz, intensities=intensities,
                       metadata={'precursor_mz': 150.0,
                               'spectrum_id': 'test_spectrum'})

    return spectrum

def test_mgf_save_with_encoding():
    """测试MGF文件保存，处理编码问题"""

    # 尝试使用不同的编码方式
    test_path = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/step6_output/test_mgf.mgf"

    try:
        # 创建测试谱图
        spectrum = create_simple_spectrum()

        # 尝试保存
        save_as_mgf([spectrum], test_path)
        logger.info(f"MGF文件保存成功: {test_path}")

        # 读取验证
        with open(test_path, 'r', encoding='utf-8') as f:
            content = f.read()
            logger.info(f"文件内容长度: {len(content)} 字符")
            logger.info("文件预览:")
            print(content[:200])

        # 删除测试文件
        os.remove(test_path)

    except UnicodeEncodeError as e:
        logger.error(f"编码错误: {e}")
        logger.info("尝试使用不同的文件名...")

        # 尝试使用英文名称
        test_path_2 = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/step6_output/test_spectrum.mgf"

        try:
            save_as_mgf([spectrum], test_path_2)
            logger.info(f"使用英文名称保存成功: {test_path_2}")
            os.remove(test_path_2)
        except Exception as e2:
            logger.error(f"仍然失败: {e2}")

    except Exception as e:
        logger.error(f"其他错误: {e}")

if __name__ == "__main__":
    test_mgf_save_with_encoding()