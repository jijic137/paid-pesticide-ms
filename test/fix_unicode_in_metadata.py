#!/usr/bin/env python3
"""修复元数据文件中的Unicode字符问题"""

import os
import pandas as pd
import re

def clean_unicode_characters(text):
    """清理文本中的Unicode特殊字符，替换为普通字符"""
    if not isinstance(text, str):
        return text

    # 替换上标数字
    text = text.replace('⁰', '0')
    text = text.replace('¹', '1')
    text = text.replace('²', '2')
    text = text.replace('³', '3')
    text = text.replace('⁴', '4')
    text = text.replace('⁵', '5')
    text = text.replace('⁶', '6')
    text = text.replace('⁷', '7')
    text = text.replace('⁸', '8')
    text = text.replace('⁹', '9')

    # 替换其他特殊字符（如果需要）
    # 这里可以添加更多替换规则

    return text

def process_metadata_file():
    """处理元数据文件"""
    input_file = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/step6_output/final_dataset_metadata.csv"
    output_file = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/step6_output/final_dataset_metadata_cleaned.csv"

    print("正在读取元数据文件...")
    # 使用utf-8-sig编码读取以处理BOM
    df = pd.read_csv(input_file, encoding='utf-8-sig')

    print(f"文件包含 {len(df)} 行数据")

    # 找出包含特殊字符的列
    unicode_cols = []
    for col in df.columns:
        if df[col].dtype == 'object':  # 只检查字符串列
            # 检查是否有Unicode字符
            sample = str(df[col].iloc[0]) if len(df) > 0 else ""
            if any(ord(c) > 127 for c in sample):
                unicode_cols.append(col)

    print(f"包含Unicode字符的列: {unicode_cols}")

    # 清理所有字符串列
    print("正在清理Unicode字符...")
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].apply(clean_unicode_characters)

    # 保存清理后的文件
    print(f"正在保存清理后的文件到: {output_file}")
    df.to_csv(output_file, index=False, encoding='utf-8-sig')

    print("清理完成！")

    # 验证清理结果
    print("\n验证清理结果:")
    for col in unicode_cols:
        sample = str(df[col].iloc[0]) if len(df) > 0 else ""
        if any(ord(c) > 127 for c in sample):
            print(f"警告: 列 {col} 仍包含Unicode字符")
        else:
            print(f"列 {col} 已清理")

if __name__ == "__main__":
    process_metadata_file()