#!/usr/bin/env python3
"""直接逐行处理CSV文件以修复Unicode字符"""

import csv

def clean_unicode_characters(text):
    """清理文本中的Unicode特殊字符，替换为普通字符"""
    if not text:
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

    # 替换其他特殊字符
    text = text.replace('′', "'")  # 单引号
    text = text.replace('″', '"')  # 双引号

    return text

def process_csv_file():
    """逐行处理CSV文件"""
    input_file = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/step6_output/final_dataset_metadata.csv"
    output_file = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/step6_output/final_dataset_metadata_cleaned.csv"

    print("正在处理CSV文件...")

    # 首先读取并检查BOM
    with open(input_file, 'rb') as f:
        header = f.read(4)
        has_bom = header.startswith(b'\xef\xbb\xbf')

    print(f"BOM检测: {'有' if has_bom else '无'}")

    # 读取CSV
    with open(input_file, 'r', encoding='utf-8-sig') as infile:
        reader = csv.reader(infile)
        header = next(reader)

        # 写入新文件
        with open(output_file, 'w', encoding='utf-8-sig', newline='') as outfile:
            writer = csv.writer(outfile)
            writer.writerow(header)

            # 处理每一行
            row_count = 0
            unicode_count = 0

            for row in reader:
                row_count += 1

                # 清理每个字段
                cleaned_row = []
                has_unicode = False

                for field in row:
                    original_field = field
                    cleaned_field = clean_unicode_characters(field)
                    cleaned_row.append(cleaned_field)

                    # 检查是否清理了字符
                    if original_field != cleaned_field:
                        has_unicode = True
                        unicode_count += 1

                writer.writerow(cleaned_row)

                # 每处理1000行输出一次进度
                if row_count % 1000 == 0:
                    print(f"已处理 {row_count} 行...")

    print(f"\n处理完成！")
    print(f"总行数: {row_count}")
    print(f"包含Unicode字符的字段: {unicode_count}")
    print(f"输出文件: {output_file}")

    # 验证最后几行
    print("\n最后5行示例:")
    with open(output_file, 'r', encoding='utf-8-sig') as f:
        lines = f.readlines()
        for i, line in enumerate(lines[-5:], len(lines)-4):
            print(f"{i}: {line.strip()}")

if __name__ == "__main__":
    process_csv_file()