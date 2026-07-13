import pandas as pd

# 分析元数据文件
df = pd.read_csv('E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/step3.5_output_enhanced/final_dataset_metadata.csv')

print(f'元数据文件行数: {len(df)}')
print(f'primary_pesticide_class字段非空行数: {df["primary_pesticide_class"].notna().sum()}')
print(f'primary_pesticide_class字段值为unknown的行数: {len(df[df["primary_pesticide_class"] == "unknown"])}')
print(f'primary_pesticide_class字段值分布:')
print(df["primary_pesticide_class"].value_counts())
