# 农药质谱数据集 - 快速开始指南

## 数据集构建流程

```
Step 0: 初筛农药相关化合物
Step 1: 加载与合并数据
Step 2: 谱图清洗
Step 3: 去重与质量过滤
Step 4: 标准化处理
Step 5: 数据集导出
Step 6: 深度分析与质量评估
Step 7: 基线模型验证
```

## 一键运行

```bash
# 运行所有步骤（自动处理）
python run_all_steps.py

# 或分步运行
python step0_screen_pesticides.py      # 初筛
python step1_load_and_merge.py        # 加载合并
python step2_clean_spectra.py         # 清洗
python step3_dedup_and_filter.py       # 去重过滤
python step4_standardize.py            # 标准化
python step5_export_and_report.py      # 导出报告
python step6_dataset_analysis.py       # 深度分析
python step7_baseline_models.py       # 基线验证
```

## 输出文件结构

```
dataset_construction/
├── final_dataset_analysis.mgf          # 最终高质量数据
├── final_dataset_metadata.csv           # 完整元数据
├── step0_output/                       # 初筛结果
├── step1_output/                       # 加载合并结果
├── step2_output/                       # 清洗结果
├── step3_output/                       # 去重结果
├── step4_output/                       # 标准化结果
├── step5_output/                       # 导出结果
├── step6_output/                       # 深度分析
│   ├── final_dataset_metadata.csv      # 增强元数据
│   ├── features/                       # 特征矩阵
│   ├── plots/                         # 分析图表
│   └── dataset_quality_report.md       # 质量报告
└── step7_output/                       # 基线验证
    ├── models/                        # 预训练模型
    ├── results/                       # 性能结果
    ├── plots/                         # 评估图表
    ├── usage_examples/                # 使用示例
    └── dataset_specification.md       # 数据集规格
```

## 快速使用

### 1. 加载数据
```python
import pandas as pd

# 加载最终数据集
metadata = pd.read_csv('step6_output/final_dataset_metadata.csv')

# 过滤高质量数据
high_quality_data = metadata[metadata['quality_score'] >= 70]
```

### 2. 使用预训练模型
```python
import pickle

# 分类模型
with open('step7_output/models/classifier_RandomForest.pkl', 'rb') as f:
    model = pickle.load(f)
    
# 回归模型
with open('step7_output/models/regressor_RandomForest.pkl', 'rb') as f:
    model = pickle.load(f)
```

### 3. 计算分子指纹
```python
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

# 生成ECFP指纹
def get_ecfp(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
```

## 数据集规格

- **总数据量**：约XX,XXX张谱图
- **农药类别**：杀虫剂、杀菌剂、除草剂等
- **质量评分**：0-100分制，≥70分
- **特征维度**：谱图特征 + ECFFP(2048) + MACCS(166)
- **文件格式**：MGF + CSV

## 基线模型性能

| 任务 | 最佳模型 | 准确率/R² | RMSE |
|------|----------|-----------|------|
| 分类 | RandomForest | 0.XXX | - |
| 回归 | RandomForest | - | XX.XX |

## 使用建议

1. **机器学习任务**：使用step7_output中的预训练模型
2. **特征提取**：使用step6_output/features中的特征矩阵
3. **质量分析**：参考step6_output/dataset_quality_report.md
4. **数据格式**：参考step7_output/dataset_specification.md

## 问题排查

1. **内存不足**：分批处理数据
2. **模型加载失败**：检查Python环境和依赖版本
3. **特征维度错误**：确保使用相同的特征列表

## 支持与联系

- 详细文档：README_step*.md
- 使用示例：step7_output/usage_examples/
- 数据集规格：step7_output/dataset_specification.md

---

*数据集版本：v1.0*  
*构建完成时间：2024-12-02*