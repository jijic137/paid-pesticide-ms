# Step 6: 数据集深度分析与质量评估

## 概述

Step 6 对最终构建的农药质谱数据集进行深度分析和质量评估，为论文提供丰富的分析内容，确保数据集达到"aiready"标准。

## 主要功能

### 1. 🧬 农药分类识别
- 自动识别农药类别（杀虫剂、杀菌剂、除草剂等）
- 支持基于名称和SMILES的分类
- 统计各类别分布

### 2. 📊 特征工程
- **分子指纹**：ECFP (2048维) 和 MACCS (166维)
- **分子描述符**：20+ 个RDKit描述符
- **谱图特征**：峰统计、信号质量、强度分布等
- **质量评分**：100分制质量评估体系

### 3. 📈 数据分析
- 数据分布分析（m/z、分子量、离子模式等）
- 相关性分析
- PCA降维可视化
- 聚类分析（K-means）
- 特征重要性分析

### 4. 🎯 质量评估
- 多维度质量评分（0-100分）
- 数据集平衡性分析
- 多样性评估
- 异常检测

## 安装依赖

```bash
pip install numpy pandas matplotlib seaborn rdkit scikit-learn networkx
```

## 使用方法

```bash
# 运行Step 6分析
python step6_dataset_analysis.py
```

## 输出文件

### 1. 数据文件
- `final_dataset_analysis.mgf` - 增强版谱图数据（包含农药类别、质量评分等）
- `final_dataset_metadata.csv` - 完整的元数据表格

### 2. 特征矩阵
- `features/ecfp_*.npy` - ECFP4指纹（2048维）
- `features/maccs_*.npy` - MACCS指纹（166维）
- `features/similarity_indices.npy` - 相似度矩阵索引
- `features/feature_importance.csv` - 特征重要性排序

### 3. 可视化图表
- `plots/06_*.png` - 分析图表（共16张）
  - 数据分布图
  - 相关性热图
  - PCA分析
  - 聚类分析
  - 质量评分分布
  - 多样性分析等

### 4. 质量报告
- `dataset_quality_report.md` - 详细的Markdown格式报告

## 质量评分体系

评分基于四个维度（总分100分）：

### 1. 元数据完整性 (40分)
- SMILES：15分
- InChIKey：15分
- 分子式：5分
- 前体m/z：5分

### 2. 谱图质量 (35分)
- 峰数量分布：10分
- 强度分布：10分
- 信号质量：10分
- m/z范围：5分

### 3. 仪器信息 (10分)
- 仪器类型：5分
- 碰撞能量：5分

### 4. 数据多样性 (15分)
- 农药类别：5分
- 分子性质：5分
- 谱图特征：5分

## 质量等级划分

- **优秀（≥85分）**：可直接用于模型训练
- **良好（70-84分）**：建议优先使用
- **合格（60-69分）**：可用于数据扩充
- **不合格（<60分）**：建议审查或剔除

## 论文贡献

### 1. 数据质量验证
- 证明数据集的高质量特性
- 提供详细的量化指标

### 2. 特征工程方法
- 标准化的特征提取流程
- 适用于农药质谱的特征体系

### 3. 数据集构建理论
- 质量评分体系设计
- 数据平衡性策略

### 4. 可视化分析
- 直观展示数据分布
- 突出数据集优势

## 后续应用

基于Step 6的输出，可以：

### 1. 机器学习模型训练
```python
import numpy as np

# 加载ECFP特征
ecfp_features = []
for i in range(num_samples):
    ecfp = np.load(f'features/ecfp_{i}.npy')
    ecfp_features.append(ecfp)
ecfp_features = np.array(ecfp_features)

# 加载元数据
metadata = pd.read_csv('final_dataset_metadata.csv')
labels = metadata['primary_pesticide_class']
```

### 2. 数据质量过滤
```python
# 选择高质量数据
high_quality_data = metadata[metadata['quality_score'] >= 70]
```

### 3. 数据平衡处理
```python
# 按农药类别分层采样
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    features, labels, test_size=0.2, stratify=labels, random_state=42
)
```

## 注意事项

1. 内存需求：大规模数据可能需要调整n_samples参数
2. 计算时间：特征计算和相似度分析较耗时
3. RDKit版本：确保使用最新稳定版本

## 扩展建议

1. **添加更多特征**：
   - 保留时间特征（如果有）
   - 添加MS3数据支持
   - 集成第三方指纹

2. **增强分析方法**：
   - 添加UMAP降维
   - 实现自动聚类
   - 集成外部数据库

3. **优化性能**：
   - 使用多进程计算
   - 添加进度显示
   - 支持增量分析

## 故障排除

1. **RDKit安装问题**：
   ```bash
   conda install -c conda-forge rdkit
   ```

2. **内存不足**：
   - 减少采样数量
   - 分批处理数据

3. **文件路径问题**：
   - 确保输入文件路径正确
   - 检查输出目录权限

---

**版本**：1.0  
**更新时间**：2024-12-02  
**作者**：数据处理团队