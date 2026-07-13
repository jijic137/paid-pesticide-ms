# Step 7: 基线模型验证与数据集可用性评估

## 概述

Step 7 通过训练三个基线模型来验证农药质谱数据集的可用性，并生成详细的数据集规格说明，确保数据集达到"aiready"标准。

## 主要功能

### 1. 🧪 农药类别分类模型
- **任务**：将农药分为杀虫剂、杀菌剂、除草剂等类别
- **输入特征**：谱图特征 + ECFP指纹
- **模型**：RandomForest、XGBoost、LightGBM、SVM、LogisticRegression
- **输出**：分类准确率、F1分数、混淆矩阵

### 2. 📊 分子量预测模型
- **任务**：基于谱图预测分子量（回归任务）
- **输入特征**：谱图特征
- **模型**：RandomForest、XGBoost、LightGBM、LinearRegression
- **输出**：RMSE、MAE、R²分数

### 3. 🔍 相似性搜索模型
- **任务**：基于质谱相似度查找相似化合物
- **输入**：谱图数据
- **方法**：余弦相似度、谱图匹配
- **输出**：相似度矩阵、最相似化合物

### 4. 📋 数据集规格说明
- 详细的数据格式说明
- 元数据字段解释
- 使用示例代码
- 模型性能基准

## 安装依赖

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost lightgbm matchms
```

## 使用方法

```bash
# 运行Step 7基线模型验证
python step7_baseline_models.py
```

## 输出文件

### 1. 模型文件 (models/)
- `classifier_RandomForest.pkl` - 随机森林分类器
- `classifier_XGBoost.pkl` - XGBoost分类器
- `classifier_LightGBM.pkl` - LightGBM分类器
- `classifier_SVM.pkl` - SVM分类器
- `classifier_LogisticRegression.pkl` - 逻辑回归分类器
- `regressor_*.pkl` - 各种回归模型

### 2. 性能结果 (results/)
- `baseline_results.csv` - 所有模型的性能指标汇总

### 3. 可视化图表 (plots/)
- `07_classification_results.png` - 分类模型性能对比
- `07_regression_results.png` - 回归模型性能对比
- `07_similarity_results.png` - 相似性搜索可视化

### 4. 数据集规格说明
- `dataset_specification.md` - 详细的数据集文档

### 5. 使用示例 (usage_examples/)
- `classification_example.py` - 分类模型使用示例
- `regression_example.py` - 回归模型使用示例
- `similarity_search_example.py` - 相似性搜索示例

## 模型性能评估

### 分类模型性能指标
| 模型 | 准确率 | 精确率 | 召回率 | F1分数 | 交叉验证 |
|------|--------|--------|--------|--------|----------|
| RandomForest | 0.XXX | 0.XXX | 0.XXX | 0.XXX | 0.XXX±0.XXX |
| XGBoost | 0.XXX | 0.XXX | 0.XXX | 0.XXX | 0.XXX±0.XXX |
| LightGBM | 0.XXX | 0.XXX | 0.XXX | 0.XXX | 0.XXX±0.XXX |

### 回归模型性能指标
| 模型 | RMSE | MAE | R² | 交叉验证R² |
|------|------|-----|----|------------|
| RandomForest | XXX.XX | XX.XX | 0.XXX | 0.XXX±0.XXX |
| XGBoost | XXX.XX | XX.XX | 0.XXX | 0.XXX±0.XXX |
| LightGBM | XXX.XX | XX.XX | 0.XXX | 0.XXX±0.XXX |

## 数据集规格

### 基本信息
- **总谱图数**：约XX,XXX张
- **质量评分**：平均XX.XX分（≥70分）
- **农药类别**：X类
- **峰数量范围**：5-300

### 数据格式详解

#### MGF文件格式
```plaintext
BEGIN IONS
NAME=化合物名称
SMILES=Cc1ccccc1Cl
INCHIKEY=GHSQYOAGWAQPOH-UHFFFAOYSA-N
FORMULA=C6H5Cl
PRECURSOR_MZ=112.00
IONMODE=positive
PEAKS=[50.0 100.0, 77.0 200.0, 112.0 1000.0]
END IONS
```

#### 元数据CSV字段
- `identifier`：唯一标识符
- `smiles`：SMILES字符串
- `inchikey`：InChIKey
- `precursor_mz`：前体m/z
- `quality_score`：质量评分（0-100）
- `primary_pesticide_class`：主要农药类别
- 等等...

## 使用示例

### 1. 加载预训练分类模型
```python
import pickle

# 加载模型
with open('models/classifier_RandomForest.pkl', 'rb') as f:
    model_data = pickle.load(f)
    classifier = model_data['model']
    scaler = model_data['scaler']
    label_encoder = model_data['label_encoder']

# 准备新数据
new_features = scaler.transform(new_data)
prediction = classifier.predict(new_features)
class_name = label_encoder.inverse_transform(prediction)[0]
```

### 2. 使用回归模型
```python
# 加载模型
with open('models/regressor_RandomForest.pkl', 'rb') as f:
    model_data = pickle.load(f)
    regressor = model_data['model']
    scaler = model_data['scaler']

# 预测分子量
scaled_features = scaler.transform(features)
predicted_mw = regressor.predict(scaled_features)
```

### 3. 相似性搜索
```python
from matchms import Spectrum
from matchms.similarity import CosineGreedy

# 计算相似度
similarity = query_spectrum.similarity_to(target_spectrum, "cosine_greedy")
```

## 为论文提供的贡献

### 1. 数据可用性证明
- 通过基线模型验证数据集质量
- 提供可量化的性能指标
- 证明数据集适合机器学习任务

### 2. 基准性能
- 为后续研究提供性能基准
- 便于对比不同方法的效果
- 展示数据集的潜力

### 3. 详细文档
- 完整的数据集规格说明
- 清晰的使用指南
- 标准化的接口设计

### 4. 实际应用示例
- 提供可直接运行的代码
- 涵盖多个应用场景
- 降低使用门槛

## 数据集优势

1. **高质量**：严格的质量控制标准
2. **完整性**：丰富的元数据信息
3. **标准化**：统一的特征工程流程
4. **即用性**：预训练模型可直接使用
5. **可扩展**：模块化设计便于扩展

## 注意事项

1. **模型性能**：基线模型性能会随数据变化，建议定期更新
2. **特征工程**：使用前可能需要根据具体任务调整特征
3. **数据质量**：建议继续监控数据质量，定期更新
4. **版本管理**：建议使用Git管理不同版本的数据集

## 后续研究方向

1. **深度学习模型**
   - 使用深度学习框架（PyTorch、TensorFlow）
   - 构建端到端的预测模型

2. **多任务学习**
   - 同时进行多个任务
   - 共享特征表示

3. **迁移学习**
   - 使用预训练模型
   - 针对特定任务微调

4. **在线更新**
   - 实时更新模型
   - 增量学习新数据

## 故障排除

### 常见问题
1. **内存不足**：减少相似性搜索的样本数量
2. **模型加载失败**：检查pickle文件完整性
3. **特征维度不匹配**：确保使用相同的特征列表

### 调试建议
1. 使用小批量数据测试
2. 检查数据预处理步骤
3. 验证输入特征格式

---

**版本**：1.0  
**更新时间**：2024-12-02  
**作者**：数据处理团队