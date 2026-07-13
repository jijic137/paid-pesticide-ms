# 图片输出路径重构说明

## 概述

本次重构将原本分散在各步骤输出目录中的图片文件统一迁移到 `plots/` 目录下，按步骤分类，并使用中文描述的英文名称。

## 新的目录结构

```
plots/
├── step0_data_filtering/          # Step 0: 农药筛选
├── step1_data_loading/             # Step 1: 数据加载
│   ├── 01_source_distribution.png          # 数据源分布
│   └── 01_metadata_completeness.png         # 元数据完整性
├── step2_data_cleaning/            # Step 2: 数据清理
│   ├── 02_data_flow_diagram.png            # 数据处理流程
│   └── 02_metadata_coverage.png             # 元数据覆盖率
├── step3_deduplication/            # Step 3: 去重
│   ├── 03_duplicate_removal.png             # 重复数据移除
│   ├── 03_peak_count_analysis.png          # 峰数量分析
│   └── 03_mass_distribution.png             # 质量分布
├── step4_standardization/          # Step 4: 标准化
│   ├── 04_standardization_effects.png       # 标准化效果
│   ├── 04_instrument_type_analysis.png     # 仪器类型分析
│   └── 04_collision_energy_analysis.png     # 碰撞能量分析
├── step5_data_export/              # Step 5: 数据导出
│   ├── 05_processing_pipeline.png          # 处理管道
│   └── 05_quality_overview.png             # 质量概览
├── step6_dataset_analysis/        # Step 6: 数据集分析
└── step7_baseline_validation/      # Step 7: 基线验证
```

## 文件命名规则

新的文件命名遵循以下规则：
- 格式：`{step}_{english_descriptive_name}.png`
- 命名：使用中文含义的英文描述，便于国际交流
- 统一：所有步骤使用一致的命名风格

## 映射关系

| 步骤 | 旧文件名 | 新文件名 | 中文描述 |
|------|---------|---------|---------|
| 1 | 01_source_counts.png | 01_source_distribution.png | 数据源分布 |
| 1 | 01_metadata_heatmap.png | 01_metadata_completeness.png | 元数据完整性 |
| 2 | 02_cleaning_funnel.png | 02_data_flow_diagram.png | 数据处理流程 |
| 2 | 02_metadata_heatmap.png | 02_metadata_coverage.png | 元数据覆盖率 |
| 3 | 03_dedup_funnel.png | 03_duplicate_removal.png | 重复数据移除 |
| 3 | 03_peak_count_distribution.png | 03_peak_count_analysis.png | 峰数量分析 |
| 3 | 03_precursor_mz_distribution.png | 03_mass_distribution.png | 质量分布 |
| 4 | 04_standardization_comparison.png | 04_standardization_effects.png | 标准化效果 |
| 4 | 04_instrument_distribution.png | 04_instrument_type_analysis.png | 仪器类型分析 |
| 4 | 04_collision_energy_distribution.png | 04_collision_energy_analysis.png | 碰撞能量分析 |
| 5 | 05_quality_dashboard.png | 05_quality_overview.png | 质量概览 |
| 5 | 05_processing_funnel.png | 05_processing_pipeline.png | 处理管道 |

## 已完成的更新

1. ✅ 创建了新的目录结构
2. ✅ 更新了所有步骤的代码，使用新的输出路径
3. ✅ 迁移了现有的图片文件
4. ✅ 保留了所有原有的功能和样式

## 后续步骤

- Step 6 和 Step 7 的图片将在运行时自动保存到新的目录结构中
- 新生成的图片将使用新的命名规则
- 原有的图片保留在各步骤的输出目录中作为备份

## 使用说明

- 在生成新图片时，各步骤的代码会自动使用新的输出路径
- 所有图片现在都集中在 `plots/` 目录下，便于查看和管理
- 文件名使用英文，便于与国际期刊和论文接轨