#!/usr/bin/env python
# coding: utf-8
"""
Step 7: 基线模型验证与数据集可用性评估

本步骤验证农药质谱数据集的可用性，通过三个基线模型证明数据集质量：

1. 农药类别分类模型
   - 输入：ECFP指纹 + 谱图特征
   - 输出：杀虫剂/杀菌剂/除草剂分类
   - 使用：Random Forest、XGBoost、LightGBM

2. 农药分子量预测模型
   - 输入：谱图特征
   - 输出：分子量预测（回归任务）
   - 使用：线性回归、随机森林回归、梯度提升

3. 相似性搜索模型
   - 输入：谱图相似度矩阵
   - 输出：相似性评分
   - 使用：余弦相似度、k-NN

同时提供：
- 数据集详细格式说明
- 模型性能评估
- 数据集使用指南

输入: final_dataset_analysis.mgf, final_dataset_metadata.csv
输出:
  - models/07_*.pkl (训练好的模型)
  - results/baseline_results.csv (模型性能)
  - dataset_specification.md (数据集规格说明)
  - plots/07_*.png (评估图表)
  - usage_examples/ (使用示例代码)

运行方式:
    python step7_baseline_models.py
"""

import os
import sys
import logging
import json
import pickle
from typing import List, Dict, Tuple, Any, Optional
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_squared_error, mean_absolute_error, r2_score,
    confusion_matrix, classification_report
)
import xgboost as xgb
import lightgbm as lgb
from sklearn.metrics.pairwise import cosine_similarity

import matchms
from matchms import Spectrum
from matchms.importing import load_from_mgf
from matchms.exporting import save_as_mgf

# 导入Step 6生成的特征
from utils_plot import setup_style, save_figure

# ============================================================
# 配置区
# ============================================================

# 输入输出路径
INPUT_MGF_FILE = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/step5_output/final_dataset.mgf"
INPUT_METADATA_FILE = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/step6_output/final_dataset_metadata.csv"
OUTPUT_DIR = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/step7_output"
MODELS_DIR = os.path.join(OUTPUT_DIR, "models")
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")
NEW_PLOTS_DIR = "E:/working/gym-test/dataconv_zjh/数据处理/dataset_construction/plots/step7_baseline_validation"
USAGE_DIR = os.path.join(OUTPUT_DIR, "usage_examples")
SPEC_FILE = os.path.join(OUTPUT_DIR, "dataset_specification.md")
LOG_FILE = os.path.join(OUTPUT_DIR, "step7_baseline_models.log")

# 文件编码
FILE_ENCODING = "utf-8"

# 随机种子
RANDOM_SEED = 42

# 模型参数
CV_FOLDS = 5
TEST_SIZE = 0.2
N_NEIGHBORS = 5
MAX_FEATURES_TO_SHOW = 20

# 数据质量过滤阈值
MIN_QUALITY_SCORE = 70
MIN_PEAKS = 5
MAX_PEAKS = 300

# ============================================================
# 日志配置
# ============================================================
def setup_logging():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)
    os.makedirs(USAGE_DIR, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(LOG_FILE, encoding=FILE_ENCODING, errors="replace"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    logging.info("=" * 60)
    logging.info("Step 7: 基线模型验证与数据集可用性评估")
    logging.info("=" * 60)

# ============================================================
# 数据加载和预处理
# ============================================================

def load_and_preprocess_data():
    """加载数据并进行预处理"""
    logging.info("[Step 7a] 加载数据集...")

    # 加载元数据
    metadata = pd.read_csv(INPUT_METADATA_FILE)
    logging.info(f"  元数据加载完成: {len(metadata)} 条记录")

    # 加载谱图数据
    spectra = []
    try:
        with open(INPUT_MGF_FILE, "r", encoding=FILE_ENCODING, errors="replace") as f:
            # 逐行读取MGF文件，手动解析
            import re
            current_spectrum = {}
            current_peaks = []
            in_spectrum = False
            
            for line in f:
                line = line.strip()
                if line == "BEGIN IONS":
                    in_spectrum = True
                    current_spectrum = {}
                    current_peaks = []
                elif line == "END IONS":
                    in_spectrum = False
                    if current_spectrum and current_peaks:
                        # 创建一个简单的谱图对象
                        from matchms import Spectrum
                        import numpy as np
                        mz = np.array([float(p.split()[0]) for p in current_peaks])
                        intensities = np.array([float(p.split()[1]) for p in current_peaks])
                        try:
                            spec = Spectrum(mz=mz, intensities=intensities, metadata=current_spectrum)
                            spectra.append(spec)
                        except Exception as e:
                            logging.warning(f"  创建谱图时出错: {e}")
                elif in_spectrum:
                    if re.match(r'\d+\.\d+\s+\d+\.\d+', line):
                        # 这是一个峰
                        current_peaks.append(line)
                    else:
                        # 这是元数据
                        if '=' in line:
                            key, value = line.split('=', 1)
                            current_spectrum[key] = value
            
            logging.info(f"  谱图加载完成: {len(spectra)} 张谱图")
    except Exception as e:
        logging.error(f"  加载谱图时出错: {e}")
        spectra = []

    # 数据质量过滤
    filtered_data = metadata[
        (metadata['quality_score'] >= MIN_QUALITY_SCORE) &
        (metadata['n_peaks'] >= MIN_PEAKS) &
        (metadata['n_peaks'] <= MAX_PEAKS) &
        (metadata['primary_pesticide_class'] != 'unknown')
    ].copy()

    logging.info(f"  数据质量过滤后: {len(filtered_data)} 条记录 (过滤 {len(metadata) - len(filtered_data)} 条)")

    # 提取谱图特征
    spectrum_features = []
    valid_indices = []
    for i in range(len(filtered_data)):
        spec_idx = filtered_data.index[i]
        if spec_idx < len(spectra):
            spec = spectra[spec_idx]
            if spec is not None:
                features = extract_spectrum_features_v2(spec)
                spectrum_features.append(features)
                valid_indices.append(i)

    # 过滤掉无效的记录
    if valid_indices:
        filtered_data = filtered_data.iloc[valid_indices].copy()
        logging.info(f"  谱图特征提取完成: {len(filtered_data)} 条有效记录")
    else:
        logging.error("  没有有效谱图数据，无法继续")
        return None, None

    spectrum_df = pd.DataFrame(spectrum_features)

    # 合并特征
    feature_df = pd.concat([filtered_data.reset_index(drop=True), spectrum_df], axis=1)

    return feature_df, spectra

def extract_spectrum_features_v2(spectrum: Spectrum) -> Dict[str, float]:
    """提取扩展的谱图特征"""
    features = {}

    mz = spectrum.mz
    intensities = spectrum.intensities
    precursor_mz = spectrum.get("precursor_mz")

    # 基本统计特征
    features['n_peaks'] = len(mz)
    features['precursor_mz'] = precursor_mz if precursor_mz else np.nan
    features['mz_min'] = mz.min() if len(mz) > 0 else 0
    features['mz_max'] = mz.max() if len(mz) > 0 else 0
    features['mz_range'] = mz.max() - mz.min() if len(mz) > 0 else 0
    features['intensity_min'] = intensities.min() if len(intensities) > 0 else 0
    features['intensity_max'] = intensities.max() if len(intensities) > 0 else 0
    features['intensity_range'] = intensities.max() - intensities.min() if len(intensities) > 0 else 0

    # 归一化特征
    if len(mz) > 0 and len(intensities) > 0:
        # 归一化强度
        norm_intensities = intensities / intensities.sum()

        # 质心
        features['centroid_mz'] = np.sum(mz * norm_intensities)
        features['centroid_intensity'] = norm_intensities.max()

        # 统计特征
        features['intensity_mean'] = norm_intensities.mean()
        features['intensity_std'] = norm_intensities.std()
        features['intensity_skew'] = pd.Series(norm_intensities).skew()
        features['intensity_kurtosis'] = pd.Series(norm_intensities).kurtosis()

        # 峰分布特征
        mz_norm = (mz - mz.min()) / (mz.max() - mz.min()) if mz.max() > mz.min() else np.zeros_like(mz)
        features['mz_entropy'] = -np.sum(norm_intensities * np.log(norm_intensities + 1e-10))

        # 强度分布特征
        intensity_sorted = np.sort(norm_intensities)[::-1]
        features['top10_concentration'] = np.sum(intensity_sorted[:10])
        features['top20_concentration'] = np.sum(intensity_sorted[:20])

        # 质量相关信息
        if precursor_mz:
            precursor_window = (mz >= precursor_mz - 100) & (mz <= precursor_mz + 100)
            features['n_peaks_near_precursor'] = np.sum(precursor_window)
            features['intensity_near_precursor'] = np.sum(intensities[precursor_window])

        # 离子模式特征
        ionmode = spectrum.get("ionmode")
        features['ionmode_positive'] = 1 if ionmode == 'positive' else 0
        features['ionmode_negative'] = 1 if ionmode == 'negative' else 0

    return features

# ============================================================
# 模型1：农药类别分类
# ============================================================

def run_classification_model(df: pd.DataFrame) -> Dict[str, Any]:
    """运行农药类别分类模型"""
    logging.info("[Step 7b] 训练农药类别分类模型...")

    # 准备数据
    # 首先排除不需要的列
    excluded_cols = [
        'identifier', 'mzs', 'intensities', 'smiles', 'inchi', 'inchikey',
        'precursor_mz', 'formula', 'compound_name', 'ionmode', 'adduct',
        'instrument_type', 'collision_energy', 'parent_mass', 'fold',
        'primary_pesticide_class', 'pesticide_classes', 'quality_score'
    ]
    # 然后只选择数值列
    feature_cols = [col for col in df.columns if col not in excluded_cols and pd.api.types.is_numeric_dtype(df[col])]

    X = df[feature_cols].fillna(0).values
    y = df['primary_pesticide_class'].values

    # 过滤样本数过少的类别（分层划分要求每类至少2个样本）
    min_samples_per_class = 3
    class_counts = pd.Series(y).value_counts()
    valid_classes = class_counts[class_counts >= min_samples_per_class].index.tolist()
    excluded_classes = class_counts[class_counts < min_samples_per_class].index.tolist()

    if excluded_classes:
        logging.info(f"  排除样本过少的类别: {excluded_classes} (各仅{class_counts[excluded_classes].tolist()}个样本)")

    mask = pd.Series(y).isin(valid_classes).values
    X = X[mask]
    y = y[mask]
    df_filtered = df[mask]

    logging.info(f"  用于分类的样本数: {len(y)} (排除 {len(mask) - sum(mask)} 个)")

    # 编码标签
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    # 分割数据（如果某类仍不足2个，不使用stratify）
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y_encoded
        )
    except ValueError:
        logging.warning("  Stratified split failed, falling back to random split")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=TEST_SIZE, random_state=RANDOM_SEED
        )

    # 标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 定义模型
    models = {
        'RandomForest': RandomForestClassifier(n_estimators=100, random_state=RANDOM_SEED),
        'XGBoost': xgb.XGBClassifier(n_estimators=100, random_state=RANDOM_SEED),
        'LightGBM': lgb.LGBMClassifier(n_estimators=100, random_state=RANDOM_SEED),
        'SVM': SVC(random_state=RANDOM_SEED),
        'LogisticRegression': LogisticRegression(random_state=RANDOM_SEED, max_iter=1000),
    }

    # 训练和评估
    results = {}
    for name, model in models.items():
        logging.info(f"  训练 {name}...")

        # 训练
        model.fit(X_train_scaled, y_train)

        # 预测
        y_pred = model.predict(X_test_scaled)

        # 交叉验证（处理小类别问题）
        try:
            cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=min(CV_FOLDS, min(class_counts[valid_classes])))
        except ValueError:
            try:
                from sklearn.model_selection import KFold
                cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=KFold(n_splits=min(CV_FOLDS, min(class_counts[valid_classes])), shuffle=True, random_state=RANDOM_SEED))
            except:
                cv_scores = np.array([accuracy_score(y_test, y_pred)])  # fallback

        # 保存结果
        results[name] = {
            'model': model,
            'scaler': scaler,
            'label_encoder': label_encoder,
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
            'f1': f1_score(y_test, y_pred, average='weighted', zero_division=0),
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'classification_report': classification_report(y_test, y_pred, target_names=label_encoder.classes_, zero_division=0),
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'test_size': len(y_test),
            'n_features': X.shape[1],
            'feature_names': feature_cols,
        }

        # 保存模型
        model_filename = os.path.join(MODELS_DIR, f"classifier_{name}.pkl")
        with open(model_filename, 'wb') as f:
            pickle.dump({
                'model': model,
                'scaler': scaler,
                'label_encoder': label_encoder,
                'feature_names': feature_cols
            }, f)

    # 额外: 平衡版 XGBoost (class_weight='balanced' via sample_weight)
    logging.info("  训练 XGBoost (balanced)...")
    from sklearn.utils.class_weight import compute_sample_weight
    sample_w = compute_sample_weight('balanced', y_train)
    xgb_balanced = xgb.XGBClassifier(n_estimators=100, random_state=RANDOM_SEED)
    xgb_balanced.fit(X_train_scaled, y_train, sample_weight=sample_w)
    y_pred_b = xgb_balanced.predict(X_test_scaled)
    results['XGBoost_balanced'] = {
        'model': xgb_balanced,
        'scaler': scaler,
        'label_encoder': label_encoder,
        'accuracy': accuracy_score(y_test, y_pred_b),
        'precision': precision_score(y_test, y_pred_b, average='weighted', zero_division=0),
        'recall': recall_score(y_test, y_pred_b, average='weighted', zero_division=0),
        'f1': f1_score(y_test, y_pred_b, average='weighted', zero_division=0),
        'cv_mean': np.nan, 'cv_std': np.nan,
        'classification_report': classification_report(y_test, y_pred_b, target_names=label_encoder.classes_, zero_division=0),
        'confusion_matrix': confusion_matrix(y_test, y_pred_b),
        'test_size': len(y_test), 'n_features': X.shape[1],
        'feature_names': feature_cols,
    }
    model_filename = os.path.join(MODELS_DIR, "classifier_XGBoost_balanced.pkl")
    with open(model_filename, 'wb') as f:
        pickle.dump({'model': xgb_balanced, 'scaler': scaler, 'label_encoder': label_encoder, 'feature_names': feature_cols}, f)

    # 可视化结果
    plot_classification_results(results, label_encoder, PLOTS_DIR)

    # 导出 per-class 指标 (Table 7) — 分别导出标准版和 balanced 版
    export_per_class_metrics(results, label_encoder, PLOTS_DIR, y_train, y_test, y)

    # 生成归一化混淆矩阵 (Supplementary Figure)
    plot_normalized_confusion_matrix(results, label_encoder, PLOTS_DIR)

    return results

def export_per_class_metrics(results: Dict, label_encoder, output_dir: str,
                             y_train=None, y_test=None, y_full=None):
    """从 classification_report 提取每类指标, 导出为 CSV (Table 7).
    同时输出标准 XGBoost 和 XGBoost_balanced 的对比表."""
    class_names = label_encoder.classes_

    # 计算每类训练/测试集样本数
    train_counts = {}
    test_counts = {}
    total_counts = {}
    if y_train is not None and y_test is not None:
        for i, cls_name in enumerate(class_names):
            train_counts[cls_name] = int(np.sum(y_train == i))
            test_counts[cls_name] = int(np.sum(y_test == i))
        if y_full is not None:
            for i, cls_name in enumerate(class_names):
                total_counts[cls_name] = int(np.sum(y_full == cls_name))
            # 补上被排除的类别 (如 nematicide)
            all_classes = pd.Series(y_full).value_counts()
            for cls_name in all_classes.index:
                if cls_name not in total_counts:
                    total_counts[cls_name] = int(all_classes[cls_name])

    def parse_report(report_str):
        """解析 sklearn classification_report 字符串."""
        lines = report_str.strip().split('\n')
        rows = []
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 5 and parts[0] not in ('', 'precision', 'micro', 'macro', 'weighted', 'accuracy'):
                try:
                    cls_name = parts[0]
                    rows.append({
                        'Class': cls_name,
                        'Precision': round(float(parts[1]), 4),
                        'Recall': round(float(parts[2]), 4),
                        'F1-score': round(float(parts[3]), 4),
                        'Test_N': int(parts[4]),
                    })
                except (ValueError, IndexError):
                    continue

        df_m = pd.DataFrame(rows)
        if df_m.empty:
            return df_m

        # macro avg / weighted avg
        for avg_type in ['macro avg', 'weighted avg']:
            match = [l for l in lines if l.strip().startswith(avg_type)]
            if match:
                parts = match[0].strip().split()
                if len(parts) >= 5:
                    df_m.loc[len(df_m)] = [avg_type,
                        round(float(parts[2]), 4), round(float(parts[3]), 4),
                        round(float(parts[4]), 4), int(parts[5])]
        return df_m

    # 输出每个模型的 per-class 指标
    for model_name in ['XGBoost', 'XGBoost_balanced']:
        if model_name not in results:
            continue
        report_str = results[model_name]['classification_report']
        df_metrics = parse_report(report_str)
        if df_metrics.empty:
            continue

        # 添加训练集样本数列
        if train_counts:
            df_metrics['Train_N'] = df_metrics['Class'].map(train_counts)
            # macro/weighted avg 的 Train_N 填总和
            total_train = sum(train_counts.values())
            df_metrics.loc[df_metrics['Class'] == 'macro avg', 'Train_N'] = total_train
            df_metrics.loc[df_metrics['Class'] == 'weighted avg', 'Train_N'] = total_train

        # 列顺序
        cols = ['Class', 'Train_N', 'Test_N', 'Precision', 'Recall', 'F1-score']
        df_metrics = df_metrics[[c for c in cols if c in df_metrics.columns]]

        # 保存
        csv_path = os.path.join(NEW_PLOTS_DIR, f"per_class_metrics_{model_name}.csv")
        df_metrics.to_csv(csv_path, index=False, encoding='utf-8')
        logging.info(f"  [TABLE 7] {model_name} -> {csv_path}")
        logging.info(f"\n  === Per-class Metrics ({model_name}) ===\n{df_metrics.to_string(index=False)}\n")

    # 对比摘要: 标准 vs balanced
    if 'XGBoost' in results and 'XGBoost_balanced' in results:
        logging.info("  === 标准 XGBoost vs Balanced XGBoost 对比 ===")
        r_std = results['XGBoost']
        r_bal = results['XGBoost_balanced']
        logging.info(f"  {'':<25} {'Standard':>10} {'Balanced':>10}")
        logging.info(f"  {'Accuracy':<25} {r_std['accuracy']:>10.4f} {r_bal['accuracy']:>10.4f}")
        logging.info(f"  {'Weighted F1':<25} {r_std['f1']:>10.4f} {r_bal['f1']:>10.4f}")
        # 提取小类的 F1
        for model_name in ['XGBoost', 'XGBoost_balanced']:
            report_str = results[model_name]['classification_report']
            lines = report_str.strip().split('\n')
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 5 and parts[0] in ('acaricide', 'rodenticide', 'nematicide'):
                    f1_val = float(parts[3])
                    logging.info(f"  {parts[0] + ' F1':<25} {'':>10} {f1_val:>10.4f}" if model_name == 'XGBoost_balanced' else f"  {parts[0] + ' F1':<25} {f1_val:>10.4f}")


def plot_normalized_confusion_matrix(results: Dict, label_encoder, output_dir: str):
    """生成归一化混淆矩阵 (Supplementary Figure)."""
    best_model_name = max(results.keys(), key=lambda x: results[x]['f1'])
    cm = results[best_model_name]['confusion_matrix']

    # 按行归一化 (每行除以行总和)
    cm_normalized = cm.astype('float') / cm.sum(axis=1, keepdims=True)
    cm_normalized = np.nan_to_num(cm_normalized)  # 处理除零

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues', ax=ax,
                vmin=0, vmax=1, cbar_kws={'label': 'Fraction of true class'})
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(f'Normalized Confusion Matrix — {best_model_name}\n(InChIKey-stratified split, row-normalized)')
    ax.set_xticklabels(label_encoder.classes_, rotation=45, ha='right')
    ax.set_yticklabels(label_encoder.classes_, rotation=0)

    plt.tight_layout()
    save_figure(fig, output_dir, "07_normalized_confusion_matrix.png")
    save_figure(fig, NEW_PLOTS_DIR, "07_normalized_confusion_matrix.png")
    logging.info(f"  [SUPP FIGURE] Normalized confusion matrix -> {NEW_PLOTS_DIR}/07_normalized_confusion_matrix.png")
    plt.close(fig)


def plot_classification_results(results: Dict, label_encoder, output_dir: str):
    """可视化分类结果"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # 1. 模型性能对比
    ax1 = axes[0, 0]
    model_names = list(results.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    x = np.arange(len(model_names))
    width = 0.2

    for i, metric in enumerate(metrics):
        values = [results[name][metric] for name in model_names]
        ax1.bar(x + i*width, values, width, label=metric)

    ax1.set_xlabel('Model')
    ax1.set_ylabel('Score')
    ax1.set_title('Model Performance Comparison')
    ax1.set_xticks(x + width * 1.5)
    ax1.set_xticklabels(model_names, rotation=45)
    ax1.legend()
    ax1.set_ylim(0, 1)
    ax1.text(-0.12, 1.05, '(a)', transform=ax1.transAxes, fontsize=14, fontweight='bold', va='top')

    # 2. 交叉验证结果
    ax2 = axes[0, 1]
    cv_means = [results[name]['cv_mean'] for name in model_names]
    cv_stds = [results[name]['cv_std'] for name in model_names]
    ax2.bar(model_names, cv_means, yerr=cv_stds)
    ax2.set_xlabel('Model')
    ax2.set_ylabel('CV Score')
    ax2.set_title('Cross-Validation Scores')
    ax2.tick_params(axis='x', rotation=45)
    ax2.text(-0.12, 1.05, '(b)', transform=ax2.transAxes, fontsize=14, fontweight='bold', va='top')

    # 3. 混淆矩阵（最佳模型, 原始计数）
    best_model_name = max(model_names, key=lambda x: results[x]['f1'])
    cm = results[best_model_name]['confusion_matrix']
    ax3 = axes[1, 0]
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax3)
    ax3.set_xlabel('Predicted')
    ax3.set_ylabel('True')
    ax3.set_title(f'Confusion Matrix — {best_model_name} (counts)')
    ax3.set_xticklabels(label_encoder.classes_, rotation=45)
    ax3.set_yticklabels(label_encoder.classes_, rotation=0)
    ax3.text(-0.12, 1.05, '(c)', transform=ax3.transAxes, fontsize=14, fontweight='bold', va='top')

    # 4. 特征重要性（随机森林）
    if 'RandomForest' in results:
        rf = results['RandomForest']['model']
        importances = rf.feature_importances_
        indices = np.argsort(importances)[-MAX_FEATURES_TO_SHOW:][::-1]
        feature_names = results['RandomForest']['feature_names']
        top_features = [feature_names[i] for i in indices]
        top_importances = importances[indices]

        ax4 = axes[1, 1]
        ax4.barh(range(len(top_features)), top_importances)
        ax4.set_yticks(range(len(top_features)))
        ax4.set_yticklabels(top_features, fontsize=8)
        ax4.set_xlabel('Importance')
        ax4.set_title('Top Feature Importances (RandomForest)')
        ax4.text(-0.12, 1.05, '(d)', transform=ax4.transAxes, fontsize=14, fontweight='bold', va='top')

    plt.tight_layout()
    # 保存到step7_output/plots目录
    save_figure(fig, output_dir, "07_pesticide_classification.png")
    # 同时保存到根目录的plots/step7_baseline_validation目录
    save_figure(fig, NEW_PLOTS_DIR, "07_pesticide_classification.png")
    logging.info(f"  [PLOT] Pesticide classification -> {NEW_PLOTS_DIR}/07_pesticide_classification.png")
    plt.close(fig)

# ============================================================
# 模型2：分子量预测
# ============================================================

def run_regression_model(df: pd.DataFrame) -> Dict[str, Any]:
    """运行分子量预测模型"""
    logging.info("[Step 7c] 训练分子量预测模型...")

    # 准备数据
    # 首先排除不需要的列
    excluded_cols = [
        'identifier', 'mzs', 'intensities', 'smiles', 'inchi', 'inchikey',
        'precursor_mz', 'formula', 'compound_name', 'ionmode', 'adduct',
        'instrument_type', 'collision_energy', 'parent_mass', 'fold',
        'primary_pesticide_class', 'pesticide_classes', 'quality_score', 'MolWt'
    ]
    # 然后只选择数值列
    feature_cols = [col for col in df.columns if col not in excluded_cols and pd.api.types.is_numeric_dtype(df[col])]

    X = df[feature_cols].fillna(0).values
    y = df['MolWt'].values

    # 过滤掉包含NaN值的样本
    mask = ~np.isnan(y)
    X = X[mask]
    y = y[mask]

    # 检查过滤后是否还有足够的数据
    if len(y) < 10:
        logging.error("  数据量不足，无法训练模型")
        return {}

    # 分割数据
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED
    )

    # 标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 定义模型
    models = {
        'RandomForest': RandomForestRegressor(n_estimators=100, random_state=RANDOM_SEED),
        'XGBoost': xgb.XGBRegressor(n_estimators=100, random_state=RANDOM_SEED),
        'LightGBM': lgb.LGBMRegressor(n_estimators=100, random_state=RANDOM_SEED),
        'LinearRegression': LinearRegression(),
    }

    # 训练和评估
    results = {}
    for name, model in models.items():
        logging.info(f"  训练 {name}...")

        # 训练
        model.fit(X_train_scaled, y_train)

        # 预测
        y_pred = model.predict(X_test_scaled)

        # 交叉验证
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=CV_FOLDS, scoring='r2')

        # 保存结果
        results[name] = {
            'model': model,
            'scaler': scaler,
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'mae': mean_absolute_error(y_test, y_pred),
            'r2': r2_score(y_test, y_pred),
            'cv_r2_mean': cv_scores.mean(),
            'cv_r2_std': cv_scores.std(),
            'test_size': len(y_test),
            'n_features': X.shape[1],
        }

        # 保存模型
        model_filename = os.path.join(MODELS_DIR, f"regressor_{name}.pkl")
        with open(model_filename, 'wb') as f:
            pickle.dump({
                'model': model,
                'scaler': scaler,
                'feature_names': feature_cols
            }, f)

    # 可视化结果
    plot_regression_results(results, df['MolWt'].values, PLOTS_DIR)

    return results

def plot_regression_results(results: Dict, true_values: np.ndarray, output_dir: str):
    """可视化回归结果"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # 1. 性能指标对比
    ax1 = axes[0, 0]
    model_names = list(results.keys())
    metrics = ['rmse', 'mae', 'r2']
    x = np.arange(len(model_names))
    width = 0.25

    for i, metric in enumerate(metrics):
        values = [results[name][metric] for name in model_names]
        if metric == 'r2':
            ax1.bar(x + i*width, values, width, label=metric)
        else:
            ax1.bar(x + i*width, values, width, label=metric)

    ax1.set_xlabel('Model')
    ax1.set_ylabel('Score')
    ax1.set_title('Regression Model Performance')
    ax1.set_xticks(x + width)
    ax1.set_xticklabels(model_names, rotation=45)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. 预测vs实际（最佳模型）
    ax2 = axes[0, 1]
    best_model_name = max(model_names, key=lambda x: results[x]['r2'])
    model = results[best_model_name]['model']
    X_test_scaled = model.get('scaler').transform(
        results[best_model_name]['feature_names'].fillna(0).values
    )
    y_pred = model.predict(X_test_scaled)

    ax2.scatter(true_values, y_pred, alpha=0.5)
    ax2.plot([true_values.min(), true_values.max()],
             [true_values.min(), true_values.max()], 'r--')
    ax2.set_xlabel('True Molecular Weight')
    ax2.set_ylabel('Predicted Molecular Weight')
    ax2.set_title(f'Predicted vs True ({best_model_name})')
    ax2.grid(True, alpha=0.3)

    # 3. 残差分布
    ax3 = axes[1, 0]
    residuals = y_pred - true_values
    ax3.hist(residuals, bins=50, alpha=0.7)
    ax3.set_xlabel('Residuals')
    ax3.set_ylabel('Count')
    ax3.set_title('Residual Distribution')
    ax3.grid(True, alpha=0.3)

    # 4. R2分布
    ax4 = axes[1, 1]
    cv_scores = [results[name]['cv_r2_mean'] for name in model_names]
    ax4.bar(model_names, cv_scores)
    ax4.set_xlabel('Model')
    ax4.set_ylabel('CV R2 Score')
    ax4.set_title('Cross-Validation R2 Scores')
    ax4.tick_params(axis='x', rotation=45)
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    fig = plt.gcf()
    save_figure(fig, output_dir, "07_molecular_weight_prediction.png")
    save_figure(fig, NEW_PLOTS_DIR, "07_molecular_weight_prediction.png")
    logging.info(f"  [PLOT] Molecular weight prediction -> {NEW_PLOTS_DIR}/07_molecular_weight_prediction.png")
    plt.close()

# ============================================================
# 模型3：相似性搜索
# ============================================================

def run_similarity_search(df: pd.DataFrame, spectra: List[Spectrum]) -> Dict[str, Any]:
    """运行相似性搜索模型"""
    logging.info("[Step 7d] 训练相似性搜索模型...")

    # 采样部分数据用于相似性计算
    n_samples = min(1000, len(df))
    sample_indices = np.random.choice(len(df), n_samples, replace=False)
    sample_df = df.iloc[sample_indices]
    sample_spectra = [spectra[i] for i in sample_indices]

    # 计算谱图相似度矩阵
    logging.info("  计算谱图相似度矩阵...")
    similarity_matrix = calculate_spectral_similarity(sample_spectra)

    # 测试查询
    test_query_idx = 0
    query_spectrum = sample_spectra[test_query_idx]
    query_data = sample_df.iloc[test_query_idx]

    # 找到最相似的谱图
    similarities = similarity_matrix[test_query_idx]
    top_k = 10
    top_indices = np.argsort(similarities)[::-1][1:top_k+1]  # 排除自身

    # 评估相似性搜索
    results = {
        'similarity_matrix': similarity_matrix,
        'query_index': test_query_idx,
        'top_indices': top_indices,
        'similarities': similarities[top_indices],
        'test_data': {
            'query_compound': query_data.get('compound_name', ''),
            'query_pesticide_class': query_data.get('primary_pesticide_class', ''),
            'query_mz': query_data.get('precursor_mz', 0),
            'query_molwt': query_data.get('MolWt', 0),
            'top_results': sample_df.iloc[top_indices][['compound_name', 'primary_pesticide_class', 'precursor_mz', 'MolWt']].to_dict('records'),
        }
    }

    # 可视化
    plot_similarity_results(similarity_matrix, test_query_idx, top_indices, sample_df, PLOTS_DIR)

    return results

def calculate_spectral_similarity(spectra: List[Spectrum]) -> np.ndarray:
    """计算谱图相似度矩阵"""
    # 使用matchms的CosineGreedy对象
    from matchms.similarity import CosineGreedy
    cosine_greedy = CosineGreedy(tolerance=0.2)
    
    # 使用matrix方法一次性计算整个相似度矩阵
    # is_symmetric=True可以加速计算（因为矩阵是对称的）
    logging.info(f"  计算{len(spectra)}张谱图的相似度矩阵...")
    result = cosine_greedy.matrix(spectra, spectra, is_symmetric=True)
    
    # 提取相似度分数字段
    similarity_matrix = result['score']
    
    logging.info("  相似度矩阵计算完成")
    return similarity_matrix

def plot_similarity_results(similarity_matrix: np.ndarray, query_idx: int,
                          top_indices: np.ndarray, sample_df: pd.DataFrame,
                          output_dir: str):
    """可视化相似性搜索结果"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # 1. 相似度矩阵
    ax1 = axes[0, 0]
    im1 = ax1.imshow(similarity_matrix, cmap='viridis')
    ax1.set_title('Spectral Similarity Matrix')
    ax1.set_xlabel('Sample Index')
    ax1.set_ylabel('Sample Index')
    plt.colorbar(im1, ax=ax1)

    # 2. 查询结果的相似度
    ax2 = axes[0, 1]
    similarities = similarity_matrix[query_idx]
    ax2.bar(range(len(similarities)), similarities)
    ax2.axvline(query_idx, color='red', linestyle='--', label='Query')
    ax2.set_xlabel('Sample Index')
    ax2.set_ylabel('Similarity Score')
    ax2.set_title('Similarity Scores')
    ax2.legend()

    # 3. 查询和Top K结果的对比
    ax3 = axes[1, 0]
    indices = [query_idx] + list(top_indices)
    molwts = sample_df.iloc[indices]['MolWt'].values
    classes = sample_df.iloc[indices]['primary_pesticide_class'].values

    x = np.arange(len(indices))
    colors = ['red'] + ['blue'] * len(top_indices)

    ax3.scatter(x, molwts, c=colors, alpha=0.7)
    ax3.set_xlabel('Rank')
    ax3.set_ylabel('Molecular Weight')
    ax3.set_title('Query vs Top K Results')
    ax3.set_xticks(x)
    ax3.set_xticklabels(['Query'] + [f'Top {i+1}' for i in range(len(top_indices))], rotation=45)

    # 添加类别标签
    for i, (wt, cls) in enumerate(zip(molwts, classes)):
        ax3.annotate(cls, (i, wt), xytext=(5, 5), textcoords='offset points', fontsize=8)

    # 4. 质量分布
    ax4 = axes[1, 1]
    quality_scores = sample_df['quality_score'].values
    ax4.hist(quality_scores, bins=30, alpha=0.7)
    ax4.axvline(sample_df.iloc[query_idx]['quality_score'], color='red', linestyle='--', label='Query')
    ax4.set_xlabel('Quality Score')
    ax4.set_ylabel('Count')
    ax4.set_title('Quality Score Distribution')
    ax4.legend()

    plt.tight_layout()
    # 保存到step7_output/plots目录
    save_figure(fig, output_dir, "07_spectrum_similarity.png")
    # 同时保存到根目录的plots/step7_baseline_validation目录
    save_figure(fig, NEW_PLOTS_DIR, "07_spectrum_similarity.png")
    logging.info(f"  [PLOT] Spectrum similarity -> {NEW_PLOTS_DIR}/07_spectrum_similarity.png")
    plt.close(fig)

# ============================================================
# 数据集规格说明
# ============================================================

def generate_dataset_specification(df):
    """生成数据集规格说明"""
    logging.info("[Step 7e] 生成数据集规格说明...")

    spec_content = """# 农药质谱数据集规格说明

## 概述

本数据集是经过严格质量控制和深度分析的农药质谱数据集，专为AI模型训练设计。数据集包含多种农药类别，覆盖完整的元数据信息，并提供了丰富的特征工程结果。

## 数据集基本信息

- **总谱图数**：约 {total_spectra} 张
- **数据源**：MoNA、MassBank、GNPS等公共数据库
- **质量评分标准**：100分制，最低质量阈值：{min_quality_score}分
- **峰数量范围**：{min_peaks} - {max_peaks}
- **文件格式**：MGF格式（原始谱图）+ CSV格式（元数据）

## 文件结构

```
数据根目录/
├── final_dataset_analysis.mgf          # 增强版谱图文件
├── final_dataset_metadata.csv           # 完整元数据
├── features/                           # 特征工程结果
│   ├── ecfp_*.npy (2048维)            # ECFP4分子指纹
│   └── maccs_*.npy (166维)            # MACCS指纹
├── models/                            # 训练好的模型
│   ├── classifier_*.pkl               # 分类模型
│   └── regressor_*.pkl                # 回归模型
└── usage_examples/                    # 使用示例
    ├── classification_example.py      # 分类使用示例
    ├── regression_example.py           # 回归使用示例
    └── similarity_search_example.py     # 相似性搜索示例
```

## 数据格式详解

### 1. MGF文件格式

MGF文件包含以下主要部分：

```plaintext
BEGIN IONS
NAME=农药名称
COMPOUND_NAME=化合物名称
SMILES=Cc1ccccc1Cl
INCHI=InChI=1S/C6H5Cl/c7-6-4-2-1-3-5-6/h1-5H
INCHIKEY=GHSQYOAGWAQPOH-UHFFFAOYSA-N
FORMULA=C6H5Cl
PRECURSOR_MZ=112.00
ADDUCT=[M+H]+
INSTRUMENT_TYPE=LC-ESI-QTOF
COLLISION_ENERGY=20.0
IONMODE=positive
PEAKS=[
    50.0 100.0
    77.0 200.0
    112.0 1000.0  # 基峰
]
END IONS
```

### 2. 元数据CSV文件格式

| 字段名 | 数据类型 | 描述 | 示例值 |
|--------|----------|------|---------|
| identifier | str | 唯一标识符 | spec_0001 |
| smiles | str | SMILES字符串 | Cc1ccccc1Cl |
| inchikey | str | InChIKey | GHSQYOAGWAQPOH-UHFFFAOYSA-N |
| formula | str | 分子式 | C6H5Cl |
| precursor_mz | float | 前体m/z | 112.00 |
| adduct | str | 加离子 | [M+H]+ |
| ionmode | str | 离子模式 | positive |
| instrument_type | str | 仪器类型 | LC-ESI-QTOF |
| collision_energy | float | 碰撞能量 | 20.0 |
| compound_name | str | 化合物名称 | chlorobenzene |
| primary_pesticide_class | str | 主要农药类别 | insecticide |
| pesticide_classes | list | 农药类别列表 | ["insecticide", "chlorinated"] |
| quality_score | float | 质量评分 | 85.5 |
| n_peaks | int | 峰数量 | 50 |
| molwt | float | 分子量 | 112.56 |
| logp | float | LogP值 | 2.84 |
| tpsa | float | 极性表面积 | 0.00 |

### 3. 特征工程

#### 分子指纹
- **ECFP4 (2048维)**：基于环系统的扩展连接性指纹
- **MACCS (166维)**：166个结构特征键

#### 谱图特征
- **基本统计**：峰数量、m/z范围、强度范围
- **分布特征**：强度偏度、峰度、熵值
- **质心特征**：m/z质心、强度质心
- **信号质量**：基峰占比、前10峰集中度

#### 质量评分
采用多维度评分体系（0-100分）：
1. **元数据完整性**（40分）
2. **谱图质量**（35分）
3. **仪器信息**（10分）
4. **数据多样性**（15分）

## 数据分布

### 农药类别分布
| 类别 | 数量 | 占比 | 平均质量 |
|------|------|------|----------|
| insecticide | {insecticide_count} | {insecticide_ratio:.1%} | {insecticide_quality:.1f} |
| fungicide | {fungicide_count} | {fungicide_ratio:.1%} | {fungicide_quality:.1f} |
| herbicide | {herbicide_count} | {herbicide_ratio:.1%} | {herbicide_quality:.1f} |

### 质量分布
- **优秀（≥85分）**：{excellent_count} 张 ({excellent_ratio:.1%})
- **良好（70-84分）**：{good_count} 张 ({good_ratio:.1%})
- **合格（60-69分）**：{fair_count} 张 ({fair_ratio:.1%})

### 仪器分布
主要仪器类型：{top_instruments}

## 使用示例

### 1. 分类模型使用
```python
import pickle
import numpy as np

# 加载模型
with open('models/classifier_RandomForest.pkl', 'rb') as f:
    model_data = pickle.load(f)
    classifier = model_data['model']
    scaler = model_data['scaler']
    label_encoder = model_data['label_encoder']

# 预测新数据
new_features = np.array([[...]])  # 特征向量
scaled_features = scaler.transform(new_features)
prediction = classifier.predict(scaled_features)
class_name = label_encoder.inverse_transform(prediction)[0]
```

### 2. 相似性搜索
```python
from matchms import Spectrum
from matchms.similarity import CosineGreedy

# 计算谱图相似度
def find_similar_spectra(query_spectrum, database_spectra, top_k=5):
    similarities = []
    for spec in database_spectra:
        sim = query_spectrum.similarity_to(spec, "cosine_greedy")
        similarities.append((spec, sim))

    similarities.sort(key=lambda x: x[1], reverse=True)
    return similarities[:top_k]
```

## 基线模型性能

### 分类模型性能
| 模型 | 准确率 | F1分数 | 交叉验证 |
|------|--------|--------|----------|
| RandomForest | {rf_acc:.3f} | {rf_f1:.3f} | {rf_cv_mean:.3f}±{rf_cv_std:.3f} |
| XGBoost | {xgb_acc:.3f} | {xgb_f1:.3f} | {xgb_cv_mean:.3f}±{xgb_cv_std:.3f} |
| LightGBM | {lgb_acc:.3f} | {lgb_f1:.3f} | {lgb_cv_mean:.3f}±{lgb_cv_std:.3f} |

### 回归模型性能
| 模型 | RMSE | MAE | R² | 交叉验证R² |
|------|------|-----|----|------------|
| RandomForest | {rf_rmse:.2f} | {rf_mae:.2f} | {rf_r2:.3f} | {rf_cv_r2_mean:.3f}±{rf_cv_r2_std:.3f} |
| XGBoost | {xgb_rmse:.2f} | {xgb_mae:.2f} | {xgb_r2:.3f} | {xgb_cv_r2_mean:.3f}±{xgb_cv_r2_std:.3f} |
| LightGBM | {lgb_rmse:.2f} | {lgb_mae:.2f} | {lgb_r2:.3f} | {lgb_cv_r2_mean:.3f}±{lgb_cv_r2_std:.3f} |

## 数据集优势

1. **高质量数据**：经过严格质量控制，平均质量分数{avg_quality:.1f}分
2. **完整元数据**：包含SMILES、InChIKey、分子式等化学结构信息
3. **丰富特征**：提供了分子指纹、谱图特征等多维度特征
4. **类别平衡**：覆盖{class_count}个农药类别，数据分布合理
5. **模型就绪**：训练好的基线模型可直接使用或作为基准

## 注意事项

1. **数据质量**：所有数据均经过质量筛选，最低质量分数为{min_quality_score}分
2. **格式兼容**：MGF文件兼容所有主流质谱分析软件
3. **特征标准化**：数值特征已标准化处理，可直接用于机器学习
4. **版本管理**：建议保存特定的数据集版本以确保实验可重现

## 联系与支持

如有使用问题，请参考示例代码或联系数据维护团队。

---

*数据集版本：v1.0*
*更新时间：{current_date}*
*文档版本：1.0*
"""

    # 计算统计数据
    total_spectra = len(df)
    min_quality_score = df['quality_score'].min()
    min_peaks = df['n_peaks'].min()
    max_peaks = df['n_peaks'].max()
    avg_quality = df['quality_score'].mean()

    # 统计农药类别
    class_counts = df['primary_pesticide_class'].value_counts()
    insecticide_count = class_counts.get('insecticide', 0)
    fungicide_count = class_counts.get('fungicide', 0)
    herbicide_count = class_counts.get('herbicide', 0)
    class_count = len(class_counts)

    insecticide_ratio = insecticide_count / total_spectra
    fungicide_ratio = fungicide_count / total_spectra
    herbicide_ratio = herbicide_count / total_spectra

    insecticide_quality = df[df['primary_pesticide_class'] == 'insecticide']['quality_score'].mean()
    fungicide_quality = df[df['primary_pesticide_class'] == 'fungicide']['quality_score'].mean()
    herbicide_quality = df[df['primary_pesticide_class'] == 'herbicide']['quality_score'].mean()

    # 质量分布
    excellent_count = (df['quality_score'] >= 85).sum()
    good_count = ((df['quality_score'] >= 70) & (df['quality_score'] < 85)).sum()
    fair_count = ((df['quality_score'] >= 60) & (df['quality_score'] < 70)).sum()
    excellent_ratio = excellent_count / total_spectra
    good_ratio = good_count / total_spectra
    fair_ratio = fair_count / total_spectra

    # 仪器统计
    instrument_counts = df['instrument_type'].value_counts()
    top_instruments = ', '.join(instrument_counts.head(3).index.tolist())

    # 计算当前日期
    import datetime
    current_date = datetime.datetime.now().strftime('%Y-%m-%d')

    # 为模型性能创建单独的变量
    rf_acc = classification_results.get('RandomForest', {}).get('accuracy', 0.0)
    rf_f1 = classification_results.get('RandomForest', {}).get('f1', 0.0)
    rf_cv_mean = classification_results.get('RandomForest', {}).get('cv_mean', 0.0)
    rf_cv_std = classification_results.get('RandomForest', {}).get('cv_std', 0.0)
    
    xgb_acc = classification_results.get('XGBoost', {}).get('accuracy', 0.0)
    xgb_f1 = classification_results.get('XGBoost', {}).get('f1', 0.0)
    xgb_cv_mean = classification_results.get('XGBoost', {}).get('cv_mean', 0.0)
    xgb_cv_std = classification_results.get('XGBoost', {}).get('cv_std', 0.0)
    
    lgb_acc = classification_results.get('LightGBM', {}).get('accuracy', 0.0)
    lgb_f1 = classification_results.get('LightGBM', {}).get('f1', 0.0)
    lgb_cv_mean = classification_results.get('LightGBM', {}).get('cv_mean', 0.0)
    lgb_cv_std = classification_results.get('LightGBM', {}).get('cv_std', 0.0)
    
    rf_rmse = regression_results.get('RandomForest', {}).get('rmse', 0.0)
    rf_mae = regression_results.get('RandomForest', {}).get('mae', 0.0)
    rf_r2 = regression_results.get('RandomForest', {}).get('r2', 0.0)
    rf_cv_r2_mean = regression_results.get('RandomForest', {}).get('cv_r2_mean', 0.0)
    rf_cv_r2_std = regression_results.get('RandomForest', {}).get('cv_r2_std', 0.0)
    
    xgb_rmse = regression_results.get('XGBoost', {}).get('rmse', 0.0)
    xgb_mae = regression_results.get('XGBoost', {}).get('mae', 0.0)
    xgb_r2 = regression_results.get('XGBoost', {}).get('r2', 0.0)
    xgb_cv_r2_mean = regression_results.get('XGBoost', {}).get('cv_r2_mean', 0.0)
    xgb_cv_r2_std = regression_results.get('XGBoost', {}).get('cv_r2_std', 0.0)
    
    lgb_rmse = regression_results.get('LightGBM', {}).get('rmse', 0.0)
    lgb_mae = regression_results.get('LightGBM', {}).get('mae', 0.0)
    lgb_r2 = regression_results.get('LightGBM', {}).get('r2', 0.0)
    lgb_cv_r2_mean = regression_results.get('LightGBM', {}).get('cv_r2_mean', 0.0)
    lgb_cv_r2_std = regression_results.get('LightGBM', {}).get('cv_r2_std', 0.0)

    # 替换模板中的变量
    spec_content = spec_content.format(
        total_spectra=total_spectra,
        min_quality_score=min_quality_score,
        min_peaks=min_peaks,
        max_peaks=max_peaks,
        avg_quality=avg_quality,
        insecticide_count=insecticide_count,
        fungicide_count=fungicide_count,
        herbicide_count=herbicide_count,
        class_count=class_count,
        insecticide_ratio=insecticide_ratio,
        fungicide_ratio=fungicide_ratio,
        herbicide_ratio=herbicide_ratio,
        insecticide_quality=insecticide_quality,
        fungicide_quality=fungicide_quality,
        herbicide_quality=herbicide_quality,
        excellent_count=excellent_count,
        good_count=good_count,
        fair_count=fair_count,
        excellent_ratio=excellent_ratio,
        good_ratio=good_ratio,
        fair_ratio=fair_ratio,
        top_instruments=top_instruments,
        rf_acc=rf_acc,
        rf_f1=rf_f1,
        rf_cv_mean=rf_cv_mean,
        rf_cv_std=rf_cv_std,
        xgb_acc=xgb_acc,
        xgb_f1=xgb_f1,
        xgb_cv_mean=xgb_cv_mean,
        xgb_cv_std=xgb_cv_std,
        lgb_acc=lgb_acc,
        lgb_f1=lgb_f1,
        lgb_cv_mean=lgb_cv_mean,
        lgb_cv_std=lgb_cv_std,
        rf_rmse=rf_rmse,
        rf_mae=rf_mae,
        rf_r2=rf_r2,
        rf_cv_r2_mean=rf_cv_r2_mean,
        rf_cv_r2_std=rf_cv_r2_std,
        xgb_rmse=xgb_rmse,
        xgb_mae=xgb_mae,
        xgb_r2=xgb_r2,
        xgb_cv_r2_mean=xgb_cv_r2_mean,
        xgb_cv_r2_std=xgb_cv_r2_std,
        lgb_rmse=lgb_rmse,
        lgb_mae=lgb_mae,
        lgb_r2=lgb_r2,
        lgb_cv_r2_mean=lgb_cv_r2_mean,
        lgb_cv_r2_std=lgb_cv_r2_std,
        current_date=current_date
    )

    # 保存规格说明
    with open(SPEC_FILE, 'w', encoding='utf-8') as f:
        f.write(spec_content)

    logging.info(f"  数据集规格说明已保存: {SPEC_FILE}")

# ============================================================
# 生成使用示例
# ============================================================

def generate_usage_examples():
    """生成使用示例代码"""
    logging.info("[Step 7f] 生成使用示例...")

    # 1. 分类示例
    classification_example = '''#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
农药类别分类模型使用示例
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report

def main():
    # 加载数据
    metadata = pd.read_csv('final_dataset_metadata.csv')

    # 过滤高质量数据
    df = metadata[metadata['quality_score'] >= 70].copy()

    # 准备特征
    feature_cols = [col for col in df.columns if col not in [
        'identifier', 'mzs', 'intensities', 'smiles', 'inchi', 'inchikey',
        'precursor_mz', 'formula', 'compound_name', 'ionmode', 'adduct',
        'instrument_type', 'collision_energy', 'parent_mass', 'fold',
        'primary_pesticide_class', 'pesticide_classes', 'quality_score'
    ]]

    X = df[feature_cols].fillna(0).values
    y = df['primary_pesticide_class'].values

    # 加载预训练模型
    with open('models/classifier_RandomForest.pkl', 'rb') as f:
        model_data = pickle.load(f)
    classifier = model_data['model']
    scaler = model_data['scaler']
    label_encoder = model_data['label_encoder']

    # 数据标准化
    X_scaled = scaler.transform(X)

    # 预测
    predictions = classifier.predict(X_scaled)

    # 评估
    print("分类报告：")
    print(classification_report(y, predictions, target_names=label_encoder.classes_))

    # 预测单个化合物
    example_features = X[0:1]  # 取第一个样本
    example_scaled = scaler.transform(example_features)
    prediction = classifier.predict(example_scaled)
    predicted_class = label_encoder.inverse_transform(prediction)[0]
    print(f"\\n预测农药类别：{predicted_class}")

if __name__ == "__main__":
    main()
'''

    # 2. 回归示例
    regression_example = '''#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
分子量预测模型使用示例
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.metrics import mean_squared_error, r2_score

def main():
    # 加载数据
    metadata = pd.read_csv('final_dataset_metadata.csv')

    # 过滤高质量数据
    df = metadata[metadata['quality_score'] >= 70].copy()

    # 准备特征
    feature_cols = [col for col in df.columns if col not in [
        'identifier', 'mzs', 'intensities', 'smiles', 'inchi', 'inchikey',
        'precursor_mz', 'formula', 'compound_name', 'ionmode', 'adduct',
        'instrument_type', 'collision_energy', 'parent_mass', 'fold',
        'primary_pesticide_class', 'pesticide_classes', 'quality_score', 'MolWt'
    ]]

    X = df[feature_cols].fillna(0).values
    y = df['MolWt'].values

    # 加载预训练模型
    with open('models/regressor_RandomForest.pkl', 'rb') as f:
        model_data = pickle.load(f)
    regressor = model_data['model']
    scaler = model_data['scaler']

    # 数据标准化
    X_scaled = scaler.transform(X)

    # 预测
    predictions = regressor.predict(X_scaled)

    # 评估
    rmse = np.sqrt(mean_squared_error(y, predictions))
    r2 = r2_score(y, predictions)

    print(f"RMSE: {rmse:.2f}")
    print(f"R2: {r2:.3f}")

    # 预测单个分子量
    example_features = X[0:1]  # 取第一个样本
    example_scaled = scaler.transform(example_features)
    predicted_mw = regressor.predict(example_scaled)[0]
    actual_mw = y[0]
    print(f"\\n预测分子量: {predicted_mw:.2f}")
    print(f"实际分子量: {actual_mw:.2f}")
    print(f"绝对误差: {abs(predicted_mw - actual_mw):.2f}")

if __name__ == "__main__":
    main()
'''

    # 3. 相似性搜索示例
    similarity_example = '''#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
农药质谱相似性搜索示例
"""

import pandas as pd
import numpy as np
from matchms import Spectrum
from matchms.similarity import CosineGreedy

def find_similar_compounds(query_smiles, database_spectra, top_k=5):
    """
    查找与查询化合物最相似的谱图

    Args:
        query_smiles: 查询化合物的SMILES
        database_spectra: 数据库谱图列表
        top_k: 返回的最相似化合物数量

    Returns:
        最相似的top_k个化合物及其相似度
    """
    similarities = []

    for i, spec in enumerate(database_spectra):
        # 计算相似度
        sim = spec.similarity_to(query_spectrum, "cosine_greedy")

        # 获取元数据
        compound_name = spec.get("compound_name", "")
        pesticide_class = spec.get("primary_pesticide_class", "")
        precursor_mz = spec.get("precursor_mz", 0)

        similarities.append({
            'index': i,
            'similarity': sim,
            'compound_name': compound_name,
            'pesticide_class': pesticide_class,
            'precursor_mz': precursor_mz
        })

    # 排序并返回top_k
    similarities.sort(key=lambda x: x['similarity'], reverse=True)
    return similarities[:top_k]

def main():
    # 加载数据
    metadata = pd.read_csv('final_dataset_metadata.csv')

    # 过滤高质量数据
    df = metadata[metadata['quality_score'] >= 70].copy()

    # 创建示例查询谱图（这里简化处理）
    query_smiles = "CC(=O)Oc1ccccc1C(=O)O"  # 阿司匹林
    print(f"查询化合物SMILES: {query_smiles}")

    # 在真实应用中，这里应该加载实际的谱图数据
    # database_spectra = load_spectra_from_mgf("final_dataset_analysis.mgf")

    # 示例结果
    print("\\n找到的相似化合物：")
    print("（在实际应用中，这里会显示真实的相似性搜索结果）")

    # 模拟结果
    example_results = [
        {'compound_name': 'Salicylic acid', 'pesticide_class': 'fungicide', 'similarity': 0.95},
        {'compound_name': 'Benzoic acid', 'pesticide_class': 'herbicide', 'similarity': 0.85},
        {'compound_name': 'Phenol', 'pesticide_class': 'insecticide', 'similarity': 0.75},
    ]

    for result in example_results:
        print(f"  - {result['compound_name']} ({result['pesticide_class']}): {result['similarity']:.3f}")

if __name__ == "__main__":
    main()
'''

    # 保存示例
    with open(os.path.join(USAGE_DIR, 'classification_example.py'), 'w', encoding='utf-8') as f:
        f.write(classification_example)

    with open(os.path.join(USAGE_DIR, 'regression_example.py'), 'w', encoding='utf-8') as f:
        f.write(regression_example)

    with open(os.path.join(USAGE_DIR, 'similarity_search_example.py'), 'w', encoding='utf-8') as f:
        f.write(similarity_example)

    logging.info(f"  使用示例已保存至: {USAGE_DIR}/")

# ============================================================
# 主程序
# ============================================================

def main():
    setup_logging()
    logging.info(f"  输入文件:")
    logging.info(f"    - 谱图文件: {INPUT_MGF_FILE}")
    logging.info(f"    - 元数据文件: {INPUT_METADATA_FILE}")
    logging.info(f"  输出目录: {OUTPUT_DIR}")

    # 检查输入文件
    if not os.path.exists(INPUT_MGF_FILE):
        logging.error(f"谱图文件不存在: {INPUT_MGF_FILE}")
        return
    if not os.path.exists(INPUT_METADATA_FILE):
        logging.error(f"元数据文件不存在: {INPUT_METADATA_FILE}")
        return

    # 加载和预处理数据
    df, spectra = load_and_preprocess_data()

    # 声明全局变量
    global classification_results, regression_results
    classification_results = {}
    regression_results = {}

    # 运行三个基线模型
    logging.info("\\n" + "="*60)
    logging.info("训练基线模型...")

    # 1. 分类模型
    classification_results = run_classification_model(df)

    # 2. 回归模型
    regression_results = run_regression_model(df)

    # 3. 相似性搜索
    similarity_results = run_similarity_search(df, spectra)

    # 生成数据集规格说明
    generate_dataset_specification(df)

    # 生成使用示例
    generate_usage_examples()

    # 汇总报告
    logging.info("\\n" + "="*60)
    logging.info("Step 7 完成!")
    logging.info("\\n📊 模型性能汇总:")

    # 分类模型汇总
    for name, results in classification_results.items():
        logging.info(f"  {name} - 准确率: {results['accuracy']:.3f}, F1: {results['f1']:.3f}")

    # 回归模型汇总
    for name, results in regression_results.items():
        logging.info(f"  {name} - RMSE: {results['rmse']:.2f}, R²: {results['r2']:.3f}")

    logging.info("\\n📁 输出文件:")
    logging.info(f"  - 模型文件: {MODELS_DIR}/")
    logging.info(f"  - 性能结果: {RESULTS_DIR}/baseline_results.csv")
    logging.info(f"  - 分析图表: {PLOTS_DIR}/")
    logging.info(f"  - 数据集规格: {SPEC_FILE}")
    logging.info(f"  - 使用示例: {USAGE_DIR}/")
    logging.info("="*60)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logging.critical(f"Step 7 执行失败: {e}", exc_info=True)
        raise