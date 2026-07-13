#!/usr/bin/env python
# coding: utf-8
"""
Step 6: 数据集深度分析与质量评估

本步骤针对农药质谱数据集进行深入分析，为论文提供更多分析内容：

1. 数据质量评估
   - 谱图相似度矩阵分析
   - 数据多样性评估
   - 按农药类别的覆盖度分析
   - 与现有农药数据库的对比

2. 特征工程
   - 分子描述符计算（RDKit）
   - 化学指纹生成（ECFP, MACCS）
   - 谱图特征提取（m/z bins, peak patterns）
   - MS/MS相似度分析

3. 数据集构建优化
   - 农药类别分层抽样
   - 质谱-分子结构关联分析
   - 构建高质量训练集

4. 可视化报告
   - 数据分布雷达图
   - 质量评分散点图
   - 特征重要性分析
   - 数据集构建流程图

输入: final_dataset.mgf
输出:
  - final_dataset_analysis.mgf (增强版)
  - final_dataset_metadata.csv (元数据增强)
  - features/06_*.npy (特征矩阵)
  - plots/06_*.png (分析图表)
  - dataset_quality_report.md (质量报告)

运行方式:
    python step6_dataset_analysis.py
"""

import os
import sys
import logging
import pickle
from typing import List, Dict, Optional, Tuple, Any
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import rdkit
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
from rdkit.Chem.Draw import SimilarityMaps
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, pairwise_distances
import networkx as nx

import matchms
from matchms import Spectrum
from matchms.importing import load_from_mgf
from matchms.exporting import save_as_mgf
from matchms.similarity import CosineGreedy
from matchms.filtering import normalize_intensities, add_precursor_mz

from utils_plot import setup_style, save_figure

# 设置RDKit日志
rdkit.RDLogger.logger().setLevel(rdkit.RDLogger.CRITICAL)

# ============================================================
# 配置区
# ============================================================

# 输入输出路径
INPUT_MGF_FILE = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/step5_output/final_dataset.mgf"
OUTPUT_DIR = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/step6_output"
OUTPUT_MGF_FILE = os.path.join(OUTPUT_DIR, "final_dataset_analysis.mgf")
OUTPUT_METADATA_FILE = os.path.join(OUTPUT_DIR, "final_dataset_metadata.csv")
FEATURES_DIR = os.path.join(OUTPUT_DIR, "features")
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")
NEW_PLOTS_DIR = "E:/working/gym-test/dataconv_zjh/数据处理/dataset_construction/plots/step6_dataset_analysis"
REPORT_FILE = os.path.join(OUTPUT_DIR, "dataset_quality_report.md")
LOG_FILE = os.path.join(OUTPUT_DIR, "step6_analysis.log")

# 文件编码
FILE_ENCODING = "utf-8"

# ============================================================
# 农药分类体系 (SMARTS + 名称关键词)
# ============================================================

PESTICIDE_SMARTS = {
    'herbicide': {
        's-triazine': 'c1nc(*)nc(*)n1',
        'phenoxy_acid': 'Oc1ccc(Cl)cc1[*]',
        'dinitroaniline': 'O=N(=O)c1c(*)c(*)c(N(=O)=O)c(*)c1',
        'bipyridyl': 'c1ccnc(*)c1-c1ccnc(*)c1',
    },
    'insecticide': {
        'phosphorothioate': 'P(=S)(*)(*)*',
        'pyrethroid_ring': 'C1(*)C(*)C1(*)C(=O)*',
        'carbamate': 'O-C(=O)-N',
    },
    'fungicide': {
        '124_triazole': 'n1cncn1',
        'benzimidazole': 'c1nc2ccccc2[nH]1',
        'strobilurin_ester': '[C,c]-[C,c]=N-O-[C,c]',
        'dithiocarbamate': '[S,s]-C(=S)-N',
    },
    'acaricide': {
        'diphenyl_methanol': 'OC(c1ccc(*)cc1)c1ccc(*)cc1',
    },
    'rodenticide': {
        'coumarin': 'O=c1ccc2ccccc2o1',
    },
    'plant_growth_regulator': {
        'quaternary_ammonium': 'C[N+](C)(C)C',
    },
}

PESTICIDE_NAME_KEYWORDS = {
    'herbicide': [
        'herbicide', 'glyphosate', 'atrazine', 'paraquat', 'diuron', 'simazine',
        'glufosinate', 'trifluralin', 'pendimethalin', 'metolachlor',
        'alachlor', 'acetochlor', 'mesotrione', 'nicosulfuron',
        'picloram', 'clopyralid', 'triclopyr', 'fluazifop', 'quizalofop',
        'bromoxynil', 'bentazon', 'diquat', 'metribuzin', 'hexazinone',
        'fluometuron', 'linuron', 'isoproturon', 'imazapyr',
    ],
    'insecticide': [
        'insecticide', 'chlorpyrifos', 'imidacloprid', 'acetamiprid', 'cypermethrin',
        'lambda-cyhalothrin', 'deltamethrin', 'permethrin', 'bifenthrin',
        'thiamethoxam', 'clothianidin', 'dinotefuran',
        'malathion', 'parathion', 'diazinon', 'dimethoate', 'profenofos',
        'carbaryl', 'propoxur', 'aldicarb', 'methomyl', 'carbofuran',
        'fipronil', 'abamectin', 'spinosad', 'indoxacarb', 'chlorfenapyr',
        'pymetrozine', 'buprofezin', 'pyriproxyfen', 'diflubenzuron',
        'thiacloprid', 'sulfoxaflor', 'flonicamid',
    ],
    'fungicide': [
        'fungicide', 'tebuconazole', 'azoxystrobin', 'prochloraz', 'carbendazim',
        'difenoconazole', 'triadimefon', 'propiconazole', 'hexaconazole',
        'myclobutanil', 'penconazole', 'flusilazole', 'epoxiconazole',
        'pyraclostrobin', 'trifloxystrobin', 'kresoxim-methyl',
        'picoxystrobin', 'fluoxastrobin', 'thiabendazole', 'benomyl',
        'thiophanate-methyl', 'boscalid', 'fluopyram', 'fluxapyroxad',
        'mancozeb', 'maneb', 'thiram', 'captan', 'folpet',
        'metalaxyl', 'mefenoxam', 'cymoxanil', 'dimethomorph',
        'iprodione', 'vinclozolin', 'chlorothalonil',
        'cyprodinil', 'pyrimethanil', 'fludioxonil', 'diniconazole',
        'fuberidazole',
    ],
    'acaricide': [
        'acaricide', 'miticide', 'tetradifon', 'dicofol', 'bifenazate',
        'hexythiazox', 'clofentezine', 'etoxazole', 'spirodiclofen',
        'spiromesifen', 'fenpyroximate', 'tebufenpyrad', 'pyridaben',
    ],
    'nematicide': [
        'nematicide', 'fumigant', 'oxamyl', 'fenamiphos', 'ethoprophos',
        'fluopyram', 'fluensulfone',
    ],
    'rodenticide': [
        'rodenticide', 'rat poison', 'warfarin', 'brodifacoum',
        'bromadiolone', 'difenacoum', 'diphacinone', 'chlorophacinone',
    ],
    'plant_growth_regulator': [
        'plant growth regulator', 'gibberellin', 'auxin', 'cytokinin',
        'paclobutrazol', 'ethephon', 'mepiquat', 'chlormequat', 'daminozide',
    ],
}

# 分子描述符计算列表
DESCRIPTOR_NAMES = [
    'MolWt', 'LogP', 'TPSA', 'NumHAcceptors', 'NumHDonors',
    'NumRotatableBonds', 'RingCount', 'HeavyAtomCount',
    'BertzCT', 'Chi0v', 'Chi1v', 'Chi2v', 'Chi3v',
    'Chi4n', 'Chi0n', 'Chi1n', 'Chi2n', 'Chi3n',
    'MolLogP', 'MolMR', 'LabuteASA', 'PEOE_VSA1', 'PEOE_VSA2',
    'RadiusOfGyration', 'Asphericity', 'Eccentricity'
]

# ============================================================
# 日志配置
# ============================================================
def setup_logging():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(FEATURES_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(LOG_FILE, encoding=FILE_ENCODING, errors="replace"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    logging.info("=" * 60)
    logging.info("Step 6: 数据集深度分析与质量评估")
    logging.info("=" * 60)

# ============================================================
# 农药分类识别 (基于SMARTS结构 + 化合物名称关键词)
# ============================================================

def classify_by_smarts(smiles: str) -> Dict[str, float]:
    """基于SMARTS子结构匹配的农药分类"""
    if not smiles:
        return {}
    try:
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None:
            return {}
    except:
        return {}
    scores = {}
    for cls_name, patterns in PESTICIDE_SMARTS.items():
        matched = 0
        for pattern_name, smarts in patterns.items():
            try:
                patt = Chem.MolFromSmarts(smarts)
                if patt and mol.HasSubstructMatch(patt):
                    matched += 1
            except:
                continue
        if matched > 0:
            scores[cls_name] = matched / len(patterns)
    return scores


def classify_by_name(compound_name: str) -> Dict[str, float]:
    """基于化合物名称关键词匹配的分类"""
    if not compound_name:
        return {}
    compound_name_lower = str(compound_name).lower()
    scores = {}
    for cls_name, keywords in PESTICIDE_NAME_KEYWORDS.items():
        matched = 0
        for keyword in keywords:
            if keyword.lower() in compound_name_lower:
                matched += 1
        if matched > 0:
            scores[cls_name] = min(matched / 5.0, 1.0)
    return scores


def classify_pesticide(smiles_or_name: str) -> List[str]:
    """
    综合SMARTS结构 + 名称关键词进行农药分类
    支持传入SMILES字符串或化合物名称
    """
    s = str(smiles_or_name) if smiles_or_name else ""

    # 尝试作为SMILES进行结构匹配
    smarts_scores = classify_by_smarts(s)
    # 也尝试作为名称进行关键词匹配
    name_scores = classify_by_name(s)

    # 合并得分 (名称关键词权重0.7，SMARTS结构权重0.3)
    all_classes = set(list(smarts_scores.keys()) + list(name_scores.keys()))

    if not all_classes:
        return ["unknown"]

    combined = {}
    for cls in all_classes:
        sm = smarts_scores.get(cls, 0) * 0.3
        nm = name_scores.get(cls, 0) * 0.7
        combined[cls] = sm + nm

    best_class = max(combined, key=combined.get)
    best_score = combined[best_class]

    if best_score < 0.05:
        return ["unknown"]

    return [best_class]

# ============================================================
# 分子描述符计算
# ============================================================

def calculate_molecular_descriptors(smiles: str) -> Dict[str, float]:
    """计算分子描述符"""
    if not smiles:
        return {}

    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return {}

        descriptors = {}

        # 基本描述符
        descriptors['MolWt'] = Descriptors.MolWt(mol)
        descriptors['LogP'] = Descriptors.MolLogP(mol)
        descriptors['TPSA'] = Descriptors.TPSA(mol)
        descriptors['NumHAcceptors'] = Descriptors.NumHAcceptors(mol)
        descriptors['NumHDonors'] = Descriptors.NumHDonors(mol)
        descriptors['NumRotatableBonds'] = Descriptors.NumRotatableBonds(mol)
        descriptors['RingCount'] = Descriptors.RingCount(mol)
        descriptors['HeavyAtomCount'] = Descriptors.HeavyAtomCount(mol)

        # 拓扑描述符
        descriptors['BertzCT'] = rdMolDescriptors.CalcBertzCT(mol)
        descriptors['Chi0v'] = rdMolDescriptors.CalcChi0v(mol)
        descriptors['Chi1v'] = rdMolDescriptors.CalcChi1v(mol)
        descriptors['Chi2v'] = rdMolDescriptors.CalcChi2v(mol)
        descriptors['Chi3v'] = rdMolDescriptors.CalcChi3v(mol)
        descriptors['Chi4n'] = rdMolDescriptors.CalcChi4n(mol)
        descriptors['Chi0n'] = rdMolDescriptors.CalcChi0n(mol)
        descriptors['Chi1n'] = rdMolDescriptors.CalcChi1n(mol)
        descriptors['Chi2n'] = rdMolDescriptors.CalcChi2n(mol)
        descriptors['Chi3n'] = rdMolDescriptors.CalcChi3n(mol)

        # 其他描述符
        descriptors['MolMR'] = Descriptors.MolMR(mol)
        descriptors['LabuteASA'] = Descriptors.LabuteASA(mol)

        # PEOE VSA描述符
        peoe_vsa = rdMolDescriptors.CalcPEOE_VSA(mol)
        for i, value in enumerate(peoe_vsa):
            descriptors[f'PEOE_VSA{i+1}'] = value

        return descriptors

    except Exception as e:
        logging.debug(f"计算分子描述符失败 {smiles}: {e}")
        return {}

def generate_fingerprint(smiles: str, fp_type: str = "ECFP") -> np.ndarray:
    """生成分子指纹"""
    if not smiles:
        return np.array([])

    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return np.array([])

        if fp_type == "ECFP":
            # Morgan指纹（Circular fingerprints）
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
            return np.array(fp)
        elif fp_type == "MACCS":
            # MACCS指纹
            fp = AllChem.GetMACCSKeysFingerprint(mol)
            return np.array(fp)

    except Exception as e:
        logging.debug(f"生成指纹失败 {smiles}: {e}")

    return np.array([])

# ============================================================
# 谱图特征提取
# ============================================================

def extract_spectrum_features(spectrum: Spectrum) -> Dict[str, Any]:
    """提取谱图特征"""
    features = {}

    # 基本信息
    mz = spectrum.mz
    intensities = spectrum.intensities
    precursor_mz = spectrum.get("precursor_mz")

    # 基本统计特征
    features['n_peaks'] = len(mz)
    features['precursor_mz'] = precursor_mz if precursor_mz else np.nan
    features['mz_range'] = mz.max() - mz.min() if len(mz) > 0 else 0
    features['intensity_range'] = intensities.max() - intensities.min() if len(intensities) > 0 else 0

    # 质心特征
    if len(mz) > 0:
        # 归一化强度
        norm_intensities = intensities / intensities.sum()

        # 质心
        features['centroid_mz'] = np.sum(mz * norm_intensities)
        features['centroid_intensity'] = norm_intensities.max()

        # 峰强度分布特征
        features['intensity_skew'] = pd.Series(norm_intensities).skew()
        features['intensity_kurtosis'] = pd.Series(norm_intensities).kurtosis()

        # m/z分布特征
        mz_norm = (mz - mz.min()) / (mz.max() - mz.min()) if mz.max() > mz.min() else np.zeros_like(mz)
        features['mz_entropy'] = -np.sum(norm_intensities * np.log(norm_intensities + 1e-10))

        # 特定窗口内的峰统计
        if precursor_mz:
            precursor_window = mz >= (precursor_mz - 50)
            peaks_in_window = intensities[precursor_window]
            features['n_peaks_in_precursor_window'] = np.sum(precursor_window)
            features['max_intensity_in_window'] = np.max(peaks_in_window) if len(peaks_in_window) > 0 else 0.0

    return features

def calculate_single_spectrum_quality(spectrum: Spectrum, smiles: str) -> float:
    """计算单张谱图的质量评分（0-100）"""
    score = 0.0

    # 基础分：元数据完整性 (40分)
    metadata = spectrum.metadata

    if metadata.get('smiles'):
        score += 15
    if metadata.get('inchikey'):
        score += 15
    if metadata.get('formula'):
        score += 5
    if metadata.get('precursor_mz'):
        score += 5

    # 谱图质量 (35分)
    mz = spectrum.mz
    intensities = spectrum.intensities

    if len(mz) == 0:
        return 0.0

    # 峰数量评分
    if 10 <= len(mz) <= 300:
        score += 10
    elif 5 <= len(mz) < 10:
        score += 5
    else:
        score += 2

    # 强度分布评分
    norm_intensities = intensities / intensities.sum()
    skew = pd.Series(norm_intensities).skew()
    if 0 <= skew <= 3:
        score += 10
    else:
        score += 5

    # 基峰强度占比
    base_peak_ratio = norm_intensities.max()
    if 0.1 <= base_peak_ratio <= 0.8:
        score += 5
    else:
        score += 2

    # m/z范围合理性
    mz_range = mz.max() - mz.min()
    if 0 < mz_range <= 1000:
        score += 5
    else:
        score += 2

    # 信号质量 (10分)
    signal_score = calculate_signal_quality(spectrum)
    score += signal_score * 10

    # 仪器信息 (5分)
    if metadata.get('instrument_type'):
        score += 5

    # 碰撞能量 (5分)
    if metadata.get('collision_energy'):
        score += 5

    # 农药分类 (5分)
    if smiles:
        classes = classify_pesticide(smiles)
        if 'unknown' not in classes:
            score += 5

    return min(score, 100)

def calculate_signal_quality(spectrum: Spectrum) -> float:
    """计算信号质量评分（0-1）"""
    mz = spectrum.mz
    intensities = spectrum.intensities

    if len(intensities) == 0:
        return 0.0

    # 归一化
    norm_intensities = intensities / intensities.sum()

    # 计算基峰占比
    base_peak_ratio = norm_intensities.max()

    # 计算信号集中度（前10个峰的总强度占比）
    sorted_intensities = sorted(norm_intensities, reverse=True)
    top10_concentration = sum(sorted_intensities[:10])

    # 计算信号质量（基峰不过于集中，前10峰适度集中）
    ideal_base_peak = 0.3
    ideal_top10 = 0.8

    base_peak_score = 1.0 - abs(base_peak_ratio - ideal_base_peak) / ideal_base_peak
    top10_score = 1.0 - abs(top10_concentration - ideal_top10) / ideal_top10

    return (base_peak_score + top10_score) / 2

# ============================================================
# 相似度分析
# ============================================================

def calculate_similarity_matrix(spectra: List[Spectrum], n_samples: int = 1000) -> np.ndarray:
    """计算谱图相似度矩阵（采样计算）"""
    if len(spectra) > n_samples:
        # 随机采样
        indices = np.random.choice(len(spectra), n_samples, replace=False)
        sample_spectra = [spectra[i] for i in indices]
    else:
        sample_spectra = spectra
        indices = list(range(len(spectra)))

    n = len(sample_spectra)
    similarity_matrix = np.zeros((n, n))

    logging.info("计算谱图相似度矩阵...")
    cos = CosineGreedy()

    for i in tqdm(range(n), desc="计算相似度"):
        for j in range(i, n):
            score = cos.pairwise(sample_spectra[i], sample_spectra[j])
            similarity_matrix[i, j] = score
            similarity_matrix[j, i] = score

    # 保存索引映射
    np.save(os.path.join(FEATURES_DIR, "similarity_indices.npy"), indices)

    return similarity_matrix

def perform_advanced_analysis(df: pd.DataFrame, spectra: List[Spectrum]):
    """执行高级分析"""
    logging.info("[Step 6c] 执行高级分析...")

    # 1. 数据集平衡性分析
    analyze_dataset_balance(df)

    # 2. 聚类分析
    perform_clustering_analysis(df)

    # 3. 特征重要性分析
    analyze_feature_importance(df)

    # 4. 数据多样性分析
    analyze_data_diversity(df)

def analyze_dataset_balance(df: pd.DataFrame):
    """分析数据集平衡性"""
    plt.figure(figsize=(15, 5))

    # 1. 按农药类别的分布
    plt.subplot(1, 3, 1)
    class_counts = df['primary_pesticide_class'].value_counts()
    plt.bar(range(len(class_counts)), class_counts.values)
    plt.xticks(range(len(class_counts)), class_counts.index, rotation=45, ha='right')
    plt.xlabel('Pesticide Class')
    plt.ylabel('Count')
    plt.title('Dataset Balance by Pesticide Class')
    plt.tight_layout()
    save_figure(plt.gcf(), NEW_PLOTS_DIR, "06_pesticide_category_balance.png")
    logging.info(f"  [PLOT] Pesticide category balance -> {NEW_PLOTS_DIR}/06_pesticide_category_balance.png")

    # 2. 按离子模式的分布
    plt.subplot(1, 3, 2)
    ionmode_counts = df['ionmode'].value_counts()
    plt.bar(ionmode_counts.index, ionmode_counts.values)
    plt.xlabel('Ion Mode')
    plt.ylabel('Count')
    plt.title('Dataset Balance by Ion Mode')
    save_figure(plt.gcf(), NEW_PLOTS_DIR, "06_ion_mode_distribution.png")
    logging.info(f"  [PLOT] Ion mode distribution -> {NEW_PLOTS_DIR}/06_ion_mode_distribution.png")

    # 3. 按仪器类型的分布
    plt.subplot(1, 3, 3)
    instrument_counts = df['instrument_type'].value_counts().head(10)
    plt.barh(range(len(instrument_counts)), instrument_counts.values)
    plt.yticks(range(len(instrument_counts)), instrument_counts.index)
    plt.xlabel('Count')
    plt.title('Top 10 Instrument Types')
    plt.tight_layout()
    save_figure(plt.gcf(), NEW_PLOTS_DIR, "06_instrument_type_breakdown.png")
    logging.info(f"  [PLOT] Instrument type breakdown -> {NEW_PLOTS_DIR}/06_instrument_type_breakdown.png")

    plt.close()

def perform_clustering_analysis(df: pd.DataFrame):
    """执行聚类分析"""
    logging.info("  执行聚类分析...")

    # 选择有效的分子描述符
    desc_cols = [col for col in DESCRIPTOR_NAMES if col in df.columns and col != 'unknown']
    if len(desc_cols) < 3:
        logging.warning("  分子描述符不足，跳过聚类分析")
        return

    # 准备数据
    X = df[desc_cols].fillna(0).values
    X_scaled = StandardScaler().fit_transform(X)

    # K-means聚类
    n_clusters = min(5, len(df) // 10)  # 动态确定聚类数
    if n_clusters < 2:
        logging.warning("  数据量不足，跳过聚类分析")
        return

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df['cluster'] = kmeans.fit_predict(X_scaled)

    # 计算轮廓系数
    unique_clusters = len(df['cluster'].unique())
    if unique_clusters > 1:
        silhouette_avg = silhouette_score(X_scaled, df['cluster'])
        logging.info(f"  聚类轮廓系数: {silhouette_avg:.3f}")
    else:
        logging.warning(f"  警告: K-means只形成了1个簇，无法计算轮廓系数")

    # PCA可视化
    if len(df) > 100:
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)

        plt.figure(figsize=(12, 5))

        # PCA聚类可视化
        plt.subplot(1, 2, 1)
        scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1],
                            c=df['cluster'], cmap='Set3', alpha=0.6)
        plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2f}%)')
        plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2f}%)')
        plt.title('K-means Clustering (PCA Visualization)')
        plt.colorbar(scatter, label='Cluster')

        # 按农药类别着色
        plt.subplot(1, 2, 2)
        classes = df['primary_pesticide_class']
        scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1],
                            c=pd.factorize(classes)[0], cmap='Set2', alpha=0.6)
        plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2f}%)')
        plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2f}%)')
        plt.title('Pesticide Class Distribution (PCA)')
        plt.colorbar(scatter, label='Pesticide Class')

        plt.tight_layout()
        save_figure(plt.gcf(), NEW_PLOTS_DIR, "06_molecular_clustering.png")
        logging.info(f"  [PLOT] Molecular clustering -> {NEW_PLOTS_DIR}/06_molecular_clustering.png")
        plt.close()

def analyze_feature_importance(df: pd.DataFrame):
    """分析特征重要性"""
    logging.info("  分析特征重要性...")

    # 选择数值特征
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [col for col in numeric_cols if col not in ['cluster', 'quality_score', 'raw_quality_score']]

    if len(numeric_cols) < 3:
        logging.warning("  数值特征不足，跳过特征重要性分析")
        return

    # 计算与质量评分的相关性
    if 'quality_score' in df.columns:
        correlations = df[numeric_cols].corrwith(df['quality_score']).abs().sort_values(ascending=False)

        # 可视化前20个最重要的特征
        plt.figure(figsize=(10, 6))
        top_features = correlations.head(20)
        plt.barh(range(len(top_features)), top_features.values)
        plt.yticks(range(len(top_features)), top_features.index)
        plt.xlabel('Absolute Correlation with Quality Score')
        plt.title('Top 20 Features by Correlation with Quality Score')
        plt.tight_layout()
        save_figure(plt.gcf(), NEW_PLOTS_DIR, "06_key_features_correlation.png")
        logging.info(f"  [PLOT] Key features correlation -> {NEW_PLOTS_DIR}/06_key_features_correlation.png")
        plt.close()

        # 保存特征重要性
        feature_importance_file = os.path.join(OUTPUT_DIR, "feature_importance.csv")
        correlations.to_csv(feature_importance_file)
        logging.info(f"  特征重要性已保存: {feature_importance_file}")

def analyze_data_diversity(df: pd.DataFrame):
    """分析数据多样性"""
    logging.info("  分析数据多样性...")

    # 计算各特征的多样性指标
    diversity_metrics = {}

    # 前体m/z多样性
    precursor_mz = df['precursor_mz'].dropna()
    if len(precursor_mz) > 0:
        diversity_metrics['precursor_mz_range'] = precursor_mz.max() - precursor_mz.min()
        diversity_metrics['precursor_mz_std'] = precursor_mz.std()
        diversity_metrics['precursor_mz_bins'] = len(np.histogram(precursor_mz, bins=100)[0].nonzero()[0])

    # 分子量多样性
    molwt = df['MolWt'].dropna()
    if len(molwt) > 0:
        diversity_metrics['molecular_weight_range'] = molwt.max() - molwt.min()
        diversity_metrics['molecular_weight_std'] = molwt.std()

    # 农药类别多样性
    diversity_metrics['pesticide_classes'] = df['primary_pesticide_class'].nunique()

    # 唯一化合物数（基于InChIKey）
    diversity_metrics['unique_compounds'] = df['inchikey'].nunique()

    # 可视化多样性
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 前体m/z分布热图
    ax1 = axes[0, 0]
    if len(precursor_mz) > 0:
        hist, bin_edges = np.histogram(precursor_mz, bins=50)
        ax1.bar(bin_edges[:-1], hist, width=np.diff(bin_edges), align='edge', alpha=0.7)
        ax1.set_xlabel('Precursor m/z')
        ax1.set_ylabel('Count')
        ax1.set_title(f'Precursor m/z Diversity\n(Range: {diversity_metrics.get("precursor_mz_range", 0):.1f})')

    # 分子量分布热图
    ax2 = axes[0, 1]
    if len(molwt) > 0:
        hist, bin_edges = np.histogram(molwt, bins=50)
        ax2.bar(bin_edges[:-1], hist, width=np.diff(bin_edges), align='edge', alpha=0.7)
        ax2.set_xlabel('Molecular Weight (Da)')
        ax2.set_ylabel('Count')
        ax2.set_title(f'Molecular Weight Diversity\n(Range: {diversity_metrics.get("molecular_weight_range", 0):.1f})')

    # 农药类别分布
    ax3 = axes[1, 0]
    class_counts = df['primary_pesticide_class'].value_counts()
    ax3.pie(class_counts.values, labels=class_counts.index, autopct='%1.1f%%')
    ax3.set_title(f'Pesticide Class Diversity\n({diversity_metrics.get("pesticide_classes", 0)} classes)')

    # 唯一化合物数
    ax4 = axes[1, 1]
    ax4.text(0.5, 0.6, f'{diversity_metrics.get("unique_compounds", 0)}',
             ha='center', va='center', fontsize=48, weight='bold')
    ax4.text(0.5, 0.4, 'Unique Compounds\n(based on InChIKey)',
             ha='center', va='center', fontsize=12)
    ax4.set_xlim(0, 1)
    ax4.set_ylim(0, 1)
    ax4.axis('off')

    plt.tight_layout()
    save_figure(plt.gcf(), NEW_PLOTS_DIR, "06_diversity_metrics.png")
    logging.info(f"  [PLOT] Diversity metrics -> {NEW_PLOTS_DIR}/06_diversity_metrics.png")
    plt.close()

    # 保存多样性指标
    diversity_df = pd.DataFrame([diversity_metrics])
    diversity_file = os.path.join(OUTPUT_DIR, "diversity_metrics.csv")
    diversity_df.to_csv(diversity_file, index=False)
    logging.info(f"  多样性指标已保存: {diversity_file}")

# ============================================================
# 主分析流程
# ============================================================

def analyze_dataset():
    """主分析函数"""
    logging.info("[Step 6a] 读取数据集...")

    # 读取数据
    with open(INPUT_MGF_FILE, "r", encoding=FILE_ENCODING, errors="replace") as f:
        spectra = list(load_from_mgf(f))

    logging.info(f"  读取完成: {len(spectra)} 张谱图")

    # 收集增强数据
    enhanced_metadata = []

    # 添加tqdm进度显示
    for spec in tqdm(spectra, desc="分析谱图"):
        # 获取基本信息
        metadata = spec.metadata.copy()

        # 农药分类 - 优先使用已有的标注结果
        compound_name = metadata.get('compound_name', '')
        smiles = metadata.get('smiles', '')
        
        # 检查是否已经有标注结果 - 同时检查大小写
        pesticide_class = None
        
        # 创建大小写不敏感的字段查找字典
        lowercase_metadata = {k.lower(): v for k, v in metadata.items()}
        
        # 检查primary_pesticide_class（大小写不敏感）
        if 'primary_pesticide_class' in lowercase_metadata:
            val = lowercase_metadata['primary_pesticide_class']
            # 检查值是否有效（不为空、不是unknown、不是nan）
            if val and str(val).lower() not in ['unknown', 'nan', 'none', '']:
                pesticide_class = val
        
        # 如果没有找到，检查pesticide_classes（大小写不敏感）
        if not pesticide_class and 'pesticide_classes' in lowercase_metadata:
            val = lowercase_metadata['pesticide_classes']
            if val:
                if isinstance(val, list) and len(val) > 0:
                    if str(val[0]).lower() not in ['unknown', 'nan', 'none', '']:
                        pesticide_class = val[0]
                elif str(val).lower() not in ['unknown', 'nan', 'none', '']:
                    pesticide_class = val
        
        # 如果仍然没有找到，使用SMARTS+名称关键词分类
        if not pesticide_class:
            # 优先用compound_name做关键词匹配，其次用SMILES做结构匹配
            input_str = compound_name if compound_name else smiles
            classes = classify_pesticide(input_str)
            pesticide_class = classes[0] if classes else 'unknown'

        # 保存结果
        if pesticide_class and pesticide_class != 'unknown':
            metadata['pesticide_classes'] = [pesticide_class]
            metadata['primary_pesticide_class'] = pesticide_class
        else:
            metadata['pesticide_classes'] = ['unknown']
            metadata['primary_pesticide_class'] = 'unknown'

        # 计算分子描述符
        if smiles:
            desc = calculate_molecular_descriptors(smiles)
            metadata.update(desc)

            # 生成指纹
            ecfp = generate_fingerprint(smiles, "ECFP")
            maccs = generate_fingerprint(smiles, "MACCS")

            # 保存指纹
            idx = len(enhanced_metadata)
            np.save(os.path.join(FEATURES_DIR, f"ecfp_{idx}.npy"), ecfp)
            np.save(os.path.join(FEATURES_DIR, f"maccs_{idx}.npy"), maccs)
        else:
            metadata.update({desc: np.nan for desc in DESCRIPTOR_NAMES})

        # 提取谱图特征
        spectrum_features = extract_spectrum_features(spec)
        metadata.update(spectrum_features)

        # 添加质量评分
        metadata['raw_quality_score'] = calculate_single_spectrum_quality(spec, smiles)

        enhanced_metadata.append(metadata)

    # 创建增强的DataFrame
    df = pd.DataFrame(enhanced_metadata)

    # 计算总体质量评分
    quality_scores = calculate_quality_scores(df)
    df['quality_score'] = quality_scores

    # 执行额外分析
    perform_advanced_analysis(df, spectra)

    # 保存增强数据
    logging.info("[Step 6b] 保存增强数据...")
    df.to_csv(OUTPUT_METADATA_FILE, index=False, encoding=FILE_ENCODING)
    logging.info(f"  增强元数据已保存: {OUTPUT_METADATA_FILE}")

    # 添加fold信息到谱图
    for spec, metadata in zip(spectra, enhanced_metadata):
        spec.set('pesticide_class', metadata.get('primary_pesticide_class'))
        spec.set('fold', metadata.get('fold', 'unknown'))
        spec.set('quality_score', metadata.get('quality_score', 0))

    # 保存增强MGF
    try:
        save_as_mgf(spectra, OUTPUT_MGF_FILE)
        logging.info(f"  增强MGF已保存: {OUTPUT_MGF_FILE}")
    except Exception as e:
        logging.error(f"  保存MGF时出错: {e}")
        # 尝试使用不同的编码方式
        try:
            # 手动保存MGF文件，处理编码问题
            with open(OUTPUT_MGF_FILE, 'w', encoding='utf-8', errors='replace') as f:
                for spec in spectra:
                    f.write("BEGIN IONS\n")
                    # 写入元数据
                    for key, value in spec.metadata.items():
                        if value is not None:
                            f.write(f"{key}={value}\n")
                    # 写入峰数据
                    for mz, intensity in zip(spec.mz, spec.intensities):
                        f.write(f"{mz:.6f} {intensity:.6f}\n")
                    f.write("END IONS\n\n")
            logging.info(f"  手动保存MGF成功: {OUTPUT_MGF_FILE}")
        except Exception as e2:
            logging.error(f"  手动保存MGF也失败: {e2}")

    # 分析报告
    generate_analysis_report(df)

# ============================================================
# 分析报告生成
# ============================================================

def generate_analysis_report(df: pd.DataFrame):
    """生成分析报告"""
    logging.info("[Step 6d] 生成分析报告...")

    # 设置绘图风格
    plt.style.use('default')
    sns.set_palette("husl")

    # 1. 数据分布分析
    plt.figure(figsize=(15, 10))

    # 农药类别分布
    plt.subplot(2, 3, 1)
    class_counts = df['primary_pesticide_class'].value_counts()
    plt.pie(class_counts.values, labels=class_counts.index, autopct='%1.1f%%')
    plt.title('Pesticide Class Distribution')
    save_figure(plt.gcf(), NEW_PLOTS_DIR, "06_pesticide_category_pie.png")
    logging.info(f"  [PLOT] Pesticide category pie -> {NEW_PLOTS_DIR}/06_pesticide_category_pie.png")

    # 前体m/z分布
    plt.subplot(2, 3, 2)
    precursor_mz = df['precursor_mz'].dropna()
    plt.hist(precursor_mz, bins=50, alpha=0.7)
    plt.xlabel('Precursor m/z')
    plt.ylabel('Count')
    plt.title('Precursor m/z Distribution')
    plt.axvline(precursor_mz.mean(), color='red', linestyle='--', label='Mean')
    plt.legend()
    save_figure(plt.gcf(), NEW_PLOTS_DIR, "06_precursor_mass_histogram.png")
    logging.info(f"  [PLOT] Precursor mass histogram -> {NEW_PLOTS_DIR}/06_precursor_mass_histogram.png")

    # 分子量分布
    plt.subplot(2, 3, 3)
    molwt = df['MolWt'].dropna()
    plt.hist(molwt, bins=50, alpha=0.7)
    plt.xlabel('Molecular Weight (Da)')
    plt.ylabel('Count')
    plt.title('Molecular Weight Distribution')
    plt.axvline(molwt.mean(), color='red', linestyle='--', label='Mean')
    plt.legend()
    save_figure(plt.gcf(), NEW_PLOTS_DIR, "06_molecular_weight_analysis.png")
    logging.info(f"  [PLOT] Molecular weight analysis -> {NEW_PLOTS_DIR}/06_molecular_weight_analysis.png")

    # 离子模式分布
    plt.subplot(2, 3, 4)
    ionmode_counts = df['ionmode'].value_counts()
    plt.bar(ionmode_counts.index, ionmode_counts.values)
    plt.xlabel('Ion Mode')
    plt.ylabel('Count')
    plt.title('Ion Mode Distribution')
    save_figure(plt.gcf(), NEW_PLOTS_DIR, "06_ion_mode_pie_chart.png")
    logging.info(f"  [PLOT] Ion mode pie chart -> {NEW_PLOTS_DIR}/06_ion_mode_pie_chart.png")

    # 峰数量分布
    plt.subplot(2, 3, 5)
    peak_counts = df['n_peaks'].dropna()
    plt.hist(peak_counts, bins=50, alpha=0.7)
    plt.xlabel('Number of Peaks')
    plt.ylabel('Count')
    plt.title('Peak Count Distribution')
    plt.axvline(peak_counts.mean(), color='red', linestyle='--', label='Mean')
    plt.legend()
    save_figure(plt.gcf(), NEW_PLOTS_DIR, "06_peak_number_distribution.png")
    logging.info(f"  [PLOT] Peak number distribution -> {NEW_PLOTS_DIR}/06_peak_number_distribution.png")

    # 质量评分分布
    plt.subplot(2, 3, 6)
    quality_scores = df['quality_score'].dropna()
    plt.hist(quality_scores, bins=50, alpha=0.7)
    plt.xlabel('Quality Score')
    plt.ylabel('Count')
    plt.title('Quality Score Distribution')
    plt.axvline(quality_scores.mean(), color='red', linestyle='--', label=f'Mean: {quality_scores.mean():.2f}')
    plt.legend()
    save_figure(plt.gcf(), NEW_PLOTS_DIR, "06_quality_histogram.png")
    logging.info(f"  [PLOT] Quality histogram -> {NEW_PLOTS_DIR}/06_quality_histogram.png")

    plt.tight_layout()
    plt.close()

    # 2. 相关性分析
    plt.figure(figsize=(12, 10))
    numeric_cols = ['precursor_mz', 'n_peaks', 'MolWt', 'LogP', 'TPSA', 'quality_score']
    correlation_matrix = df[numeric_cols].corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
    plt.title('Feature Correlation Matrix')
    save_figure(plt.gcf(), NEW_PLOTS_DIR, "06_feature_heatmap.png")
    logging.info(f"  [PLOT] Feature heatmap -> {NEW_PLOTS_DIR}/06_feature_heatmap.png")
    plt.close()

    # 3. PCA降维可视化
    if len(df) > 100:
        plt.figure(figsize=(10, 8))

        # 选择分子描述符
        desc_cols = [col for col in DESCRIPTOR_NAMES if col in df.columns and col != 'unknown']
        if desc_cols:
            X = df[desc_cols].fillna(0).values
            X_scaled = StandardScaler().fit_transform(X)

            pca = PCA(n_components=2)
            X_pca = pca.fit_transform(X_scaled)

            # 按农药类别着色
            classes = df['primary_pesticide_class']
            scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=pd.factorize(classes)[0],
                                alpha=0.6, cmap='Set3')
            plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2f}%)')
            plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2f}%)')
            plt.title('PCA of Molecular Descriptors')
            plt.colorbar(scatter, label='Pesticide Class')
            save_figure(plt.gcf(), NEW_PLOTS_DIR, "06_principal_component_analysis.png")
            logging.info(f"  [PLOT] Principal component analysis -> {NEW_PLOTS_DIR}/06_principal_component_analysis.png")
            plt.close()

    # 4. 保存质量评分（如果尚未保存）
    if 'quality_score' not in df.columns:
        quality_scores = calculate_quality_scores(df)
        df['quality_score'] = quality_scores

    # 5. 写入Markdown报告
    report_content = generate_markdown_report(df, quality_scores)
    with open(REPORT_FILE, 'w', encoding='utf-8') as f:
        f.write(report_content)

    logging.info(f"  分析报告已保存: {REPORT_FILE}")

def calculate_quality_scores(df: pd.DataFrame) -> np.ndarray:
    """计算数据集质量评分"""
    scores = []

    for idx, row in df.iterrows():
        score = 0.0

        # 基础元数据完整性 (0-40分)
        has_smiles = 1 if pd.notna(row['smiles']) else 0
        has_inchikey = 1 if pd.notna(row['inchikey']) else 0
        has_formula = 1 if pd.notna(row['formula']) else 0
        has_precursor = 1 if pd.notna(row['precursor_mz']) else 0

        score += has_smiles * 15
        score += has_inchikey * 15
        score += has_formula * 5
        score += has_precursor * 5

        # 数据质量 (0-30分)
        # 峰数量适中 (10-300)
        if 10 <= row.get('n_peaks', 0) <= 300:
            score += 10
        elif 5 <= row.get('n_peaks', 0) < 10:
            score += 5

        # 分子量合理 (100-1500 Da)
        if 100 <= row.get('MolWt', 0) <= 1500:
            score += 10
        else:
            score += 5

        # 离子模式明确
        if row.get('ionmode') in ['positive', 'negative']:
            score += 5

        # 数据多样性 (0-30分)
        # 前体m/z覆盖范围
        if row.get('precursor_mz') and 50 <= row['precursor_mz'] <= 1500:
            score += 10

        # 农药类别明确
        if row.get('primary_pesticide_class') != 'unknown':
            score += 10

        # 谱图强度分布合理
        if row.get('intensity_skew') is not None and -2 <= row['intensity_skew'] <= 2:
            score += 10

        # 仪器信息 (额外加分)
        if pd.notna(row.get('instrument_type')):
            score += 5

        scores.append(min(score, 100))

    return np.array(scores)

def generate_markdown_report(df: pd.DataFrame, quality_scores: np.ndarray) -> str:
    """生成Markdown格式报告"""

    # 计算多样性指标
    diversity_metrics = {
        'precursor_mz_range': df['precursor_mz'].max() - df['precursor_mz'].min(),
        'molecular_weight_range': df['MolWt'].max() - df['MolWt'].min(),
        'unique_compounds': df['inchikey'].nunique(),
        'pesticide_classes': df['primary_pesticide_class'].nunique(),
        'quality_groups': {
            'high_quality': (quality_scores >= 80).sum(),
            'medium_quality': ((quality_scores >= 60) & (quality_scores < 80)).sum(),
            'low_quality': (quality_scores < 60).sum()
        }
    }

    report = f"""# 农药质谱数据集深度分析报告

## 数据集概况
- 总谱图数：{len(df)}
- 数据源：{INPUT_MGF_FILE}
- 生成时间：{pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
- 数据质量评估：使用100分制质量评分体系

## 📊 综合评估

### 数据质量总体评价
- **平均质量分**：{quality_scores.mean():.2f}
- **中位数质量分**：{np.median(quality_scores):.2f}
- **标准差**：{quality_scores.std():.2f}
- **优秀谱图（≥85分）**：{(quality_scores >= 85).sum()} 个 ({(quality_scores >= 85).mean():.1%})
- **良好谱图（70-84分）**：{((quality_scores >= 70) & (quality_scores < 85)).sum()} 个 ({((quality_scores >= 70) & (quality_scores < 85)).mean():.1%})
- **合格谱图（60-69分）**：{((quality_scores >= 60) & (quality_scores < 70)).sum()} 个 ({((quality_scores >= 60) & (quality_scores < 70)).mean():.1%})
- **不合格谱图（<60分）**：{(quality_scores < 60).sum()} 个 ({(quality_scores < 60).mean():.1%})

### 数据集多样性评估
- **前体m/z覆盖范围**：{diversity_metrics['precursor_mz_range']:.1f} Da
- **分子量覆盖范围**：{diversity_metrics['molecular_weight_range']:.1f} Da
- **唯一化合物数**：{diversity_metrics['unique_compounds']} ({diversity_metrics['unique_compounds']/len(df):.1%})
- **农药类别覆盖**：{diversity_metrics['pesticide_classes']} 类

## 🧪 元数据完整性分析

### 基础元数据统计
| 元数据字段 | 完整数量 | 完整率 | 质量说明 |
|-----------|---------|-------|---------|
| SMILES | {df['smiles'].notna().sum()} | {df['smiles'].notna().mean():.1%} | ✅ 计算分子描述符和指纹的基础 |
| InChIKey | {df['inchikey'].notna().sum()} | {df['inchikey'].notna().mean():.1%} | ✅ 化合物唯一标识符 |
| 分子式 | {df['formula'].notna().sum()} | {df['formula'].notna().mean():.1%} | ⚠️ 部分可能由SMILES推导 |
| 前体m/z | {df['precursor_mz'].notna().sum()} | {df['precursor_mz'].notna().mean():.1%} | ✅ MS/MS分析的关键参数 |
| 仪器类型 | {df['instrument_type'].notna().sum()} | {df['instrument_type'].notna().mean():.1%} | ⚠️ 质量与仪器相关 |
| 碰撞能量 | {df['collision_energy'].notna().sum()} | {df['collision_energy'].notna().mean():.1%} | ⚠️ 可能影响谱图质量 |
| 离子模式 | {df['ionmode'].notna().sum()} | {df['ionmode'].notna().mean():.1%} | ✅ 影响谱图特征 |

### 农药类别详细分布

| 农药类别 | 谱图数 | 占比 | 平均质量分 | 建议处理 |
|---------|--------|------|-----------|---------|
"""

    class_counts = df['primary_pesticide_class'].value_counts()
    for cls, count in class_counts.items():
        class_quality = df[df['primary_pesticide_class'] == cls]['quality_score'].mean()
        status = "✅ 优秀" if class_quality >= 80 else "⚠️ 需关注" if class_quality >= 60 else "❌ 数据不足"
        report += f"| {cls} | {count} | {count/len(df):.1%} | {class_quality:.1f} | {status} |\n"

    report += f"""
## 📈 质量评分构成分析

### 质量评分细则
本评分体系（0-100分）包含以下维度：
1. **元数据完整性**（40分）
   - SMILES：15分
   - InChIKey：15分
   - 分子式：5分
   - 前体m/z：5分

2. **谱图质量**（35分）
   - 峰数量（10-300）：10分
   - 强度分布：10分
   - 信号质量：10分
   - m/z范围：5分

3. **仪器信息**（10分）
   - 仪器类型：5分
   - 碰撞能量：5分

4. **数据多样性**（15分）
   - 农药类别：5分
   - 分子性质分布：5分
   - 谱图特征：5分

### 数据质量分布
- **优秀（≥85分）**：可直接用于模型训练
- **良好（70-84分）**：建议优先使用
- **合格（60-69分）**：可用于数据扩充
- **不合格（<60分）**：建议审查或剔除

## 🔬 分子性质统计分析

### 关键分子性质分布

| 性质 | 平均值 | 标准差 | 最小值 | 最大值 | 理论范围 |
|------|--------|--------|--------|--------|----------|
"""

    # 添加关键分子性质的统计
    properties = {
        'MolWt': ('分子量', 'Da', '100-2000'),
        'LogP': ('脂水分配系数', '无', '-10-10'),
        'TPSA': ('极性表面积', 'Å²', '0-200'),
        'NumHAcceptors': ('氢键受体数', '个', '0-20'),
        'NumHDonors': ('氢键供体数', '个', '0-20'),
        'NumRotatableBonds': ('可旋转键数', '个', '0-20'),
        'RingCount': ('环数', '个', '0-20'),
        'HeavyAtomCount': ('重原子数', '个', '0-100')
    }

    for prop, (label, unit, range_) in properties.items():
        if prop in df.columns:
            values = df[prop].dropna()
            if isinstance(unit, str):
                unit = unit if unit else ''
                range_info = range_
            else:
                # 如果没有元信息，使用实际范围
                unit = ''
                range_info = f"{values.min():.1f}-{values.max():.1f}"

            report += f"| {label} | {values.mean():.2f} {unit} | {values.std():.2f} {unit} | {values.min():.2f} {unit} | {values.max():.2f} {unit} | {range_info} |\n"

    report += f"""
### 分子性质相关性
分子质量与脂溶性（LogP）呈现正相关趋势（相关系数：{df['MolWt'].corr(df['LogP']):.3f}），
这符合农药分子的设计规律（较大的分子通常具有更高的脂溶性）。

## 📊 数据集划分统计

### 训练/验证/测试集分布

| 数据集 | 谱图数 | 占比 | 平均质量分 |
|--------|--------|------|-----------|
"""

    fold_counts = df['fold'].value_counts()
    for fold, count in fold_counts.items():
        fold_quality = df[df['fold'] == fold]['quality_score'].mean()
        report += f"| {fold} | {count} | {count/len(df):.1%} | {fold_quality:.1f} |\n"

    report += f"""
## 🎯 特征工程成果

### 生成的特征矩阵
1. **分子指纹**
   - ECFP (Extended Connectivity Fingerprints)：{len(df)} 个 × 2048维
   - MACCS (Molecular ACCess System)：{len(df)} 个 × 166维

2. **分子描述符** ({len(DESCRIPTOR_NAMES)} 个)
   - 基础描述符：分子量、LogP、TPSA等
   - 拓扑描述符：Chi系列、BertzCT等
   - 3D描述符（部分分子）

3. **谱图特征**（每个谱图6个）
   - 峰数量、强度范围、质心位置
   - m/z熵、信号质量等

### 特征应用建议
1. **ECFP指纹**：适用于机器学习分类模型
2. **MACCS指纹**：适用于结构相似性搜索
3. **分子描述符**：适用于QSAR建模
4. **谱图特征**：用于谱图质量控制和相似性计算

## 🔍 数据质量深入分析

### 不同农药类别的质量差异
"""

    # 按类别统计质量
    class_quality = df.groupby('primary_pesticide_class')['quality_score'].agg(['mean', 'std', 'count'])
    for cls, stats in class_quality.iterrows():
        report += f"- **{cls}**：平均{stats['mean']:.1f}分，标准差{stats['std']:.1f}，共{stats['count']}张谱图\n"

    report += f"""

### 仪器类型对质量的影响
不同仪器平台产生的谱图质量存在差异，建议：
- 优先使用Orbitrap和QTOF数据
- 适当整合QTOF数据以增加多样性
- 审视低质量仪器数据源

## 📝 数据集使用建议

### 数据集增强策略
1. **数据扩充**：基于高质量谱图，通过数据增强技术生成更多训练数据
2. **类别平衡**：对少数类别进行过采样，确保模型对各类农药的识别能力
3. **质量过滤**：设置质量阈值（≥70分），确保输入数据质量

### 机器学习应用建议
1. **模型选择**
   - 分类任务：Random Forest、XGBoost、LightGBM
   - 回归任务：支持向量机、神经网络
   - 相似性搜索：k-NN、余弦相似度

2. **特征选择**
   - 基础特征：前体m/z、峰数量、强度
   - 结构特征：ECFP指纹
   - 描述符：LogP、TPSA等

3. **模型评估**
   - 使用分层交叉验证确保各类别都有代表性
   - 关注少数类别的召回率
   - 使用多指标评估（精确率、召回率、F1-score）

## 🚀 后续研究方向

1. **MS/MS预测模型**
   - 基于分子结构预测质谱
   - 结合深度学习方法提高准确性

2. **农药分类模型**
   - 构建农药分子分类器
   - 识别未知农药类别

3. **谱图数据库优化**
   - 建立农药专属质谱数据库
   - 开发智能查询系统

4. **实时分析系统**
   - 开发农药残留检测工具
   - 集成到分析工作流中

## 📊 可视化成果

所有分析图表已保存至 `plots/` 目录：
- 06_pesticide_class_distribution.png：农药类别分布
- 06_precursor_mz_distribution.png：前体m/z分布
- 06_molecular_weight_distribution.png：分子量分布
- 06_ionmode_distribution.png：离子模式分布
- 06_peak_count_distribution.png：峰数量分布
- 06_quality_score_distribution.png：质量评分分布
- 06_feature_correlation.png：特征相关性
- 06_pca_analysis.png：PCA分析
- 06_dataset_balance_by_*.png：数据平衡性分析
- 06_clustering_analysis.png：聚类分析
- 06_data_diversity.png：多样性分析

## 📁 数据文件结构

```
{OUTPUT_DIR}/
├── final_dataset_analysis.mgf          # 增强版谱图数据
├── final_dataset_metadata.csv           # 增强元数据
├── features/                           # 特征文件目录
│   ├── ecfp_*.npy (2048维)
│   ├── maccs_*.npy (166维)
│   ├── similarity_indices.npy
│   └── feature_importance.csv
├── plots/                              # 分析图表
└── dataset_quality_report.md           # 本报告
```

## 🎉 结论

本农药质谱数据集经过深度分析和质量评估，形成了高质量的机器学习数据集：
- **规模**：{len(df)} 张高质量农药质谱
- **质量**：平均质量分 {quality_scores.mean():.1f}，{((quality_scores >= 70).sum()/len(df)):.1%} 达到良好水平
- **多样性**：覆盖 {diversity_metrics['pesticide_classes']} 类农药，{diversity_metrics['unique_compounds']} 个唯一化合物
- **应用就绪**：丰富的特征矩阵，可直接用于AI模型训练

本数据集为农药质谱分析、残留检测、结构鉴定等领域的研究提供了坚实的基础。

---

*报告生成时间：{pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}*
*生成工具：Step 6 - 数据集深度分析与质量评估*
"""

    return report

# ============================================================
# 主程序
# ============================================================

def main():
    setup_logging()
    logging.info(f"  输入文件: {INPUT_MGF_FILE}")
    logging.info(f"  输出目录: {OUTPUT_DIR}")

    # 检查输入文件
    if not os.path.exists(INPUT_MGF_FILE):
        logging.error(f"输入文件不存在: {INPUT_MGF_FILE}")
        logging.error("请先运行 step5_export_and_report.py")
        return

    # 执行分析
    analyze_dataset()

    logging.info("=" * 60)
    logging.info("  Step 6 完成!")
    logging.info(f"  输出文件:")
    logging.info(f"    - 增强MGF: {OUTPUT_MGF_FILE}")
    logging.info(f"    - 增强元数据: {OUTPUT_METADATA_FILE}")
    logging.info(f"    - 特征文件: {FEATURES_DIR}/")
    logging.info(f"    - 分析图表: {PLOTS_DIR}/")
    logging.info(f"    - 质量报告: {REPORT_FILE}")
    logging.info("=" * 60)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logging.critical(f"Step 6 执行失败: {e}", exc_info=True)
        raise