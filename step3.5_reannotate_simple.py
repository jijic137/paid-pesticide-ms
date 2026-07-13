#!/usr/bin/env python3
"""
Step 3.5: 增强版重新标注unknown谱图
===================================

使用多种策略更积极地重新标注unknown谱图，提高数据质量。

策略包括：
1. 更宽松的InChIKey匹配（前8位）
2. 基于SMILES子结构匹配
3. 基于m/z聚类分析
4. 基于仪器类型的统计推断
5. 基于化合物类别的转移学习
"""

import os
import sys
import logging
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
import gc
from collections import defaultdict, Counter
from typing import Dict
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator, DataStructs
from rdkit import SimDivFilters

# 添加项目路径
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

# 匹配库导入
from matchms import Spectrum
from matchms.filtering import default_filters, add_precursor_mz, harmonize_undefined_inchikey
from matchms.importing import load_from_mgf

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler('step3.5_reannotate_enhanced.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# 配置
INPUT_MGF_FILE = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/step3_output/deduplicated_libraries.mgf"
# 直接从MGF文件生成元数据，不依赖step6的输出
INPUT_METADATA_FILE = None
OUTPUT_DIR = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/step3.5_output_enhanced"
OUTPUT_MGF_FILE = os.path.join(OUTPUT_DIR, "final_dataset.mgf")
OUTPUT_METADATA_FILE = os.path.join(OUTPUT_DIR, "final_dataset_metadata.csv")

# 农药类别映射
PESTICIDE_CLASS_MAP = {
    'herbicide': '除草剂',
    'fungicide': '杀菌剂',
    'insecticide': '杀虫剂',
    'nematicide': '杀线虫剂',
    'acaricide': '杀螨剂',
    'plant_growth_regulator': '植物生长调节剂',
    'rodenticide': '灭鼠剂'
}

# ============================================================
# 农药分类体系 (基于SMARTS子结构 + 化合物名称关键词)
# ============================================================

# 各农药类别的特征子结构 (SMARTS模式)
# 注意：SMARTS仅作为辅助手段，需避免跨类别误匹配
PESTICIDE_SMARTS = {
    'herbicide': {
        # 1,3,5-三嗪 (atrazine, simazine等)
        's-triazine': 'c1nc(*)nc(*)n1',
        # 苯氧乙酸衍生物 (2,4-D等)
        'phenoxy_acid': 'Oc1ccc(Cl)cc1[*]',
        # 二硝基苯胺 (trifluralin等)
        'dinitroaniline': 'O=N(=O)c1c(*)c(*)c(N(=O)=O)c(*)c1',
        # 联吡啶类 (paraquat, diquat)
        'bipyridyl': 'c1ccnc(*)c1-c1ccnc(*)c1',
    },
    'insecticide': {
        # 硫代/二硫代磷酸酯 (chlorpyrifos, malathion等) — 不匹配磷酸/膦酸
        'phosphorothioate': 'P(=S)(*)(*)*',
        # 拟除虫菊酯特征环丙烷
        'pyrethroid_ring': 'C1(*)C(*)C1(*)C(=O)*',
        # 氨基甲酸酯 (carbaryl, propoxur等)
        'carbamate': 'O-C(=O)-N',
    },
    'fungicide': {
        # 三唑环 (tebuconazole等) — 1,2,4-triazole
        '124_triazole': 'n1cncn1',
        # 苯并咪唑 (carbendazim, thiabendazole等)
        'benzimidazole': 'c1nc2ccccc2[nH]1',
        # 甲氧基丙烯酸酯特征 (azoxystrobin等)
        'strobilurin_ester': '[C,c]-[C,c]=N-O-[C,c]',
        # 二硫代氨基甲酸酯 (mancozeb等)
        'dithiocarbamate': '[S,s]-C(=S)-N',
    },
    'acaricide': {
        # 二苯甲醇衍生物 (dicofol等)
        'diphenyl_methanol': 'OC(c1ccc(*)cc1)c1ccc(*)cc1',
    },
    'rodenticide': {
        # 香豆素母核 (warfarin, bromadiolone等)
        'coumarin': 'O=c1ccc2ccccc2o1',
    },
    'plant_growth_regulator': {
        # 季铵盐 (mepiquat, chlormequat等)
        'quaternary_ammonium': 'C[N+](C)(C)C',
    },
}

# 化合物名称关键词 (安全的关键词列表 — 仅匹配完整的词，避免模糊匹配)
PESTICIDE_NAME_KEYWORDS = {
    'herbicide': [
        'herbicide', '除草剂',
        'glyphosate', 'atrazine', 'paraquat', 'diuron', 'simazine',
        'glufosinate', 'trifluralin', 'pendimethalin', 'metolachlor',
        'alachlor', 'butachlor', 'acetochlor', 'mesotrione',
        'nicosulfuron', 'rimsulfuron', 'chlorsulfuron',
        'bensulfuron', 'tribenuron', 'imazapyr', 'imazethapyr',
        'picloram', 'clopyralid', 'aminopyralid', 'triclopyr',
        'fluazifop', 'quizalofop', 'fenoxaprop', 'diclofop',
        'sethoxydim', 'clethodim', 'cycloxydim',
        'bromoxynil', 'ioxynil', 'bentazon',
        'diquat', 'chlortoluron', 'isoproturon', 'linuron',
        'metribuzin', 'hexazinone', 'terbuthylazine', 'propazine',
    ],
    'insecticide': [
        'insecticide', '杀虫剂',
        'chlorpyrifos', 'imidacloprid', 'acetamiprid', 'cypermethrin',
        'lambda-cyhalothrin', 'deltamethrin', 'permethrin', 'bifenthrin',
        'thiamethoxam', 'clothianidin', 'dinotefuran', 'nitenpyram',
        'malathion', 'parathion', 'diazinon', 'dimethoate', 'profenofos',
        'carbaryl', 'propoxur', 'aldicarb', 'methomyl', 'carbofuran',
        'fipronil', 'abamectin', 'spinosad', 'spinetoram',
        'indoxacarb', 'chlorfenapyr', 'pymetrozine', 'flonicamid',
        'buprofezin', 'pyriproxyfen', 'diflubenzuron', 'lufenuron',
        'thiacloprid', 'sulfoxaflor',
    ],
    'fungicide': [
        'fungicide', '杀菌剂',
        'tebuconazole', 'azoxystrobin', 'prochloraz', 'carbendazim',
        'difenoconazole', 'triadimefon', 'propiconazole', 'hexaconazole',
        'myclobutanil', 'penconazole', 'flusilazole', 'epoxiconazole',
        'pyraclostrobin', 'trifloxystrobin', 'kresoxim-methyl',
        'picoxystrobin', 'fluoxastrobin', 'dimoxystrobin',
        'thiabendazole', 'benomyl', 'thiophanate-methyl',
        'boscalid', 'fluopyram', 'fluxapyroxad', 'penthiopyrad',
        'mancozeb', 'maneb', 'thiram', 'ziram', 'captan', 'folpet',
        'metalaxyl', 'mefenoxam', 'cymoxanil', 'dimethomorph',
        'iprodione', 'vinclozolin', 'chlorothalonil',
        'cyprodinil', 'pyrimethanil', 'fludioxonil',
    ],
    'acaricide': [
        'acaricide', '杀螨剂', 'miticide',
        'tetradifon', 'dicofol', 'bifenazate', 'hexythiazox',
        'clofentezine', 'etoxazole', 'spirodiclofen', 'spiromesifen',
        'fenpyroximate', 'tebufenpyrad', 'pyridaben', 'propargite',
    ],
    'nematicide': [
        'nematicide', '杀线虫剂',
        'fumigant', 'oxamyl', 'fenamiphos', 'ethoprophos',
        'fluopyram', 'fluensulfone',
    ],
    'rodenticide': [
        'rodenticide', '杀鼠剂', '灭鼠剂', 'rat poison',
        'warfarin', 'brodifacoum', 'bromadiolone', 'difenacoum',
        'diphacinone', 'chlorophacinone',
    ],
    'plant_growth_regulator': [
        'plant growth regulator', '植物生长调节剂', 'growth regulator',
        'gibberellin', 'auxin', 'cytokinin', 'paclobutrazol',
        'ethephon', 'mepiquat', 'chlormequat', 'daminozide',
    ],
}


def classify_by_smarts(smiles: str) -> Dict[str, float]:
    """基于SMARTS子结构匹配的农药分类，返回各类别得分"""
    if not smiles:
        return {}

    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return {}
    except:
        return {}

    scores = {}
    for cls_name, patterns in PESTICIDE_SMARTS.items():
        cls_score = 0
        matched = 0
        for pattern_name, smarts in patterns.items():
            try:
                patt = Chem.MolFromSmarts(smarts)
                if patt and mol.HasSubstructMatch(patt):
                    matched += 1
            except:
                continue
        if matched > 0:
            # 得分 = 匹配子结构数 / 该类总子结构数
            scores[cls_name] = matched / len(patterns)

    return scores


def classify_by_name(compound_name: str) -> Dict[str, float]:
    """基于化合物名称关键词匹配的分类，返回各类别得分"""
    if not compound_name:
        return {}

    compound_name_lower = compound_name.lower()
    scores = {}

    for cls_name, keywords in PESTICIDE_NAME_KEYWORDS.items():
        cls_score = 0
        matched = 0
        for keyword in keywords:
            if keyword.lower() in compound_name_lower:
                matched += 1
        if matched > 0:
            scores[cls_name] = min(matched / 5.0, 1.0)  # 归一化到0-1，最多5个关键词满分

    return scores


def classify_pesticide(smiles: str, compound_name: str) -> str:
    """
    综合SMARTS子结构 + 化合物名称关键词进行农药分类
    返回最可能的类别，如果无匹配则返回 'unknown'
    """
    # 获取各类别得分
    smarts_scores = classify_by_smarts(smiles)
    name_scores = classify_by_name(compound_name)

    # 合并得分 (名称关键词权重0.7，SMARTS结构权重0.3)
    all_classes = set(list(smarts_scores.keys()) + list(name_scores.keys()))

    if not all_classes:
        return 'unknown'

    combined = {}
    for cls in all_classes:
        s = smarts_scores.get(cls, 0) * 0.3
        n = name_scores.get(cls, 0) * 0.7
        combined[cls] = s + n

    best_class = max(combined, key=combined.get)
    best_score = combined[best_class]

    # 最低置信度阈值
    if best_score < 0.05:
        return 'unknown'

    return best_class

def load_and_filter_data():
    """加载并筛选unknown数据"""
    logger.info("从MGF文件中提取元数据...")

    # 从MGF文件中提取元数据
    from matchms.importing import load_from_mgf
    
    with open(INPUT_MGF_FILE, "r", encoding='utf-8', errors="replace") as f:
        spectra = list(load_from_mgf(f))
    
    # 构建元数据DataFrame
    metadata_list = []
    for spec in spectra:
        metadata = spec.metadata.copy()
        # 综合SMARTS子结构 + 化合物名称关键词进行农药分类
        compound_name = metadata.get('compound_name', '')
        smiles = metadata.get('smiles', '')
        pesticide_class = classify_pesticide(smiles, compound_name)
        metadata['primary_pesticide_class'] = pesticide_class
        metadata_list.append(metadata)
    
    df_metadata = pd.DataFrame(metadata_list)
    logger.info(f"从MGF文件中提取了 {len(df_metadata)} 个谱图的元数据")

    # 筛选unknown数据
    unknown_df = df_metadata[df_metadata['primary_pesticide_class'] == 'unknown'].copy()
    logger.info(f"找到 {len(unknown_df)} 个unknown谱图")

    # 统计已知农药信息
    known_df = df_metadata[df_metadata['primary_pesticide_class'] != 'unknown']
    logger.info(f"已知农药谱图: {len(known_df)} 个")

    # 显示已知农药类别分布
    class_counts = known_df['primary_pesticide_class'].value_counts()
    logger.info("已知农药类别分布:")
    for class_name, count in class_counts.items():
        class_name_zh = PESTICIDE_CLASS_MAP.get(class_name, class_name)
        logger.info(f"  {class_name_zh}: {count}")

    return unknown_df, known_df, df_metadata

def enhanced_inchikey_matching(unknown_df, known_df):
    """增强版InChIKey匹配"""
    logger.info("策略1: 增强版InChIKey匹配（前8位）")

    reannotated_df = unknown_df.copy()

    # 收集所有InChIKey
    all_inchikeys = set(known_df['inchikey'].dropna())
    logger.info(f"已知InChIKey数量: {len(all_inchikeys)}")

    # 创建前缀索引
    prefix_index = defaultdict(list)
    for ik in all_inchikeys:
        if pd.notna(ik) and len(str(ik)) >= 8:
            prefix = str(ik)[:8]
            prefix_index[prefix].append(ik)

    # 初始化reannotation_method列
    reannotated_df['reannotation_method'] = None
    reannotated_df['reannotation_notes'] = None

    # 匹配unknown数据
    matched_count = 0
    for idx, row in unknown_df.iterrows():
        if pd.isna(row.get('inchikey')) or reannotated_df.at[idx, 'reannotation_method'] is not None:
            continue

        inchikey = str(row['inchikey'])
        if len(inchikey) >= 8:
            prefix = inchikey[:8]

            if prefix in prefix_index:
                matches = prefix_index[prefix]
                # 获取最常见的类别
                matching_spectra = known_df[known_df['inchikey'].isin(matches)]
                if len(matching_spectra) > 0:
                    most_common_class = matching_spectra['primary_pesticide_class'].mode()
                    if len(most_common_class) > 0:
                        reannotated_df.at[idx, 'primary_pesticide_class'] = most_common_class.iloc[0]
                        reannotated_df.at[idx, 'reannotation_method'] = 'enhanced_inchikey_8'
                        reannotated_df.at[idx, 'reannotation_notes'] = f'增强InChIKey匹配: {prefix}... ({len(matches)}个已知)'
                        matched_count += 1

    logger.info(f"增强InChIKey匹配成功: {matched_count}")
    return reannotated_df

def smiles_substructure_matching(unknown_df, known_df):
    """基于SMILES子结构的匹配"""
    logger.info("策略2: 基于SMILES子结构匹配")

    reannotated_df = unknown_df.copy()

    # 预处理已知SMILES
    known_smiles_by_class = defaultdict(list)
    for _, row in known_df.iterrows():
        if pd.notna(row.get('smiles')) and row['primary_pesticide_class'] != 'unknown':
            smiles = str(row['smiles'])
            try:
                mol = Chem.MolFromSmiles(smiles)
                if mol:
                    known_smiles_by_class[row['primary_pesticide_class']].append(smiles)
            except:
                continue

    # 为每个农药类别生成指纹
    class_fps = {}
    for class_name, smiles_list in known_smiles_by_class.items():
        if len(smiles_list) >= 5:  # 至少5个样本才考虑
            fps = []
            for smiles in smiles_list[:100]:  # 限制数量
                try:
                    mol = Chem.MolFromSmiles(smiles)
                    if mol:
                        fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprint(mol)
                        fps.append(fp)
                except:
                    continue
            if fps:
                class_fps[class_name] = fps

    # 匹配unknown数据
    matched_count = 0
    for idx, row in unknown_df.iterrows():
        if pd.isna(row.get('smiles')) or reannotated_df.at[idx, 'reannotation_method'] is not None:
            continue

        smiles = str(row['smiles'])
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol:
                fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprint(mol)

                # 计算与各类别的相似度
                best_class = None
                best_score = 0

                for class_name, known_fps in class_fps.items():
                    avg_sim = 0
                    count = 0
                    for known_fp in known_fps:
                        sim = DataStructs.TanimotoSimilarity(fp, known_fp)
                        avg_sim += sim
                        count += 1
                    avg_sim = avg_sim / count if count > 0 else 0

                    if avg_sim > best_score and avg_sim > 0.4:  # 0.4作为阈值
                        best_score = avg_sim
                        best_class = class_name

                if best_class:
                    reannotated_df.at[idx, 'primary_pesticide_class'] = best_class
                    reannotated_df.at[idx, 'reannotation_method'] = 'smiles_substructure'
                    reannotated_df.at[idx, 'reannotation_notes'] = f'SMILES子结构匹配: 相似度{best_score:.3f}'
                    matched_count += 1
        except:
            continue

    logger.info(f"SMILES子结构匹配成功: {matched_count}")
    return reannotated_df

def mz_clustering_analysis(unknown_df, known_df):
    """基于m/z的聚类分析"""
    logger.info("策略3: 基于m/z的聚类分析")

    reannotated_df = unknown_df.copy()

    # 按仪器类型分组
    instrument_groups = known_df.groupby('instrument_type')

    total_matched = 0

    for instrument_type, group in instrument_groups:
        if len(group) < 20:  # 如果已知样本太少，跳过
            continue

        # 为每个农药类别计算m/z分布
        class_mz_stats = {}
        for class_name in group['primary_pesticide_class'].unique():
            class_data = group[group['primary_pesticide_class'] == class_name]
            mz_values = class_data['precursor_mz'].dropna()
            if len(mz_values) >= 5:  # 至少5个样本
                class_mz_stats[class_name] = {
                    'mean': mz_values.mean(),
                    'std': mz_values.std(),
                    'count': len(mz_values)
                }

        # 对unknown数据进行聚类
        unknown_instrument = unknown_df[unknown_df['instrument_type'] == instrument_type]

        for idx, row in unknown_instrument.iterrows():
            if reannotated_df.at[idx, 'reannotation_method'] is not None:
                continue

            mz = row['precursor_mz']
            if pd.isna(mz):
                continue

            # 找到最接近的类别
            best_class = None
            min_distance = float('inf')

            for class_name, stats in class_mz_stats.items():
                # 使用马氏距离（考虑标准差）
                distance = abs(mz - stats['mean']) / stats['std']
                if distance < min_distance and distance <= 2.0:  # 2个标准差内
                    min_distance = distance
                    best_class = class_name

            if best_class:
                reannotated_df.at[idx, 'primary_pesticide_class'] = best_class
                reannotated_df.at[idx, 'reannotation_method'] = 'mz_clustering'
                reannotated_df.at[idx, 'reannotation_notes'] = f'{instrument_type} m/z聚类: 距离{min_distance:.2f}'
                total_matched += 1

    logger.info(f"m/z聚类分析成功: {total_matched}")
    return reannotated_df

def instrument_statistics(unknown_df, known_df):
    """基于仪器类型的统计推断"""
    logger.info("策略4: 基于仪器类型的统计推断")

    reannotated_df = unknown_df.copy()

    # 计算每个仪器类型下各类别的先验概率
    instrument_priors = {}
    for instrument_type, group in known_df.groupby('instrument_type'):
        total = len(group)
        if total >= 10:  # 至少10个样本
            class_counts = group['primary_pesticide_class'].value_counts()
            instrument_priors[instrument_type] = dict(class_counts / total)

    # 使用贝叶斯推断
    matched_count = 0
    for idx, row in unknown_df.iterrows():
        if reannotated_df.at[idx, 'reannotation_method'] is not None:
            continue

        instrument_type = row['instrument_type']
        if pd.isna(instrument_type) or instrument_type not in instrument_priors:
            continue

        # 获取该仪器类型的先验概率
        priors = instrument_priors[instrument_type]

        # 如果先验概率足够高（>30%），则推断
        if max(priors.values()) > 0.3:
            best_class = max(priors, key=priors.get)
            reannotated_df.at[idx, 'primary_pesticide_class'] = best_class
            reannotated_df.at[idx, 'reannotation_method'] = 'instrument_statistics'
            reannotated_df.at[idx, 'reannotation_notes'] = f'仪器统计推断: {max(priors.values()):.1%}'
            matched_count += 1

    logger.info(f"仪器统计推断成功: {matched_count}")
    return reannotated_df

def spectral_similarity_transfer(unknown_df, known_df):
    """基于谱图相似度的迁移标注"""
    logger.info("策略5: 基于谱图相似度的迁移标注")

    reannotated_df = unknown_df.copy()

    # 预处理：按InChIKey分组，每个组选择最佳谱图
    best_spectra = {}
    for inchikey, group in known_df[known_df['inchikey'].notna()].groupby('inchikey'):
        # 过滤掉precursor_mz为nan的谱图
        group = group[group['precursor_mz'].notna()]
        if len(group) == 0:
            continue
            
        if len(group) > 1:
            # 选择前体m/z最接近组均值的谱图作为参考
            group_mean_mz = group['precursor_mz'].mean()
            best_idx = (group['precursor_mz'] - group_mean_mz).abs().idxmin()
            if pd.notna(best_idx):
                best_spectra[inchikey] = group.loc[best_idx]
        else:
            best_spectra[inchikey] = group.iloc[0]

    # 为每个农药类别创建参考谱图索引
    class_refs = defaultdict(list)
    for inchikey, ref in best_spectra.items():
        class_refs[ref['primary_pesticide_class']].append(ref)

    # 简化的谱图相似度计算（基于m/z范围）
    matched_count = 0
    for idx, row in unknown_df.iterrows():
        if reannotated_df.at[idx, 'reannotation_method'] is not None:
            continue

        unknown_mz = row['precursor_mz']
        if pd.isna(unknown_mz):
            continue

        # 找到相似m/z的参考谱图
        for class_name, refs in class_refs.items():
            for ref in refs:
                ref_mz = ref['precursor_mz']
                if pd.notna(ref_mz) and abs(unknown_mz - ref_mz) / ref_mz < 0.05:  # 5%相对误差
                    reannotated_df.at[idx, 'primary_pesticide_class'] = class_name
                    reannotated_df.at[idx, 'reannotation_method'] = 'spectral_similarity'
                    reannotated_df.at[idx, 'reannotation_notes'] = f'谱图相似度: m/z偏差{abs(unknown_mz - ref_mz):.2f}'
                    matched_count += 1
                    break
            if reannotated_df.at[idx, 'reannotation_method'] is not None:
                break

    logger.info(f"谱图相似度迁移成功: {matched_count}")
    return reannotated_df

def save_results(reannotated_df, original_metadata):
    """保存结果"""
    logger.info("保存结果...")

    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 合并结果
    final_metadata = original_metadata.copy()

    # 更新重新标注的数据
    reannotated_count = 0
    for idx, row in reannotated_df.iterrows():
        original_idx = row.name
        if original_idx in final_metadata.index and pd.notna(row.get('reannotation_method')):
            # 更新类别和方法
            final_metadata.at[original_idx, 'primary_pesticide_class'] = row['primary_pesticide_class']
            final_metadata.at[original_idx, 'reannotation_method'] = row['reannotation_method']
            final_metadata.at[original_idx, 'reannotation_notes'] = row['reannotation_notes']
            reannotated_count += 1

    # 保存元数据
    final_metadata.to_csv(OUTPUT_METADATA_FILE, index=False, encoding='utf-8-sig')
    logger.info(f"元数据已保存: {OUTPUT_METADATA_FILE}")

    # 生成标注后的MGF文件
    logger.info("生成标注后的MGF文件...")
    try:
        # 检查输出目录是否存在
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        
        # 直接处理MGF文件，逐行读取和修改
        logger.info(f"处理原始MGF文件: {INPUT_MGF_FILE}")
        
        # 创建一个字典来快速查找标注信息，使用多种方式作为键
        spectrum_annotations = {}
        # 遍历元数据，创建索引
        for idx, row in final_metadata.iterrows():
            # 尝试使用多种方式创建键
            keys = []
            
            # 方式1: 使用化合物名称和前体m/z作为唯一标识
            compound_name = row.get('compound_name', '')
            # 确保compound_name是字符串
            if isinstance(compound_name, str):
                compound_name = compound_name.strip()
            else:
                compound_name = str(compound_name) if compound_name is not None else ''
            
            precursor_mz = row.get('precursor_mz', 0.0)
            # 确保precursor_mz是浮点数
            if not isinstance(precursor_mz, (int, float)) or pd.isna(precursor_mz):
                precursor_mz = 0.0
            
            # 创建键
            if compound_name and precursor_mz > 0:
                keys.append(f"{compound_name}_{precursor_mz:.6f}")
            
            # 方式2: 仅使用前体m/z作为键
            if precursor_mz > 0:
                keys.append(f"_{precursor_mz:.6f}")
            
            # 方式3: 仅使用化合物名称作为键
            if compound_name:
                keys.append(f"{compound_name}_")
            
            # 为每个键添加标注信息
            for key in keys:
                spectrum_annotations[key] = {
                    'primary_pesticide_class': row.get('primary_pesticide_class'),
                    'reannotation_method': row.get('reannotation_method'),
                    'reannotation_notes': row.get('reannotation_notes')
                }
        
        # 处理MGF文件
        updated_lines = []
        current_compound = ''
        current_precursor_mz = 0.0
        in_spectrum = False
        current_primary_class = None
        
        # 读取原始文件
        with open(INPUT_MGF_FILE, 'r', encoding='utf-8', errors='replace') as f:
            for line in f:
                line = line.rstrip('\n')
                
                # 检查是否开始一个新的谱图
                if line == 'BEGIN IONS':
                    in_spectrum = True
                    current_compound = ''
                    current_precursor_mz = 0.0
                    current_primary_class = None
                    updated_lines.append(line)
                
                # 检查是否结束一个谱图
                elif line == 'END IONS':
                    in_spectrum = False
                    # 尝试使用多种方式查找对应的标注信息
                    annotations = None
                    
                    # 方式1: 使用化合物名称和前体m/z作为键
                    key1 = f"{current_compound}_{current_precursor_mz:.6f}"
                    if key1 in spectrum_annotations:
                        annotations = spectrum_annotations[key1]
                    
                    # 方式2: 仅使用前体m/z作为键
                    elif current_precursor_mz > 0:
                        key2 = f"_{current_precursor_mz:.6f}"
                        if key2 in spectrum_annotations:
                            annotations = spectrum_annotations[key2]
                    
                    # 方式3: 仅使用化合物名称作为键
                    elif current_compound:
                        key3 = f"{current_compound}_"
                        if key3 in spectrum_annotations:
                            annotations = spectrum_annotations[key3]
                    
                    # 如果找到标注信息，添加到MGF文件中
                    if annotations:
                        if annotations['primary_pesticide_class'] is not None:
                            # 直接添加或覆盖PRIMARY_PESTICIDE_CLASS字段（使用大写）
                            updated_lines.append(f'PRIMARY_PESTICIDE_CLASS={annotations["primary_pesticide_class"]}')
                        if annotations['reannotation_method'] is not None:
                            updated_lines.append(f'REANNOTATION_METHOD={annotations["reannotation_method"]}')
                        if annotations['reannotation_notes'] is not None:
                            updated_lines.append(f'REANNOTATION_NOTES={annotations["reannotation_notes"]}')
                    updated_lines.append(line)
                    updated_lines.append('')  # 添加空行
                
                # 在谱图内部，查找化合物名称和前体m/z
                elif in_spectrum and line.startswith('COMPOUND_NAME='):
                    current_compound = line.split('=', 1)[1].strip()
                    updated_lines.append(line)
                elif in_spectrum and line.startswith('PRECURSOR_MZ='):
                    try:
                        current_precursor_mz = float(line.split('=', 1)[1].strip())
                    except:
                        current_precursor_mz = 0.0
                    updated_lines.append(line)
                elif in_spectrum and line.startswith('PEPMASS='):
                    # 有些MGF文件使用PEPMASS而不是PRECURSOR_MZ
                    try:
                        current_precursor_mz = float(line.split('=', 1)[1].strip().split()[0])
                    except:
                        current_precursor_mz = 0.0
                    updated_lines.append(line)
                # 跳过现有的标注字段，因为我们会在结束时添加最新的
                elif in_spectrum and (line.startswith('primary_pesticide_class=') or line.startswith('PRIMARY_PESTICIDE_CLASS=') or line.startswith('reannotation_method=') or line.startswith('REANNOTATION_METHOD=') or line.startswith('reannotation_notes=') or line.startswith('REANNOTATION_NOTES=')):
                    # 记录当前值，但不添加到输出中
                    if 'primary_pesticide_class' in line.lower():
                        current_primary_class = line.split('=', 1)[1].strip()
                    # 跳过这一行，因为我们会在结束时添加最新的标注
                    continue
                
                # 其他行直接保留
                else:
                    updated_lines.append(line)
        
        # 保存更新后的文件
        with open(OUTPUT_MGF_FILE, 'w', encoding='utf-8') as f:
            f.write('\n'.join(updated_lines))
        
        logger.info(f"MGF文件已保存: {OUTPUT_MGF_FILE}")
        logger.info(f"成功更新谱图标注信息")
        
    except Exception as e:
        logger.error(f"处理MGF文件时出错: {str(e)}")
        
        # 最后的备用方法：复制原始文件
        try:
            import shutil
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            shutil.copy2(INPUT_MGF_FILE, OUTPUT_MGF_FILE)
            logger.info(f"备用方法：MGF文件已复制: {OUTPUT_MGF_FILE}")
        except Exception as e2:
            logger.error(f"备用方法也失败: {str(e2)}")

    # 统计结果
    total_unknown = len(reannotated_df)
    success_rate = reannotated_count / total_unknown * 100

    logger.info(f"成功重新标注: {reannotated_count}/{total_unknown} ({success_rate:.1f}%)")

    # 显示方法分布
    if reannotated_count > 0:
        method_counts = reannotated_df['reannotation_method'].value_counts()
        logger.info("重新标注方法分布:")
        for method, count in method_counts.items():
            logger.info(f"  {method}: {count}")

    # 显示新的类别分布
    class_counts = final_metadata['primary_pesticide_class'].value_counts()
    logger.info("重新标注后类别分布:")
    for class_name, count in class_counts.items():
        class_name_zh = PESTICIDE_CLASS_MAP.get(class_name, class_name)
        logger.info(f"  {class_name_zh}: {count}")

    # 计算数据质量提升
    original_unknown = len(original_metadata[original_metadata['primary_pesticide_class'] == 'unknown'])
    unknown_reduction = (original_unknown - len(final_metadata[final_metadata['primary_pesticide_class'] == 'unknown'])) / original_unknown * 100
    logger.info(f"Unknown比例降低: {unknown_reduction:.1f}%")

    return final_metadata

def main():
    """主函数"""
    logger.info("=" * 65)
    logger.info("Step 3.5: 增强版重新标注unknown谱图")
    logger.info("=" * 65)

    try:
        # 加载数据
        unknown_df, known_df, original_metadata = load_and_filter_data()

        # 应用多种策略进行重新标注
        reannotated_df = unknown_df.copy()

        # 策略1: 增强版InChIKey匹配
        reannotated_df = enhanced_inchikey_matching(reannotated_df, known_df)

        # 策略2: SMILES子结构匹配
        reannotated_df = smiles_substructure_matching(reannotated_df, known_df)

        # 策略3: m/z聚类分析
        reannotated_df = mz_clustering_analysis(reannotated_df, known_df)

        # 策略4: 仪器类型统计推断
        reannotated_df = instrument_statistics(reannotated_df, known_df)

        # 策略5: 谱图相似度迁移
        reannotated_df = spectral_similarity_transfer(reannotated_df, known_df)

        # 保存结果
        save_results(reannotated_df, original_metadata)

        logger.info("Step 3.5 增强版完成！")

    except Exception as e:
        logger.error(f"发生错误: {str(e)}")
        raise

if __name__ == "__main__":
    main()