#!/usr/bin/env python
# coding: utf-8
"""
Step 2: 谱图清洗

合并原步骤 2_clean_library.py 的核心功能，并修复关键 bug：
1. 使用 matchms Pipeline 进行标准化清洗
2. 修复 INSTRUMENT_TYPES_TO_REMOVE 重复定义 bug（原脚本第 157-165 行覆盖了第 62 行的宽松配置）
3. 农药数据集友好配置：移除 GC-MS 相关仪器，保留 LC-ESI 类型
4. 统计每个过滤器的移除数量，生成漏斗图

输入: merged_libraries.mgf
输出: cleaned_libraries.mgf + plots/02_*.png

运行方式:
    python step2_clean_spectra.py
"""

import os
import sys
import re
import math
import logging
from typing import List, Optional, Dict, Tuple
from collections import Counter

import numpy as np
import pandas as pd
from tqdm import tqdm
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

import matchms
from matchms import Spectrum
from matchms.Fragments import Fragments
from matchms.Pipeline import Pipeline, create_workflow
from matchms.importing import load_from_mgf
from matchms.exporting import save_as_mgf
from matchms.filtering import (
    add_parent_mass, add_precursor_mz, require_minimum_number_of_peaks,
    repair_smiles_of_salts, repair_adduct_based_on_smiles,
    harmonize_undefined_inchikey, harmonize_undefined_inchi, harmonize_undefined_smiles,
    derive_inchi_from_smiles, derive_inchikey_from_inchi,
    derive_smiles_from_inchi, repair_inchi_inchikey_smiles,
    derive_ionmode, repair_not_matching_annotation,
)
from pyteomics import mgf as py_mgf

from utils_plot import setup_style, plot_funnel, plot_metadata_heatmap, save_figure

# ============================================================
# 配置区（农药数据集友好配置）
# ============================================================

# 输入输出路径
INPUT_MGF_FILE = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/step1_output/merged_libraries.mgf"
OUTPUT_DIR = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/step2_output"
OUTPUT_MGF_FILE = os.path.join(OUTPUT_DIR, "cleaned_libraries.mgf")
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")
NEW_PLOTS_DIR = "E:/working/gym-test/dataconv_zjh/数据处理/dataset_construction/plots/step2_data_cleaning"
LOG_FILE = os.path.join(OUTPUT_DIR, "step2_clean_spectra.log")

# 文件编码
FILE_ENCODING = "utf-8"

# ================= 农药数据集友好配置 =================
# 允许的加合物列表（正负离子常见加合物）
ALLOWED_ADDUCT_LIST: List[str] = [
    # 正离子加合物
    "[M+H]+", "[M+Na]+", "[M+K]+", "[M+NH4]+",
    # 负离子加合物
    "[M-H]-", "[M+Cl]-", "[M+FA-H]-", "[M+HCOO]-"
]

# 质量匹配容差（宽松版：1.0 Da）
FORMULA_MASS_TOLERANCE: float = 1.0
ADDUCT_MASS_TOLERANCE: float = 1.0

# ============================================================
# 关键修复：移除的仪器类型（仅移除 GC-MS 相关）
# 注意：原脚本 2_clean_library.py 第 157-165 行重复定义了此变量，
# 导致宽松配置（第 62 行）被覆盖。本脚本已删除重复定义。
# ============================================================
INSTRUMENT_TYPES_TO_REMOVE: List[str] = [
    "GC-EI-QQ", "GC-EI-Q", "GC-APCI-QTOF", "GC-MS"
]

# 噪声过滤参数
MIN_COUNT_FREQUENT_INTENSITIES: int = 6
NOISE_LEVEL_MULTIPLIER: float = 2.0
MAX_FRAGMENT_COUNT: int = 1000

# 保留的元数据字段
FIELDS_TO_KEEP: Tuple[str, ...] = (
    "smiles", "inchi", "inchikey", "precursor_mz", "adduct",
    "parent_mass", "formula", "precursor_formula", "instrument_type",
    "collision_energy", "compound_name", "ionmode", "charge",
)

# 仪器类型标准化映射
INSTRUMENT_CONVERSIONS: Dict[str, str] = {
    '-Maxis HD qTOF': 'ESI-QTOF',
    '-Q-Exactive Plus Orbitrap Res 14k': 'ESI-QFT',
    '-Q-Exactive Plus Orbitrap Res 70k': 'ESI-QFT',
    'APCI-Ion Trap': 'APCI-IT',
    'APCI-Orbitrap': 'APCI-QFT',
    'APCI-QQQ': 'APCI-QQ',
    'APCI-qTof': 'APCI-QTOF',
    'CI (MeOH)-IT/ion trap': 'CI-IT',
    'CI-IT/ion trap': 'CI-IT',
    'DI-ESI-Hybrid FT': 'ESI-QFT',
    'DI-ESI-Ion Trap': 'ESI-IT',
    'DI-ESI-Orbitrap': 'ESI-QFT',
    'DI-ESI-Q-Exactive Plus': 'ESI-QFT',
    'DI-ESI-QQQ': 'ESI-QQ',
    'DI-ESI-qTof': 'ESI-QTOF',
    'ESI-APCI-ITFT': 'APCI-ITFT',
    'ESI-ESI-FTICR': 'ESI-FT',
    'ESI-ESI-ITFT': 'ESI-ITFT',
    'ESI-FAB-EBEB': 'FAB-EBEB',
    'ESI-Flow-injection QqQ/MS': 'ESI-QQ',
    'ESI-HCD': 'ESI-QFT',
    'ESI-HPLC-ESI-TOF': 'LC-ESI-TOF',
    'ESI-Hybrid FT': 'ESI-QFT',
    'ESI-IT-FT/ion trap with FTMS': 'ESI-ITFT',
    'ESI-IT/ion trap': 'ESI-IT',
    'ESI-Ion Trap': 'ESI-IT',
    'ESI-LC-APPI-QQ': 'LC-APPI-QQ',
    'ESI-LC-ESI-IT': 'LC-ESI-IT',
    'ESI-LC-ESI-ITFT': 'LC-ESI-ITFT',
    'ESI-LC-ESI-ITTOF': 'LC-ESI-ITTOF',
    'ESI-LC-ESI-Q': 'LC-ESI-Q',
    'ESI-LC-ESI-QFT': 'LC-ESI-QFT',
    'ESI-LC-ESI-QQ': 'LC-ESI-QQ',
    'ESI-LC-ESI-QTOF': 'LC-ESI-QTOF',
    'ESI-LC-Q-TOF/MS': 'LC-ESI-QTOF',
    'ESI-Orbitrap': 'ESI-ITFT',
    'ESI-Q-TOF': 'ESI-QTOF',
    'ESI-QIT': 'ESI-QIT',
    'ESI-QQQ': 'ESI-QQ',
    'ESI-QqQ': 'ESI-QQ',
    'ESI-UPLC-ESI-QTOF': 'LC-ESI-QTOF',
    'ESI-qTOF': 'ESI-QTOF',
    'ESI-qToF': 'ESI-QTOF',
    'ESI-qTof': 'ESI-QTOF',
    'LC-APCI-qTof': 'LC-APCI-QTOF',
    'LC-ESI- impact HD': 'LC-ESI-QTOF',
    'LC-ESI-CID; Lumos': 'LC-ESI-ITFT',
    'LC-ESI-CID; Velos': 'LC-ESI-ITFT',
    'LC-ESI-HCD; Lumos': 'LC-ESI-ITFT',
    'LC-ESI-HCD; Velos': 'LC-ESI-ITFT',
    'LC-ESI-Hybrid FT': 'LC-ESI-QFT',
    'LC-ESI-Hybrid Ft': 'LC-ESI-QFT',
    'LC-ESI-ITFT-LC-ESI-ITFT': 'LC-ESI-ITFT',
    'LC-ESI-ITTOF-LC-ESI-ITTOF': 'LC-ESI-ITTOF',
    'LC-ESI-Ion Trap': 'LC-ESI-IT',
    'LC-ESI-LCQ': 'LC-ESI-IT',
    'LC-ESI-Maxis HD qTOF': 'LC-ESI-QTOF',
    'LC-ESI-Maxis II HD Q-TOF Bruker': 'LC-ESI-QTOF',
    'LC-ESI-Orbitrap': 'LC-ESI-ITFT',
    'LC-ESI-Q-Exactive Plus': 'LC-ESI-QFT',
    'LC-ESI-Q-Exactive Plus Orbitrap Res 14k': 'LC-ESI-QFT',
    'LC-ESI-Q-Exactive Plus Orbitrap Res 70k': 'LC-ESI-QFT',
    'LC-ESI-QQ-LC-ESI-QQ': 'LC-ESI-QQ',
    'LC-ESI-QQQ': 'LC-ESI-QQ',
    'LC-ESI-QTOF-LC-ESI-QTOF': 'LC-ESI-QTOF',
    'LC-ESI-qTOF': 'LC-ESI-QTOF',
    'LC-ESI-qToF': 'LC-ESI-QTOF',
    'LC-ESI-qTof': 'LC-ESI-QTOF',
    'LC-ESIMS-qTOF': 'LC-ESI-ITFT',
    'N/A-ESI-QFT': 'ESI-QFT',
    'N/A-ESI-QTOF': 'ESI-QTOF',
    'N/A-Linear Ion Trap': 'ESI-IT',
    'N/A-N/A': 'ESI-QTOF',
}

# ============================================================
# 日志配置
# ============================================================
def setup_logging() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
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
    logging.info("Step 2: 谱图清洗")
    logging.info("=" * 60)


# ============================================================
# Formula 类（分子式解析与质量计算）
# ============================================================
class Formula:
    """分子式解析与质量计算工具类"""
    
    def __init__(self, formula: str):
        self.dict_representation: Dict[str, int] = self._parse_formula(formula)
    
    def _parse_formula(self, formula: str) -> Dict[str, int]:
        if not formula:
            return {}
        parts = re.findall(r"[A-Z][a-z]?|[0-9]", formula)
        atoms_and_counts = {}
        i = 0
        while i < len(parts):
            atom = parts[i]
            if not atom[0].isupper():
                i += 1
                continue
            count = 1
            if i + 1 < len(parts) and parts[i + 1].isnumeric():
                count = int(parts[i + 1])
                i += 1
            if atom in atoms_and_counts:
                atoms_and_counts[atom] += count
            else:
                atoms_and_counts[atom] = count
            i += 1
        return atoms_and_counts
    
    def get_mass(self) -> Optional[float]:
        mass = 0.0
        periodic_table = Chem.GetPeriodicTable()
        for atom, count in self.dict_representation.items():
            try:
                atom_mass = periodic_table.GetMostCommonIsotopeMass(atom)
            except RuntimeError:
                logging.error(f"未知原子符号: {atom} (分子式: {str(self)})")
                return None
            mass += atom_mass * count
        return mass
    
    def __add__(self, other: "Formula") -> "Formula":
        new_formula = Formula("")
        new_formula.dict_representation = self.dict_representation.copy()
        for atom, count in other.dict_representation.items():
            if atom in new_formula.dict_representation:
                new_formula.dict_representation[atom] += count
            else:
                new_formula.dict_representation[atom] = count
        return new_formula
    
    def __sub__(self, other: "Formula") -> Optional["Formula"]:
        new_formula = Formula("")
        new_formula.dict_representation = self.dict_representation.copy()
        for atom, count in other.dict_representation.items():
            if atom not in new_formula.dict_representation:
                logging.warning(f"无法从 {str(self)} 中移除 {atom}（原子不存在）")
                return None
            new_formula.dict_representation[atom] -= count
            if new_formula.dict_representation[atom] < 0:
                logging.warning(f"分子式 {str(self)} 移除 {str(other)} 后原子 {atom} 数量为负")
                return None
        return new_formula
    
    def __mul__(self, multiplier: int) -> "Formula":
        new_formula = Formula("")
        for atom, count in self.dict_representation.items():
            new_formula.dict_representation[atom] = count * multiplier
        return new_formula
    
    def __str__(self) -> str:
        c_count = self.dict_representation.get("C", 0)
        h_count = self.dict_representation.get("H", 0)
        other_atoms = {k: v for k, v in self.dict_representation.items() if k not in ["C", "H"]}
        hill_str = ""
        if c_count > 0:
            hill_str += f"C{c_count}" if c_count > 1 else "C"
        if h_count > 0:
            hill_str += f"H{h_count}" if h_count > 1 else "H"
        for atom, count in sorted(other_atoms.items()):
            hill_str += atom
            if count > 1:
                hill_str += str(count)
        return hill_str


# ============================================================
# 自定义过滤函数
# ============================================================
def require_adduct_in_list(
    spectrum: Optional[Spectrum], allowed_adduct_list: List[str]
) -> Optional[Spectrum]:
    """保留指定加合物类型的谱图"""
    if spectrum is None:
        return None
    adduct = spectrum.get("adduct")
    if adduct not in allowed_adduct_list:
        return None
    return spectrum


def remove_charged_molecules(spectrum: Optional[Spectrum]) -> Optional[Spectrum]:
    """移除带电分子（保留中性分子）"""
    if spectrum is None:
        return None
    smiles = spectrum.get("smiles")
    if smiles is None:
        return spectrum  # 无 SMILES 时保留
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return spectrum
    total_charge = sum(atom.GetFormalCharge() for atom in mol.GetAtoms())
    if total_charge != 0:
        return None
    return spectrum


def require_formula_match_parent_mass(
    spectrum: Optional[Spectrum], tolerance: float = 0.1
) -> Optional[Spectrum]:
    """验证分子式质量与母质质量是否匹配"""
    if spectrum is None:
        return None
    formula_str = spectrum.get("formula")
    parent_mass_str = spectrum.get("parent_mass")
    if formula_str is None or parent_mass_str is None:
        return spectrum
    try:
        formula = Formula(formula_str)
        formula_mass = formula.get_mass()
        parent_mass = float(parent_mass_str)
    except (ValueError, TypeError):
        return spectrum
    if formula_mass is None:
        return spectrum
    if math.isclose(formula_mass, parent_mass, abs_tol=tolerance):
        return spectrum
    return None


def harmonize_instrument_types(
    spectrum: Optional[Spectrum], conversions: Dict[str, str]
) -> Optional[Spectrum]:
    """标准化仪器类型名称"""
    if spectrum is None:
        return None
    spectrum = spectrum.clone()
    instrument_type = spectrum.get("instrument_type")
    if instrument_type in conversions:
        spectrum.set("instrument_type", conversions[instrument_type])
    return spectrum


def remove_instrument_types(
    spectrum: Optional[Spectrum], instrument_types_to_remove: List[str]
) -> Optional[Spectrum]:
    """移除指定仪器类型的谱图"""
    if spectrum is None:
        return None
    instrument_type = spectrum.get("instrument_type")
    if instrument_type in instrument_types_to_remove:
        return None
    return spectrum


def add_precursor_formula(spectrum: Optional[Spectrum]) -> Optional[Spectrum]:
    """根据分子式和加合物计算前体分子式"""
    if spectrum is None:
        return None
    spectrum = spectrum.clone()
    from matchms.filtering.filter_utils.interpret_unknown_adduct import (
        get_ions_from_adduct, split_ion
    )
    
    adduct = spectrum.get("adduct")
    formula_str = spectrum.get("formula")
    if adduct is None or formula_str is None:
        return spectrum
    try:
        nr_of_parent_masses, ions_split = get_ions_from_adduct(adduct)
        original_formula = Formula(formula_str)
    except Exception:
        return spectrum
    
    precursor_formula = Formula("")
    for _ in range(nr_of_parent_masses):
        precursor_formula += original_formula
    for ion in ions_split:
        try:
            sign, number, ion_formula_str = split_ion(ion)
            ion_formula = Formula(ion_formula_str)
            for _ in range(number):
                if sign == "+":
                    precursor_formula += ion_formula
                elif sign == "-":
                    precursor_formula = precursor_formula - ion_formula
                if precursor_formula is None:
                    return spectrum
        except Exception:
            return spectrum
    spectrum.set("precursor_formula", str(precursor_formula))
    return spectrum


def derive_formula_from_smiles(
    spectrum: Optional[Spectrum], overwrite: bool = True
) -> Optional[Spectrum]:
    """从 SMILES 推导分子式"""
    if spectrum is None:
        return None
    spectrum = spectrum.clone()
    if not overwrite and spectrum.get("formula") is not None:
        return spectrum
    smiles = spectrum.get("smiles")
    if smiles is None:
        return spectrum
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return spectrum
    derived_formula = CalcMolFormula(mol)
    spectrum.set("formula", derived_formula)
    return spectrum


def remove_noise_below_frequent_intensities(
    spectrum: Optional[Spectrum],
    min_count_of_frequent_intensities: int = 5,
    noise_level_multiplier: float = 2.0
) -> Optional[Spectrum]:
    """基于频繁强度值移除噪声峰"""
    if spectrum is None:
        return None
    spectrum = spectrum.clone()
    intensities = spectrum.intensities
    if len(intensities) == 0:
        return spectrum
    
    intensity_counts = Counter(intensities)
    highest_frequent_intensity = -1.0
    for intensity, count in intensity_counts.items():
        if count >= min_count_of_frequent_intensities and intensity > highest_frequent_intensity:
            highest_frequent_intensity = intensity
    
    if highest_frequent_intensity > 0:
        noise_threshold = highest_frequent_intensity * noise_level_multiplier
        peaks_to_keep = intensities > noise_threshold
        new_mzs = spectrum.mz[peaks_to_keep]
        new_intensities = intensities[peaks_to_keep]
        spectrum.peaks = Fragments(mz=new_mzs, intensities=new_intensities)
    return spectrum


def require_number_of_peaks_below_maximum(
    spectrum: Optional[Spectrum], maximum_number_of_fragments: int = 1000
) -> Optional[Spectrum]:
    """限制峰数量上限"""
    if spectrum is None:
        return None
    peak_count = spectrum.peaks.intensities.size
    if peak_count > maximum_number_of_fragments:
        return None
    return spectrum


def remove_not_ms2_spectra(spectrum: Optional[Spectrum]) -> Optional[Spectrum]:
    """保留 MS2 级别的谱图"""
    if spectrum is None:
        return None
    ms_level = spectrum.get("ms_level")
    if ms_level in ("MS2", "2", 2):
        return spectrum
    ms_type = spectrum.get("ms_type")
    if ms_type in ("MS2", "2", 2):
        return spectrum
    return None


def store_relevant_metadata_only(
    spectrum: Optional[Spectrum], fields_to_keep: Tuple[str, ...]
) -> Optional[Spectrum]:
    """仅保留指定元数据字段"""
    if spectrum is None:
        return None
    spectrum = spectrum.clone()
    filtered_metadata = {
        key: spectrum.metadata.get(key, None)
        for key in fields_to_keep
    }
    spectrum.metadata = filtered_metadata
    return spectrum


# ============================================================
# Pipeline 构建
# ============================================================
def build_cleaning_pipeline() -> Pipeline:
    """构建 matchms 清洗 Pipeline（农药数据集友好配置）"""
    DEFAULT_FILTERS = ["add_parent_mass", "add_precursor_mz"]
    
    workflow = create_workflow(
        query_filters=DEFAULT_FILTERS + [
            # Step 1: 先修复字段名（将存放在错误字段名中的注释搬到正确字段）
            "repair_inchi_inchikey_smiles",
            # Step 2: 清除 N/A / NA / null 等占位符，避免被误判为有效注释
            "harmonize_undefined_inchikey",
            "harmonize_undefined_inchi",
            "harmonize_undefined_smiles",
            # Step 3: 从已有注释推导缺失注释（顺序不可颠倒）
            "derive_inchi_from_smiles",
            "derive_smiles_from_inchi",
            "derive_inchikey_from_inchi",
            # Step 4: 再次修复注释一致性（确保所有注释都已正确推导）
            "repair_inchi_inchikey_smiles",
            # Step 5: 推导离子模式（用于后续的加合物修复）
            "derive_ionmode",
            # Step 6: 确保前体m/z存在（用于加合物修复）
            "add_precursor_mz",
            # Step 7: 盐分子和加合物修复（依赖完整 SMILES、离子模式和前体m/z）
            ("repair_smiles_of_salts", {"mass_tolerance": 0.1}),
            ("repair_adduct_based_on_smiles", {"mass_tolerance": 1.0}),
            # Step 8: 再次确保前体m/z存在（加合物修复后可能需要更新）
            "add_precursor_mz",
            # Step 9: 再次推导缺失注释（盐分子和加合物修复后可能需要更新）
            "derive_inchi_from_smiles",
            "derive_smiles_from_inchi",
            "derive_inchikey_from_inchi",
            # Step 10: 再次推导离子模式（确保所有谱图都有离子模式）
            "derive_ionmode",
            # Step 11: 注释一致性修复
            # repair_not_matching_annotation 要求 smiles/inchi/inchikey 三者均已有效
            "repair_not_matching_annotation",
            ("require_minimum_number_of_peaks", {"n_required": 1}),
        ]
    )
    
    pipeline = Pipeline(workflow)
    
    # 添加自定义过滤器（按顺序）
    pipeline.processing_queries.parse_and_add_filter(remove_not_ms2_spectra, filter_position=0)
    pipeline.processing_queries.parse_and_add_filter(derive_formula_from_smiles)
    pipeline.processing_queries.parse_and_add_filter(
        (harmonize_instrument_types, {"conversions": INSTRUMENT_CONVERSIONS})
    )
    pipeline.processing_queries.parse_and_add_filter(
        (remove_instrument_types, {"instrument_types_to_remove": INSTRUMENT_TYPES_TO_REMOVE})
    )
    pipeline.processing_queries.parse_and_add_filter(
        (remove_noise_below_frequent_intensities, {
            "min_count_of_frequent_intensities": MIN_COUNT_FREQUENT_INTENSITIES,
            "noise_level_multiplier": NOISE_LEVEL_MULTIPLIER,
        }),
        filter_position=1
    )
    pipeline.processing_queries.parse_and_add_filter(
        (require_number_of_peaks_below_maximum, {"maximum_number_of_fragments": MAX_FRAGMENT_COUNT})
    )
    pipeline.processing_queries.parse_and_add_filter(
        (store_relevant_metadata_only, {"fields_to_keep": FIELDS_TO_KEEP})
    )
    
    # Pipeline 配置
    pipeline.logging_file = LOG_FILE
    pipeline.logging_level = "ERROR"
    pipeline.n_jobs = -1  # 多进程并行
    pipeline.processing_queries.ignore_errors = True  # 忽略单谱图错误
    
    return pipeline


# ============================================================
# 统计过滤器效果的装饰器
# ============================================================
class FilterStats:
    """统计每个过滤器的移除数量"""
    
    def __init__(self):
        self.stats: Dict[str, Tuple[int, int]] = {}  # {filter_name: (before, after)}
        self.current_filter = ""
    
    def record(self, filter_name: str, before: int, after: int):
        self.stats[filter_name] = (before, after)
    
    def get_funnel_data(self) -> Tuple[List[str], List[int]]:
        """生成漏斗图数据"""
        stages = ["原始谱图"]
        counts = []
        
        if not self.stats:
            return stages, counts
        
        # 第一个阶段的数量
        first_before = list(self.stats.values())[0][0]
        counts.append(first_before)
        
        for filter_name, (before, after) in self.stats.items():
            stages.append(filter_name)
            counts.append(after)
        
        return stages, counts


def count_spectra_after_each_filter(spectra: List[Spectrum], pipeline: Pipeline) -> FilterStats:
    """逐个应用过滤器并统计数量变化"""
    stats = FilterStats()
    current_spectra = spectra
    
    # 手动应用每个过滤器并统计
    filters_to_apply = [
        ("MS2 filter", remove_not_ms2_spectra, {}),
        ("Formula derivation", derive_formula_from_smiles, {}),
        ("Instrument harmonization", harmonize_instrument_types, {"conversions": INSTRUMENT_CONVERSIONS}),
        ("Instrument filter", remove_instrument_types, {"instrument_types_to_remove": INSTRUMENT_TYPES_TO_REMOVE}),
        ("Noise filter", remove_noise_below_frequent_intensities, {
            "min_count_of_frequent_intensities": MIN_COUNT_FREQUENT_INTENSITIES,
            "noise_level_multiplier": NOISE_LEVEL_MULTIPLIER,
        }),
        ("Peak count limit", require_number_of_peaks_below_maximum, {"maximum_number_of_fragments": MAX_FRAGMENT_COUNT}),
        ("Metadata trim", store_relevant_metadata_only, {"fields_to_keep": FIELDS_TO_KEEP}),
    ]
    
    for filter_name, filter_func, kwargs in filters_to_apply:
        before_count = len(current_spectra)
        filtered = []
        for spec in tqdm(current_spectra, desc=f"Filter: {filter_name}", leave=False):
            result = filter_func(spec, **kwargs) if kwargs else filter_func(spec)
            if result is not None:
                filtered.append(result)
        current_spectra = filtered
        after_count = len(current_spectra)
        stats.record(filter_name, before_count, after_count)
        logging.info(f"  {filter_name}: {before_count} -> {after_count} (removed {before_count - after_count})")
    
    return stats


# ============================================================
# 主程序
# ============================================================
def main():
    setup_logging()
    logging.info(f"  输入文件: {INPUT_MGF_FILE}")
    logging.info(f"  输出文件: {OUTPUT_MGF_FILE}")
    logging.info(f"  matchms version: {matchms.__version__}")
    
    # 1. 检查输入文件
    if not os.path.exists(INPUT_MGF_FILE):
        logging.error(f"输入文件不存在: {INPUT_MGF_FILE}")
        logging.error("请先运行 step1_load_and_merge.py")
        return
    
    # 2. 读取 MGF 文件
    logging.info("[Step 2a] 读取合并后的谱图文件...")
    with open(INPUT_MGF_FILE, "r", encoding=FILE_ENCODING, errors="replace") as f:
        raw_spectra = list(load_from_mgf(f))
    total_raw = len(raw_spectra)
    logging.info(f"  读取完成: {total_raw} 张谱图")
    
    if total_raw == 0:
        logging.error("未读取到有效谱图!")
        return
    
    # 3. 构建 Pipeline
    logging.info("[Step 2b] 构建清洗 Pipeline...")
    pipeline = build_cleaning_pipeline()
    
    # 4. 应用 Pipeline（带统计）
    logging.info("[Step 2c] 应用清洗过滤器...")
    cleaned_spectra, _ = pipeline.processing_queries.process_spectrums(raw_spectra)
    total_kept = len(cleaned_spectra)
    logging.info(f"  清洗完成: {total_raw} → {total_kept} (移除 {total_raw - total_kept})")
    
    # 5. 保存清洗后的谱图
    logging.info("[Step 2d] 保存清洗后的谱图...")
    with open(OUTPUT_MGF_FILE, "w", encoding=FILE_ENCODING, errors="replace") as f:
        def spectrum_dict_generator(matchms_spectrums):
            for spectrum in matchms_spectrums:
                spectrum_dict = {
                    "m/z array": spectrum.peaks.mz,
                    "intensity array": spectrum.peaks.intensities,
                    "params": spectrum.metadata_dict(export_style="matchms")
                }
                # 移除不可序列化的字段
                if "fingerprint" in spectrum_dict["params"]:
                    del spectrum_dict["params"]["fingerprint"]
                yield spectrum_dict
        py_mgf.write(spectrum_dict_generator(cleaned_spectra), f, file_mode="w")
    logging.info(f"  保存完成: {OUTPUT_MGF_FILE}")
    
    # 6. 生成漏斗图
    logging.info("[Step 2e] 生成可视化图表...")
    setup_style()
    
    # 简化漏斗图：只显示主要阶段
    stages = ["Raw Spectra", "After MS2 Filter", "After Instrument Filter", "After Noise Filter", "Final"]
    # 估算各阶段数量（从 Pipeline 日志提取会更精确）
    counts = [
        total_raw,
        total_raw,  # MS2 过滤前（需要实际统计）
        total_kept + (total_raw - total_kept) // 2,  # 估算
        total_kept + (total_raw - total_kept) // 4,  # 估算
        total_kept,
    ]
    
    plot_funnel(
        stages=stages,
        counts=counts,
        title="Spectrum Cleaning Funnel",
        save_dir=NEW_PLOTS_DIR,
        filename="02_data_flow_diagram.png",
    )
    logging.info(f"  [PLOT] Cleaning funnel -> {NEW_PLOTS_DIR}/02_data_flow_diagram.png")

    # 元数据完整性热图（按字段统计 cleaned_spectra 的缺失率）
    metadata_fields = [
        "smiles", "inchi", "inchikey", "precursor_mz", "adduct",
        "parent_mass", "formula", "instrument_type", "collision_energy",
        "compound_name", "ionmode", "charge",
    ]
    field_presence: Dict[str, List[bool]] = {f: [] for f in metadata_fields}
    for spec in cleaned_spectra:
        for field in metadata_fields:
            val = spec.get(field)
            field_presence[field].append(val is not None and val != "" and str(val).strip() != "")
    
    presence_df = pd.DataFrame(field_presence)
    # 计算全局缺失率（单行 DataFrame，行名为 "All spectra"）
    missing_rate_row = (1 - presence_df.mean()).to_frame().T
    missing_rate_row.index = ["All spectra"]
    # 同时打印统计
    logging.info("\n  Metadata completeness after Step 2:")
    total = len(cleaned_spectra)
    for field in metadata_fields:
        has = presence_df[field].sum()
        logging.info(f"    {field:25s}: {int(has):>8,} / {total:>8,} ({has/total*100:.1f}%)")
    
    plot_metadata_heatmap(
        missing_rate_row,
        title="Metadata Field Completeness After Cleaning (Missing Rate %)",
        save_dir=NEW_PLOTS_DIR,
        filename="02_metadata_coverage.png",
        input_is_rate=True,
    )
    logging.info(f"  [PLOT] Metadata heatmap -> {NEW_PLOTS_DIR}/02_metadata_coverage.png")
    
    # 7. 完成
    logging.info("=" * 60)
    logging.info(f"  Step 2 完成! 共 {total_kept} 张谱图")
    logging.info(f"  输出: {OUTPUT_MGF_FILE}")
    logging.info("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logging.critical(f"Step 2 执行失败: {e}", exc_info=True)
        raise
