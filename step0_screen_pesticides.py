"""
初筛步骤: 从大型MSP库中筛选农药相关化合物

目标数据集:
- MoNA-export-LC-MS_Spectra.msp (1105MB)
- MassBank_NIST.msp (111MB)

筛选策略:
1. 农药类别关键词匹配
2. 农药常见化学骨架识别
3. 农药数据库交叉验证
"""

import os
import re
import csv
import json
import multiprocessing
from pathlib import Path
from typing import Set, List, Dict, Tuple
from functools import partial
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable

try:
    import matplotlib.pyplot as plt
    import seaborn as sns
except ImportError:
    plt = None
    sns = None

# ==================== 农药关键词库 ====================

# 农药类别(英文)
PESTICIDE_CLASSES = {
    "herbicide", "insecticide", "fungicide", "nematicide", "acaricide",
    "rodenticide", "molluscicide", "algicide", "bactericide", "virucide",
    "disinfectant", "biocide", "pesticide", "agrochemical", "agrichemical"
}

# 农药常见化学结构特征
PESTICIDE_SUBSTRUCTURES = {
    # 有机磷类
    "phosphorothioate", "phosphorodithioate", "phosphonate", "phosphoramidate",
    "phosphate ester", "organophosphate", "phosphorothioyl",
    
    # 氨基甲酸酯类
    "carbamate", "carbamoyl", "methylcarbamate", "dimethylcarbamate",
    
    # 拟除虫菊酯类
    "pyrethroid", "pyrethrin", "chrysanthemate", "cyclopropanecarboxylate",
    
    # 三唑类杀菌剂
    "triazole", "triazolyl", "conazole", "tebuconazole", "tricyclazole",
    
    # 酰胺类除草剂
    "acetamide", "anilide", "chloroacetamide", "propionamide",
    
    # 脲类除草剂
    "urea", "phenylurea", "sulfonylurea", "thioureido",
    
    # 除草剂类别
    "s-triazine", "triazine", "benzoic acid", "phenoxy", "dinitroaniline",
    "glyphosate", "paraquat", "diquat",
    
    # 杀虫剂类别
    "neonicotinoid", "oxadiazine", "diamide", "anthranilic diamide",
    "spinosyn", "avermectin", "milbemycin",
    
    # 除螨剂
    "tetrazine", "pyrazole", "pyridazinone",
    
    # 杀菌剂类别
    "strobilurin", "carboxamide", "benzimidazole", "imidazolinone",
    
    # 有机氯类
    "chlorinated hydrocarbon", "chloro", "DDT", "lindane",
    
    # 有机锡类
    "tin", "stannyl", "triphenyltin",
    
    # 其他
    "pyridine", "pyrimidine", "pyrazole", "triazole", "imidazole",
}

# 常见农药基团/片段
PESTICIDE_FRAGMENTS = {
    # 农药常见离子
    "chlorpyrifos", "dimethoate", "malathion", "parathion", "atrazine",
    "simazine", "imidacloprid", "acetamiprid", "thiamethoxam", "clothianidin",
    "lambda-cyhalothrin", "cypermethrin", "deltamethrin", "glyphosate",
    "carbendazim", "thiabendazole", "mancozeb", "propineb", "zineb",
    "prochloraz", "tebuconazole", "azoxystrobin", "kresoxim-methyl",
    "diuron", "isoproturon", "linuron", "chlorotoluron",
    "fluazifop", "quizalofop", "diclofop",
    "2,4-D", "MCPA", "mecoprop", "dicamba", "triclopyr",
    "propiconazole", "difenoconazole", "triadimefon", "myclobutanil",
    "abamectin", "emamectin", "ivermectin",
}

# 农药CAS号前缀模式 (部分农药家族有特定前缀)
PESTICIDE_CAS_PATTERNS = [
    r'\d{2,3}-\d{2}-\d',  # 标准CAS格式
]

# ==================== 工具函数 ====================

def clean_text(text: str) -> str:
    """标准化文本用于匹配"""
    if not text:
        return ""
    return text.lower().strip()

def is_pesticide_related(name: str, formula: str = "", 
                         smiles: str = "", inchikey: str = "") -> Tuple[bool, List[str]]:
    """
    判断化合物是否与农药相关
    
    返回: (是否相关, 匹配到的关键词列表)
    """
    if not name:
        return False, []
    
    # 准备所有文本字段
    all_text = " ".join([name, formula, smiles, inchikey]).lower()
    
    matched_keywords = []
    
    # 1. 农药类别词匹配
    for cls in PESTICIDE_CLASSES:
        if cls in all_text:
            matched_keywords.append(f"class:{cls}")
            if not formula and not smiles:  # 如果只有类别词,直接判定为相关
                return True, matched_keywords
    
    # 2. 化学结构特征匹配
    for struct in PESTICIDE_SUBSTRUCTURES:
        if struct in all_text:
            matched_keywords.append(f"struct:{struct}")
    
    # 3. 农药片段匹配
    for frag in PESTICIDE_FRAGMENTS:
        if frag.lower() in all_text:
            matched_keywords.append(f"fragment:{frag}")
    
    # 4. 农药数据库交叉验证 (如果有SMILES/InChIKey)
    # 这里可以后续添加与已知农药数据库的匹配
    
    # 判定规则: 至少匹配一个结构特征或一个农药片段
    is_related = len([k for k in matched_keywords if 'struct:' in k or 'fragment:' in k]) > 0
    
    return is_related, matched_keywords

def parse_msp_entry(lines: List[str]) -> Dict:
    """
    解析MSP条目
    
    返回包含元数据和峰信息的字典
    """
    entry = {}
    peaks = []
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        if ':' in line:
            # 元数据行
            key, value = line.split(':', 1)
            key = key.strip().lower()
            value = value.strip()
            
            # 转换为标准字段名
            if key == "name":
                entry['name'] = value
            elif key == "formula":
                entry['formula'] = value
            elif key == "smiles":
                entry['smiles'] = value
            elif key == "inchikey":
                entry['inchikey'] = value
            elif key == "exactmass":
                entry['exact_mass'] = float(value)
            elif key == "comment":
                entry['comment'] = value
            elif key == "synon":
                entry['synonyms'] = value
            elif key == "library":
                entry['library'] = value
            elif key == "cas_no":
                entry['cas'] = value
            else:
                entry[key] = value
        else:
            # 峰数据行 (格式: m/z intensity)
            try:
                parts = line.split()
                if len(parts) >= 2:
                    mz = float(parts[0])
                    intensity = float(parts[1])
                    peaks.append((mz, intensity))
            except (ValueError, IndexError):
                continue
    
    entry['peaks'] = peaks
    return entry

def screen_msp_file(input_path: str, output_path: str, 
                    min_peaks: int = 3) -> Dict:
    """
    筛选MSP文件中的农药相关化合物
    
    参数:
        input_path: 输入MSP文件路径
        output_path: 输出筛选后的MSP文件路径
        min_peaks: 最少峰数(低于此值的谱图会被跳过)
    
    返回: 筛选统计信息
    """
    print(f"\n正在处理: {os.path.basename(input_path)}")
    print(f"文件大小: {os.path.getsize(input_path)/1024/1024:.2f}MB")
    
    # 统计
    total_entries = 0
    kept_entries = 0
    skipped_no_peaks = 0
    skipped_unrelated = 0
    
    # 匹配关键词统计
    keyword_counts = {}
    
    # 读取并处理
    with open(input_path, 'r', encoding='utf-8', errors='ignore') as f_in, \
         open(output_path, 'w', encoding='utf-8') as f_out:
        
        entry_lines = []
        in_entry = False
        
        for line in tqdm(f_in, desc="Processing entries"):
            line = line.rstrip()
            
            if line.startswith('Name:'):
                # 新条目开始
                if entry_lines:
                    # 处理前一个条目
                    entry = parse_msp_entry(entry_lines)
                    total_entries += 1
                    
                    # 检查峰数
                    if len(entry.get('peaks', [])) < min_peaks:
                        skipped_no_peaks += 1
                        entry_lines = []
                        in_entry = False
                        continue
                    
                    # 农药相关性判断
                    name = entry.get('name', '')
                    formula = entry.get('formula', '')
                    smiles = entry.get('smiles', '')
                    inchikey = entry.get('inchikey', '')
                    
                    is_related, keywords = is_pesticide_related(name, formula, smiles, inchikey)
                    
                    # 统计关键词
                    for kw in keywords:
                        keyword_counts[kw] = keyword_counts.get(kw, 0) + 1
                    
                    if is_related:
                        # 保留条目
                        for el in entry_lines:
                            f_out.write(el + '\n')
                        kept_entries += 1
                    else:
                        skipped_unrelated += 1
                    
                    entry_lines = []
                
                entry_lines.append(line)
                in_entry = True
            elif in_entry:
                entry_lines.append(line)
        
        # 处理最后一个条目
        if entry_lines:
            entry = parse_msp_entry(entry_lines)
            total_entries += 1
            
            if len(entry.get('peaks', [])) < min_peaks:
                skipped_no_peaks += 1
            else:
                name = entry.get('name', '')
                formula = entry.get('formula', '')
                smiles = entry.get('smiles', '')
                inchikey = entry.get('inchikey', '')
                
                is_related, keywords = is_pesticide_related(name, formula, smiles, inchikey)
                
                for kw in keywords:
                    keyword_counts[kw] = keyword_counts.get(kw, 0) + 1
                
                if is_related:
                    for el in entry_lines:
                        f_out.write(el + '\n')
                    kept_entries += 1
                else:
                    skipped_unrelated += 1
    
    # 输出统计
    stats = {
        'total_entries': total_entries,
        'kept_entries': kept_entries,
        'skipped_no_peaks': skipped_no_peaks,
        'skipped_unrelated': skipped_unrelated,
        'keep_rate': kept_entries / total_entries * 100 if total_entries > 0 else 0,
        'keyword_counts': keyword_counts
    }
    
    return stats

def print_statistics(stats: Dict, filename: str):
    """打印筛选统计"""
    print(f"\n{'='*60}")
    print(f"{filename} 筛选统计")
    print(f"{'='*60}")
    print(f"总条目数: {stats['total_entries']}")
    print(f"保留条目: {stats['kept_entries']}")
    print(f"跳过(无峰): {stats['skipped_no_peaks']}")
    print(f"跳过(无关): {stats['skipped_unrelated']}")
    print(f"保留率: {stats['keep_rate']:.2f}%")
    
    # Top 匹配关键词
    print(f"\nTop 10 匹配关键词:")
    sorted_keywords = sorted(stats['keyword_counts'].items(), 
                            key=lambda x: x[1], reverse=True)
    for kw, count in sorted_keywords[:10]:
        print(f"  {kw}: {count}")

def main():
    """主函数"""
    # 路径配置
    input_dir = Path("E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries")
    output_dir = Path("E:/working/gym-test/dataconv_zjh/data/screened_libraries")
    output_dir.mkdir(exist_ok=True, parents=True)
    
    # 处理文件列表
    files_to_process = [
        "MoNA-export-LC-MS_Spectra.msp",
        "MassBank_NIST.msp",
        "ms2_spectra_corinna.mgf",
    ]
    
    all_stats = {}
    
    for filename in files_to_process:
        input_path = input_dir / filename
        output_path = output_dir / f"pesticides_only_{filename}"
        
        if not input_path.exists():
            print(f"\n警告: 文件不存在 - {input_path}")
            continue
        
        stats = screen_msp_file(str(input_path), str(output_path))
        all_stats[filename] = stats
        print_statistics(stats, filename)
        
        # 保存统计
        stats_path = output_dir / f"{filename}_screening_stats.csv"
        with open(stats_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['keyword', 'count'])
            for kw, count in sorted(stats['keyword_counts'].items(), 
                                   key=lambda x: x[1], reverse=True):
                writer.writerow([kw, count])
        print(f"\n统计已保存至: {stats_path}")
    
    # 汇总报告
    print(f"\n{'='*60}")
    print("汇总报告")
    print(f"{'='*60}")
    for filename, stats in all_stats.items():
        print(f"{filename}: {stats['kept_entries']}/{stats['total_entries']} ({stats['keep_rate']:.2f}%)")
    
    # 生成可视化图表
    if plt is not None:
        print(f"\n{'='*60}")
        print("生成可视化图表...")
        print(f"{'='*60}")
        
        # 创建plots目录
        plots_dir = Path("E:/working/gym-test/dataconv_zjh/数据处理/dataset_construction/plots/step0_pesticide_screening")
        plots_dir.mkdir(parents=True, exist_ok=True)
        
        # 1. 各文件筛选结果对比
        plt.figure(figsize=(12, 6))
        filenames = list(all_stats.keys())
        total_entries = [s['total_entries'] for s in all_stats.values()]
        kept_entries = [s['kept_entries'] for s in all_stats.values()]
        
        x = range(len(filenames))
        width = 0.35
        
        plt.bar([i - width/2 for i in x], total_entries, width, label='Total Entries')
        plt.bar([i + width/2 for i in x], kept_entries, width, label='Kept Entries')
        plt.xlabel('Files')
        plt.ylabel('Count')
        plt.title('Screening Results by File')
        plt.xticks(x, filenames, rotation=45, ha='right')
        plt.legend()
        plt.tight_layout()
        
        # 保存图表
        plot_path = plots_dir / "00_screening_results.png"
        plt.savefig(plot_path)
        print(f"  筛选结果图表已保存至: {plot_path}")
        plt.close()
        
        # 2. 关键词匹配统计（如果有）
        for filename, stats in all_stats.items():
            keyword_counts = stats.get('keyword_counts', {})
            if keyword_counts:
                # 取前10个最常见的关键词
                top_keywords = sorted(keyword_counts.items(), key=lambda x: x[1], reverse=True)[:10]
                if top_keywords:
                    plt.figure(figsize=(12, 6))
                    keywords, counts = zip(*top_keywords)
                    
                    plt.bar(range(len(keywords)), counts)
                    plt.xlabel('Keywords')
                    plt.ylabel('Count')
                    plt.title(f'Top 10 Keywords for {filename}')
                    plt.xticks(range(len(keywords)), keywords, rotation=45, ha='right')
                    plt.tight_layout()
                    
                    # 保存图表
                    plot_path = plots_dir / f"00_{filename}_keywords.png"
                    plt.savefig(plot_path)
                    print(f"  {filename}关键词图表已保存至: {plot_path}")
                    plt.close()

if __name__ == "__main__":
    main()
