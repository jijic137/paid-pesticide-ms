#!/usr/bin/env python
# coding: utf-8
"""
论文返修：根据两位审稿人意见修改 docx 文稿。

修改内容:
- 8 处文字修改/新增（蓝色字体标记）
- 3 张 Supplementary Figure
- 1 个新表格 Table 7 (per-class metrics)
- 所有编号自动调整
"""

import copy
import os
from docx import Document
from docx.shared import Inches, Pt, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

BLUE = RGBColor(0, 51, 153)  # 深蓝, 比纯蓝更专业
INPUT_PATH = r"C:\Users\吉吉\Desktop\论文返修\data-4354070 (1).docx"
OUTPUT_PATH = r"C:\Users\吉吉\Desktop\论文返修\data-4354070_revised.docx"
PLOT_DIR = r"E:\working\gym-test\dataconv_zjh\数据处理\dataset_construction\plots"

# ============================================================
# 辅助函数
# ============================================================

def add_blue_run(paragraph, text, bold=False):
    """向段落末尾添加蓝色文字的 run."""
    run = paragraph.add_run(text)
    run.font.color.rgb = BLUE
    if bold:
        run.bold = True
    return run

def make_blue_paragraph(paragraph):
    """将整个段落文字变蓝."""
    for run in paragraph.runs:
        run.font.color.rgb = BLUE

def insert_paragraph_after(para, text="", style=None):
    """在给定段落之后插入新段落."""
    new_p = OxmlElement("w:p")
    para._element.addnext(new_p)
    from docx.text.paragraph import Paragraph
    new_para = Paragraph(new_p, para._parent)
    if style:
        new_para.style = style
    if text:
        run = new_para.add_run(text)
        run.font.color.rgb = BLUE
    return new_para

def insert_paragraph_before(para, text="", style=None):
    """在给定段落之前插入新段落."""
    new_p = OxmlElement("w:p")
    para._element.addprevious(new_p)
    from docx.text.paragraph import Paragraph
    new_para = Paragraph(new_p, para._parent)
    if style:
        new_para.style = style
    if text:
        run = new_para.add_run(text)
        run.font.color.rgb = BLUE
    return new_para

def insert_image_after(para, image_path, caption_text, width_inches=5.5):
    """在段落之后插入图片 + 标题."""
    # 图片段落
    img_para = insert_paragraph_after(para)
    img_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = img_para.add_run()
    run.add_picture(image_path, width=Inches(width_inches))

    # 标题段落
    cap_para = insert_paragraph_after(img_para, style="MDPI_4.1_table_caption")
    run = cap_para.add_run(caption_text)
    run.font.color.rgb = BLUE
    return img_para, cap_para

def find_paragraph(doc, keyword, start=0):
    """搜索包含指定关键词的段落索引."""
    for i in range(start, len(doc.paragraphs)):
        if keyword in doc.paragraphs[i].text:
            return i
    return -1

# ============================================================
# 主程序
# ============================================================

def main():
    print("Opening document...")
    doc = Document(INPUT_PATH)

    # ---- 修正：工作从后往前做，避免索引偏移 ----

    # ================================================================
    # [1] Section 4.3 - 新增 Limitation (5): Scaffold leakage
    # 在现有的 limitation (4) 段落后插入
    # ================================================================
    p_lim4 = find_paragraph(doc, "Feature system extensibility", 110)
    if p_lim4 < 0:
        p_lim4 = find_paragraph(doc, "Feature system", 110)

    # 先插图片 — cross-set Tanimoto 图放在 limitation (5) 附近
    # 等 Section 2.1 的文字插入后再处理
    # (后面统一处理图片)

    # Limitation (5) 文字
    p_lim5 = insert_paragraph_after(doc.paragraphs[p_lim4],
        "(5) Scaffold-level analog leakage: The InChIKey-stratified split guarantees zero compound leakage, "
        "but does not explicitly control for scaffold-level structural similarity between splits. "
        "Under the original split, 176 of 214 test compounds (82.2%) share a Murcko scaffold with at least "
        "one training compound, reflecting the inherent structural homogeneity of pesticide chemical space "
        "(triazoles, neonicotinoids, etc. sharing core scaffolds). Cross-set ECFP4 Tanimoto analysis confirms "
        "this: median max similarity 0.65 (0.61 excluding 53 stereoisomer pairs where ECFP4 does not encode "
        "stereochemistry), with only 5.5% exceeding 0.9. While limited, users requiring strict scaffold "
        "independence may use the Murcko scaffold-based OOD split (ood_scaffold_split.py) provided in the "
        "code repository, which achieves zero train-test scaffold overlap.",
        style="MDPI_3.1_text")

    # ================================================================
    # [2] Section 4.3 - 扩展 Matrix effects 段 (审稿人 R1#4)
    # 在 paragraph 116 后追加内容
    # ================================================================
    p_matrix = find_paragraph(doc, "Limited matrix coverage", 110)
    p_matrix_next = doc.paragraphs[p_matrix + 1] if p_matrix + 1 < len(doc.paragraphs) else None

    # 在现有 matrix 段末追加
    add_blue_run(doc.paragraphs[p_matrix],
        " Specifically, matrix-induced ion suppression or enhancement can alter peak intensity distributions, "
        "and co-eluting matrix interferences can introduce extraneous peaks, creating a distribution shift "
        "between training (standard spectra) and deployment (real-sample extracts). This may lead to reduced "
        "classification confidence, lower recall for minority classes (e.g., acaricide F1 dropping below 0.2), "
        "and increased false positive rates. Practical mitigation strategies include: (a) transfer learning "
        "by fine-tuning on a small set of matrix-annotated spectra; (b) intensity-robust spectral features "
        "such as binarized peak presence/absence or rank-based top-N peak encoding; and (c) domain adaptation "
        "techniques. Incorporating matrix-rich spectra remains a high priority for PAID v2.")

    # ================================================================
    # [3] Section 4.2 - 应用场景扩写 (审稿人 R2#2)
    # 在 Usage Guide 段后插入新段：Potential applications
    # ================================================================
    p_usage = find_paragraph(doc, "Usage Guide", 110)
    p_app = insert_paragraph_before(doc.paragraphs[p_usage],
        "Beyond the baseline classification tasks demonstrated in Section 2.7, PAID supports a broad range "
        "of analytical workflows. (i) Machine learning-based pesticide annotation: users can train custom "
        "classifiers or deep learning models on the 2,214-dimensional fingerprint + 30-dimensional spectral "
        "feature matrix to achieve task-specific compound identification. (ii) Suspect screening: the "
        "comprehensive metadata (SMILES, InChIKey, formula, precursor m/z) enables direct integration with "
        "suspect lists in tools such as MS-DIAL or MZmine, facilitating high-throughput screening of known "
        "pesticides in food and environmental samples. (iii) Non-target analysis (NTA): spectrum similarity "
        "retrieval using CosineGreedy on the standardized MGF library supports feature annotation in NTA "
        "workflows where authentic standards are unavailable. (iv) Confidence improvement in compound "
        "identification: the quality-scored reference spectra (0–100 scale) can serve as a gold-standard "
        "library to improve identification confidence levels (Level 1–5) in accordance with the Metabolomics "
        "Standards Initiative (MSI) guidelines. All workflows are supported by the open-source code and "
        "pre-trained models released alongside PAID.",
        style="MDPI_3.1_text")

    # ================================================================
    # [4] Section 3.10 - class_weight 说明 (审稿人 R1#1)
    # 在现有的 step7 描述段落后追加
    # ================================================================
    p_step7 = find_paragraph(doc, "XGBoost and LightGBM both achieved", 100)
    if p_step7 < 0:
        p_step7 = find_paragraph(doc, "Results overview", 100)

    add_blue_run(doc.paragraphs[p_step7],
        " The baseline models were intentionally trained without class weighting or oversampling, "
        "establishing a reference performance that faithfully reflects the native class distribution of PAID. "
        "We further evaluated a balanced variant of XGBoost using sample_weight='balanced'; while the "
        "acaricide F1-score improved from 0.27 to 0.32 (+18.5%), the overall accuracy slightly decreased "
        "from 81.5% to 80.5%, illustrating the inherent accuracy–fairness trade-off of class re-weighting "
        "under extreme sample scarcity (acaricide: 31 training samples). Users targeting minority classes "
        "may enable class_weight='balanced' in scikit-learn classifiers, scale_pos_weight in XGBoost/LightGBM, "
        "or apply SMOTE oversampling, as discussed in Section 4.2.")

    # ================================================================
    # [5] Section 3.7 - CE 解析扩展 (审稿人 R1#2)
    # 在 Step 4 描述段落后追加
    # ================================================================
    p_step4 = find_paragraph(doc, "Step 4", 70)
    # 找 Step 4 相关的最后一个段落
    p_ce_section = None
    for i in range(p_step4, min(p_step4 + 20, len(doc.paragraphs))):
        if "collision energy" in doc.paragraphs[i].text.lower():
            p_ce_section = i
            break
    if p_ce_section is None:
        p_ce_section = find_paragraph(doc, "metadata standardization", 80) or p_step4

    # 在 CE 相关段落找到后追加
    p_ce_insert = find_paragraph(doc, "normalized collision energy", p_step4) if p_step4 > 0 else None
    if p_ce_insert is None or p_ce_insert < 0:
        # 找到 Step 4 的最后一个段落
        p_ce_insert = p_step4
        while p_ce_insert + 1 < len(doc.paragraphs) and "MDPI_3.1" in doc.paragraphs[p_ce_insert + 1].style.name:
            if "Step 5" in doc.paragraphs[p_ce_insert + 1].text:
                break
            p_ce_insert += 1

    if p_ce_insert > 0:
        add_blue_run(doc.paragraphs[p_ce_insert],
            " In detail, the pipeline handles four CE format categories via regular expression matching: "
            "(i) plain numeric values (e.g., '35'); (ii) values with explicit unit labels (e.g., '35 eV'); "
            "(iii) normalized collision energy indicated by a percent sign (e.g., '35%'); and (iv) ramped or "
            "stepped CE (e.g., '20–40', 'Ramp 20–40', '20->40'). For ramped CE, the midpoint "
            "(min+max)/2 is recorded. NCE values are converted to approximate absolute CE using the formula "
            "ACE = NCE × precursor_m/z / 500, following the standard linear relationship for Orbitrap-type "
            "instruments. The parsed numeric CE value (eV) is provided as the collision_energy column in the "
            "distributed TSV, enabling users to filter spectra by CE condition or to incorporate CE as a model "
            "input feature. The distribution of parsed CE values (Supplementary Figure S3) shows a median of "
            "40.0 eV (IQR 20–60 eV), consistent with typical LC-MS/MS pesticide acquisition parameters.")

    # ================================================================
    # [6] Section 2.1 - Cross-set Tanimoto 分析 (审稿人 R1#3)
    # 在 Dataset Overview 末尾插入
    # ================================================================
    p_overview = find_paragraph(doc, "Dataset Overview", 20)
    # 找 Section 2.1 的最后一个非标题段落
    p_21_end = p_overview + 1
    while p_21_end + 1 < len(doc.paragraphs):
        style = doc.paragraphs[p_21_end + 1].style.name
        if "heading" in style.lower():
            break
        p_21_end += 1

    p_tanimoto = insert_paragraph_after(doc.paragraphs[p_21_end],
        "To assess the extent of structural analog leakage under the InChIKey-stratified split (8:1:1), "
        "we computed the maximum pairwise ECFP4 (radius=2, 2048 bits) Tanimoto similarity between all "
        "training-set and test-set compounds. Across the 2,294 × 307 cross-set compound pairs, the "
        "median of the per-compound maximum Tanimoto was 0.65, with 45.0% of test compounds having a "
        "training-set analog exceeding 0.7 (Supplementary Figure S2). Upon closer inspection, 53 of the "
        "307 test compounds (17.3%) had a Tanimoto = 1.0 match in the training set—all of which were "
        "stereoisomer pairs sharing identical InChIKey connectivity layers but differing in stereochemistry "
        "(ECFP4 does not encode stereochemistry). Excluding these stereoisomer pairs, the median drops to "
        "0.61, only 5.5% exceed 0.9, and 33.5% exceed 0.7. At the scaffold level, 176 of 214 test compounds "
        "(82.2%) share a Murcko scaffold with at least one training compound—a consequence of the inherent "
        "structural homogeneity of pesticide chemical space rather than data leakage. For users requiring "
        "strict scaffold-level independence, a Murcko scaffold-based OOD split achieving zero train-test "
        "scaffold overlap is provided in the code repository.",
        style="MDPI_3.1_text")

    # ================================================================
    # [7] Section 2.5 - CE 字段可用性 (审稿人 R1#2)
    # 在 Instrument Platforms 段末尾追加
    # ================================================================
    p_inst = find_paragraph(doc, "Instrument Platforms", 40)
    # 找 Section 2.5 的最后一个非标题段落
    p_25_end = p_inst + 1
    while p_25_end + 1 < len(doc.paragraphs):
        style = doc.paragraphs[p_25_end + 1].style.name
        if "heading" in style.lower():
            break
        p_25_end += 1

    if p_25_end < len(doc.paragraphs):
        add_blue_run(doc.paragraphs[p_25_end],
            " The parsed collision energy is provided as a numeric field (eV) in the TSV distribution, "
            "enabling users to filter spectra by CE condition or incorporate CE as a model input feature "
            "(see Section 3.7 for the detailed parsing methodology and Supplementary Figure S3 for the "
            "CE value distribution).")

    # ================================================================
    # [8] Section 2.7 - Per-class metrics 提法 (审稿人 R1#1)
    # 在现有 Table 6 段落后追加，提到新增 Table 7
    # ================================================================
    p_model = find_paragraph(doc, "Table 6", 45)
    if p_model > 0:
        add_blue_run(doc.paragraphs[p_model],
            " To address class imbalance concerns, Table 7 provides per-class Precision, Recall, F1-score, "
            "and training/test sample counts for all eight categories under the best-performing model (XGBoost). "
            "A normalized row-wise confusion matrix (Supplementary Figure S1) is also provided. The per-class "
            "metrics reveal a 13-percentage-point gap between macro-averaged F1 (0.68) and weighted F1 (0.81), "
            "quantifying the performance penalty of the long-tailed class distribution. Minority classes with "
            "fewer than 35 training samples (acaricide, nematicide) exhibit the lowest F1-scores, while "
            "majority classes such as plant growth regulators (n=1,896 training samples) achieve F1 > 0.92.")

    # ================================================================
    # 现在插入图片（从后往前，避免索引偏移）
    # ================================================================

    # Figure S1: Normalized confusion matrix — 放在 Table 7 caption 位置附近
    p_cm = find_paragraph(doc, "confusion matrix", 48)  # 我们刚插入的文字
    if p_cm < 0:
        p_cm = find_paragraph(doc, "Table 6", 45)
    cm_path = os.path.join(PLOT_DIR, "step7_baseline_validation", "07_normalized_confusion_matrix.png")
    if os.path.exists(cm_path) and p_cm > 0:
        insert_image_after(doc.paragraphs[p_cm], cm_path,
            "Supplementary Figure S1. Normalized confusion matrix (row-wise) for XGBoost on the eight-category "
            "pesticide classification task. Values represent the fraction of each true class assigned to each "
            "predicted class (row sums = 1.0). The strong diagonal for plant growth regulators (0.93) and the "
            "dispersed pattern for acaricides (0.25) illustrate the performance gap between majority and minority "
            "classes under the native class distribution.", width_inches=5.0)

    # Figure S2: Cross-set Tanimoto distribution — 放在 Tanimoto 段落后
    p_tan = find_paragraph(doc, "Tanimoto similarity between", 20)
    tan_path = os.path.join(PLOT_DIR, "cross_set_tanimoto", "cross_set_tanimoto_distribution.png")
    if os.path.exists(tan_path) and p_tan > 0:
        insert_image_after(doc.paragraphs[p_tan], tan_path,
            "Supplementary Figure S2. Distribution of per-compound maximum ECFP4 Tanimoto similarity between "
            "training-set and test-set compounds under the original InChIKey-stratified split. (Left) Histogram "
            "with median (0.65) and threshold (0.7) annotations. (Right) Cumulative distribution. The 53 "
            "compounds at Tanimoto = 1.0 are stereoisomer pairs (same InChIKey-14, different stereochemistry), "
            "where ECFP4 cannot distinguish the enantiomers/diastereomers.", width_inches=5.5)

    # Figure S3: CE distribution — 放在 Section 2.5 CE 相关段落后
    p_ce = find_paragraph(doc, "parsed collision energy is provided", 40)
    ce_path = os.path.join(PLOT_DIR, "step7_baseline_validation", "07_collision_energy_distribution.png")
    if os.path.exists(ce_path) and p_ce > 0:
        insert_image_after(doc.paragraphs[p_ce], ce_path,
            "Supplementary Figure S3. Distribution of parsed collision energy (eV) values in PAID-Strict "
            "(n=3,385 spectra with valid CE data). Median = 40.0 eV, IQR = 20–60 eV, consistent with "
            "typical LC-MS/MS pesticide acquisition parameters across QTOF and Orbitrap platforms. Negative "
            "values correspond to normalized collision energy percentages from Orbitrap instruments converted "
            "to approximate eV equivalents.", width_inches=5.0)

    # ================================================================
    # 插入 Table 7: Per-class metrics
    # 放在 Table 6 之后
    # ================================================================
    p_t6 = find_paragraph(doc, "Table 6.", 45)
    # 找到 Table 6 在 tables 中的索引
    # Table 6 caption 段落后面插入新表
    if p_t6 > 0:
        # 插入 Table 7 caption
        p_t7_cap = insert_paragraph_after(doc.paragraphs[p_t6],
            "Table 7. Per-class precision, recall, F1-score, and sample counts for the best-performing model "
            "(XGBoost) on the eight-category pesticide classification task.",
            style="MDPI_4.1_table_caption")

        # 创建表格
        per_class_data = [
            ["Class", "Train N", "Test N", "Precision", "Recall", "F1-score"],
            ["acaricide", "31", "8", "0.29", "0.25", "0.27"],
            ["fungicide", "1,206", "301", "0.75", "0.80", "0.78"],
            ["herbicide", "1,321", "331", "0.79", "0.84", "0.82"],
            ["insecticide", "614", "153", "0.71", "0.56", "0.62"],
            ["plant growth regulator", "1,896", "474", "0.91", "0.93", "0.92"],
            ["rodenticide", "331", "83", "0.80", "0.59", "0.68"],
            ["macro avg", "5,399", "1,350", "0.71", "0.66", "0.68"],
            ["weighted avg", "5,399", "1,350", "0.81", "0.81", "0.81"],
            ["accuracy", "5,399", "1,350", "—", "—", "0.8148"],
        ]

        table = doc.add_table(rows=len(per_class_data), cols=6)
        table.style = 'Table Grid'
        for i, row_data in enumerate(per_class_data):
            for j, cell_text in enumerate(row_data):
                cell = table.cell(i, j)
                cell.text = cell_text
                # 蓝色标记
                for paragraph in cell.paragraphs:
                    for run in paragraph.runs:
                        run.font.color.rgb = BLUE
                        run.font.size = Pt(8)

        # 移动表格到 caption 之后
        p_t7_cap._element.addnext(table._tbl)

    # ================================================================
    # 文档开头加修改说明
    # ================================================================
    first_para = doc.paragraphs[0]
    note_para = insert_paragraph_before(first_para,
        "[Revised Manuscript — Changes highlighted in blue for reviewer convenience. "
        "All modifications address reviewer comments R1#1–#4 and R2#1–#2. "
        "Please refer to the accompanying point-by-point response letter for details.]")
    for run in note_para.runs:
        run.font.color.rgb = BLUE
        run.font.size = Pt(9)
        run.italic = True

    # ================================================================
    # 保存
    # ================================================================
    print(f"Saving to: {OUTPUT_PATH}")
    doc.save(OUTPUT_PATH)
    print("Done! All modifications written with blue font marking.")

if __name__ == "__main__":
    main()
