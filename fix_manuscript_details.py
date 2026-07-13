#!/usr/bin/env python
"""修复论文稿细节：命名、nematicide排除说明、QTOF/Orbitrap CE对比。"""
import os
from docx import Document
from docx.shared import RGBColor, Pt
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from docx.text.paragraph import Paragraph

BLUE = RGBColor(0, 51, 153)
INPUT_PATH = r"C:\Users\吉吉\Desktop\论文返修\data-4354070_revised.docx"
OUTPUT_PATH = r"C:\Users\吉吉\Desktop\论文返修\data-4354070_revised.docx"

doc = Document(INPUT_PATH)

def add_blue(para, text):
    run = para.add_run(text)
    run.font.color.rgb = BLUE
    return run

# ============================================================
# Fix 1: 全局替换 "Supplementary Figure S" → "Figure S"
# (MDPI 惯例: 不加 "Supplementary" 前缀)
# ============================================================
count = 0
for p in doc.paragraphs:
    for run in p.runs:
        if "Supplementary Figure S" in (run.text or ""):
            run.text = run.text.replace("Supplementary Figure S", "Figure S")
            count += 1
# Also check tables
for table in doc.tables:
    for row in table.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                for run in p.runs:
                    if "Supplementary Figure S" in (run.text or ""):
                        run.text = run.text.replace("Supplementary Figure S", "Figure S")
                        count += 1
print(f"Fix 1: Renamed {count} occurrences of 'Supplementary Figure S' -> 'Figure S'")

# ============================================================
# Fix 2: 在 Table 7 相关段落后追加 nematicide 排除说明
# ============================================================
for i, p in enumerate(doc.paragraphs):
    if "nematicide" in p.text and "exhibit the lowest" in p.text:
        add_blue(p, " (Nematicide, with only 1 sample in the entire dataset, "
                  "was excluded from classification model training and evaluation as it could not "
                  "be stratified into the train/test split.)")
        print(f"Fix 2: Added nematicide exclusion note at paragraph {i}")
        break

# ============================================================
# Fix 3: Section 3.7 CE段落补充 QTOF vs Orbitrap 对比
# ============================================================
for i, p in enumerate(doc.paragraphs):
    if "four CE format categories" in p.text and "ACE = NCE" in p.text:
        add_blue(p, " For QTOF platforms, collision energy is typically reported as "
                  "absolute eV values (formats i and ii), while Orbitrap platforms commonly use "
                  "normalized collision energy (NCE) percentages (format iii), which are subsequently "
                  "converted via the ACE formula.")
        print(f"Fix 3: Added QTOF vs Orbitrap CE comparison at paragraph {i}")
        break

# ============================================================
# Fix 4: 替换 Table 7 中的 "Supplementary Figure S1" 引用为 "Figure S1"
# ============================================================
for i, p in enumerate(doc.paragraphs):
    if "Supplementary Figure" in (p.text or ""):
        for run in p.runs:
            if "Supplementary Figure" in (run.text or ""):
                run.text = run.text.replace("Supplementary Figure ", "Figure S")
                print(f"Fix 4: Cleaned '{run.text[:60]}...' at paragraph {i}")

# ============================================================
# Fix 5: 文档开头修改说明更新
# ============================================================
for i, p in enumerate(doc.paragraphs):
    if "Revised Manuscript" in (p.text or "") and "Changes highlighted" in (p.text or ""):
        p.runs[0].text = ("[Revised Manuscript — Changes highlighted in blue for reviewer convenience. "
                          "All modifications address Reviewer 1 comments #1–#4 and Reviewer 2 comments #1–#2. "
                          "Please refer to the accompanying point-by-point response letter for details. "
                          "Figure numbers for newly added figures follow MDPI convention (Figure S1, S2, S3).]")
        print(f"Fix 5: Updated revision header at paragraph {i}")
        break

doc.save(OUTPUT_PATH)
print(f"\nSaved: {OUTPUT_PATH}")
print("All fixes applied.")
