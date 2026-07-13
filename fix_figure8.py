#!/usr/bin/env python
"""修复 Figure 8：解决小类别标签重叠问题，重新生成高质量版本。"""
import os, sys, warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

warnings.filterwarnings("ignore")

INPUT_CSV = "E:/working/gym-test/dataconv_zjh/data/unprocessed_libraries/step6_output/final_dataset_metadata.csv"
OUT_DIR = "E:/working/gym-test/dataconv_zjh/数据处理/dataset_construction/plots/step6_dataset_analysis"
os.makedirs(OUT_DIR, exist_ok=True)

DPI = 300
plt.rcParams.update({
    "font.family": "Arial", "font.size": 10,
    "figure.dpi": DPI, "savefig.dpi": DPI,
})

df = pd.read_csv(INPUT_CSV)
class_counts = df["primary_pesticide_class"].value_counts()
print(f"Classes: {dict(class_counts)}")

# ============================================================
# Figure 8: 农药类别分布 (a) 横向柱状图 (b) 饼图
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# 颜色映射（固定，保证可复现）
colors = ["#0173B2", "#DE8F05", "#029E73", "#CC78BC", "#CA9161", "#949494", "#ECE133", "#FBAFE4"][:len(class_counts)]
color_dict = dict(zip(class_counts.index, colors))

# (a) 横向柱状图 — 避免 X 轴标签重叠
classes_ordered = class_counts.sort_values(ascending=True)  # 从小到大排列
bars = ax1.barh(range(len(classes_ordered)), classes_ordered.values,
                color=[color_dict[c] for c in classes_ordered.index], edgecolor="white", linewidth=0.8)
ax1.set_yticks(range(len(classes_ordered)))
ax1.set_yticklabels(classes_ordered.index, fontsize=10)
ax1.set_xlabel("Number of spectra", fontsize=12)
ax1.set_title("(a) Spectral count by pesticide category", fontsize=13, fontweight="bold")
# 在柱上标注数值和占比
total = class_counts.sum()
for i, (cls, cnt) in enumerate(classes_ordered.items()):
    pct = cnt / total * 100
    ax1.text(cnt + 10, i, f"{cnt} ({pct:.1f}%)", va="center", fontsize=8, color="#333333")
ax1.set_xlim(0, classes_ordered.max() * 1.25)
ax1.grid(axis="x", alpha=0.3)

# (b) 饼图 — 占比<2%的类别不显示百分比标签，避免重叠
def autopct_filter(pct):
    """占比低于 2% 的 slice 不显示标签."""
    return f"{pct:.1f}%" if pct >= 2 else ""

wedges, texts, autotexts = ax2.pie(
    class_counts.values,
    labels=None,
    autopct=autopct_filter,
    colors=[color_dict[c] for c in class_counts.index],
    startangle=90,
    pctdistance=0.72,
    wedgeprops={"edgecolor": "white", "linewidth": 1},
)
# 确保 autopct 字体大小合适
for at in autotexts:
    at.set_fontsize(9)
ax2.set_title("(b) Category proportion", fontsize=13, fontweight="bold")
# legend — 小类(<2%) 用 ↑ 标记指向对应 wedge
legend_labels = []
for cls, cnt in class_counts.items():
    pct = cnt / total * 100
    if pct < 2:
        legend_labels.append(f"↑ {cls} ({cnt}, {pct:.1f}%)")
    else:
        legend_labels.append(f"{cls} ({cnt}, {pct:.1f}%)")
ax2.legend(wedges, legend_labels, title="Pesticide categories",
           loc="center left", bbox_to_anchor=(1, 0.5), fontsize=8, title_fontsize=9)

plt.tight_layout()
out_path = os.path.join(OUT_DIR, "Figure8_pesticide_category_distribution.png")
fig.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
print(f"[OK] Figure 8 saved: {out_path}")
plt.close()

# 同时重新保存旧的 bar 和 pie 文件名以保持兼容
fig2, ax = plt.subplots(figsize=(12, 6))
bars2 = ax.barh(range(len(classes_ordered)), classes_ordered.values,
                color=[color_dict[c] for c in classes_ordered.index], edgecolor="white")
ax.set_yticks(range(len(classes_ordered)))
ax.set_yticklabels(classes_ordered.index, fontsize=11)
ax.set_xlabel("Number of spectra")
ax.set_title("PAID-Strict: Spectral count by pesticide category")
for i, (cls, cnt) in enumerate(classes_ordered.items()):
    ax.text(cnt + 5, i, f"{cnt} ({cnt/total*100:.1f}%)", va="center", fontsize=9)
ax.set_xlim(0, classes_ordered.max() * 1.25)
ax.grid(axis="x", alpha=0.3)
fig2.savefig(os.path.join(OUT_DIR, "06_pesticide_category_balance.png"), dpi=DPI, bbox_inches="tight", facecolor="white")
plt.close(fig2)
print(f"[OK] Balance chart updated: {OUT_DIR}/06_pesticide_category_balance.png")

fig3, ax3 = plt.subplots(figsize=(10, 8))
wedges3, _, autotexts3 = ax3.pie(
    class_counts.values, labels=None, autopct="%1.1f%%",
    colors=[color_dict[c] for c in class_counts.index],
    startangle=90, pctdistance=0.75,
    wedgeprops={"edgecolor": "white", "linewidth": 1})
ax3.set_title("PAID-Strict: Pesticide category proportion")
ax3.legend(wedges3, legend_labels, title="Categories",
           loc="center left", bbox_to_anchor=(1, 0.5), fontsize=8)
fig3.savefig(os.path.join(OUT_DIR, "06_pesticide_category_pie.png"), dpi=DPI, bbox_inches="tight", facecolor="white")
plt.close(fig3)
print(f"[OK] Pie chart updated: {OUT_DIR}/06_pesticide_category_pie.png")
print("DONE")
