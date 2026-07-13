#!/usr/bin/env python
# coding: utf-8
"""
Shared plotting utilities for pesticide MS dataset construction.
Provides unified color schemes, font configurations, and common chart templates for step1-5.
All figures are saved as PNG (DPI=300 for publication quality).
"""

import os
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server/script environments
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

# ============================================================
# Global Style Configuration - Scientific Publication Standard
# ============================================================
DPI = 300  # Publication quality (was 150)
FONT_FAMILY = "Arial"  # Standard scientific font
FONT_SIZE_TITLE = 14
FONT_SIZE_LABEL = 12
FONT_SIZE_TICK = 10
FONT_SIZE_LEGEND = 10
FIGSIZE_DEFAULT = (10, 6)


def fmt_num(n: int) -> str:
    """Format integer per MDPI style: comma only for 5+ digits (e.g. 1200, 10,000)."""
    if abs(n) >= 10000:
        return f"{n:,}"
    return f"{n}"

# Color palette - Nature/Science style (colorblind-friendly, elegant)
# Inspired by Wong's color palette with modern adjustments
PALETTE_MAIN = [
    "#0173B2",  # Deep blue - professional
    "#DE8F05",  # Orange - vibrant
    "#029E73",  # Teal - elegant
    "#CC78BC",  # Purple - soft
    "#ECE133",  # Yellow - accent
    "#CA9161",  # Brown - warm
    "#949494",  # Gray - neutral
    "#FBAFE4",  # Pink - light
]

# Action-specific colors
COLOR_KEEP = "#0173B2"      # Blue for retained
COLOR_REMOVE = "#CC3311"    # Red for removed
COLOR_PASS = "#029E73"      # Green for passed
COLOR_FAIL = "#DE8F05"      # Orange for failed


def setup_style() -> None:
    """
    Set global matplotlib/seaborn style for scientific publications.
    Call this once at the beginning of each script.
    
    Style features:
    - Clean, minimal grid (not distracting)
    - Professional fonts (Arial/Helvetica)
    - Proper spacing and margins
    - High DPI for print quality
    """
    # Font configuration - standard scientific fonts
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    
    # Font sizes - following Nature/Science guidelines
    plt.rcParams["font.size"] = FONT_SIZE_TICK
    plt.rcParams["axes.titlesize"] = FONT_SIZE_TITLE
    plt.rcParams["axes.labelsize"] = FONT_SIZE_LABEL
    plt.rcParams["xtick.labelsize"] = FONT_SIZE_TICK
    plt.rcParams["ytick.labelsize"] = FONT_SIZE_TICK
    plt.rcParams["legend.fontsize"] = FONT_SIZE_LEGEND
    
    # Figure quality - publication standard
    plt.rcParams["figure.dpi"] = DPI
    plt.rcParams["savefig.dpi"] = DPI
    plt.rcParams["savefig.format"] = "png"
    plt.rcParams["savefig.bbox"] = "tight"
    plt.rcParams["savefig.facecolor"] = "white"
    plt.rcParams["figure.facecolor"] = "white"
    
    # Axes style - clean and elegant
    plt.rcParams["axes.linewidth"] = 1.2
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.3
    plt.rcParams["grid.linestyle"] = "--"
    plt.rcParams["grid.linewidth"] = 0.5
    
    # Tick style
    plt.rcParams["xtick.major.size"] = 5
    plt.rcParams["ytick.major.size"] = 5
    plt.rcParams["xtick.minor.size"] = 3
    plt.rcParams["ytick.minor.size"] = 3
    plt.rcParams["xtick.major.width"] = 1.0
    plt.rcParams["ytick.major.width"] = 1.0
    
    # Spines - remove top and right for cleaner look
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    
    # Seaborn style
    sns.set_style("whitegrid", {
        "grid.linestyle": "--",
        "grid.alpha": 0.3,
        "axes.edgecolor": ".15",
    })
    sns.set_palette(PALETTE_MAIN)


def save_figure(fig: plt.Figure, save_dir: str, filename: str, close: bool = True) -> str:
    """Save figure to specified directory and return full path."""
    os.makedirs(save_dir, exist_ok=True)
    filepath = os.path.join(save_dir, filename)
    fig.savefig(filepath, dpi=DPI, bbox_inches="tight", facecolor="white")
    if close:
        plt.close(fig)
    return filepath


def get_step_plot_dir(step: int) -> str:
    """Get the plot directory for a specific step."""
    step_dirs = {
        0: "step0_data_filtering",
        1: "step1_data_loading",
        2: "step2_data_cleaning",
        3: "step3_deduplication",
        4: "step4_standardization",
        5: "step5_data_export",
        6: "step6_dataset_analysis",
        7: "step7_baseline_validation"
    }
    step_name = step_dirs.get(step, f"step{step}_unknown")
    return os.path.join("plots", step_name)


# ============================================================
# Funnel Chart
# ============================================================
def plot_funnel(
    stages: List[str],
    counts: List[int],
    title: str = "Data Processing Funnel",
    save_dir: str = "plots",
    filename: str = "funnel.png",
    colors: Optional[List[str]] = None,
) -> str:
    """
    Plot horizontal funnel chart showing spectrum count changes across stages.
    
    Args:
        stages: Stage names (top to bottom)
        counts: Counts retained at each stage
        title: Chart title
        save_dir: Output directory
        filename: Output filename
        colors: Colors for each stage (optional, defaults to PALETTE_MAIN)
    
    Returns:
        Saved file path
    """
    setup_style()
    if colors is None:
        colors = PALETTE_MAIN[: len(stages)]

    n = len(stages)
    fig, ax = plt.subplots(figsize=(10, max(4, n * 0.7)))

    # Reverse order: largest on top
    stages_rev = stages[::-1]
    counts_rev = counts[::-1]
    colors_rev = colors[:n][::-1]

    max_count = max(counts_rev) if counts_rev else 1

    for i, (stage, count) in enumerate(zip(stages_rev, counts_rev)):
        width = count / max_count
        bar_color = colors_rev[i % len(colors_rev)]
        ax.barh(i, width, height=0.6, color=bar_color, alpha=0.85, edgecolor="white", linewidth=1)
        # Labels
        ax.text(
            width + 0.01, i,
            f"{stage}: {fmt_num(count)}",
            va="center", fontsize=FONT_SIZE_TICK,
        )

    ax.set_xlim(0, 1.35)
    ax.set_ylim(-0.5, n - 0.5)
    ax.axis("off")
    ax.set_title(title, fontsize=FONT_SIZE_TITLE, fontweight="bold", pad=12)

    return save_figure(fig, save_dir, filename)


# ============================================================
# Distribution Histogram
# ============================================================
def plot_histogram(
    data: np.ndarray,
    title: str = "",
    xlabel: str = "",
    ylabel: str = "Count",
    bins: int = 50,
    color: str = COLOR_KEEP,
    log_y: bool = False,
    vline: Optional[float] = None,
    vline_label: str = "",
    save_dir: str = "plots",
    filename: str = "histogram.png",
    figsize: Tuple[float, float] = FIGSIZE_DEFAULT,
) -> str:
    """Plot univariate histogram with optional vertical threshold line."""
    setup_style()
    fig, ax = plt.subplots(figsize=figsize)
    ax.hist(data, bins=bins, color=color, alpha=0.8, edgecolor="white", linewidth=0.5)
    if vline is not None:
        ax.axvline(vline, color=COLOR_REMOVE, linestyle="--", linewidth=1.5, label=vline_label)
        ax.legend()
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel(xlabel, fontweight="bold")
    ax.set_ylabel(ylabel, fontweight="bold")
    if log_y:
        ax.set_yscale("log")
    
    # Improve grid
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)
    
    return save_figure(fig, save_dir, filename)


# ============================================================
# Metadata Completeness Heatmap
# ============================================================
def plot_metadata_heatmap(
    metadata_df: pd.DataFrame,
    title: str = "Metadata Field Completeness",
    save_dir: str = "plots",
    filename: str = "metadata_heatmap.png",
    figsize: Tuple[float, float] = (12, 6),
    input_is_rate: bool = False,
) -> str:
    """
    Plot metadata field missing rate heatmap.

    Args:
        metadata_df: One of two formats:
            - Boolean presence DataFrame (rows=spectra, cols=fields): 
              input_is_rate=False (default) — will compute missing rate via isna().mean()
            - Pre-computed missing rate DataFrame (rows=sources, cols=fields, values in [0,1]):
              input_is_rate=True — will multiply by 100 directly
        title: Chart title
        input_is_rate: Set True when metadata_df already contains missing rates [0,1]
    """
    setup_style()

    if input_is_rate:
        # metadata_df rows=data sources, cols=fields, values=missing rate [0,1]
        df_plot = (metadata_df * 100).round(1)
    else:
        # metadata_df rows=spectra, cols=fields, values=bool/NaN (presence)
        missing_rate = metadata_df.isna().mean() * 100
        df_plot = missing_rate.to_frame().T

    # Dynamic figsize: wider when more columns, taller when more rows
    n_rows, n_cols = df_plot.shape
    if figsize == (12, 6):
        figsize = (max(12, n_cols * 1.2), max(4, n_rows * 0.7 + 2))

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        df_plot, annot=True, fmt=".1f", cmap="RdYlGn_r",
        vmin=0, vmax=100, ax=ax, cbar_kws={"label": "Missing Rate (%)"},
        linewidths=0.5, linecolor="white",
    )
    ax.set_title(title, fontsize=FONT_SIZE_TITLE, fontweight="bold", pad=15)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)

    return save_figure(fig, save_dir, filename)


# ============================================================
# Source Count Bar Chart
# ============================================================
def plot_source_counts(
    source_counts: Dict[str, int],
    title: str = "Spectrum Count by Data Source",
    xlabel: str = "Spectrum Count",
    save_dir: str = "plots",
    filename: str = "source_counts.png",
    figsize: Optional[Tuple[float, float]] = None,
    horizontal: bool = True,
) -> str:
    """Plot bar chart of spectrum counts per data source."""
    setup_style()
    # Dynamic figsize based on number of sources
    if figsize is None:
        figsize = (10, max(4, len(source_counts) * 0.5))
    # Sort by count
    sorted_items = sorted(source_counts.items(), key=lambda x: x[1])
    names = [x[0] for x in sorted_items]
    values = [x[1] for x in sorted_items]

    fig, ax = plt.subplots(figsize=figsize)
    if horizontal:
        bars = ax.barh(names, values, color=PALETTE_MAIN[0], alpha=0.85, edgecolor="white", linewidth=0.5)
        ax.set_xlabel(xlabel, fontweight="bold")
        ax.set_ylabel("Data Source", fontweight="bold")
        
        # Add value labels on bars
        for bar in bars:
            width = bar.get_width()
            ax.text(width, bar.get_y() + bar.get_height()/2, f'{fmt_num(int(width))}',
                   ha='left', va='center', fontsize=FONT_SIZE_TICK-1, color='gray')
    else:
        bars = ax.bar(names, values, color=PALETTE_MAIN[0], alpha=0.85, edgecolor="white", linewidth=0.5)
        ax.set_ylabel(xlabel, fontweight="bold")
        ax.set_xlabel("Data Source", fontweight="bold")
        plt.xticks(rotation=45, ha="right")
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, height, f'{fmt_num(int(height))}',
                   ha='center', va='bottom', fontsize=FONT_SIZE_TICK-1, color='gray')
    
    ax.set_title(title, fontweight="bold", pad=15)
    
    # Improve grid
    ax.grid(True, axis='x' if horizontal else 'y', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)

    return save_figure(fig, save_dir, filename)


# ============================================================
# Before-After Comparison Bar Chart
# ============================================================
def plot_before_after(
    labels: List[str],
    before: List[int],
    after: List[int],
    title: str = "Before vs. After Processing",
    save_dir: str = "plots",
    filename: str = "before_after.png",
    figsize: Tuple[float, float] = FIGSIZE_DEFAULT,
) -> str:
    """Plot grouped before-after comparison bar chart."""
    setup_style()
    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=figsize)
    bars1 = ax.bar(x - width / 2, before, width, label="Before", color=COLOR_REMOVE, alpha=0.8, edgecolor="white")
    bars2 = ax.bar(x + width / 2, after, width, label="After", color=COLOR_KEEP, alpha=0.8, edgecolor="white")

    ax.set_title(title, fontweight="bold", pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.legend(frameon=True, fancybox=True, shadow=False)
    
    # Add count labels on bars
    for bar in bars1:
        h = bar.get_height()
        if h > 0:
            ax.text(bar.get_x() + bar.get_width() / 2, h, f"{fmt_num(int(h))}", ha="center", va="bottom", fontsize=8, color='gray')
    for bar in bars2:
        h = bar.get_height()
        if h > 0:
            ax.text(bar.get_x() + bar.get_width() / 2, h, f"{fmt_num(int(h))}", ha="center", va="bottom", fontsize=8, color='gray')
    
    # Improve grid
    ax.grid(True, axis='y', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)

    return save_figure(fig, save_dir, filename)


# ============================================================
# Instrument Type Pie Chart
# ============================================================
def plot_instrument_pie(
    instrument_counts: pd.Series,
    title: str = "Instrument Type Distribution",
    top_n: int = 8,
    save_dir: str = "plots",
    filename: str = "instrument_pie.png",
    figsize: Tuple[float, float] = (8, 8),
) -> str:
    """Plot instrument type distribution pie chart (Top N, rest merged as 'Other')."""
    setup_style()
    top = instrument_counts.value_counts().nlargest(top_n)
    other = instrument_counts.value_counts().iloc[top_n:].sum()
    if other > 0:
        top["Other"] = other

    fig, ax = plt.subplots(figsize=figsize)
    wedges, texts, autotexts = ax.pie(
        top.values, labels=top.index, autopct="%1.1f%%",
        colors=PALETTE_MAIN[: len(top)], startangle=90,
        wedgeprops={"edgecolor": "white", "linewidth": 1},
    )
    
    # Improve text appearance
    for text in texts:
        text.set_fontsize(FONT_SIZE_TICK)
    for autotext in autotexts:
        autotext.set_fontsize(FONT_SIZE_TICK - 1)
        autotext.set_color("white")
        autotext.set_fontweight("bold")
    
    ax.set_title(title, fontsize=FONT_SIZE_TITLE, fontweight="bold", pad=15)

    return save_figure(fig, save_dir, filename)


# ============================================================
# Adduct Distribution Bar Chart
# ============================================================
def plot_adduct_distribution(
    adduct_counts: pd.Series,
    title: str = "Adduct Type Distribution",
    save_dir: str = "plots",
    filename: str = "adduct_distribution.png",
    figsize: Tuple[float, float] = (8, 5),
) -> str:
    """Plot adduct type distribution bar chart."""
    setup_style()
    counts = adduct_counts.value_counts()

    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.bar(counts.index, counts.values, color=PALETTE_MAIN[0], alpha=0.85, edgecolor="white", linewidth=0.5)
    ax.set_title(title, fontweight="bold", pad=15)
    ax.set_xlabel("Adduct Type", fontweight="bold")
    ax.set_ylabel("Spectrum Count", fontweight="bold")
    plt.xticks(rotation=45, ha="right")
    
    # Improve grid
    ax.grid(True, axis='y', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)

    return save_figure(fig, save_dir, filename)


# ============================================================
# Collision Energy Distribution
# ============================================================
def plot_collision_energy_distribution(
    ce_values: np.ndarray,
    title: str = "Collision Energy Distribution",
    save_dir: str = "plots",
    filename: str = "ce_distribution.png",
    figsize: Tuple[float, float] = FIGSIZE_DEFAULT,
) -> str:
    """Plot collision energy distribution histogram."""
    return plot_histogram(
        ce_values,
        title=title,
        xlabel="Collision Energy (eV)",
        ylabel="Count",
        bins=60,
        color=PALETTE_MAIN[1],
        save_dir=save_dir,
        filename=filename,
        figsize=figsize,
    )


# ============================================================
# Quality Dashboard (Multi-subplot)
# ============================================================
def plot_dashboard(
    stats: Dict[str, object],
    save_dir: str = "plots",
    filename: str = "quality_dashboard.png",
) -> str:
    """
    Plot dataset quality dashboard (2x2 subplots).
    
    Args:
        stats: Dictionary containing:
            - precursor_mz: np.ndarray  Precursor m/z distribution
            - peak_counts: np.ndarray  Peak count distribution
            - instrument_counts: pd.Series  Instrument type distribution
            - ionmode_counts: pd.Series or dict  Ion mode distribution
    """
    setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Dataset Quality Overview", fontsize=FONT_SIZE_TITLE + 2, fontweight="bold", y=1.02)

    # 1. Precursor m/z distribution
    ax = axes[0, 0]
    ax.hist(stats.get("precursor_mz", []), bins=80, color=PALETTE_MAIN[0], alpha=0.8, edgecolor="white", linewidth=0.5)
    ax.set_title("Precursor m/z Distribution", fontweight="bold")
    ax.set_xlabel("Precursor m/z", fontweight="bold")
    ax.set_ylabel("Count", fontweight="bold")
    ax.grid(True, alpha=0.3, linestyle='--')

    # 2. Peak count distribution
    ax = axes[0, 1]
    peak_data = stats.get("peak_counts", [])
    ax.hist(peak_data, bins=80, color=PALETTE_MAIN[1], alpha=0.8, edgecolor="white", linewidth=0.5)
    ax.set_title("Peak Count Distribution", fontweight="bold")
    ax.set_xlabel("Peak Count", fontweight="bold")
    ax.set_ylabel("Count", fontweight="bold")
    ax.axvline(300, color=COLOR_REMOVE, linestyle="--", linewidth=1.5, label="Threshold (300)")
    ax.legend(fontsize=8, frameon=True, fancybox=True)
    ax.grid(True, alpha=0.3, linestyle='--')

    # 3. Instrument type
    ax = axes[1, 0]
    inst_counts = stats.get("instrument_counts")
    if inst_counts is not None:
        top = inst_counts.value_counts().nlargest(6)
        bars = ax.barh(top.index, top.values, color=PALETTE_MAIN[2], alpha=0.85, edgecolor="white", linewidth=0.5)
        ax.set_title("Instrument Type (Top 6)", fontweight="bold")
        ax.set_xlabel("Spectrum Count", fontweight="bold")
        ax.grid(True, axis='x', alpha=0.3, linestyle='--')
        ax.set_axisbelow(True)

    # 4. Ion mode
    ax = axes[1, 1]
    ionmode = stats.get("ionmode_counts")
    if ionmode is not None:
        if isinstance(ionmode, dict):
            labels = list(ionmode.keys())
            values = list(ionmode.values())
        else:
            labels = ionmode.index.astype(str).tolist()
            values = ionmode.values.tolist()
        wedges, texts, autotexts = ax.pie(values, labels=labels, autopct="%1.1f%%", 
                                          colors=[PALETTE_MAIN[4], PALETTE_MAIN[5]], startangle=90,
                                          wedgeprops={"edgecolor": "white", "linewidth": 1})
        for text in texts:
            text.set_fontsize(FONT_SIZE_TICK)
        for autotext in autotexts:
            autotext.set_fontsize(FONT_SIZE_TICK - 1)
            autotext.set_color("white")
            autotext.set_fontweight("bold")
        ax.set_title("Ion Mode Distribution", fontweight="bold")

    plt.tight_layout()
    return save_figure(fig, save_dir, filename)
