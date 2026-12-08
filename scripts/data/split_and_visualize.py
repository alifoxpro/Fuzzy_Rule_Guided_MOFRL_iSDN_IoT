# -*- coding: utf-8 -*-
"""
============================================================================
FL-RLMAMS: Non-IID Data Split & Academic Visualization
============================================================================
*** SUPERSEDED ***
This script has been replaced by the dedicated per-dataset scripts:
  - split_diad2024.py    (DIAD 2024 with streaming mode)
  - split_ciciot2023.py  (CICIoT2023 with streaming mode)

Kept for reference only. Do NOT use for new experiments.
============================================================================
"""

import os
import sys
import io
import json
import csv
import random
import warnings
from pathlib import Path
from collections import Counter

# Force UTF-8
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import numpy as np

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    print("[WARNING] matplotlib not found. Install: pip install matplotlib")

warnings.filterwarnings('ignore')

# ============================================================================
# Configuration
# ============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DIAD_DIR = PROJECT_ROOT / "data" / "raw" / "cic_iot_diad_2024"
CIC23_DIR = PROJECT_ROOT / "data" / "raw" / "ciciot2023_organized"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
CHARTS_DIR = PROJECT_ROOT / "experiments" / "results" / "charts"

# Severity mapping
SEVERITY_MAP = {
    'DDOS': 'High', 'Mirai': 'High',
    'DOS': 'Medium',
    'Recon': 'Low', 'Benign': 'Low'
}

# Categories to keep (LFA-relevant)
KEEP_CATEGORIES = ['DDOS', 'Mirai', 'DOS', 'Recon', 'Benign']

# Non-IID distribution for 5 Links
# Each link: (High%, Medium%, Low%)
NON_IID_DIST = {
    'Link_1_Core':          {'High': 0.50, 'Medium': 0.30, 'Low': 0.20},
    'Link_2_Aggregation_L': {'High': 0.40, 'Medium': 0.20, 'Low': 0.40},
    'Link_3_Aggregation_R': {'High': 0.10, 'Medium': 0.60, 'Low': 0.30},
    'Link_4_Edge_L':        {'High': 0.05, 'Medium': 0.15, 'Low': 0.80},
    'Link_5_Edge_R':        {'High': 0.20, 'Medium': 0.30, 'Low': 0.50},
}

# Academic chart style
COLORS = {
    'High': '#E74C3C',    # Red
    'Medium': '#F39C12',  # Orange/Yellow
    'Low': '#27AE60',     # Green
}

LINK_COLORS = ['#3498DB', '#E74C3C', '#2ECC71', '#9B59B6', '#F39C12']

SEVERITY_ORDER = ['High', 'Medium', 'Low']

RANDOM_SEED = 42

# ============================================================================
# Helper Functions
# ============================================================================

def fmt_size(b):
    if b >= 1024**3: return f'{b/1024**3:.2f} GB'
    elif b >= 1024**2: return f'{b/1024**2:.1f} MB'
    else: return f'{b/1024:.1f} KB'


def fmt_num(n):
    return f'{n:,}'


def setup_academic_style():
    """Setup matplotlib for academic paper quality."""
    if not HAS_MPL:
        return
    plt.rcParams.update({
        'font.size': 12,
        'font.family': 'serif',
        'axes.labelsize': 14,
        'axes.titlesize': 15,
        'axes.titleweight': 'bold',
        'xtick.labelsize': 11,
        'ytick.labelsize': 11,
        'legend.fontsize': 11,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'axes.grid': True,
        'grid.alpha': 0.3,
        'axes.spines.top': False,
        'axes.spines.right': False,
    })


# ============================================================================
# Step 1: Count data per category
# ============================================================================

def count_categories(data_dir, dataset_name):
    """Count rows per category folder."""
    print(f'  Counting {dataset_name}...')
    results = {}

    for cat in os.listdir(data_dir):
        cat_dir = os.path.join(data_dir, cat)
        if not os.path.isdir(cat_dir):
            continue

        total_rows = 0
        total_size = 0
        file_count = 0

        for root, dirs, files in os.walk(cat_dir):
            for f in files:
                if f.endswith('.csv'):
                    fpath = os.path.join(root, f)
                    total_size += os.path.getsize(fpath)
                    file_count += 1
                    with open(fpath, 'r') as fh:
                        rc = sum(1 for _ in fh) - 1
                        if rc > 0:
                            total_rows += rc

        results[cat] = {
            'rows': total_rows,
            'size': total_size,
            'files': file_count
        }
        print(f'    {cat}: {fmt_num(total_rows)} rows, {fmt_size(total_size)}')

    return results


# ============================================================================
# Step 2: Build severity counts
# ============================================================================

def build_severity_counts(cat_counts):
    """Convert category counts to severity counts."""
    severity = {'High': 0, 'Medium': 0, 'Low': 0}
    severity_size = {'High': 0, 'Medium': 0, 'Low': 0}

    for cat, info in cat_counts.items():
        sev = SEVERITY_MAP.get(cat)
        if sev:
            severity[sev] += info['rows']
            severity_size[sev] += info['size']

    return severity, severity_size


# ============================================================================
# Step 3: Non-IID Split
# ============================================================================

def compute_non_iid_split(severity_counts, samples_per_link=None):
    """
    Compute how many samples each link gets per severity.
    If samples_per_link not specified, distribute all data.
    """
    total = sum(severity_counts.values())

    if samples_per_link is None:
        samples_per_link = total // 5  # equal total per link

    link_distribution = {}

    for link_name, dist in NON_IID_DIST.items():
        link_data = {}
        for sev in SEVERITY_ORDER:
            desired = int(samples_per_link * dist[sev])
            available = severity_counts[sev]
            link_data[sev] = min(desired, available)
        link_distribution[link_name] = link_data

    return link_distribution


def perform_non_iid_split(data_dir, dataset_name, output_subdir):
    """
    Actually split the data files into 5 link folders.
    Reads CSV files, assigns rows to links based on Non-IID distribution.
    """
    print(f'\n  Performing Non-IID split for {dataset_name}...')

    out_dir = OUTPUT_DIR / output_subdir
    os.makedirs(out_dir, exist_ok=True)

    # First pass: count all rows per severity
    severity_rows = {'High': [], 'Medium': [], 'Low': []}

    for cat in KEEP_CATEGORIES:
        cat_dir = os.path.join(data_dir, cat)
        if not os.path.exists(cat_dir):
            continue

        sev = SEVERITY_MAP[cat]

        for root, dirs, files in os.walk(cat_dir):
            for f in files:
                if f.endswith('.csv'):
                    fpath = os.path.join(root, f)
                    with open(fpath, 'r') as fh:
                        reader = csv.reader(fh)
                        header = next(reader)
                        for row in reader:
                            if len(row) >= len(header):
                                severity_rows[sev].append((row, cat))

        print(f'    Loaded {cat}: {fmt_num(len(severity_rows[sev]))} rows ({sev})')

    # Shuffle each severity
    random.seed(RANDOM_SEED)
    for sev in SEVERITY_ORDER:
        random.shuffle(severity_rows[sev])

    severity_counts = {sev: len(rows) for sev, rows in severity_rows.items()}
    total = sum(severity_counts.values())
    samples_per_link = total // 5

    print(f'    Total LFA rows: {fmt_num(total)}')
    print(f'    Samples per link (approx): {fmt_num(samples_per_link)}')

    # Compute split
    link_dist = compute_non_iid_split(severity_counts, samples_per_link)

    # Get header from first available file
    header = None
    for cat in KEEP_CATEGORIES:
        cat_dir = os.path.join(data_dir, cat)
        if not os.path.exists(cat_dir):
            continue
        for root, dirs, files in os.walk(cat_dir):
            for f in files:
                if f.endswith('.csv'):
                    with open(os.path.join(root, f), 'r') as fh:
                        reader = csv.reader(fh)
                        header = next(reader)
                    break
            if header:
                break
        if header:
            break

    # Add severity and original_category columns
    extended_header = header + ['original_category', 'severity', 'link_id']

    # Distribute rows to links
    severity_index = {'High': 0, 'Medium': 0, 'Low': 0}
    link_actual = {}
    link_rows_data = {}

    for link_name, dist in link_dist.items():
        link_rows_data[link_name] = []
        link_actual[link_name] = {'High': 0, 'Medium': 0, 'Low': 0}

        for sev in SEVERITY_ORDER:
            count = dist[sev]
            start = severity_index[sev]
            end = min(start + count, len(severity_rows[sev]))

            for i in range(start, end):
                row, cat = severity_rows[sev][i]
                extended_row = row + [cat, sev, link_name]
                link_rows_data[link_name].append(extended_row)
                link_actual[link_name][sev] += 1

            severity_index[sev] = end

    # Save each link
    for link_name, rows in link_rows_data.items():
        link_file = out_dir / f'{link_name}.csv'
        with open(link_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(extended_header)
            writer.writerows(rows)

        total_link = len(rows)
        print(f'    Saved {link_name}: {fmt_num(total_link)} rows', end='')
        for sev in SEVERITY_ORDER:
            cnt = link_actual[link_name][sev]
            pct = cnt / total_link * 100 if total_link > 0 else 0
            print(f' | {sev}: {pct:.1f}%', end='')
        print()

    # Save distribution report
    report = {
        'dataset': dataset_name,
        'total_rows': total,
        'severity_counts': severity_counts,
        'non_iid_distribution': NON_IID_DIST,
        'actual_distribution': {}
    }

    for link_name in link_dist:
        total_link = sum(link_actual[link_name].values())
        report['actual_distribution'][link_name] = {
            'total': total_link,
            'counts': link_actual[link_name],
            'percentages': {
                sev: round(link_actual[link_name][sev] / total_link * 100, 2)
                if total_link > 0 else 0
                for sev in SEVERITY_ORDER
            }
        }

    report_path = out_dir / 'distribution_report.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)

    return report


# ============================================================================
# Step 4: Academic Charts
# ============================================================================

def chart_1_original_distribution(diad_cats, cic23_cats, save_path):
    """
    Chart 1: Original dataset distribution (BEFORE filtering)
    Bar chart showing all 8 categories for both datasets.
    """
    if not HAS_MPL:
        return

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    all_cats = ['DDOS', 'DOS', 'Mirai', 'Recon', 'Benign', 'BruteForce', 'Spoofing', 'Web-Based']
    cat_colors = []
    for cat in all_cats:
        if cat in SEVERITY_MAP:
            cat_colors.append(COLORS[SEVERITY_MAP[cat]])
        else:
            cat_colors.append('#95A5A6')  # Gray for removed

    for ax, cats, title in [(axes[0], diad_cats, 'CIC IoT-DIAD 2024'),
                             (axes[1], cic23_cats, 'CICIoT2023')]:
        values = [cats.get(c, {}).get('rows', 0) for c in all_cats]
        bars = ax.barh(all_cats, values, color=cat_colors, edgecolor='white', linewidth=0.5)

        # Add value labels
        for bar, val in zip(bars, values):
            if val > 0:
                ax.text(bar.get_width() + max(values) * 0.01, bar.get_y() + bar.get_height() / 2,
                        fmt_num(val), va='center', fontsize=9)

        ax.set_xlabel('Number of Samples')
        ax.set_title(title)
        ax.invert_yaxis()

    # Legend
    legend_elements = [
        mpatches.Patch(color=COLORS['High'], label='High (DDoS, Mirai)'),
        mpatches.Patch(color=COLORS['Medium'], label='Medium (DoS)'),
        mpatches.Patch(color=COLORS['Low'], label='Low (Recon, Benign)'),
        mpatches.Patch(color='#95A5A6', label='Removed (Not LFA)'),
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.02))

    fig.suptitle('Figure 1: Original Dataset Distribution (Before Filtering)',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', pad_inches=0.3)
    plt.close()
    print(f'    Saved: {save_path}')


def chart_2_severity_comparison(diad_sev, cic23_sev, save_path):
    """
    Chart 2: Severity distribution comparison (AFTER re-labeling)
    Side-by-side grouped bar chart.
    """
    if not HAS_MPL:
        return

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # --- Subplot 1: Grouped Bar Chart ---
    x = np.arange(len(SEVERITY_ORDER))
    width = 0.35

    d_vals = [diad_sev[s] for s in SEVERITY_ORDER]
    c_vals = [cic23_sev[s] for s in SEVERITY_ORDER]

    bars1 = axes[0].bar(x - width/2, d_vals, width, label='DIAD 2024',
                         color='#3498DB', edgecolor='white')
    bars2 = axes[0].bar(x + width/2, c_vals, width, label='CICIoT2023',
                         color='#E67E22', edgecolor='white')

    axes[0].set_xlabel('Severity Level')
    axes[0].set_ylabel('Number of Samples')
    axes[0].set_title('(a) Sample Count Comparison')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(SEVERITY_ORDER)
    axes[0].legend()

    # Add value labels
    for bar in bars1:
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                     fmt_num(int(bar.get_height())), ha='center', va='bottom', fontsize=8)
    for bar in bars2:
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                     fmt_num(int(bar.get_height())), ha='center', va='bottom', fontsize=8)

    # --- Subplot 2: Pie Chart DIAD ---
    d_total = sum(d_vals)
    d_pcts = [v/d_total*100 for v in d_vals]
    wedges1, texts1, autotexts1 = axes[1].pie(
        d_vals, labels=SEVERITY_ORDER,
        colors=[COLORS[s] for s in SEVERITY_ORDER],
        autopct='%1.1f%%', startangle=90, explode=(0.05, 0.05, 0.05)
    )
    axes[1].set_title('(b) DIAD 2024 Distribution')

    # --- Subplot 3: Pie Chart CIC23 ---
    c_total = sum(c_vals)
    wedges2, texts2, autotexts2 = axes[2].pie(
        c_vals, labels=SEVERITY_ORDER,
        colors=[COLORS[s] for s in SEVERITY_ORDER],
        autopct='%1.1f%%', startangle=90, explode=(0.05, 0.05, 0.05)
    )
    axes[2].set_title('(c) CICIoT2023 Distribution')

    fig.suptitle('Figure 2: Severity Distribution After Re-labeling (LFA-Relevant Only)',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', pad_inches=0.3)
    plt.close()
    print(f'    Saved: {save_path}')


def chart_3_class_imbalance(diad_sev, cic23_sev, save_path):
    """
    Chart 3: Class Imbalance visualization
    Shows the imbalance ratio problem that justifies class-weighted loss.
    """
    if not HAS_MPL:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, sev_counts, title in [(axes[0], diad_sev, 'CIC IoT-DIAD 2024'),
                                   (axes[1], cic23_sev, 'CICIoT2023')]:
        vals = [sev_counts[s] for s in SEVERITY_ORDER]
        total = sum(vals)
        min_val = min(vals)

        bars = ax.bar(SEVERITY_ORDER, vals,
                      color=[COLORS[s] for s in SEVERITY_ORDER],
                      edgecolor='white', linewidth=0.5)

        # Add imbalance ratio labels
        for bar, val in zip(bars, vals):
            ratio = val / min_val
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + total * 0.01,
                    f'{fmt_num(val)}\n(ratio: {ratio:.1f}x)',
                    ha='center', va='bottom', fontsize=10, fontweight='bold')

        ax.set_xlabel('Severity Level')
        ax.set_ylabel('Number of Samples')
        ax.set_title(title)

        # Add imbalance ratio annotation
        max_val = max(vals)
        ir = max_val / min_val
        ax.annotate(f'Imbalance Ratio: {ir:.1f}:1',
                    xy=(0.95, 0.95), xycoords='axes fraction',
                    ha='right', va='top', fontsize=12,
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.5))

    fig.suptitle('Figure 3: Class Imbalance Analysis',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', pad_inches=0.3)
    plt.close()
    print(f'    Saved: {save_path}')


def chart_4_non_iid_distribution(report, dataset_name, save_path):
    """
    Chart 4: Non-IID distribution across 5 Links
    Stacked bar chart showing severity proportions per link.
    """
    if not HAS_MPL:
        return

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    link_names = list(NON_IID_DIST.keys())
    short_names = ['Link 1\nCore', 'Link 2\nAggr-L', 'Link 3\nAggr-R',
                   'Link 4\nEdge-L', 'Link 5\nEdge-R']

    # --- Subplot 1: Stacked Bar (Percentages) ---
    actual = report['actual_distribution']

    high_pcts = [actual[ln]['percentages']['High'] for ln in link_names]
    med_pcts = [actual[ln]['percentages']['Medium'] for ln in link_names]
    low_pcts = [actual[ln]['percentages']['Low'] for ln in link_names]

    x = np.arange(len(link_names))
    width = 0.6

    bars1 = axes[0].bar(x, high_pcts, width, label='High', color=COLORS['High'])
    bars2 = axes[0].bar(x, med_pcts, width, bottom=high_pcts, label='Medium', color=COLORS['Medium'])
    bars3 = axes[0].bar(x, low_pcts, width,
                         bottom=[h + m for h, m in zip(high_pcts, med_pcts)],
                         label='Low', color=COLORS['Low'])

    # Add percentage labels
    for i in range(len(link_names)):
        # High label
        if high_pcts[i] > 5:
            axes[0].text(x[i], high_pcts[i]/2, f'{high_pcts[i]:.0f}%',
                        ha='center', va='center', fontweight='bold', color='white', fontsize=10)
        # Medium label
        if med_pcts[i] > 5:
            axes[0].text(x[i], high_pcts[i] + med_pcts[i]/2, f'{med_pcts[i]:.0f}%',
                        ha='center', va='center', fontweight='bold', color='white', fontsize=10)
        # Low label
        if low_pcts[i] > 5:
            axes[0].text(x[i], high_pcts[i] + med_pcts[i] + low_pcts[i]/2, f'{low_pcts[i]:.0f}%',
                        ha='center', va='center', fontweight='bold', color='white', fontsize=10)

    axes[0].set_xlabel('FL Client (Link)')
    axes[0].set_ylabel('Percentage (%)')
    axes[0].set_title(f'(a) Non-IID Distribution - {dataset_name}')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_names)
    axes[0].legend(loc='upper right')
    axes[0].set_ylim(0, 110)

    # --- Subplot 2: Actual Sample Counts ---
    high_counts = [actual[ln]['counts']['High'] for ln in link_names]
    med_counts = [actual[ln]['counts']['Medium'] for ln in link_names]
    low_counts = [actual[ln]['counts']['Low'] for ln in link_names]

    axes[1].bar(x, high_counts, width, label='High', color=COLORS['High'])
    axes[1].bar(x, med_counts, width, bottom=high_counts, label='Medium', color=COLORS['Medium'])
    axes[1].bar(x, low_counts, width,
                bottom=[h + m for h, m in zip(high_counts, med_counts)],
                label='Low', color=COLORS['Low'])

    # Add total labels on top
    for i in range(len(link_names)):
        total_i = actual[link_names[i]]['total']
        axes[1].text(x[i], total_i + max(
            [actual[ln]['total'] for ln in link_names]) * 0.01,
                    fmt_num(total_i),
                    ha='center', va='bottom', fontsize=9, fontweight='bold')

    axes[1].set_xlabel('FL Client (Link)')
    axes[1].set_ylabel('Number of Samples')
    axes[1].set_title(f'(b) Sample Count per Link - {dataset_name}')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_names)
    axes[1].legend(loc='upper right')

    fig.suptitle(f'Figure 4: Non-IID Data Distribution Across 5 FL Clients ({dataset_name})',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', pad_inches=0.3)
    plt.close()
    print(f'    Saved: {save_path}')


def chart_5_network_topology(save_path):
    """
    Chart 5: Network topology diagram showing 5 links in SDN architecture.
    """
    if not HAS_MPL:
        return

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # SDN Controller
    ctrl = plt.Rectangle((4.5, 8.5), 3, 1, linewidth=2,
                          edgecolor='black', facecolor='#2C3E50', zorder=5)
    ax.add_patch(ctrl)
    ax.text(6, 9, 'SDN Controller\n(Ryu)', ha='center', va='center',
            fontsize=12, fontweight='bold', color='white', zorder=6)

    # Core Switch
    core = plt.Circle((6, 7), 0.5, linewidth=2,
                       edgecolor='black', facecolor='#E74C3C', zorder=5)
    ax.add_patch(core)
    ax.text(6, 7, 'S1\nCore', ha='center', va='center',
            fontsize=9, fontweight='bold', color='white', zorder=6)

    # Connection: Controller -> Core
    ax.annotate('', xy=(6, 7.5), xytext=(6, 8.5),
                arrowprops=dict(arrowstyle='<->', color='black', lw=1.5))
    ax.text(6.3, 8, 'OpenFlow', fontsize=8, style='italic')

    # Aggregation Switches
    aggr_positions = [(3, 5), (9, 5)]
    aggr_labels = ['S2\nAggr-L', 'S3\nAggr-R']

    for pos, label in zip(aggr_positions, aggr_labels):
        circle = plt.Circle(pos, 0.5, linewidth=2,
                            edgecolor='black', facecolor='#F39C12', zorder=5)
        ax.add_patch(circle)
        ax.text(pos[0], pos[1], label, ha='center', va='center',
                fontsize=9, fontweight='bold', color='white', zorder=6)

    # Link 1: Core -> Aggr-L
    ax.annotate('', xy=(3.4, 5.3), xytext=(5.6, 6.7),
                arrowprops=dict(arrowstyle='-', color=COLORS['High'], lw=3))
    ax.text(4.2, 6.3, 'Link 1\n(Core)', fontsize=9, fontweight='bold',
            color=COLORS['High'], ha='center',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))

    # Link 1: Core -> Aggr-R
    ax.annotate('', xy=(8.6, 5.3), xytext=(6.4, 6.7),
                arrowprops=dict(arrowstyle='-', color=COLORS['High'], lw=3))

    # Edge Switches
    edge_positions = [(1.5, 3), (4.5, 3), (7.5, 3), (10.5, 3)]
    edge_labels = ['S4\nEdge', 'S5\nEdge', 'S6\nEdge', 'S7\nEdge']

    for pos, label in zip(edge_positions, edge_labels):
        circle = plt.Circle(pos, 0.4, linewidth=2,
                            edgecolor='black', facecolor='#27AE60', zorder=5)
        ax.add_patch(circle)
        ax.text(pos[0], pos[1], label, ha='center', va='center',
                fontsize=8, fontweight='bold', color='white', zorder=6)

    # Links 2,3: Aggr -> Edge
    link_conns = [
        ((1.5, 3.4), (2.7, 4.6), 'Link 2\n(Aggr)', COLORS['Medium']),
        ((4.5, 3.4), (3.3, 4.6), 'Link 3\n(Aggr)', COLORS['Medium']),
        ((7.5, 3.4), (8.7, 4.6), 'Link 4\n(Edge)', COLORS['Low']),
        ((10.5, 3.4), (9.3, 4.6), 'Link 5\n(Edge)', COLORS['Low']),
    ]

    for (ex, ey), (ax_, ay), label, color in link_conns:
        ax.annotate('', xy=(ex, ey), xytext=(ax_, ay),
                    arrowprops=dict(arrowstyle='-', color=color, lw=2.5))

    ax.text(1.8, 4.2, 'Link 2\n(Aggr)', fontsize=8, fontweight='bold', color=COLORS['Medium'],
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))
    ax.text(4.2, 4.2, 'Link 3\n(Aggr)', fontsize=8, fontweight='bold', color=COLORS['Medium'],
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))
    ax.text(7.8, 4.2, 'Link 4\n(Edge)', fontsize=8, fontweight='bold', color=COLORS['Low'],
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))
    ax.text(10.2, 4.2, 'Link 5\n(Edge)', fontsize=8, fontweight='bold', color=COLORS['Low'],
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))

    # IoT Devices
    iot_positions = [(1.5, 1.5), (4.5, 1.5), (7.5, 1.5), (10.5, 1.5)]
    for pos in iot_positions:
        rect = plt.Rectangle((pos[0]-0.8, pos[1]-0.5), 1.6, 1, linewidth=1,
                              edgecolor='black', facecolor='#ECF0F1', zorder=5,
                              linestyle='--')
        ax.add_patch(rect)
        ax.text(pos[0], pos[1], 'IoT\nDevices', ha='center', va='center',
                fontsize=8, color='gray', zorder=6)
        ax.annotate('', xy=(pos[0], pos[1]+0.5), xytext=(pos[0], 2.6),
                    arrowprops=dict(arrowstyle='-', color='gray', lw=1, linestyle='--'))

    # Layer labels
    ax.text(11.5, 9, 'Control\nPlane', fontsize=10, ha='center', style='italic', color='gray')
    ax.text(11.5, 7, 'Core\nLayer', fontsize=10, ha='center', style='italic', color='gray')
    ax.text(11.5, 5, 'Aggregation\nLayer', fontsize=10, ha='center', style='italic', color='gray')
    ax.text(11.5, 3, 'Edge\nLayer', fontsize=10, ha='center', style='italic', color='gray')
    ax.text(11.5, 1.5, 'IoT\nLayer', fontsize=10, ha='center', style='italic', color='gray')

    ax.set_title('Figure 5: SDN-IoT Network Topology with 5 Target Links',
                 fontsize=16, fontweight='bold', pad=20)

    plt.savefig(save_path, bbox_inches='tight', pad_inches=0.3)
    plt.close()
    print(f'    Saved: {save_path}')


def chart_6_before_after_summary(diad_cats, cic23_cats, diad_sev, cic23_sev, save_path):
    """
    Chart 6: Before vs After filtering summary.
    """
    if not HAS_MPL:
        return

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    # --- Before: DIAD 2024 ---
    all_cats = list(diad_cats.keys())
    d_vals = [diad_cats[c]['rows'] for c in all_cats]
    d_colors = [COLORS.get(SEVERITY_MAP.get(c, ''), '#95A5A6') for c in all_cats]

    axes[0, 0].barh(all_cats, d_vals, color=d_colors, edgecolor='white')
    axes[0, 0].set_title('(a) BEFORE: DIAD 2024 - All 8 Categories')
    axes[0, 0].set_xlabel('Samples')
    axes[0, 0].invert_yaxis()

    # --- Before: CICIoT2023 ---
    all_cats_23 = list(cic23_cats.keys())
    c_vals = [cic23_cats[c]['rows'] for c in all_cats_23]
    c_colors = [COLORS.get(SEVERITY_MAP.get(c, ''), '#95A5A6') for c in all_cats_23]

    axes[0, 1].barh(all_cats_23, c_vals, color=c_colors, edgecolor='white')
    axes[0, 1].set_title('(b) BEFORE: CICIoT2023 - All 8 Categories')
    axes[0, 1].set_xlabel('Samples')
    axes[0, 1].invert_yaxis()

    # --- After: DIAD 2024 ---
    d_sev_vals = [diad_sev[s] for s in SEVERITY_ORDER]
    bars = axes[1, 0].bar(SEVERITY_ORDER, d_sev_vals,
                           color=[COLORS[s] for s in SEVERITY_ORDER], edgecolor='white')
    for bar, val in zip(bars, d_sev_vals):
        axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                        fmt_num(val), ha='center', va='bottom', fontsize=10)
    axes[1, 0].set_title('(c) AFTER: DIAD 2024 - 3 Severity Levels')
    axes[1, 0].set_ylabel('Samples')

    # --- After: CICIoT2023 ---
    c_sev_vals = [cic23_sev[s] for s in SEVERITY_ORDER]
    bars = axes[1, 1].bar(SEVERITY_ORDER, c_sev_vals,
                           color=[COLORS[s] for s in SEVERITY_ORDER], edgecolor='white')
    for bar, val in zip(bars, c_sev_vals):
        axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                        fmt_num(val), ha='center', va='bottom', fontsize=10)
    axes[1, 1].set_title('(d) AFTER: CICIoT2023 - 3 Severity Levels')
    axes[1, 1].set_ylabel('Samples')

    # Arrow annotations
    fig.text(0.5, 0.5, 'FILTERING + RE-LABELING', ha='center', va='center',
             fontsize=14, fontweight='bold', color='#E74C3C',
             bbox=dict(boxstyle='rarrow,pad=0.3', facecolor='#FADBD8', edgecolor='#E74C3C'))

    fig.suptitle('Figure 6: Dataset Transformation - Before vs After',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', pad_inches=0.3)
    plt.close()
    print(f'    Saved: {save_path}')


def chart_7_iid_vs_non_iid(report, dataset_name, save_path):
    """
    Chart 7: IID vs Non-IID comparison
    Shows why Non-IID is chosen.
    """
    if not HAS_MPL:
        return

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    link_names = list(NON_IID_DIST.keys())
    short_names = ['Link 1', 'Link 2', 'Link 3', 'Link 4', 'Link 5']
    x = np.arange(len(link_names))
    width = 0.25

    total = sum(report['severity_counts'].values())

    # --- IID (hypothetical) ---
    iid_pcts = {s: report['severity_counts'][s] / total * 100 for s in SEVERITY_ORDER}

    for i, sev in enumerate(SEVERITY_ORDER):
        vals = [iid_pcts[sev]] * 5
        axes[0].bar(x + i * width, vals, width, label=sev, color=COLORS[sev])

    axes[0].set_xlabel('FL Client (Link)')
    axes[0].set_ylabel('Percentage (%)')
    axes[0].set_title('(a) IID Distribution (Homogeneous)')
    axes[0].set_xticks(x + width)
    axes[0].set_xticklabels(short_names)
    axes[0].legend()
    axes[0].set_ylim(0, 100)

    # --- Non-IID (actual) ---
    actual = report['actual_distribution']

    for i, sev in enumerate(SEVERITY_ORDER):
        vals = [actual[ln]['percentages'][sev] for ln in link_names]
        axes[1].bar(x + i * width, vals, width, label=sev, color=COLORS[sev])

    axes[1].set_xlabel('FL Client (Link)')
    axes[1].set_ylabel('Percentage (%)')
    axes[1].set_title('(b) Non-IID Distribution (Heterogeneous)')
    axes[1].set_xticks(x + width)
    axes[1].set_xticklabels(short_names)
    axes[1].legend()
    axes[1].set_ylim(0, 100)

    fig.suptitle(f'Figure 7: IID vs Non-IID Distribution Comparison ({dataset_name})',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', pad_inches=0.3)
    plt.close()
    print(f'    Saved: {save_path}')


# ============================================================================
# Main
# ============================================================================

def main():
    print('=' * 80)
    print('  FL-RLMAMS: Non-IID Data Split & Academic Visualization')
    print('=' * 80)
    print()

    # Create output directories
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(CHARTS_DIR, exist_ok=True)

    if HAS_MPL:
        setup_academic_style()

    # ---------------------------------------------------------------
    # Step 1: Count categories
    # ---------------------------------------------------------------
    print('[Step 1] Counting dataset categories...')
    print()

    diad_cats = count_categories(str(DIAD_DIR), 'CIC IoT-DIAD 2024')
    print()
    cic23_cats = count_categories(str(CIC23_DIR), 'CICIoT2023')

    # ---------------------------------------------------------------
    # Step 2: Build severity counts
    # ---------------------------------------------------------------
    print()
    print('[Step 2] Building severity counts...')

    diad_sev, diad_sev_size = build_severity_counts(diad_cats)
    cic23_sev, cic23_sev_size = build_severity_counts(cic23_cats)

    print(f'  DIAD 2024:  High={fmt_num(diad_sev["High"])}, Medium={fmt_num(diad_sev["Medium"])}, Low={fmt_num(diad_sev["Low"])}')
    print(f'  CICIoT2023: High={fmt_num(cic23_sev["High"])}, Medium={fmt_num(cic23_sev["Medium"])}, Low={fmt_num(cic23_sev["Low"])}')

    # ---------------------------------------------------------------
    # Step 3: Perform Non-IID split
    # ---------------------------------------------------------------
    print()
    print('[Step 3] Performing Non-IID split on 5 Links...')

    diad_report = perform_non_iid_split(str(DIAD_DIR), 'CIC IoT-DIAD 2024', 'diad2024_5links')
    cic23_report = perform_non_iid_split(str(CIC23_DIR), 'CICIoT2023', 'ciciot2023_5links')

    # ---------------------------------------------------------------
    # Step 4: Generate academic charts
    # ---------------------------------------------------------------
    print()
    print('[Step 4] Generating academic charts...')
    print()

    chart_1_original_distribution(
        diad_cats, cic23_cats,
        str(CHARTS_DIR / 'fig1_original_distribution.png'))

    chart_2_severity_comparison(
        diad_sev, cic23_sev,
        str(CHARTS_DIR / 'fig2_severity_comparison.png'))

    chart_3_class_imbalance(
        diad_sev, cic23_sev,
        str(CHARTS_DIR / 'fig3_class_imbalance.png'))

    chart_4_non_iid_distribution(
        diad_report, 'DIAD 2024',
        str(CHARTS_DIR / 'fig4a_non_iid_diad2024.png'))

    chart_4_non_iid_distribution(
        cic23_report, 'CICIoT2023',
        str(CHARTS_DIR / 'fig4b_non_iid_ciciot2023.png'))

    chart_5_network_topology(
        str(CHARTS_DIR / 'fig5_network_topology.png'))

    chart_6_before_after_summary(
        diad_cats, cic23_cats, diad_sev, cic23_sev,
        str(CHARTS_DIR / 'fig6_before_after.png'))

    chart_7_iid_vs_non_iid(
        diad_report, 'DIAD 2024',
        str(CHARTS_DIR / 'fig7a_iid_vs_noniid_diad.png'))

    chart_7_iid_vs_non_iid(
        cic23_report, 'CICIoT2023',
        str(CHARTS_DIR / 'fig7b_iid_vs_noniid_cic23.png'))

    # ---------------------------------------------------------------
    # Summary
    # ---------------------------------------------------------------
    print()
    print('=' * 80)
    print('  COMPLETE!')
    print('=' * 80)
    print()
    print(f'  Split data saved to:')
    print(f'    {OUTPUT_DIR / "diad2024_5links/"}')
    print(f'    {OUTPUT_DIR / "ciciot2023_5links/"}')
    print()
    print(f'  Charts saved to:')
    print(f'    {CHARTS_DIR}/')
    print()
    print('  Generated charts:')
    print('    Fig 1: Original Dataset Distribution (Before Filtering)')
    print('    Fig 2: Severity Distribution (After Re-labeling)')
    print('    Fig 3: Class Imbalance Analysis')
    print('    Fig 4: Non-IID Distribution per Link (both datasets)')
    print('    Fig 5: SDN-IoT Network Topology')
    print('    Fig 6: Before vs After Summary')
    print('    Fig 7: IID vs Non-IID Comparison (both datasets)')
    print()
    print('=' * 80)


if __name__ == '__main__':
    main()
